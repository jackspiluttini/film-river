"""FLIP water on the graphics card with NVIDIA Warp. Shore metres, z up. Dense grid, 8 particles a cell, conjugate gradient with an aggregation multigrid, open face fractions, ghost fluid surface, density correction."""

import numpy as np, warp as wp

wp.config.enable_backward = False
wp.config.quiet = True
wp.init()
wp.set_device("cuda:0")
NONE = 1000000000.0
ISO = 0.5
A3 = wp.array3d


@wp.func
def tri(a: A3(dtype=float), p: wp.vec3) -> float:
    i = int(wp.floor(p[0]))
    j = int(wp.floor(p[1]))
    k = int(wp.floor(p[2]))
    i = wp.clamp(i, 0, a.shape[0] - 2)
    j = wp.clamp(j, 0, a.shape[1] - 2)
    k = wp.clamp(k, 0, a.shape[2] - 2)
    x = wp.clamp(p[0] - float(i), 0.0, 1.0)
    y = wp.clamp(p[1] - float(j), 0.0, 1.0)
    z = wp.clamp(p[2] - float(k), 0.0, 1.0)
    c0 = (a[i, j, k] * (1.0 - x) + a[i + 1, j, k] * x) * (1.0 - y) + (a[i, j + 1, k] * (1.0 - x) + a[i + 1, j + 1, k] * x) * y
    c1 = (a[i, j, k + 1] * (1.0 - x) + a[i + 1, j, k + 1] * x) * (1.0 - y) + (
        a[i, j + 1, k + 1] * (1.0 - x) + a[i + 1, j + 1, k + 1] * x
    ) * y
    return c0 * (1.0 - z) + c1 * z


@wp.func
def speed(u: A3(dtype=float), v: A3(dtype=float), w: A3(dtype=float), g: wp.vec3) -> wp.vec3:
    return wp.vec3(tri(u, g - wp.vec3(0.0, 0.5, 0.5)), tri(v, g - wp.vec3(0.5, 0.0, 0.5)), tri(w, g - wp.vec3(0.5, 0.5, 0.0)))


@wp.func
def bil(a: wp.array2d(dtype=float), x: float, y: float) -> float:
    i = wp.clamp(int(wp.floor(x)), 0, a.shape[0] - 2)
    j = wp.clamp(int(wp.floor(y)), 0, a.shape[1] - 2)
    s = wp.clamp(x - float(i), 0.0, 1.0)
    t = wp.clamp(y - float(j), 0.0, 1.0)
    return (a[i, j] * (1.0 - s) + a[i + 1, j] * s) * (1.0 - t) + (a[i, j + 1] * (1.0 - s) + a[i + 1, j + 1] * s) * t


# ===== solids
@wp.kernel
def ground(H: wp.array2d(dtype=float), o: wp.vec3, dx: float, ho: wp.vec2, hd: float, phi: A3(dtype=float)):
    i, j, k = wp.tid()
    x = (o[0] + (float(i) + 0.5) * dx - ho[0]) / hd
    y = (o[1] + (float(j) + 0.5) * dx - ho[1]) / hd
    z = o[2] + (float(k) + 0.5) * dx
    e = 0.5 * dx / hd
    h = 0.25 * (
        bil(H, x - 0.5 * e, y - 0.5 * e)
        + bil(H, x + 0.5 * e, y - 0.5 * e)
        + bil(H, x - 0.5 * e, y + 0.5 * e)
        + bil(H, x + 0.5 * e, y + 0.5 * e)
    )
    a = (bil(H, x + e, y) - bil(H, x - e, y)) / dx
    b = (bil(H, x, y + e) - bil(H, x, y - e)) / dx
    phi[i, j, k] = (z - h) / wp.sqrt(1.0 + wp.min(a * a + b * b, 400.0))


@wp.kernel
def body(
    mesh: wp.uint64,
    o: wp.vec3,
    dx: float,
    off: wp.vec3i,
    pad: float,
    base: A3(dtype=float),
    phi: A3(dtype=float),
    sv: A3(dtype=wp.vec3),
):
    a, b, c = wp.tid()
    i = a + off[0]
    j = b + off[1]
    k = c + off[2]
    p = o + wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5) * dx
    q = wp.mesh_query_point_sign_winding_number(mesh, p, 4.0 * dx + pad)
    d = 4.0 * dx
    if q.result:
        r = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        d = q.sign * wp.length(p - r) - pad
        sv[i, j, k] = wp.mesh_eval_velocity(mesh, q.face, q.u, q.v)
    else:
        sv[i, j, k] = wp.vec3(0.0, 0.0, 0.0)
    phi[i, j, k] = wp.min(base[i, j, k], d)


@wp.kernel
def openness(phi: A3(dtype=float), ax: int, idx: float, wall: int, f: A3(dtype=float)):
    i, j, k = wp.tid()
    n = wp.vec3i(phi.shape[0], phi.shape[1], phi.shape[2])
    c = wp.vec3i(i, j, k)
    m = c[ax]
    if ax != 0 and i >= n[0] or (ax != 1 and j >= n[1]) or (ax != 2 and k >= n[2]):
        f[i, j, k] = 0.0
        return
    l = wp.vec3i(i, j, k)
    l[ax] = m - 1
    r = wp.vec3i(i, j, k)
    # downstream end is open, the others are walls, the top is open air
    if m == 0:
        if ax == 1 and wall == 0:
            f[i, j, k] = wp.clamp(0.5 + phi[i, j, k] * idx, 0.0, 1.0)
        else:
            f[i, j, k] = 0.0
        return
    if m == n[ax]:
        f[i, j, k] = 0.0
        return
    f[i, j, k] = wp.clamp(0.5 + 0.5 * (phi[l[0], l[1], l[2]] + phi[r[0], r[1], r[2]]) * idx, 0.0, 1.0)
    # nothing flows into a stone
    if f[i, j, k] < 0.02 or wp.min(phi[l[0], l[1], l[2]], phi[r[0], r[1], r[2]]) * idx < -0.5:
        f[i, j, k] = 0.0


@wp.kernel
def slide(
    u: A3(dtype=float),
    v: A3(dtype=float),
    w: A3(dtype=float),
    f: A3(dtype=float),
    ax: int,
    phi: A3(dtype=float),
    sv: A3(dtype=wp.vec3),
    on: int,
    a: A3(dtype=float),
    b: A3(dtype=float),
):
    i, j, k = wp.tid()
    q = a[i, j, k]
    b[i, j, k] = q
    c = wp.vec3i(i, j, k)[ax]
    if f[i, j, k] > 0.0 or q > 100000000.0 or i > phi.shape[0] or (j > phi.shape[1]) or (k > phi.shape[2]):
        return
    if ax != 0 and i == phi.shape[0] or (ax != 1 and j == phi.shape[1]) or (ax != 2 and k == phi.shape[2]):
        return
    if c == 0 or (c == phi.shape[ax] and ax == 0):
        b[i, j, k] = 0.0
        return
    if c == phi.shape[ax]:
        return
    g = wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5)
    g[ax] = g[ax] - 0.5
    h = g - wp.vec3(0.5, 0.5, 0.5)
    n = wp.normalize(
        wp.vec3(
            tri(phi, h + wp.vec3(0.5, 0.0, 0.0)) - tri(phi, h - wp.vec3(0.5, 0.0, 0.0)),
            tri(phi, h + wp.vec3(0.0, 0.5, 0.0)) - tri(phi, h - wp.vec3(0.0, 0.5, 0.0)),
            tri(phi, h + wp.vec3(0.0, 0.0, 0.5)) - tri(phi, h - wp.vec3(0.0, 0.0, 0.5)),
        )
    )
    x = speed(u, v, w, g)
    s = wp.vec3(0.0, 0.0, 0.0)
    if on == 1:
        s = sv[
            wp.clamp(int(h[0] + 0.5), 0, sv.shape[0] - 1),
            wp.clamp(int(h[1] + 0.5), 0, sv.shape[1] - 1),
            wp.clamp(int(h[2] + 0.5), 0, sv.shape[2] - 1),
        ]
    z = wp.dot(x - s, n)
    if z < 0.0:
        b[i, j, k] = q - n[ax] * z


# ===== particles -> grid
@wp.func
def put(m: A3(dtype=float), w: A3(dtype=float), g: wp.vec3, v: float):
    i = int(wp.floor(g[0]))
    j = int(wp.floor(g[1]))
    k = int(wp.floor(g[2]))
    x = g[0] - float(i)
    y = g[1] - float(j)
    z = g[2] - float(k)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                ii = i + a
                jj = j + b
                kk = k + c
                if ii >= 0 and jj >= 0 and (kk >= 0) and (ii < m.shape[0]) and (jj < m.shape[1]) and (kk < m.shape[2]):
                    q = (x if a == 1 else 1.0 - x) * (y if b == 1 else 1.0 - y) * (z if c == 1 else 1.0 - z)
                    wp.atomic_add(m, ii, jj, kk, q * v)
                    wp.atomic_add(w, ii, jj, kk, q)


@wp.kernel
def p2g(
    X: wp.array(dtype=wp.vec3),
    V: wp.array(dtype=wp.vec3),
    o: wp.vec3,
    idx: float,
    u: A3(dtype=float),
    v: A3(dtype=float),
    w: A3(dtype=float),
    a: A3(dtype=float),
    b: A3(dtype=float),
    c: A3(dtype=float),
    rho: A3(dtype=float),
):
    n = wp.tid()
    g = (X[n] - o) * idx
    q = V[n]
    put(u, a, g - wp.vec3(0.0, 0.5, 0.5), q[0])
    put(v, b, g - wp.vec3(0.5, 0.0, 0.5), q[1])
    put(w, c, g - wp.vec3(0.5, 0.5, 0.0), q[2])
    r = g - wp.vec3(0.5, 0.5, 0.5)
    i = int(wp.floor(r[0]))
    j = int(wp.floor(r[1]))
    k = int(wp.floor(r[2]))
    x = r[0] - float(i)
    y = r[1] - float(j)
    z = r[2] - float(k)
    for e in range(2):
        for f in range(2):
            for h in range(2):
                ii = i + e
                jj = j + f
                kk = k + h
                if ii >= 0 and jj >= 0 and (kk >= 0) and (ii < rho.shape[0]) and (jj < rho.shape[1]) and (kk < rho.shape[2]):
                    wp.atomic_add(
                        rho,
                        ii,
                        jj,
                        kk,
                        0.125 * (x if e == 1 else 1.0 - x) * (y if f == 1 else 1.0 - y) * (z if h == 1 else 1.0 - z),
                    )


@wp.kernel
def normal(m: A3(dtype=float), w: A3(dtype=float), add: float):
    i, j, k = wp.tid()
    q = w[i, j, k]
    if q > 0.0001:
        x = m[i, j, k] / q
        w[i, j, k] = x
        m[i, j, k] = x + add
    else:
        m[i, j, k] = NONE
        w[i, j, k] = NONE


@wp.kernel
def fillrho(rho: A3(dtype=float), water: A3(dtype=float), phi: A3(dtype=float), idx: float):
    i, j, k = wp.tid()
    s = 1.0 - wp.clamp(0.5 + phi[i, j, k] * idx, 0.0, 1.0)
    if s <= 0.0:
        return
    # the part of the cell that is stone counts as full, but only beside real water
    m = float(0.0)
    for f in range(6):
        for e in range(1, 3):
            t = wp.vec3i(i, j, k)
            t[f // 2] = t[f // 2] + e * (2 * (f % 2) - 1)
            if (
                t[0] >= 0
                and t[1] >= 0
                and (t[2] >= 0)
                and (t[0] < rho.shape[0])
                and (t[1] < rho.shape[1])
                and (t[2] < rho.shape[2])
            ):
                m = wp.max(m, water[t[0], t[1], t[2]])
    if water[i, j, k] > 0.02 or m > 0.15 or phi[i, j, k] * idx < -3.0:
        rho[i, j, k] = water[i, j, k] + s


# ===== pressure
@wp.func
def wet(rho: A3(dtype=float), phi: A3(dtype=float), i: int, j: int, k: int, h: float) -> int:
    if i < 0 or j < 0 or k < 0 or (i >= rho.shape[0]) or (j >= rho.shape[1]) or (k >= rho.shape[2]):
        return 0
    if phi[i, j, k] < -0.5 * h:
        return 2
    if rho[i, j, k] > ISO:
        return 1
    return 0


@wp.func
def sflux(sv: A3(dtype=wp.vec3), i: int, j: int, k: int, ax: int, on: int) -> float:
    if on == 0:
        return 0.0
    a = wp.vec3i(i, j, k)
    a[ax] = a[ax] - 1
    if a[ax] < 0 or i >= sv.shape[0] or j >= sv.shape[1] or (k >= sv.shape[2]):
        return 0.0
    return 0.5 * (sv[a[0], a[1], a[2]][ax] + sv[i, j, k][ax])


@wp.kernel
def system(
    rho: A3(dtype=float),
    phi: A3(dtype=float),
    u: A3(dtype=float),
    v: A3(dtype=float),
    w: A3(dtype=float),
    fu: A3(dtype=float),
    fv: A3(dtype=float),
    fw: A3(dtype=float),
    sv: A3(dtype=wp.vec3),
    on: int,
    vin: wp.array2d(dtype=float),
    box: int,
    ex: A3(dtype=float),
    ey: A3(dtype=float),
    dx: float,
    dt: float,
    kap: float,
    z0: float,
    hout: float,
    d: A3(dtype=float),
    cx: A3(dtype=float),
    cy: A3(dtype=float),
    cz: A3(dtype=float),
    b: A3(dtype=float),
):
    i, j, k = wp.tid()
    d[i, j, k] = 0.0
    cx[i, j, k] = 0.0
    cy[i, j, k] = 0.0
    cz[i, j, k] = 0.0
    b[i, j, k] = 0.0
    if wet(rho, phi, i, j, k, dx) != 1:
        return
    dia = float(0.0)
    div = float(0.0)
    full = int(1)
    me = rho[i, j, k]
    for f in range(6):
        ax = f // 2
        up = f % 2
        t = wp.vec3i(i, j, k)
        t[ax] = t[ax] + up
        q = wp.vec3i(i, j, k)
        q[ax] = q[ax] + 2 * up - 1
        o = float(0.0)
        s = float(0.0)
        if ax == 0:
            o = fu[t[0], t[1], t[2]]
            s = u[t[0], t[1], t[2]]
        elif ax == 1:
            o = fv[t[0], t[1], t[2]]
            s = v[t[0], t[1], t[2]]
        else:
            o = fw[t[0], t[1], t[2]]
            s = w[t[0], t[1], t[2]]
        if s > 100000000.0:
            s = 0.0
        us = sflux(sv, t[0], t[1], t[2], ax, on)
        # the four sides carry the speed of the river
        if box == 1:
            if ax == 0 and up == 0 and (i == 0):
                us = ex[0, j, k]
            if ax == 0 and up == 1 and (i == rho.shape[0] - 1):
                us = ex[1, j, k]
            if ax == 1 and up == 0 and (j == 0):
                us = ey[0, i, k]
            if ax == 1 and up == 1 and (j == rho.shape[1] - 1):
                us = ey[1, i, k]
        elif ax == 1 and up == 1 and (j == rho.shape[1] - 1):
            us = vin[i, k]
        div += (2.0 * float(up) - 1.0) * (o * s + (1.0 - o) * us)
        if o > 0.0:
            if ax == 1 and up == 0 and (j == 0):
                dia += o
                b[i, j, k] = b[i, j, k] + o * 9.81 * wp.max(hout - (z0 + (float(k) + 0.5) * dx), 0.0) * dt / dx
                continue
            n = wet(rho, phi, q[0], q[1], q[2], dx)
            if n == 1:
                dia += o
                if up == 1:
                    if ax == 0:
                        cx[i, j, k] = o
                    elif ax == 1:
                        cy[i, j, k] = o
                    else:
                        cz[i, j, k] = o
            elif n == 0:
                full = 0
                r = float(0.0)
                if (
                    q[2] < rho.shape[2]
                    and q[0] >= 0
                    and (q[0] < rho.shape[0])
                    and (q[1] >= 0)
                    and (q[1] < rho.shape[1])
                    and (q[2] >= 0)
                ):
                    r = rho[q[0], q[1], q[2]]
                th = wp.clamp((me - ISO) / wp.max(me - r, 0.001), 0.15, 1.0)
                dia += o / th
            else:
                dia += o
    e = me - 1.0
    if full == 0:
        e = wp.max(e, 0.0)
    d[i, j, k] = dia * (1.0 + 5e-06) + 3e-05
    b[i, j, k] = b[i, j, k] - div + kap * wp.clamp(e, -0.15, 0.6) * dx / dt


@wp.kernel
def push(
    rho: A3(dtype=float),
    phi: A3(dtype=float),
    p: A3(dtype=float),
    f: A3(dtype=float),
    ax: int,
    dx: float,
    dt: float,
    z0: float,
    hout: float,
    u: A3(dtype=float),
):
    i, j, k = wp.tid()
    o = f[i, j, k]
    if o <= 0.0:
        u[i, j, k] = NONE
        return
    l = wp.vec3i(i, j, k)
    l[ax] = l[ax] - 1
    a = wet(rho, phi, l[0], l[1], l[2], dx)
    b = wet(rho, phi, i, j, k, dx)
    s = u[i, j, k]
    if s > 100000000.0:
        s = 0.0
    if a != 1 and b != 1:
        return
    g = float(0.0)
    if ax == 1 and j == 0:
        g = p[i, j, k] - 9.81 * wp.max(hout - (z0 + (float(k) + 0.5) * dx), 0.0) * dt / dx
    elif a == 1 and b == 1:
        g = p[i, j, k] - p[l[0], l[1], l[2]]
    elif a == 1 and b == 0:
        r = float(0.0)
        if i < rho.shape[0] and j < rho.shape[1] and (k < rho.shape[2]):
            r = rho[i, j, k]
        m = rho[l[0], l[1], l[2]]
        g = -p[l[0], l[1], l[2]] / wp.clamp((m - ISO) / wp.max(m - r, 0.001), 0.15, 1.0)
    elif b == 1 and a == 0:
        r = float(0.0)
        if l[0] >= 0 and l[1] >= 0 and (l[2] >= 0):
            r = rho[l[0], l[1], l[2]]
        m = rho[i, j, k]
        g = p[i, j, k] / wp.clamp((m - ISO) / wp.max(m - r, 0.001), 0.15, 1.0)
    elif a == 1:
        g = -p[l[0], l[1], l[2]]
    else:
        g = p[i, j, k]
    u[i, j, k] = s - g


@wp.func
def nbs(p: A3(dtype=float), cx: A3(dtype=float), cy: A3(dtype=float), cz: A3(dtype=float), i: int, j: int, k: int) -> float:
    s = float(0.0)
    if i + 1 < p.shape[0]:
        s += cx[i, j, k] * p[i + 1, j, k]
    if i > 0:
        s += cx[i - 1, j, k] * p[i - 1, j, k]
    if j + 1 < p.shape[1]:
        s += cy[i, j, k] * p[i, j + 1, k]
    if j > 0:
        s += cy[i, j - 1, k] * p[i, j - 1, k]
    if k + 1 < p.shape[2]:
        s += cz[i, j, k] * p[i, j, k + 1]
    if k > 0:
        s += cz[i, j, k - 1] * p[i, j, k - 1]
    return s


@wp.kernel
def smooth(
    b: A3(dtype=float),
    d: A3(dtype=float),
    cx: A3(dtype=float),
    cy: A3(dtype=float),
    cz: A3(dtype=float),
    col: int,
    p: A3(dtype=float),
):
    i, j, m = wp.tid()
    k = 2 * m + (i + j + col) % 2
    if k < p.shape[2] and d[i, j, k] > 0.0:
        p[i, j, k] = (b[i, j, k] + nbs(p, cx, cy, cz, i, j, k)) / d[i, j, k]


@wp.kernel
def residual(
    b: A3(dtype=float),
    d: A3(dtype=float),
    cx: A3(dtype=float),
    cy: A3(dtype=float),
    cz: A3(dtype=float),
    p: A3(dtype=float),
    c: A3(dtype=float),
):
    i, j, k = wp.tid()
    if d[i, j, k] > 0.0:
        wp.atomic_add(c, i // 2, j // 2, k // 2, b[i, j, k] - d[i, j, k] * p[i, j, k] + nbs(p, cx, cy, cz, i, j, k))


@wp.kernel
def prolong(c: A3(dtype=float), d: A3(dtype=float), p: A3(dtype=float)):
    i, j, k = wp.tid()
    if d[i, j, k] > 0.0:
        p[i, j, k] = p[i, j, k] + c[i // 2, j // 2, k // 2]


@wp.kernel
def coarse(
    d: A3(dtype=float),
    cx: A3(dtype=float),
    cy: A3(dtype=float),
    cz: A3(dtype=float),
    D: A3(dtype=float),
    X: A3(dtype=float),
    Y: A3(dtype=float),
    Z: A3(dtype=float),
):
    i, j, k = wp.tid()
    s = float(0.0)
    x = float(0.0)
    y = float(0.0)
    z = float(0.0)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                I = 2 * i + a
                J = 2 * j + b
                K = 2 * k + c
                if I < d.shape[0] and J < d.shape[1] and (K < d.shape[2]):
                    s += d[I, J, K]
                    if a == 0:
                        s -= 2.0 * cx[I, J, K]
                    else:
                        x += cx[I, J, K]
                    if b == 0:
                        s -= 2.0 * cy[I, J, K]
                    else:
                        y += cy[I, J, K]
                    if c == 0:
                        s -= 2.0 * cz[I, J, K]
                    else:
                        z += cz[I, J, K]
    D[i, j, k] = 0.5 * s
    X[i, j, k] = 0.5 * x
    Y[i, j, k] = 0.5 * y
    Z[i, j, k] = 0.5 * z


@wp.kernel
def mul(
    d: A3(dtype=float), cx: A3(dtype=float), cy: A3(dtype=float), cz: A3(dtype=float), p: A3(dtype=float), q: A3(dtype=float)
):
    i, j, k = wp.tid()
    q[i, j, k] = d[i, j, k] * p[i, j, k] - nbs(p, cx, cy, cz, i, j, k) if d[i, j, k] > 0.0 else 0.0


@wp.kernel
def dotk(a: A3(dtype=float), b: A3(dtype=float), s: wp.array(dtype=wp.float64)):
    i, j = wp.tid()
    t = float(0.0)
    for k in range(a.shape[2]):
        t += a[i, j, k] * b[i, j, k]
    wp.atomic_add(s, i, wp.float64(t))


@wp.kernel
def axpy(a: float, x: A3(dtype=float), y: A3(dtype=float)):
    i, j, k = wp.tid()
    y[i, j, k] = y[i, j, k] + a * x[i, j, k]


@wp.kernel
def xpay(x: A3(dtype=float), a: float, y: A3(dtype=float)):
    i, j, k = wp.tid()
    y[i, j, k] = x[i, j, k] + a * y[i, j, k]


@wp.kernel
def spread(a: A3(dtype=float), b: A3(dtype=float)):
    i, j, k = wp.tid()
    q = a[i, j, k]
    if q > 100000000.0:
        s = float(0.0)
        n = float(0.0)
        for f in range(6):
            t = wp.vec3i(i, j, k)
            t[f // 2] = t[f // 2] + 2 * (f % 2) - 1
            if t[0] >= 0 and t[1] >= 0 and (t[2] >= 0) and (t[0] < a.shape[0]) and (t[1] < a.shape[1]) and (t[2] < a.shape[2]):
                r = a[t[0], t[1], t[2]]
                if r < 100000000.0:
                    s += r
                    n += 1.0
        if n > 0.0:
            q = s / n
    b[i, j, k] = q


@wp.kernel
def clean(u: A3(dtype=float)):
    i, j, k = wp.tid()
    if wp.abs(u[i, j, k]) > 1000.0 or not wp.isfinite(u[i, j, k]):
        u[i, j, k] = 0.0


@wp.kernel
def change(u: A3(dtype=float), o: A3(dtype=float)):
    i, j, k = wp.tid()
    a = u[i, j, k]
    b = o[i, j, k]
    if a > 100000000.0:
        a = 0.0
        u[i, j, k] = 0.0
    o[i, j, k] = a - b if b < 100000000.0 else 0.0


# ===== grid -> particles, moving
@wp.kernel
def g2p(
    o: wp.vec3,
    idx: float,
    dt: float,
    flip: float,
    hi: wp.vec3,
    u: A3(dtype=float),
    v: A3(dtype=float),
    w: A3(dtype=float),
    a: A3(dtype=float),
    b: A3(dtype=float),
    c: A3(dtype=float),
    phi: A3(dtype=float),
    sv: A3(dtype=wp.vec3),
    on: int,
    vmax: float,
    box: int,
    X: wp.array(dtype=wp.vec3),
    V: wp.array(dtype=wp.vec3),
):
    n = wp.tid()
    x = X[n]
    g = (x - o) * idx
    q = speed(u, v, w, g)
    r = flip * (V[n] + speed(a, b, c, g)) + (1.0 - flip) * q
    l = wp.length(r)
    if l > vmax:
        r = r * (vmax / l)
    m = speed(u, v, w, (x + 0.5 * dt * q - o) * idx)
    rho = tri(phi, g - wp.vec3(0.5, 0.5, 0.5))
    y = x + dt * m
    h = 1.0 / idx
    gg = (y - o) * idx - wp.vec3(0.5, 0.5, 0.5)
    d = tri(phi, gg)
    if d < 0.12 * h:
        e = wp.vec3(
            tri(phi, gg + wp.vec3(0.5, 0.0, 0.0)) - tri(phi, gg - wp.vec3(0.5, 0.0, 0.0)),
            tri(phi, gg + wp.vec3(0.0, 0.5, 0.0)) - tri(phi, gg - wp.vec3(0.0, 0.5, 0.0)),
            tri(phi, gg + wp.vec3(0.0, 0.0, 0.5)) - tri(phi, gg - wp.vec3(0.0, 0.0, 0.5)),
        )
        e = wp.normalize(e)
        y = y + e * wp.min(0.12 * h - d, h)
        s = wp.vec3(0.0, 0.0, 0.0)
        if on == 1:
            s = sv[
                wp.clamp(int(gg[0] + 0.5), 0, sv.shape[0] - 1),
                wp.clamp(int(gg[1] + 0.5), 0, sv.shape[1] - 1),
                wp.clamp(int(gg[2] + 0.5), 0, sv.shape[2] - 1),
            ]
        z = wp.dot(r - s, e)
        if z < 0.0:
            r = r - e * z
    if box == 0:
        y = wp.vec3(
            wp.clamp(y[0], o[0] + 0.02 * h, hi[0] - 0.02 * h), wp.min(y[1], hi[1] - 0.02 * h), wp.max(y[2], o[2] + 0.02 * h)
        )
    X[n] = y
    V[n] = r


# ===== keep the river going, new water at the upper end
@wp.kernel
def columns(
    X: wp.array(dtype=wp.vec3),
    V: wp.array(dtype=wp.vec3),
    o: wp.vec3,
    c: float,
    m: wp.array2d(dtype=float),
    mx: wp.array2d(dtype=float),
    n: wp.array2d(dtype=float),
):
    q = wp.tid()
    i = int((X[q][0] - o[0]) / c)
    j = int((X[q][1] - o[1]) / c)
    if i >= 0 and j >= 0 and (i < m.shape[0]) and (j < m.shape[1]):
        wp.atomic_add(m, i, j, V[q][1])
        wp.atomic_add(mx, i, j, V[q][0])
        wp.atomic_add(n, i, j, 1.0)


@wp.kernel
def guide(
    a: wp.array2d(dtype=float),
    ax: wp.array2d(dtype=float),
    o: wp.vec3,
    c: float,
    X: wp.array(dtype=wp.vec3),
    V: wp.array(dtype=wp.vec3),
):
    q = wp.tid()
    g = (X[q][0] - o[0]) / c - 0.5
    h = (X[q][1] - o[1]) / c - 0.5
    V[q] = V[q] + wp.vec3(bil(ax, g, h), bil(a, g, h), 0.0)


@wp.kernel
def calm(
    X: wp.array(dtype=wp.vec3),
    V: wp.array(dtype=wp.vec3),
    o: wp.vec3,
    dx: float,
    hi: float,
    wide: float,
    H: wp.array2d(dtype=float),
    U: wp.array2d(dtype=float),
    g: float,
):
    """the last metre before the river comes in: no waves, no fountains at the wall"""
    n = wp.tid()
    x = X[n]
    a = 1.0 - (hi - x[1]) / wide
    if a <= 0.0:
        return
    i = (x[0] - o[0]) / dx - 0.5
    j = (x[1] - o[1]) / dx - 0.5
    h = bil(H, i, j) + 0.22
    w = wp.vec3(0.0, -bil(U, i, j) * g, 0.0)
    v = V[n] + (w - V[n]) * wp.min(0.35 * a, 1.0)
    if x[2] > h:
        v = wp.vec3(v[0] * 0.8, v[1], wp.min(v[2], 0.0))
    if x[2] > h + 0.25 and a > 0.2:
        X[n] = wp.vec3(0.0, -10000.0, 0.0)
    V[n] = v


@wp.kernel
def count(
    X: wp.array(dtype=wp.vec3),
    o: wp.vec3,
    idx: float,
    n: A3(dtype=int),
    alive: wp.array(dtype=int),
    top: float,
    ymin: float,
    cap: int,
    why: wp.array(dtype=int),
):
    q = wp.tid()
    g = (X[q] - o) * idx
    i = int(g[0])
    j = int(g[1])
    k = int(g[2])
    ok = int(1)
    if (
        X[q][1] < ymin
        or k >= n.shape[2]
        or X[q][2] > top
        or (not wp.isfinite(X[q][0]))
        or (not wp.isfinite(X[q][2]))
        or (i < 0)
        or (j < 0)
        or (k < 0)
        or (i >= n.shape[0])
        or (j >= n.shape[1])
    ):
        ok = 0
        wp.atomic_add(why, 0 if X[q][1] < ymin else 1, 1)
    else:
        r = wp.atomic_add(n, i, j, k, 1)
        if r >= cap:
            ok = 0
            wp.atomic_add(why, 2, 1)
        if r >= 8:
            wp.atomic_add(why, 3, 1)
    alive[q] = ok


@wp.kernel
def gather(
    X: wp.array(dtype=wp.vec3),
    V: wp.array(dtype=wp.vec3),
    alive: wp.array(dtype=int),
    at: wp.array(dtype=int),
    Y: wp.array(dtype=wp.vec3),
    W: wp.array(dtype=wp.vec3),
):
    q = wp.tid()
    if alive[q] == 1:
        Y[at[q]] = X[q]
        W[at[q]] = V[q]


@wp.kernel
def seed(
    n: A3(dtype=int),
    phi: A3(dtype=float),
    rho: A3(dtype=float),
    o: wp.vec3,
    dx: float,
    H: wp.array2d(dtype=float),
    U: wp.array2d(dtype=float),
    jmin: int,
    all: int,
    sd: int,
    u: A3(dtype=float),
    v: A3(dtype=float),
    w: A3(dtype=float),
    c: wp.array(dtype=int),
    cap: int,
    X: wp.array(dtype=wp.vec3),
    V: wp.array(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    z = o[2] + (float(k) + 0.5) * dx
    h = H[i, j]
    have = n[i, j, k]
    if phi[i, j, k] < 0.0:
        return
    want = int(0)
    if (all == 1 or j >= jmin) and z < h + 0.5 * dx:
        want = 8 - have
    # holes deep in the water
    elif all == 0 and have < 3 and (rho[i, j, k] > 0.8):
        if k + 2 < rho.shape[2] and rho[i, j, k + 2] > 0.8 and (rho[i, j, k + 1] > 0.8):
            want = 3 - have
    if want <= 0:
        return
    r = wp.rand_init(sd, i * 73856093 + j * 19349663 + k * 83492791)
    for m in range(want):
        s = m
        if want < 8:
            s = int(wp.randf(r) * 7.999)
        p = (
            o
            + wp.vec3(
                float(i) + 0.25 + 0.5 * float(s % 2) + 0.3 * (wp.randf(r) - 0.5),
                float(j) + 0.25 + 0.5 * float(s // 2 % 2) + 0.3 * (wp.randf(r) - 0.5),
                float(k) + 0.25 + 0.5 * float(s // 4) + 0.3 * (wp.randf(r) - 0.5),
            )
            * dx
        )
        if p[2] < h or not (all == 1 or j >= jmin):
            q = wp.atomic_add(c, 0, 1)
            if q < cap:
                X[q] = p
                V[q] = wp.vec3(0.0, -U[i, j], 0.0)
                if all == 0 and j < jmin:
                    V[q] = speed(u, v, w, (p - o) / dx)


@wp.kernel
def fastest(V: wp.array(dtype=wp.vec3), h: wp.array(dtype=int)):
    n = wp.tid()
    wp.atomic_add(h, wp.min(int(wp.length(V[n]) * 10.0), 199), 1)


@wp.kernel
def keyk(X: wp.array(dtype=wp.vec3), o: wp.vec3, idx: float, ny: int, nz: int, key: wp.array(dtype=int), at: wp.array(dtype=int)):
    n = wp.tid()
    g = (X[n] - o) * idx
    key[n] = (int(g[0]) // 4 * (ny // 4 + 1) + int(g[1]) // 4) * (nz // 4 + 1) + int(g[2]) // 4
    at[n] = n


@wp.kernel
def reorder(a: wp.array(dtype=wp.vec3), at: wp.array(dtype=int), b: wp.array(dtype=wp.vec3)):
    n = wp.tid()
    b[n] = a[at[n]]


class Flip:

    def __init__(
        s,
        lo,
        hi,
        dx,
        maxp,
        H,
        ho,
        hd,
        level,
        U,
        hout,
        slope=0.0,
        flip=0.97,
        kap=0.15,
        vmax=9.0,
        guide_time=2.5,
        body_on=False,
        box=False,
    ):
        """H height map of the ground [x, y], ho its corner, hd its cell; level(x, y) and U(x, y) take arrays"""
        s.dx = dx
        m = 16
        s.n = tuple((int(np.ceil((b - a) / dx / m)) * m for a, b in zip(lo, hi)))
        s.o = wp.vec3(*[float(q) for q in lo])
        s.hi = np.array(lo) + np.array(s.n) * dx
        s.flip, s.kap, s.vmax, s.slope, s.tg = (flip, kap, vmax, slope, guide_time)
        s.hout = float(hout)
        n = s.n
        F = tuple((q + 1 for q in n))
        z = lambda d=n, t=float: wp.zeros(d, dtype=t)
        s.u, s.v, s.w, s.a, s.b, s.c, s.t, s.fu, s.fv, s.fw = [z(F) for _ in range(10)]
        s.rho, s.base, s.water = (z(), z(), z())
        s.graph = None
        s.phi = z() if body_on else s.base
        s.on = 0
        s.box = int(box)
        s.ex, s.ey = (z((2, n[1], n[2])), z((2, n[0], n[2]))) if box else (z((1, 1, 1)), z((1, 1, 1)))
        s.sv = z(n if body_on else (2, 2, 2), wp.vec3)
        s.cnt = z(n, int)
        s.p, s.r, s.zz, s.q, s.s = [z() for _ in range(5)]
        s.lev = []
        d = n
        while True:
            s.lev.append(dict(d=z(d), x=z(d), y=z(d), z=z(d), b=None if not s.lev else z(d), p=None if not s.lev else z(d), n=d))
            if min(d) <= 4 or len(s.lev) > 6:
                break
            d = tuple(((q + 1) // 2 for q in d))
        s.max = int(maxp)
        s.X, s.V, s.Y, s.W = [wp.zeros(s.max, dtype=wp.vec3) for _ in range(4)]
        s.alive, s.at = (wp.zeros(s.max, dtype=int), wp.zeros(s.max, dtype=int))
        s.N = 0
        s.cn = wp.zeros(1, dtype=int)
        s.steps = 0
        s.time = 0.0
        s.cap = 24
        s.born = 0
        s.why = wp.zeros(4, dtype=int)
        s.info = {}
        s.dots = wp.zeros(n[0], dtype=wp.float64)
        hm = wp.array(np.ascontiguousarray(H, np.float32), dtype=float)
        wp.launch(ground, n, [hm, s.o, dx, wp.vec2(*[float(q) for q in ho]), float(hd), s.base])
        body_on and wp.copy(s.phi, s.base)
        s.faces()
        x = lo[0] + dx * (np.arange(n[0]) + 0.5)
        y = lo[1] + dx * (np.arange(n[1]) + 0.5)
        Xg, Yg = np.meshgrid(x, y, indexing="ij")
        s.Hw = wp.array(level(Xg, Yg).astype(np.float32), dtype=float)
        s.Un = U(Xg, Yg).astype(np.float32)
        s.Uw = wp.array(s.Un, dtype=float)
        zc = lo[2] + dx * (np.arange(n[2]) + 0.5)
        vin = -s.Un[:, -1:] * (zc[None] < level(Xg, Yg)[:, -1:])
        s.vin = wp.array(vin.astype(np.float32), dtype=float)
        s.gc = 0.5
        s.gn = (int((s.hi[0] - lo[0]) / s.gc) + 1, int((s.hi[1] - lo[1]) / s.gc) + 1)
        gx, gy = np.meshgrid(lo[0] + s.gc * (np.arange(s.gn[0]) + 0.5), lo[1] + s.gc * (np.arange(s.gn[1]) + 0.5), indexing="ij")
        s.Ug = -U(gx, gy)
        s.Ux = np.zeros(s.gn)
        s.gain = 1.0
        s.drive = 1.0
        s.level = level
        s.zc = zc
        s.lx = x
        s.ltop = level(Xg, Yg)[:, -1:]
        s.X0 = lo[0]

    def current(s, H, hd, ho, wanted, slow):
        """calm large flow through the real depths: div(K grad p) = 0, wanted = usual speed in the middle, slow(x, y) 0..1 = how free the water runs there"""
        nx, ny = s.gn
        k = max(1, int(round(s.gc / hd)))
        D = np.zeros(s.gn)
        X = s.X0 + s.gc * (np.arange(nx) + 0.5)
        Y = float(s.o[1]) + s.gc * (np.arange(ny) + 0.5)
        for i in range(nx):
            for j in range(ny):
                a, b = (int((X[i] - 0.5 * s.gc - ho[0]) / hd), int((Y[j] - 0.5 * s.gc - ho[1]) / hd))
                q = H[a : a + k, b : b + k]
                D[i, j] = np.clip(s.level(X[i], Y[j]) - np.maximum(q, float(s.o[2])), 0, None).mean() if q.size else 0
        gx, gy = np.meshgrid(X, Y, indexing="ij")
        K = np.maximum(D, 0.001) * slow(gx, gy) * np.maximum(D, 0.05) ** 0.5
        h = lambda a, b: 2 * a * b / (a + b)
        ex, ey = (h(K[1:], K[:-1]), h(K[:, 1:], K[:, :-1]))
        p = np.tile(np.linspace(0, 1, ny), (nx, 1))
        S = np.zeros(s.gn)
        S[1:] += ex
        S[:-1] += ex
        S[:, 1:] += ey
        S[:, :-1] += ey
        I, J = np.indices(s.gn)
        for it in range(700):
            for c in (0, 1):
                N = np.zeros(s.gn)
                N[1:] += ex * p[:-1]
                N[:-1] += ex * p[1:]
                N[:, 1:] += ey * p[:, :-1]
                N[:, :-1] += ey * p[:, 1:]
                m = ((I + J) % 2 == c) & (J > 0) & (J < ny - 1)
                p[m] += 1.9 * (N[m] / S[m] - p[m])
        fx, fy = (np.zeros((nx + 1, ny)), np.zeros((nx, ny + 1)))
        fx[1:-1] = -ex * (p[1:] - p[:-1])
        fy[:, 1:-1] = -ey * (p[:, 1:] - p[:, :-1])
        fy[:, 0], fy[:, -1] = (fy[:, 1], fy[:, -2])
        d = np.maximum(D, 0.12)
        s.Ux = 0.5 * (fx[1:] + fx[:-1]) / d
        s.Ug = 0.5 * (fy[:, 1:] + fy[:, :-1]) / d
        q = wanted / np.median(-s.Ug[(slow(gx, gy) > 0.9) & (D > 0.6 * D.max())])
        s.Ux *= q
        s.Ug *= q
        top = 3.0 * wanted
        l = np.maximum(np.hypot(s.Ux, s.Ug) / top, 1)
        s.Ux /= l
        s.Ug /= l
        s.depth = D
        s.uin = np.interp(s.lx, X, -s.Ug[:, -2])
        s.inflow(1.0)
        Xg, Yg = np.meshgrid(s.lx, float(s.o[1]) + s.dx * (np.arange(s.n[1]) + 0.5), indexing="ij")
        i = np.clip(((Xg - X[0]) / s.gc + 0.5).astype(int), 0, nx - 1)
        j = np.clip(((Yg - Y[0]) / s.gc + 0.5).astype(int), 0, ny - 1)
        s.Uw = wp.array((-s.Ug[i, j]).astype(np.float32), dtype=float)
        return -q * (fy[:, 1:-1].sum(0) * s.gc)

    def inflow(s, k):
        s.gain = float(k)
        s.vin = wp.array((-(s.uin * k)[:, None] * (s.zc[None] < s.ltop)).astype(np.float32), dtype=float)

    def faces(s):
        F = tuple((q + 1 for q in s.n))
        for ax, f in enumerate((s.fu, s.fv, s.fw)):
            wp.launch(openness, F, [s.phi, ax, 1.0 / s.dx, s.box, f])

    def fill(s, all=True, jm=3):
        s.cnt.zero_()
        if s.N:
            wp.launch(
                count,
                s.N,
                [s.X, s.o, 1.0 / s.dx, s.cnt, s.alive, float(s.hi[2]) - 0.5 * s.dx, float(s.o[1]) + 0.1 * s.dx, s.cap, s.why],
            )
            s.pack()
        s.cn.fill_(s.N)
        n_ = s.N
        wp.launch(
            seed,
            s.n,
            [
                s.cnt,
                s.phi,
                s.rho,
                s.o,
                s.dx,
                s.Hw,
                s.Uw,
                s.n[1] - jm,
                int(all),
                s.steps + 1,
                s.u,
                s.v,
                s.w,
                s.cn,
                s.max,
                s.X,
                s.V,
            ],
        )
        s.N = min(int(s.cn.numpy()[0]), s.max)
        s.born += s.N - n_

    def pack(s):
        wp.utils.array_scan(s.alive[: s.N], s.at[: s.N], inclusive=False)
        m = int(s.at[s.N - 1 : s.N].numpy()[0] + s.alive[s.N - 1 : s.N].numpy()[0])
        wp.launch(gather, s.N, [s.X, s.V, s.alive, s.at, s.Y, s.W])
        s.X, s.Y = (s.Y, s.X)
        s.V, s.W = (s.W, s.V)
        s.N = m

    def sort(s):
        k, a = (wp.zeros(2 * s.N, dtype=int), wp.zeros(2 * s.N, dtype=int))
        wp.launch(keyk, s.N, [s.X, s.o, 1.0 / s.dx, s.n[1], s.n[2], k, a])
        wp.utils.radix_sort_pairs(k, a, s.N)
        wp.launch(reorder, s.N, [s.X, a, s.Y])
        wp.launch(reorder, s.N, [s.V, a, s.W])
        s.X, s.Y = (s.Y, s.X)
        s.V, s.W = (s.W, s.V)

    def set_body(s, mesh, lo, hi, pad=0.0):
        a = [max(0, int((lo[i] - s.o[i]) / s.dx) - 5) for i in range(3)]
        b = [min(s.n[i], int((hi[i] - s.o[i]) / s.dx) + 6) for i in range(3)]
        wp.copy(s.phi, s.base)
        s.sv.zero_()
        s.on = 1
        if all((q > p for p, q in zip(a, b))):
            wp.launch(
                body, tuple((q - p for p, q in zip(a, b))), [mesh.id, s.o, s.dx, wp.vec3i(*a), float(pad), s.base, s.phi, s.sv]
            )
        s.faces()

    def dot(s, a, b):
        s.dots.zero_()
        wp.launch(dotk, s.n[:2], [a, b, s.dots])
        return float(s.dots.numpy().sum())

    def vcycle(s, r, z):
        L = s.lev
        L[0]["b"], L[0]["p"] = (r, z)
        h = lambda d: (d[0], d[1], (d[2] + 1) // 2)
        for l, q in enumerate(L):
            q["p"].zero_()
            last = l == len(L) - 1
            for i in range(12 if last else 2):
                for c in (0, 1):
                    wp.launch(smooth, h(q["n"]), [q["b"], q["d"], q["x"], q["y"], q["z"], c, q["p"]])
            if last:
                for i in range(12):
                    for c in (1, 0):
                        wp.launch(smooth, h(q["n"]), [q["b"], q["d"], q["x"], q["y"], q["z"], c, q["p"]])
            else:
                L[l + 1]["b"].zero_()
                wp.launch(residual, q["n"], [q["b"], q["d"], q["x"], q["y"], q["z"], q["p"], L[l + 1]["b"]])
        for l in range(len(L) - 2, -1, -1):
            q = L[l]
            wp.launch(prolong, q["n"], [L[l + 1]["p"], q["d"], q["p"]])
            for i in range(2):
                for c in (1, 0):
                    wp.launch(smooth, h(q["n"]), [q["b"], q["d"], q["x"], q["y"], q["z"], c, q["p"]])

    def solve(s, tol=0.002, most=40):
        L = s.lev
        for a, b in zip(L, L[1:]):
            wp.launch(coarse, b["n"], [a["d"], a["x"], a["y"], a["z"], b["d"], b["x"], b["y"], b["z"]])
        q = L[0]
        s.p.zero_()
        r0 = s.dot(s.r, s.r) ** 0.5
        if r0 < 1e-12:
            return (0, 0.0)
        if s.graph is None:
            with wp.ScopedCapture() as c:
                s.vcycle(s.r, s.zz)
            s.graph = c.graph
        wp.capture_launch(s.graph)
        wp.copy(s.s, s.zz)
        rz = s.dot(s.r, s.zz)
        e = 1.0
        for it in range(1, most + 1):
            wp.launch(mul, s.n, [q["d"], q["x"], q["y"], q["z"], s.s, s.q])
            al = rz / s.dot(s.s, s.q)
            wp.launch(axpy, s.n, [al, s.s, s.p])
            wp.launch(axpy, s.n, [-al, s.q, s.r])
            e = s.dot(s.r, s.r) ** 0.5 / r0
            if e < tol or not np.isfinite(e):
                break
            wp.capture_launch(s.graph)
            new = s.dot(s.r, s.zz)
            wp.launch(xpay, s.n, [s.zz, new / rz, s.s])
            rz = new
        return (it, e)

    def step(s, dt):
        F = tuple((q + 1 for q in s.n))
        idx = 1.0 / s.dx
        for q in (s.u, s.v, s.w, s.a, s.b, s.c, s.rho):
            q.zero_()
        wp.launch(p2g, s.N, [s.X, s.V, s.o, idx, s.u, s.v, s.w, s.a, s.b, s.c, s.rho])
        for m, k, g in ((s.u, s.a, 0.0), (s.v, s.b, -s.slope * 9.81 * dt), (s.w, s.c, -9.81 * dt)):
            wp.launch(normal, F, [m, k, g])
        wp.copy(s.water, s.rho)
        wp.launch(fillrho, s.n, [s.rho, s.water, s.phi, idx])
        L = s.lev[0]
        z0 = float(s.o[2])
        wp.launch(
            system,
            s.n,
            [
                s.rho,
                s.phi,
                s.u,
                s.v,
                s.w,
                s.fu,
                s.fv,
                s.fw,
                s.sv,
                s.on,
                s.vin,
                s.box,
                s.ex,
                s.ey,
                s.dx,
                dt,
                s.kap,
                z0,
                s.hout,
                L["d"],
                L["x"],
                L["y"],
                L["z"],
                s.r,
            ],
        )
        s.info["it"], s.info["err"] = s.solve()
        for ax, (m, f) in enumerate(((s.u, s.fu), (s.v, s.fv), (s.w, s.fw))):
            wp.launch(push, F, [s.rho, s.phi, s.p, f, ax, s.dx, dt, z0, s.hout, m])
        for name in "uvw":
            for _ in range(6):
                m = getattr(s, name)
                wp.launch(spread, F, [m, s.t])
                setattr(s, name, s.t)
                s.t = m
        # no empty mark (1e9) may enter the next step
        for m in (s.u, s.v, s.w):
            wp.launch(clean, F, [m])
        for ax, name in enumerate("uvw"):
            m = getattr(s, name)
            wp.launch(slide, F, [s.u, s.v, s.w, getattr(s, "f" + name), ax, s.phi, s.sv, s.on, m, s.t])
            setattr(s, name, s.t)
            s.t = m
        if s.box:
            s.border()
        for m, k in ((s.u, s.a), (s.v, s.b), (s.w, s.c)):
            wp.launch(change, F, [m, k])
        wp.launch(
            g2p,
            s.N,
            [
                s.o,
                idx,
                dt,
                s.flip,
                wp.vec3(*[float(q) for q in s.hi]),
                s.u,
                s.v,
                s.w,
                s.a,
                s.b,
                s.c,
                s.phi,
                s.sv,
                s.on,
                s.vmax,
                s.box,
                s.X,
                s.V,
            ],
        )
        s.steps += 1
        s.time += dt
        if s.tg:
            m, mx, n = [wp.zeros(s.gn, dtype=float) for _ in range(3)]
            wp.launch(columns, s.N, [s.X, s.V, s.o, s.gc, m, mx, n])
            m, mx, n = (m.numpy(), mx.numpy(), n.numpy())
            s.fillh = n * (0.5 * s.dx) ** 3 / s.gc**2
            for _ in range(3):
                for ax in (0, 1):
                    m, mx, n = [
                        0.5 * q
                        + 0.25
                        * (
                            np.concatenate([q.take([0], ax), q.take(range(q.shape[ax] - 1), ax)], ax)
                            + np.concatenate([q.take(range(1, q.shape[ax]), ax), q.take([-1], ax)], ax)
                        )
                        for q in (m, mx, n)
                    ]
            ok = n > 1
            d = np.maximum(n, 1)
            s.mean = np.where(ok, m / d, s.Ug)
            g = np.where(ok, (s.Ug * s.drive - s.mean) * dt / s.tg, 0)
            gx = np.where(ok, (s.Ux * s.drive - mx / d) * dt / s.tg, 0)
            wp.launch(
                guide,
                s.N,
                [wp.array(g.astype(np.float32), dtype=float), wp.array(gx.astype(np.float32), dtype=float), s.o, s.gc, s.X, s.V],
            )
        if not s.box:
            wp.launch(calm, s.N, [s.X, s.V, s.o, s.dx, float(s.hi[1]), 1.4, s.Hw, s.Uw, s.gain])
        s.feed() if s.box else s.fill(False)
        if s.steps % 12 == 0:
            s.sort()

    def quick(s):
        h = wp.zeros(200, dtype=int)
        wp.launch(fastest, s.N, [s.V, h])
        c = np.cumsum(h.numpy())
        return (np.searchsorted(c, 0.9995 * c[-1]) + 1) / 10.0

    def picture(s, cfl=3.0, least=1, before=None):
        """one film picture of 1/24 s"""
        n = max(least, int(np.ceil(s.quick() / 24.0 / (cfl * s.dx))))
        n = min(n, 16)
        for i in range(n):
            if before:
                before((i + 1.0) / n, n)
            s.step(1 / 24.0 / n)
        s.info["n"] = n
        return n
