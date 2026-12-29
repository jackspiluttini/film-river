"""Particles -> smooth closed water skin, in slabs along the river so that it fits on the card. Averaged positions (Zhu and Bridson 2005) with a stretched kernel along the skin, then marching cubes."""

import numpy as np, flip

wp = flip.wp
A3 = wp.array3d


@wp.kernel
def pick(
    X: wp.array(dtype=wp.vec3),
    o: wp.vec3,
    idx: float,
    rho: A3(dtype=float),
    y0: float,
    y1: float,
    c: wp.array(dtype=int),
    out: wp.array(dtype=int),
    cap: int,
):
    n = wp.tid()
    x = X[n]
    if x[1] < y0 or x[1] >= y1:
        return
    g = (x - o) * idx
    i = int(g[0])
    j = int(g[1])
    k = int(g[2])
    deep = int(1)
    for f in range(6):
        t = wp.vec3i(i, j, k)
        t[f // 2] = t[f // 2] + 2 * (2 * (f % 2) - 1)
        if t[2] < 0:
            continue
        if t[0] < 0 or t[1] < 0 or t[0] >= rho.shape[0] or (t[1] >= rho.shape[1]):
            continue
        if t[2] >= rho.shape[2]:
            deep = 0
            continue
        if rho[t[0], t[1], t[2]] < 0.82:
            deep = 0
    if deep == 1:
        return
    q = wp.atomic_add(c, 0, 1)
    if q < cap:
        out[q] = n


@wp.kernel
def lay(
    X: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    o: wp.vec3,
    ih: float,
    R: float,
    w: A3(dtype=float),
    a: A3(dtype=wp.vec3),
):
    x = X[ids[wp.tid()]]
    g = (x - o) * ih
    r = R * ih
    lo = wp.vec3i(int(wp.ceil(g[0] - r)), int(wp.ceil(g[1] - r)), int(wp.ceil(g[2] - r)))
    for i in range(lo[0], int(g[0] + r) + 1):
        for j in range(lo[1], int(g[1] + r) + 1):
            for k in range(lo[2], int(g[2] + r) + 1):
                if i >= 0 and j >= 0 and (k >= 0) and (i < w.shape[0]) and (j < w.shape[1]) and (k < w.shape[2]):
                    d = wp.vec3(float(i), float(j), float(k)) - g
                    s = 1.0 - wp.dot(d, d) / (r * r)
                    if s > 0.0:
                        s = s * s * s
                        wp.atomic_add(w, i, j, k, s)
                        wp.atomic_add(a, i, j, k, d * -s)


@wp.kernel
def dist(
    w: A3(dtype=float),
    a: A3(dtype=wp.vec3),
    rad: float,
    h: float,
    o: wp.vec3,
    so: wp.vec3,
    idx: float,
    rho: A3(dtype=float),
    solid: A3(dtype=float),
    f: A3(dtype=float),
):
    i, j, k = wp.tid()
    s = w[i, j, k]
    g = (o + wp.vec3(float(i), float(j), float(k)) * h - so) * idx - wp.vec3(0.5, 0.5, 0.5)
    d = float(2.0)
    if s > 0.001:
        d = (wp.length(a[i, j, k]) / s * h - rad) / h
    elif flip.tri(rho, g) > 0.6:
        d = -2.0
    # goes on inside the stones, so only the open skin is left
    f[i, j, k] = wp.min(d, flip.tri(solid, g) / h + 1.0 / (idx * h))


@wp.kernel
def dry(
    p: wp.array(dtype=wp.vec3), t: wp.array(dtype=int), so: wp.vec3, idx: float, solid: A3(dtype=float), keep: wp.array(dtype=int)
):
    n = wp.tid()
    c = float(-9.0)
    for e in range(3):
        c = wp.max(c, flip.tri(solid, (p[t[3 * n + e]] - so) * idx - wp.vec3(0.5, 0.5, 0.5)))
    keep[n] = 1 if c * idx > -0.25 else 0


@wp.kernel
def soft(a: A3(dtype=float), b: A3(dtype=float)):
    i, j, k = wp.tid()
    c = a[i, j, k]
    s = float(0.0)
    n = float(0.0)
    for f in range(6):
        t = wp.vec3i(i, j, k)
        t[f // 2] = t[f // 2] + 2 * (f % 2) - 1
        if t[0] >= 0 and t[1] >= 0 and (t[2] >= 0) and (t[0] < a.shape[0]) and (t[1] < a.shape[1]) and (t[2] < a.shape[2]):
            s += wp.clamp(a[t[0], t[1], t[2]], -2.0, 2.0)
            n += 1.0
    b[i, j, k] = 0.4 * wp.clamp(c, -2.0, 2.0) + 0.6 * s / n


@wp.kernel
def wide(a: A3(dtype=float), ax: int, d: int, b: A3(dtype=float)):
    i, j, k = wp.tid()
    p = wp.vec3i(i, j, k)
    q = p
    p[ax] = wp.max(p[ax] - d, 0)
    q[ax] = wp.min(q[ax] + d, a.shape[ax] - 1)
    b[i, j, k] = 0.5 * wp.min(a[i, j, k], 1.0) + 0.25 * (wp.min(a[p[0], p[1], p[2]], 1.0) + wp.min(a[q[0], q[1], q[2]], 1.0))


@wp.kernel
def fill(f: A3(dtype=float), o: wp.vec3, h: float, so: wp.vec3, idx: float, B: A3(dtype=float), sig: float):
    """no air pockets inside the water: where the water all around is mostly full, it is water"""
    i, j, k = wp.tid()
    f[i, j, k] = wp.min(
        f[i, j, k],
        wp.max(
            (0.72 - flip.tri(B, (o + wp.vec3(float(i), float(j), float(k)) * h - so) * idx - wp.vec3(0.5, 0.5, 0.5)))
            * 2.5
            * sig
            / h,
            -2.0,
        ),
    )


def fullness(s, sig=0.07):
    """how full the water is within a hand's breadth (work fields of the pressure step, free between the steps)"""
    a, b = (s.zz, s.q)
    wp.copy(a, s.rho)
    left = 2.0 * (sig / s.dx) ** 2
    d = 1
    while left > 0.5:
        while (d + 1) ** 2 <= left / 2 and d < 8:
            d += 1
        for ax in range(3):
            wp.launch(wide, s.n, [a, ax, d, b])
            a, b = (b, a)
        left -= d * d
        d = max(1, d // 2)
    return (a, sig)


@wp.kernel
def at_vert(
    p: wp.array(dtype=wp.vec3),
    so: wp.vec3,
    idx: float,
    u: A3(dtype=float),
    v: A3(dtype=float),
    w: A3(dtype=float),
    out: wp.array(dtype=wp.vec3),
):
    n = wp.tid()
    out[n] = flip.speed(u, v, w, (p[n] - so) * idx)


def field(s, lo, n, h, rounds=2, R=2.1, rad=0.95, cap=40000000, u=None):
    """distance to the skin in metres (solids not in it) for a grid of n points from lo, step h"""
    ps = 0.5 * s.dx
    w, f, b = [wp.zeros(n, dtype=float) for _ in range(3)]
    a = wp.zeros(n, dtype=wp.vec3)
    ids = wp.zeros(min(cap, max(s.N, 1)), dtype=int)
    c = wp.zeros(1, dtype=int)
    o = wp.vec3(*[float(q) for q in lo])
    wp.launch(pick, s.N, [s.X, s.o, 1 / s.dx, s.rho, float(o[1]) - R * ps, float(o[1]) + n[1] * h + R * ps, c, ids, len(ids)])
    m = min(int(c.numpy()[0]), len(ids))
    far = wp.full((2, 2, 2), 1000.0, dtype=float)
    wp.launch(lay, m, [s.X, ids, o, 1 / h, R * ps, w, a])
    wp.launch(dist, n, [w, a, rad * ps, h, o, s.o, 1 / s.dx, s.rho, far, f])
    for _ in range(rounds):
        wp.launch(soft, n, [f, b])
        f, b = (b, f)
    # in steps of h, -2 to 2
    B, sg = fullness(s)
    wp.launch(fill, n, [f, o, h, s.o, 1 / s.dx, B, sg])
    return f


def skin(s, fine=0.5, rounds=2, zlo=-1000.0, slab=3.0, cap=40000000, R=2.1, rad=0.95):
    """list of (points, triangles, speeds) numpy per slab, in shore metres; slabs share their border exactly"""
    h = s.dx * fine
    ps = 0.5 * s.dx
    nx = int((s.hi[0] - s.o[0]) / h) + 1
    z0 = max(float(s.o[2]), zlo)
    nz = int((s.hi[2] - z0) / h) + 1
    per = int(slab / h)
    ny = int((s.hi[1] - s.o[1]) / h) + 1
    g = 4
    out = []
    ids = wp.zeros(min(cap, max(s.N, 1)), dtype=int)
    c = wp.zeros(1, dtype=int)
    mc = None
    dim = (nx, per + 1 + 2 * g, nz)
    w, f, b = [wp.zeros(dim, dtype=float) for _ in range(3)]
    a = wp.zeros(dim, dtype=wp.vec3)
    FB, sg = fullness(s)
    for j0 in range(0, ny - 1, per):
        o = wp.vec3(float(s.o[0]), float(s.o[1]) + (j0 - g) * h, z0)
        w.zero_()
        a.zero_()
        c.zero_()
        wp.launch(
            pick, s.N, [s.X, s.o, 1 / s.dx, s.rho, float(o[1]) - R * ps, float(o[1]) + dim[1] * h + R * ps, c, ids, len(ids)]
        )
        n = min(int(c.numpy()[0]), len(ids))
        if not n:
            continue
        wp.launch(lay, n, [s.X, ids, o, 1 / h, R * ps, w, a])
        wp.launch(dist, dim, [w, a, rad * ps, h, o, s.o, 1 / s.dx, s.rho, s.base, f])
        for _ in range(rounds):
            wp.launch(soft, dim, [f, b])
            f, b = (b, f)
        wp.launch(fill, dim, [f, o, h, s.o, 1 / s.dx, FB, sg])
        q = wp.array(ptr=f.ptr + g * f.strides[1], shape=(nx, per + 1, nz), strides=f.strides, dtype=float, device=f.device)
        k = wp.zeros((nx, per + 1, nz), dtype=float)
        wp.copy(k, q.contiguous())
        mc = wp.MarchingCubes(
            nx,
            per + 1,
            nz,
            domain_bounds_lower_corner=wp.vec3(float(o[0]), float(o[1]) + g * h, z0),
            domain_bounds_upper_corner=wp.vec3(float(o[0]) + (nx - 1) * h, float(o[1]) + (g + per) * h, z0 + (nz - 1) * h),
        )
        mc.surface(k, 0.0)
        if mc.verts is None or not len(mc.verts):
            continue
        v = wp.zeros(len(mc.verts), dtype=wp.vec3)
        wp.launch(at_vert, len(v), [mc.verts, s.o, 1 / s.dx, s.u, s.v, s.w, v])
        kp = wp.zeros(len(mc.indices) // 3, dtype=int)
        wp.launch(dry, len(kp), [mc.verts, mc.indices, s.o, 1 / s.dx, s.base, kp])
        t = mc.indices.numpy().reshape(-1, 3)[kp.numpy() > 0]
        use = np.zeros(len(v), bool)
        use[t] = True
        new = np.cumsum(use) - 1
        out.append((mc.verts.numpy()[use], new[t].astype(np.int32), v.numpy()[use]))
    return out
