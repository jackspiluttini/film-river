"""White water after Ihmsen, Akinci, Becker, Teschner 2012 (trapped air, wave crests, energy), born from the grid. 0 spray flies, 1 foam rides on the skin, 2 bubbles rise."""

import numpy as np, flip

wp = flip.wp
A3 = wp.array3d


@wp.func
def ramp(v: float, a: float, b: float) -> float:
    return wp.clamp((v - a) / (b - a), 0.0, 1.0)


@wp.func
def grad(r: A3(dtype=float), g: wp.vec3) -> wp.vec3:
    return wp.vec3(
        flip.tri(r, g + wp.vec3(1.0, 0.0, 0.0)) - flip.tri(r, g - wp.vec3(1.0, 0.0, 0.0)),
        flip.tri(r, g + wp.vec3(0.0, 1.0, 0.0)) - flip.tri(r, g - wp.vec3(0.0, 1.0, 0.0)),
        flip.tri(r, g + wp.vec3(0.0, 0.0, 1.0)) - flip.tri(r, g - wp.vec3(0.0, 0.0, 1.0)),
    )


@wp.kernel
def blur(a: A3(dtype=float), ax: int, b: A3(dtype=float)):
    i, j, k = wp.tid()
    l = wp.vec3i(i, j, k)
    r = wp.vec3i(i, j, k)
    l[ax] = wp.max(l[ax] - 1, 0)
    r[ax] = wp.min(r[ax] + 1, a.shape[ax] - 1)
    b[i, j, k] = 0.5 * wp.min(a[i, j, k], 1.0) + 0.25 * (wp.min(a[l[0], l[1], l[2]], 1.0) + wp.min(a[r[0], r[1], r[2]], 1.0))


@wp.kernel
def birth(
    r: A3(dtype=float),
    phi: A3(dtype=float),
    u: A3(dtype=float),
    v: A3(dtype=float),
    w: A3(dtype=float),
    o: wp.vec3,
    dx: float,
    dt: float,
    seed: int,
    T: wp.vec2,
    C: wp.vec2,
    E: wp.vec2,
    kt: float,
    kc: float,
    life: wp.vec2,
    X: wp.array(dtype=wp.vec3),
    V: wp.array(dtype=wp.vec3),
    L: wp.array(dtype=float),
    A: wp.array(dtype=float),
    n: wp.array(dtype=int),
    stat: wp.array(dtype=int),
    water: A3(dtype=float),
    crowd: A3(dtype=float),
    full: float,
    kb: float,
    e: float,
    deep: int,
    base: A3(dtype=float),
    sv: A3(dtype=wp.vec3),
    on: int,
    B: wp.vec2,
):
    i, j, k = wp.tid()
    q = r[i, j, k]
    if (
        q < 0.25
        or k + 3 >= r.shape[2]
        or i < 2
        or (j < 2)
        or (k < 2)
        or (i + 3 >= r.shape[0])
        or (j + 5 >= r.shape[1])
        or (phi[i, j, k] < 0.0)
    ):
        return
    # never on dry stone or on the animal
    if water[i, j, k] < 0.15:
        return
    # only the uppermost water
    if r[i, j, wp.min(k + deep, r.shape[2] - 1)] > 0.6:
        return
    g = wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5)
    c = flip.speed(u, v, w, g)
    s = wp.length(c)
    en = ramp(0.5 * s * s, E[0], E[1])
    col = float(0.0)
    # beside the animal his own speed counts: foam collar and wake
    if on == 1 and phi[i, j, k] < 0.1 and (phi[i, j, k] < base[i, j, k] - dx):
        near = sv[i, j, k]
        for a_ in range(-1, 2):
            for b_ in range(-1, 2):
                if i + 2 * a_ >= 0 and j + 2 * b_ >= 0 and (i + 2 * a_ < r.shape[0]) and (j + 2 * b_ < r.shape[1]):
                    y_ = sv[i + 2 * a_, j + 2 * b_, k]
                    if wp.length(y_) > wp.length(near):
                        near = y_
        col = ramp(wp.length(c - near), 0.35, 1.3)
        en = wp.max(en, col)
    if en <= 0.0:
        return
    # over 5 cm at every cell size
    q2 = 0.5 / (e * dx)
    gx = (flip.speed(u, v, w, g + wp.vec3(e, 0.0, 0.0)) - flip.speed(u, v, w, g - wp.vec3(e, 0.0, 0.0))) * q2
    gy = (flip.speed(u, v, w, g + wp.vec3(0.0, e, 0.0)) - flip.speed(u, v, w, g - wp.vec3(0.0, e, 0.0))) * q2
    gz = (c - flip.speed(u, v, w, g - wp.vec3(0.0, 0.0, e))) * 2.0 * q2
    # hard braking: the foot of a drop
    sh = wp.sqrt(wp.dot(gx, gx) + wp.dot(gy, gy) + wp.dot(gz, gz))
    cv = -(gx[0] + gy[1])
    br = ramp(-wp.dot(c[0] * gx + c[1] * gy + c[2] * gz, c / s), B[0], B[1])
    # strain, more where the skin is pulled together
    t = ramp(sh, T[0], T[1]) * (0.02 + 0.98 * ramp(cv, 0.0, 0.6 * T[1]))
    h = g - wp.vec3(0.5, 0.5, 0.5)
    m = -grad(r, h)
    l = wp.length(m)
    cr = float(0.0)
    if l > 0.001 and s > 0.3:
        m = m / l
        f = wp.dot(m, c / s)
        a = wp.normalize(-grad(r, h + wp.vec3(e, 0.0, 0.0)))
        b = wp.normalize(-grad(r, h - wp.vec3(e, 0.0, 0.0)))
        d = wp.normalize(-grad(r, h + wp.vec3(0.0, e, 0.0)))
        p = wp.normalize(-grad(r, h - wp.vec3(0.0, e, 0.0)))
        cu = (a[0] - b[0] + d[1] - p[1]) * q2
        if f > 0.5:
            cr = ramp(cu, C[0], C[1]) * ramp(f, 0.5, 0.8)
        # steep faces
        if m[2] < 0.55 and s > 0.8 and (f > 0.2):
            cr = wp.max(cr, 0.5 * ramp(cu, 0.5 * C[0], C[1]))
    wp.atomic_add(stat, wp.min(int(sh), 99), 1)
    wp.atomic_add(stat, 100 + wp.min(int(wp.max(cv, 0.0)), 99), 1)
    ex = (
        en
        * (kt * t + kc * cr + kb * br + 0.3 * kb * col)
        * dt
        * dx
        * dx
        * 0.05
        * wp.min(q, 1.0)
        * (2.0 / float(deep))
        * (1.0 - wp.clamp(crowd[i, j, k] / (3.0 * full), 0.0, 1.0))
    )
    z = wp.rand_init(seed, i * 73856093 + j * 19349663 + k * 83492791)
    N = int(ex + wp.randf(z))
    a1 = kt * t
    a2 = kc * cr
    a3 = kb * br
    a4 = 0.3 * kb * col
    wp.atomic_add(stat, 200 + (0 if a1 >= wp.max(a2, wp.max(a3, a4)) else 1 if a2 >= wp.max(a3, a4) else 2 if a3 >= a4 else 3), N)
    for _ in range(wp.min(N, 200)):
        y = wp.atomic_add(n, 0, 1) % X.shape[0]
        J = wp.vec3(wp.randn(z), wp.randn(z), wp.randn(z))
        X[y] = o + (g + wp.vec3(wp.randf(z) - 0.5, wp.randf(z) - 0.5, wp.randf(z) - 0.5)) * dx
        V[y] = c + J * (0.1 * s) + m * (0.25 * s * cr * wp.randf(z))
        L[y] = life[0] + (life[1] - life[0]) * wp.randf(z) * (0.4 + 0.6 * wp.max(wp.max(t, cr), wp.max(br, col)))
        A[y] = 0.0
        # pushed under at the foot of a drop: the milk below the foam
        if br > 0.3 and wp.randf(z) < 0.5:
            X[y] = X[y] - wp.vec3(0.0, 0.0, wp.randf(z) * 0.25 * br)
            V[y] = V[y] - wp.vec3(0.0, 0.0, 0.6 * br)


@wp.kernel
def move(
    r: A3(dtype=float),
    water: A3(dtype=float),
    phi: A3(dtype=float),
    u: A3(dtype=float),
    v: A3(dtype=float),
    w: A3(dtype=float),
    crowd: A3(dtype=float),
    o: wp.vec3,
    hi: wp.vec3,
    dx: float,
    dt: float,
    full: float,
    X: wp.array(dtype=wp.vec3),
    V: wp.array(dtype=wp.vec3),
    L: wp.array(dtype=float),
    A: wp.array(dtype=float),
    K: wp.array(dtype=wp.uint8),
):
    n = wp.tid()
    if L[n] <= 0.0:
        return
    x = X[n]
    g = (x - o) / dx
    h = g - wp.vec3(0.5, 0.5, 0.5)
    q = flip.tri(r, h)
    y = V[n]
    f = flip.speed(u, v, w, g)
    wet = q > 0.12 and flip.tri(water, h) > 0.05
    kind = 0
    if not wet:
        y = y + wp.vec3(0.0, 0.0, -9.81) * dt
        y = y * (1.0 - 0.5 * dt)
        L[n] = L[n] - 0.3 * dt
    elif q < 0.72:
        kind = 1
        m = -grad(r, h)
        l = wp.length(m)
        y = f
        # held on the skin
        if l > 0.02:
            y = y + m / l * wp.clamp((q - 0.42) * dx / dt * 0.35, -0.8, 0.8)
        cc = flip.tri(crowd, h) / full
        cg = grad(crowd, h) / full
        if l > 0.02:
            cg = cg - m * (wp.dot(cg, m) / (l * l))
        # crowded foam spreads,          # thin foam dies first
        y = y - cg * wp.min(0.1, 0.2 / wp.max(wp.length(cg), 0.001))
        L[n] = L[n] - dt * wp.clamp(1.8 - 1.4 * cc, 0.45, 1.8)
    else:
        kind = 2
        y = y + (f + wp.vec3(0.0, 0.0, 0.15) - y) * wp.min(1.0, 14.0 * dt)
        L[n] = L[n] - 0.25 * dt
    x = x + y * dt
    p = (x - o) / dx - wp.vec3(0.5, 0.5, 0.5)
    d = flip.tri(phi, p)
    if d < 0.05 * dx:
        e = wp.normalize(grad(phi, p))
        x = x + e * (0.05 * dx - d)
        c = wp.dot(y, e)
        if c < 0.0:
            y = (y - e * (1.15 * c)) * (0.6 if kind == 0 else 1.0)
        if kind == 0:
            L[n] = L[n] - 0.25
    if x[0] < o[0] or x[1] < o[1] or x[0] > hi[0] or (x[1] > hi[1]) or (x[2] > hi[2]) or (x[2] < o[2]) or (not wp.isfinite(x[0])):
        L[n] = 0.0
    X[n] = x
    V[n] = y
    A[n] = A[n] + dt
    K[n] = wp.uint8(kind)


@wp.kernel
def crowdk(X: wp.array(dtype=wp.vec3), L: wp.array(dtype=float), o: wp.vec3, idx: float, c: A3(dtype=float)):
    n = wp.tid()
    if L[n] > 0.0:
        g = (X[n] - o) * idx
        wp.atomic_add(
            c,
            wp.clamp(int(g[0]), 0, c.shape[0] - 1),
            wp.clamp(int(g[1]), 0, c.shape[1] - 1),
            wp.clamp(int(g[2]), 0, c.shape[2] - 1),
            1.0,
        )


class White:

    def __init__(
        s,
        sim,
        cap=12000000,
        kt=300000.0,
        kc=1200000.0,
        kb=4000000.0,
        T=(10.0, 34.0),
        B=(9.0, 25.0),
        C=(3.0, 14.0),
        E=(0.25, 3.0),
        life=(0.5, 4.0),
        full=25.0,
    ):
        s.kb = kb
        s.B = wp.vec2(*B)
        full = full * (sim.dx / 0.05) ** 2
        s.e = max(1.0, 0.05 / sim.dx)
        s.deep = max(2, int(np.ceil(0.06 / sim.dx)))
        s.soft = int(np.clip(round((0.05 / sim.dx) ** 2), 1, 8))
        s.f = sim
        s.cap = int(cap)
        s.X, s.V = [wp.zeros(s.cap, dtype=wp.vec3) for _ in "ab"]
        s.L, s.A = [wp.zeros(s.cap, dtype=float) for _ in "ab"]
        s.K = wp.zeros(s.cap, dtype=wp.uint8)
        s.n = wp.zeros(1, dtype=int)
        s.c = wp.zeros(sim.n, dtype=float)
        s.stat = wp.zeros(204, dtype=int)
        s.kt, s.kc, s.T, s.C, s.E, s.life, s.full = (kt, kc, wp.vec2(*T), wp.vec2(*C), wp.vec2(*E), wp.vec2(*life), full)
        s.r = None
        s.seed = 1

    def step(s, dt):
        # work fields of the pressure step, free here
        f = s.f
        i = (f.lev[0]["b"], f.lev[0]["p"])
        r, q = (f.zz, f.q)
        wp.copy(r, f.rho)
        for _ in range(s.soft):
            wp.launch(blur, f.n, [r, 0, q])
            wp.launch(blur, f.n, [q, 1, r])
            wp.launch(blur, f.n, [r, 2, q])
            r, q = (q, r)
        s.seed += 1
        s.stat.zero_()
        wp.launch(
            birth,
            f.n,
            [
                r,
                f.phi,
                f.u,
                f.v,
                f.w,
                f.o,
                f.dx,
                dt,
                s.seed,
                s.T,
                s.C,
                s.E,
                s.kt,
                s.kc,
                s.life,
                s.X,
                s.V,
                s.L,
                s.A,
                s.n,
                s.stat,
                f.water,
                s.c,
                s.full,
                s.kb,
                s.e,
                s.deep,
                f.base,
                f.sv,
                int(f.on),
                s.B,
            ],
        )
        s.c.zero_()
        wp.launch(crowdk, s.cap, [s.X, s.L, f.o, 1 / f.dx, s.c])
        hi = wp.vec3(*[float(q) for q in f.hi])
        for _ in range(2):
            wp.launch(
                move, s.cap, [r, f.water, f.phi, f.u, f.v, f.w, s.c, f.o, hi, f.dx, 0.5 * dt, s.full, s.X, s.V, s.L, s.A, s.K]
            )

    def get(s):
        l = s.L.numpy() > 0
        return (s.X.numpy()[l], s.V.numpy()[l], s.K.numpy()[l], s.L.numpy()[l], s.A.numpy()[l], np.flatnonzero(l))

    def tell(s):
        l = s.L.numpy() > 0
        k = np.bincount(s.K.numpy()[l], minlength=3)
        h = s.stat.numpy()
        pc = lambda a: [int(np.searchsorted(np.cumsum(a), q * a.sum())) for q in (0.5, 0.9, 0.99)]
        return (
            "white %.2f million: spray %d, foam %d, bubbles %d thousand, born %d; strain 50/90/99%% %s, converging %s; born this step by strain/crest/braking/animal %s"
            % (l.sum() / 1000000.0, *k[:3] // 1000, int(s.n.numpy()[0]), pc(h[:100]), pc(h[100:200]), [int(q) for q in h[200:]])
        )
