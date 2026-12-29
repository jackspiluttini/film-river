"""Quick grey pictures of the simulation on the graphics card, a fraction of a second each. Judge movement here, not in slow renders."""
import numpy as np, flip

wp = flip.wp


@wp.func
def sky(d: wp.vec3) -> wp.vec3:
    a = d[0] * 5.0 + d[1] * 3.0
    t = wp.smoothstep(0.22, 0.75, d[2] + 0.10 * wp.sin(a) + 0.07 * wp.sin(2.7 * a + 1.0))
    return wp.vec3(0.035, 0.05, 0.045) * (1.0 - t) + wp.vec3(0.75, 0.85, 0.92) * t


@wp.kernel
def shoot(G: wp.uint64, W: wp.uint64, D: wp.uint64, water: int, animal: int, o: wp.vec3, R: wp.mat33, s: float, w: int, h: int,
          img: wp.array2d(dtype=wp.vec3), zb: wp.array2d(dtype=float)):
    j, i = wp.tid()
    d = wp.normalize(R * wp.vec3(((float(i) + 0.5) / float(w) - 0.5) / s, (0.5 * float(h) - float(j) - 0.5) / float(w) / s, -1.0))
    far = float(70.0)
    c = sky(d) * 0.6 + wp.vec3(0.12, 0.14, 0.14)
    kind = 0
    depth = float(0.0)
    n = wp.vec3(0.0, 0.0, 1.0)
    sun = wp.normalize(wp.vec3(-0.5, 0.55, 0.75))
    g = wp.mesh_query_ray(G, o, d, far)
    if g.result:
        far = g.t
        n = g.normal
        kind = 1
    if animal == 1:
        q = wp.mesh_query_ray(D, o, d, far)
        if q.result:
            far = q.t
            n = q.normal
            kind = 2
    if water == 1:
        q = wp.mesh_query_ray(W, o, d, far)
        if q.result:
            depth = far - q.t
            far = q.t
            kind = 3
            a = wp.mesh_get_velocity(W, wp.mesh_get_index(W, q.face * 3))
            b = wp.mesh_get_velocity(W, wp.mesh_get_index(W, q.face * 3 + 1))
            e = wp.mesh_get_velocity(W, wp.mesh_get_index(W, q.face * 3 + 2))
            n = wp.normalize(q.u * a + q.v * b + (1.0 - q.u - q.v) * e)
    if wp.dot(n, d) > 0.0:
        n = -n
    l = 0.35 + 0.3 * n[2] + 0.5 * wp.max(wp.dot(n, sun), 0.0)
    if kind == 1:
        c = wp.vec3(0.33, 0.32, 0.29) * l
    if kind == 2:
        c = wp.vec3(0.40, 0.29, 0.19) * l
    if kind == 3:
        k = wp.max(-wp.dot(n, d), 0.0)
        fr = 0.02 + 0.98 * wp.pow(1.0 - k, 5.0)
        r = d - n * (2.0 * wp.dot(n, d))
        r = wp.normalize(wp.vec3(r[0], r[1], wp.abs(r[2]) + 0.02))
        ab = wp.exp(-1.6 * wp.min(depth, 5.0))
        c = sky(r) * fr + (wp.vec3(0.20, 0.19, 0.14) * ab + wp.vec3(0.045, 0.085, 0.075) * (1.0 - ab)) * (1.0 - fr)
    img[j, i] = c
    zb[j, i] = far


@wp.kernel
def dots(P: wp.array(dtype=wp.vec3), size: float, o: wp.vec3, R: wp.mat33, s: float, w: int, h: int, zb: wp.array2d(dtype=float), add: wp.array2d(dtype=float)):
    v = wp.transpose(R) * (P[wp.tid()] - o)
    z = -v[2]
    if z < 0.2:
        return
    i = int((0.5 + s * v[0] / z) * float(w))
    j = int(0.5 * float(h) - s * v[1] / z * float(w))
    r = size * s / z * float(w)
    if i >= 0 and j >= 0 and i < w and j < h:
        if wp.length(v) < zb[j, i] + 0.03:
            wp.atomic_add(add, j, i, wp.min(3.14 * r * r, 1.0))


@wp.kernel
def corner_normals(v: wp.array(dtype=wp.vec3), t: wp.array(dtype=int), n: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    a, b, c = t[3 * i], t[3 * i + 1], t[3 * i + 2]
    f = wp.cross(v[b] - v[a], v[c] - v[a])
    wp.atomic_add(n, a, f)
    wp.atomic_add(n, b, f)
    wp.atomic_add(n, c, f)


def join_parts(parts):
    """slabs of surf.skin -> points, triangles, speeds"""
    T, n = [], 0
    for p, t, _ in parts:
        T.append(t + n)
        n += len(p)
    return np.concatenate([p for p, _, _ in parts]), np.concatenate(T).astype(np.int32), np.concatenate([u for _, _, u in parts])


def water_mesh(P, T):
    """the normals travel in the place of the velocities"""
    v, t, m = wp.array(P, dtype=wp.vec3), wp.array(T.ravel(), dtype=int), wp.zeros(len(P), dtype=wp.vec3)
    wp.launch(corner_normals, len(T), [v, t, m])
    return wp.Mesh(v, t, velocities=m)


def ground_mesh(g, step=2):
    H = g.H[::step, ::step]
    nx, ny = H.shape
    x, y = np.meshgrid(g.corner[0] + g.cell * step * np.arange(nx), g.corner[1] + g.cell * step * np.arange(ny), indexing="ij")
    k = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)[None]).ravel()
    T = np.concatenate([np.stack([k, k + ny, k + ny + 1], 1), np.stack([k, k + ny + 1, k + 1], 1)]).astype(np.int32)
    return np.stack([x, y, H], -1).reshape(-1, 3).astype(np.float32), T


def mesh(P, T):
    return wp.Mesh(wp.array(P, dtype=wp.vec3), wp.array(T.ravel(), dtype=int))


def view(cam, ground, water=None, animal=None, white=None, dot=0.006, w=960, h=540, aa=2):
    """h x w x 3, 0..1"""
    o, R, s = cam
    W, H = w * aa, h * aa
    img, zb, none = wp.zeros((H, W), dtype=wp.vec3), wp.zeros((H, W), dtype=float), wp.uint64(0)
    r, oo = wp.mat33(*[float(q) for q in R.ravel()]), wp.vec3(*[float(q) for q in o])
    wp.launch(shoot, (H, W), [ground.id, water.id if water else none, animal.id if animal else none, int(water is not None), int(animal is not None), oo, r, float(s), W, H, img, zb])
    a = img.numpy()
    if white is not None and len(white):
        add = wp.zeros((H, W), dtype=float)
        wp.launch(dots, len(white), [wp.array(white, dtype=wp.vec3), float(dot), oo, r, float(s), W, H, zb, add])
        k = np.clip(add.numpy(), 0, 1)[..., None]
        a = a * (1 - k) + k * np.array([0.85, 0.89, 0.9])
    a = a.reshape(h, aa, w, aa, 3).mean((1, 3))
    return np.clip(a / (a + 0.55) * 1.55, 0, 1) ** (1 / 2.2)
