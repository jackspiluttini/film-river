"""Step 2: finer water round the animal, inside the finished river (one way: the river drives the box).
python finebox.py SCENE [cell=.025] [warm=24] [hit=1]
Reads water/box_FRAME.npz of river.py, writes water/fine_FRAME.npz. The box is "fine" in scene.json."""
import os, time
import numpy as np
import common
from common import options, say, path, save_npz, save_png

folder, opt = options()
S = common.load_scene(folder)
num = lambda k, d: float(opt.get(k, d))
common.guard()
import flip, surf, white, view

wp, A3 = flip.wp, flip.wp.array3d
G, animal = common.Ground(folder), common.load_animal(folder, num("hit", 1))
LO, HI, DX = S["fine"]["lo"], S["fine"]["hi"], num("cell", S["fine"]["cell"])
F0, F1 = int(num("first", S["first"])), int(num("last", S["last"]))
EDGE = 4  # cells along the four sides that are set anew from the river in every step: exactly its water, never topped up


@wp.func
def two(a: A3(dtype=float), b: A3(dtype=float), g: wp.vec3, t: float) -> float:
    return flip.tri(a, g) * (1.0 - t) + flip.tri(b, g) * t


@wp.kernel
def sides(u0: A3(dtype=float), u1: A3(dtype=float), ax: int, off: wp.vec3, ro: wp.vec3, ri: float, t: float, o: wp.vec3, dx: float, n: int, e: A3(dtype=float)):
    """speed of the river through the four sides of the box"""
    s, i, k = wp.tid()
    p = wp.vec3(0.0, (float(i) + 0.5) * dx, (float(k) + 0.5) * dx)
    if ax == 1:
        p = wp.vec3((float(i) + 0.5) * dx, 0.0, (float(k) + 0.5) * dx)
    p[ax] = float(s * n) * dx
    e[s, i, k] = two(u0, u1, (o + p - ro) * ri - off, t)


@wp.kernel
def set_side(u: A3(dtype=float), ax: int, e: A3(dtype=float)):
    s, i, k = wp.tid()
    q = wp.vec3i(s * (u.shape[0] - 1), i, k)
    if ax == 1:
        q = wp.vec3i(i, s * (u.shape[1] - 1), k)
    if ax == 0 and i < u.shape[1] and k < u.shape[2] or ax == 1 and i < u.shape[0] and k < u.shape[2]:
        u[q[0], q[1], q[2]] = e[s, i, k]


@wp.kernel
def relax(X: wp.array(dtype=wp.vec3), V: wp.array(dtype=wp.vec3), u0: A3(dtype=float), v0: A3(dtype=float), w0: A3(dtype=float), u1: A3(dtype=float), v1: A3(dtype=float), w1: A3(dtype=float), ro: wp.vec3, ri: float, t: float, lo: wp.vec3, hi: wp.vec3, band: float, k: float):
    """near the sides the particles are pulled softly to the speed of the river"""
    n = wp.tid()
    x = X[n]
    d = wp.min(wp.min(x[0] - lo[0], hi[0] - x[0]), wp.min(x[1] - lo[1], hi[1] - x[1]))
    if d < band:
        c = 1.0 - wp.max(d, 0.0) / band
        g = (x - ro) * ri
        r = flip.speed(u0, v0, w0, g) * (1.0 - t) + flip.speed(u1, v1, w1, g) * t
        V[n] = V[n] + (r - V[n]) * wp.min(1.0, c * c * k)


@wp.kernel
def refill(n: A3(dtype=int), phi: A3(dtype=float), o: wp.vec3, dx: float, r0: A3(dtype=float), r1: A3(dtype=float), u0: A3(dtype=float), v0: A3(dtype=float), w0: A3(dtype=float), u1: A3(dtype=float), v1: A3(dtype=float), w1: A3(dtype=float), ro: wp.vec3, ri: float, t: float, all: int, m: int, sd: int, c: wp.array(dtype=int), cap: int, X: wp.array(dtype=wp.vec3), V: wp.array(dtype=wp.vec3)):
    """new particles where the river has water: everywhere at the start, later only in the edge"""
    i, j, k = wp.tid()
    e = wp.min(wp.min(i, n.shape[0] - 1 - i), wp.min(j, n.shape[1] - 1 - j))
    if phi[i, j, k] < 0.0 or (all == 0 and e >= m):
        return
    z = wp.rand_init(sd, i * 73856093 + j * 19349663 + k * 83492791)
    for s in range(8):
        if s < n[i, j, k]:
            continue
        a = wp.vec3(float(i) + 0.25 + 0.5 * float(s % 2), float(j) + 0.25 + 0.5 * float((s // 2) % 2), float(k) + 0.25 + 0.5 * float(s // 4))
        p = o + (a + wp.vec3(wp.randf(z) - 0.5, wp.randf(z) - 0.5, wp.randf(z) - 0.5) * 0.3) * dx
        g = (p - ro) * ri
        if two(r0, r1, g - wp.vec3(0.5, 0.5, 0.5), t) > 0.5:
            q = wp.atomic_add(c, 0, 1)
            if q < cap:
                X[q] = p
                V[q] = flip.speed(u0, v0, w0, g) * (1.0 - t) + flip.speed(u1, v1, w1, g) * t


@wp.kernel
def more(n: A3(dtype=int), phi: A3(dtype=float), o: wp.vec3, dx: float, p: float, sd: int, u: A3(dtype=float), v: A3(dtype=float), w: A3(dtype=float), c: wp.array(dtype=int), cap: int, X: wp.array(dtype=wp.vec3), V: wp.array(dtype=wp.vec3)):
    """a few new particles deep inside the water, so that the fine water keeps the volume of the river"""
    i, j, k = wp.tid()
    if i < 6 or j < 6 or k < 1 or i >= n.shape[0] - 6 or j >= n.shape[1] - 6 or k >= n.shape[2] - 3:
        return
    z = wp.rand_init(sd, i * 73856093 + j * 19349663 + k * 83492791)
    if wp.randf(z) > p or phi[i, j, k] < dx or n[i, j, k] < 5 or n[i, j, k] > 9:
        return
    if wp.min(wp.min(n[i - 1, j, k], n[i + 1, j, k]), wp.min(n[i, j - 1, k], n[i, j + 1, k])) < 4 or n[i, j, k + 2] < 4:
        return
    q = wp.atomic_add(c, 0, 1)
    g = wp.vec3(float(i) + wp.randf(z), float(j) + wp.randf(z), float(k) + wp.randf(z))
    if q < cap:
        X[q] = o + g * dx
        V[q] = flip.speed(u, v, w, g)


@wp.kernel
def thin(X: wp.array(dtype=wp.vec3), r0: A3(dtype=float), r1: A3(dtype=float), ro: wp.vec3, ri: float, t: float, lo: wp.vec3, hi: wp.vec3, m: float):
    """clears the edge, so that it can be set anew"""
    n = wp.tid()
    x = X[n]
    d = wp.min(wp.min(x[0] - lo[0], hi[0] - x[0]), wp.min(x[1] - lo[1], hi[1] - x[1]))
    if d < m or (d < 2.0 * m and two(r0, r1, (x - ro) * ri - wp.vec3(0.5, 0.5, 0.5), t) < 0.15):
        X[n] = wp.vec3(0.0, -1e4, 0.0)


class Box(flip.Flip):
    keep = {}

    def load(s, f):
        if f not in s.keep:
            q = np.load(path(folder, "box", f))
            s.ro, s.ri = wp.vec3(*[float(v) for v in q["o"]]), 1 / float(q["dx"])
            clean = lambda a: np.nan_to_num(np.clip(a.astype(np.float32), -20, 20))
            s.keep[f] = [wp.array(clean(q[k]), dtype=float) for k in ("u", "v", "w", "rho")]
        for g in [g for g in s.keep if g < f - 2]:
            del s.keep[g]
        return s.keep[f]

    def when(s, t):
        """the river at time t, between two of its frames (before the first frame: the first one)"""
        t = min(max(t, F0), F1)
        f = int(np.floor(t))
        s.r0, s.r1, s.part = s.load(f), s.load(min(f + 1, F1)), float(t - f)

    def river(s):
        return [s.r0[3], s.r1[3], *s.r0[:3], *s.r1[:3], s.ro, s.ri, s.part]

    def edges(s):
        for ax, k, off, e in ((0, 0, (0.0, 0.5, 0.5), s.ex), (1, 1, (0.5, 0.0, 0.5), s.ey)):
            wp.launch(sides, e.shape, [s.r0[k], s.r1[k], ax, wp.vec3(*off), s.ro, s.ri, s.part, s.o, s.dx, s.n[ax], e])

    def border(s):
        wp.launch(set_side, s.ex.shape, [s.u, 0, s.ex])
        wp.launch(set_side, s.ey.shape, [s.v, 1, s.ey])

    def feed(s, all=False):
        lo, hi = s.o, wp.vec3(*[float(q) for q in s.hi])
        if s.N:
            wp.launch(relax, s.N, [s.X, s.V, *s.r0[:3], *s.r1[:3], s.ro, s.ri, s.part, lo, hi, 0.30, 0.5])
            wp.launch(thin, s.N, [s.X, s.r0[3], s.r1[3], s.ro, s.ri, s.part, lo, hi, EDGE * s.dx])
            s.cnt.zero_()
            wp.launch(flip.count, s.N, [s.X, s.o, 1 / s.dx, s.cnt, s.alive, float(s.hi[2]) - 0.5 * s.dx, float(s.o[1]), s.cap, s.why])
            s.pack()
        s.cn.fill_(s.N)
        wp.launch(refill, s.n, [s.cnt, s.phi, s.o, s.dx, *s.river(), int(all), EDGE, s.steps + 7, s.cn, s.max, s.X, s.V])
        s.N = min(int(s.cn.numpy()[0]), s.max)
        if all:
            return
        if not hasattr(s, "none"):
            s.none = wp.zeros(s.n, dtype=int)
        s.cn.zero_()  # only counts: how many particles the river would have in this box
        wp.launch(refill, s.n, [s.none, s.phi, s.o, s.dx, *s.river(), 1, EDGE, 1, s.cn, 0, s.X, s.V])
        s.want = int(s.cn.numpy()[0])
        p = min(max((s.want - s.N) / max(s.N, 1) * 8 / 24, 0.0), 0.04)
        if p > 0:
            s.cn.fill_(s.N)
            wp.launch(more, s.n, [s.cnt, s.phi, s.o, s.dx, p, s.steps + 99, s.u, s.v, s.w, s.cn, s.max, s.X, s.V])
            s.N = min(int(s.cn.numpy()[0]), s.max)


zero = lambda x, y: np.zeros_like(x)
size = np.array(HI) - LO
most = min(size[0] * size[1] * min(size[2], 1.4) * 8 / DX**3 * 0.9, num("max", 60) * 1e6)
sim = Box(LO, HI, DX, most, G.H, G.corner, G.cell, zero, zero, 0.0, slope=num("slope", 0.010), guide_time=0, body_on=True, box=True, vmax=11.0, flip=num("flip", 0.98))
sim.cap = 22
warm = int(num("warm", 24))
sim.when(F0)
sim.edges()
animal.put(sim, F0 - warm)
sim.feed(True)
say("fine box", sim.n, "| particles %.2f million |" % (sim.N / 1e6), common.card())
foam = white.White(sim, cap=num("white", 4) * 1e6, kt=num("strain", 2.6e7), kc=num("crest", 6.4e7), kb=num("brake", 3.2e7), full=200.0, life=(0.5, 4.0))
now, begun = 0, False


def before_step(part, n):
    global begun
    t = now - 1 + part
    sim.when(t)
    sim.edges()
    animal.put(sim, t)
    if begun:
        foam.step(1 / 24 / n)
    begun = True


cam, stone, t0 = common.camera(S), view.mesh(*view.ground_mesh(G)), time.time()
for k in range(-warm, F1 - F0 + 1):
    t, now = time.time(), F0 + k
    n = sim.picture(least=int(num("least", 4)), before=before_step)
    if common.STOP:
        break
    if k % 12 == 0 or k == F1 - F0:
        say("frame", now, "| %.2f s, %d steps, solver %d rounds | %.2f million particles, the river would have %.2f | fastest %.1f m/s |" % (time.time() - t, n, sim.info["it"], sim.N / 1e6, sim.want / 1e6, sim.quick()), foam.tell().split(";")[0])
    if k < 0:
        continue
    h = 0.5 * DX
    nn = tuple(int((b - a) / h) + 1 for a, b in zip(LO, HI))
    phi = surf.field(sim, LO, nn, h, rounds=int(num("soft", 7)), R=num("R", 2.9)).numpy()
    X, W, K, L, A, I = foam.get()
    half = {q: getattr(sim, q)[::2, ::2, ::2].numpy().astype(np.float16) for q in "uvw"}
    save_npz(path(folder, "fine", now), phi=(np.clip(phi, -2, 2) * 60).astype(np.int8), o=np.array(LO), h=h, X=X, W=W.astype(np.float16), K=K, L=L.astype(np.float16), I=I.astype(np.int32), so=np.array(LO), sdx=DX, **half)
say("done in %.1f minutes," % ((time.time() - t0) / 60), common.card())
