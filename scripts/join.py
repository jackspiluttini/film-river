"""Step 3: river and fine box become one water: both skins mixed as distances over a soft band, then one mesh; the foam is handed over particle by particle.
python join.py SCENE [band=.4] [share=.125]
Reads water/w_, box_, fine_, writes water/j_FRAME.npz"""
import os, time, warnings
import numpy as np
import common
from common import options, say, path, save_npz, save_png

folder, opt = options()
S = common.load_scene(folder)
num = lambda k, d: float(opt.get(k, d))
common.guard()
import flip, view

wp, A3 = flip.wp, flip.wp.array3d
G, animal = common.Ground(folder), common.load_animal(folder)
F0, F1 = int(num("first", S["first"])), int(num("last", S["last"]))
BAND = num("band", 0.4)  # metres over which one water becomes the other
FADE = int(num("fade", 8))  # frames at the end over which the fine water hands back to the river (0 = never)
C = 0.03  # cell of the height maps
HM, GO, HD = wp.array(G.H, dtype=float), wp.vec2(*map(float, G.corner)), G.cell


@wp.kernel
def mix(ff: A3(dtype=float), fr: A3(dtype=float), o: wp.vec3, h: float, ro: wp.vec3, rh: float, lo: wp.vec2, hi: wp.vec2, band: float, H: wp.array2d(dtype=float), go: wp.vec2, hd: float, fade: float, D: wp.array2d(dtype=float), f: A3(dtype=float)):
    i, j, k = wp.tid()
    p = o + wp.vec3(float(i), float(j), float(k)) * h
    w = wp.smoothstep(0.0, 1.0, wp.clamp(wp.min(wp.min(p[0] - lo[0], hi[0] - p[0]), wp.min(p[1] - lo[1], hi[1] - p[1])) / band, 0.0, 1.0)) * fade
    m = flip.bil(D, (p[0] - lo[0]) / 0.03, (p[1] - lo[1]) / 0.03)  # both waters are first moved to the same height, or the border shows as a step
    r = flip.tri(fr, (p - ro - wp.vec3(0.0, 0.0, m * w)) / rh) * rh
    e = flip.tri(ff, wp.vec3(float(i), float(j), float(k) + m * (1.0 - w) / h)) * h
    c = 2.0 * h
    d = wp.clamp(r, -c, c) * (1.0 - w) + wp.clamp(e, -c, c) * w
    x = (p[0] - go[0]) / hd
    y = (p[1] - go[1]) / hd
    a = (flip.bil(H, x + 1.5, y) - flip.bil(H, x - 1.5, y)) / (3.0 * hd)
    b = (flip.bil(H, x, y + 1.5) - flip.bil(H, x, y - 1.5)) / (3.0 * hd)
    f[i, j, k] = wp.min(d, (p[2] - flip.bil(H, x, y)) / wp.sqrt(1.0 + wp.min(a * a + b * b, 400.0)) + 0.014)


@wp.kernel
def dry(p: wp.array(dtype=wp.vec3), t: wp.array(dtype=int), H: wp.array2d(dtype=float), go: wp.vec2, hd: float, keep: wp.array(dtype=int)):
    """triangles inside the ground are not needed"""
    n = wp.tid()
    c = float(-9.0)
    for e in range(3):
        q = p[t[3 * n + e]]
        c = wp.max(c, q[2] - flip.bil(H, (q[0] - go[0]) / hd, (q[1] - go[1]) / hd))
    keep[n] = 1 if c > -0.012 else 0


@wp.kernel
def carry(p: wp.array(dtype=wp.vec3), u: A3(dtype=float), v: A3(dtype=float), w: A3(dtype=float), o: wp.vec3, dx: float, out: wp.array(dtype=wp.vec3)):
    n = wp.tid()
    g = (p[n] - o) / (2.0 * dx)
    out[n] = wp.vec3(flip.tri(u, g - wp.vec3(0.0, 0.25, 0.25)), flip.tri(v, g - wp.vec3(0.25, 0.0, 0.25)), flip.tri(w, g - wp.vec3(0.25, 0.25, 0.0)))


def soft(X, lo, hi):
    t = np.clip(np.minimum(np.minimum(X[:, 0] - lo[0], hi[0] - X[:, 0]), np.minimum(X[:, 1] - lo[1], hi[1] - X[:, 1])) / BAND, 0, 1)
    return t * t * (3 - 2 * t)


def tops(ph, o, h, lo, nx, ny):
    """height of the water from its distances (negative = water); single drops do not count (median)"""
    i, j = [np.round((lo[a] + C * np.arange(n) - o[a]) / h).astype(int).clip(0, ph.shape[a] - 1) for a, n in ((0, nx), (1, ny))]
    w = np.asarray(ph)[np.ix_(i, j)] < 0
    k = w.shape[2] - 1 - np.argmax(w[:, :, ::-1], 2)
    p = np.pad(np.where(w.any(2), o[2] + k * h, np.nan), 2, mode="edge")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmedian(np.stack([p[2 + a : 2 + a + nx, 2 + b : 2 + b + ny] for a in range(-2, 3) for b in range(-2, 3)]), 0)


def gap(A, B):
    """how much higher the fine water stands than the river"""
    D = np.where(np.isfinite(A) & np.isfinite(B), np.clip(B - A, -0.15, 0.15), 0)
    for _ in range(2):
        for ax in (0, 1):
            p = np.pad(D, [(1, 1) if ax == b else (0, 0) for b in (0, 1)], mode="edge")
            D = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:] if ax == 0 else 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
    return D.astype(np.float32)


def beside(X, f):
    """1 beside the animal, 0 from 1.2 m on (on a 5 cm map): only there the fine foam replaces the foam of the river"""
    p = animal.at(f)
    p = p[:: max(1, len(p) // 1500), :2].astype(np.float32)
    a = p.min(0) - 1.3
    n = ((p.max(0) + 1.3 - a) / 0.05).astype(int) + 1
    g = np.stack(np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij"), -1).reshape(-1, 2).astype(np.float32) * 0.05 + a
    d = np.full(len(g), 9.0, np.float32)
    for k in range(0, len(p), 64):
        d = np.minimum(d, np.sqrt(((g[:, None] - p[None, k : k + 64]) ** 2).sum(-1)).min(1))
    i = ((X[:, :2] - a) / 0.05).astype(int)
    ok = ((i >= 0) & (i < n)).all(1)
    r = np.full(len(X), 9.0, np.float32)
    r[ok] = d.reshape(n)[i[ok, 0], i[ok, 1]]
    t = np.clip((1.2 - r) / 0.5, 0, 1)
    return t * t * (3 - 2 * t)


up = lambda q: wp.array(q.astype(np.float32), dtype=float)
vec = lambda q: wp.vec3(*map(float, q))
gold = lambda I: (I.astype(np.int64) * 2654435761 % 4294967296) / 4294967296.0  # every particle keeps its own number 0..1, so nothing flickers
cam, stone, look = common.camera(S), view.mesh(*view.ground_mesh(G)), int(num("look", 6))
for f in range(F0, F1 + 1):
    t0 = time.time()
    fade = min(1.0, (F1 + 1 - f) / FADE) if FADE else 1.0
    w, b, n = [np.load(path(folder, k, f)) for k in ("w", "box", "fine")]
    h, o, ph = float(n["h"]), n["o"], n["phi"]
    nn = ph.shape
    lo, hi = o[:2], o[:2] + (np.array(nn[:2]) - 1) * h
    nx, ny = [int((b_ - a_) / C) + 1 for a_, b_ in zip(lo, hi)]
    D = gap(tops(b["phi"], b["po"], float(b["ph"]), lo, nx, ny), tops(ph, o, h, lo, nx, ny))
    F = wp.zeros(nn, dtype=float)
    wp.launch(mix, nn, [up(ph / 60.0), up(b["phi"]), vec(o), h, vec(b["po"]), float(b["ph"]), wp.vec2(*map(float, lo)), wp.vec2(*map(float, hi)), BAND, HM, GO, HD, fade, wp.array(D, dtype=float), F])
    mc = wp.MarchingCubes(*nn, domain_bounds_lower_corner=vec(o), domain_bounds_upper_corner=vec(o + (np.array(nn) - 1) * h))
    mc.surface(F, 0.0)
    v, kp = wp.zeros(len(mc.verts), dtype=wp.vec3), wp.zeros(len(mc.indices) // 3, dtype=int)
    wp.launch(carry, len(v), [mc.verts, up(n["u"]), up(n["v"]), up(n["w"]), vec(n["so"]), float(n["sdx"]), v])
    wp.launch(dry, len(kp), [mc.verts, mc.indices, HM, GO, HD, kp])
    # the hole in the river's skin and the piece that fills it
    t = mc.indices.numpy().reshape(-1, 3)[kp.numpy() > 0]
    q = w["P"][w["T"]].mean(1)
    e = 0.4 * h
    out = ~((q[:, 0] > lo[0] + e) & (q[:, 0] < hi[0] - e) & (q[:, 1] > lo[1] + e) & (q[:, 1] < hi[1] - e))
    P, T = np.concatenate([w["P"], mc.verts.numpy()]), np.concatenate([w["T"][out], t + len(w["P"])])
    V = np.concatenate([w["V"], v.numpy().astype(np.float16)])
    use = np.zeros(len(P), bool)
    use[T] = True
    P, V, T = P[use], V[use], (np.cumsum(use) - 1)[T].astype(np.int32)
    # foam
    X = w["X"].copy()
    s = soft(X, lo, hi) * fade
    river, fine = gold(w["I"]) >= s * beside(X, f), gold(n["I"]) < fade * soft(n["X"], lo, hi) * beside(n["X"], f)
    u = (s > 0) & (w["K"] > 0)
    i = ((X[u, :2] - lo) / C).astype(int).clip(0, (nx - 1, ny - 1))
    X[u, 2] += (D[i[:, 0], i[:, 1]] * s[u]).astype(X.dtype)  # the river's foam lies on the fine skin
    both = lambda k: np.concatenate([(X if k == "X" else w[k])[river], n[k][fine]])
    share = np.concatenate([np.ones(river.sum(), np.float16), np.full(fine.sum(), num("share", 0.125), np.float16)])  # one fine foam particle covers less
    save_npz(path(folder, "j", f), P=P, T=T, V=V, X=both("X"), K=both("K"), W=both("W"), L=both("L"), I=both("I"), M=share, lo=w["lo"], hi=w["hi"], dx=w["dx"])
    if (f - F0) % 12 == 0 or f == F1:
        say("frame", f, "| %.2f million triangles, of the box %.2f | white %.2f + %.2f million | %.1f s" % (len(T) / 1e6, len(t) / 1e6, river.sum() / 1e6, fine.sum() / 1e6, time.time() - t0))
    if look and (f - F0) % look == 0:
        animal.at(f)
        save_png(os.path.join(folder, "preview", "joined_%04d.png" % f), view.view(cam, stone, view.water_mesh(P, T), animal.mesh, both("X"), dot=0.004))
    if common.STOP:
        break
say("done")
