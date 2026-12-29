"""Step 4 (optional): water that runs off the animal when it leaves the river, drips, and flies when it shakes. Plain numpy, no graphics card.
python drips.py SCENE [throw=1] [run=1]
Writes water/drops_FRAME.npz (X place, W speed, R radius, K 0 dripping / 1 thrown)"""
import os
import numpy as np
import common
from common import options, say, path

folder, opt = options()
S = common.load_scene(folder)
G = common.Ground(folder)
num = lambda k, d: float(opt.get(k, d))
q = np.load(os.path.join(folder, "animal.npz"))
first, V, T = int(q["first"]), q["v"].astype(np.float64), q["t"]
F0, F1, SUB, dt = S["first"], S["last"], 6, 1 / 24 / 6
WATER = num("water", 0.0)  # height of the running water at the animal
AMP, MUCH = num("amp", 9), num("much", 5e5) * num("throw", 1)
rg = np.random.default_rng(8)
speed = lambda i: (V[min(i + 1, len(V) - 1)] - V[max(i - 1, 0)]) * 12.0
wet, told = np.zeros(len(T)), []
X, W, R, B = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)
for i in range(len(V)):
    f = first + i
    if f > F1:
        break
    x, v = V[i], speed(i)
    acc = (speed(min(i + 1, len(V) - 1)) - speed(max(i - 1, 0))) * 12.0
    p, r, s = x[T[:, 0]], x[T[:, 1]], x[T[:, 2]]
    n = np.cross(r - p, s - p)
    A = np.linalg.norm(n, axis=1)
    n, A = n / np.maximum(A, 1e-12)[:, None], A / 2
    c, vc, ac = (p + r + s) / 3, v[T].mean(1), acc[T].mean(1)
    under = c[:, 2] < WATER + 0.02
    wet[under] = 1.0
    out = ~under
    # running off: streams first, then single drops, mostly from places that look down (drops per second and square metre)
    low = np.clip(-n[:, 2], 0, 1) ** 1.5 + 0.12
    rate = np.where(out, wet * low * (30000.0 * wet**2 + 130.0), 0.0) * num("run", 1)
    # shaking: thrown from everywhere the skin is pulled hard (above 13 m/s2 more than the whole body)
    rel = ac - ac.mean(0)
    pull = np.linalg.norm(rel, axis=1)
    away = np.clip((-rel * n).sum(1) / np.maximum(pull, 1e-6), 0, 1)
    c_ = np.clip((pull - 13.0) / 75.0, 0, 4.0)
    fling = np.where(out, c_ / (1.0 + AMP * c_) * (0.25 + away) * MUCH * wet**0.5, 0.0)
    for kind, k in ((0, rate), (1, fling)):
        j = np.repeat(np.arange(len(T)), rg.poisson(np.clip(k * A / 24.0, 0, 4000)))
        N = len(j)
        if not N:
            continue
        a, b = rg.random(N), rg.random(N)
        over = a + b > 1
        a[over], b[over] = 1 - a[over], 1 - b[over]
        y = p[j] + (r[j] - p[j]) * a[:, None] + (s[j] - p[j]) * b[:, None] + n[j] * (0.010 + 0.02 * rg.random(N))[:, None]
        t0 = rg.random(N) / 24.0
        if kind:  # a strand: tears off as a thread and falls apart into 3 to 9 drops of different size, the first ones fastest
            z = vc[j] * rg.uniform(0.75, 1.2, N)[:, None] + n[j] * rg.uniform(0.2, 1.5, N)[:, None] + rg.normal(0, 0.3, (N, 3))
            z += (-rel[j] / np.maximum(pull[j], 1e-6)[:, None]) * (rg.uniform(0.2, 1.9, N) * np.clip(pull[j] / 45.0, 0.3, 1.6))[:, None]
            m = rg.integers(3, 10, N)
            e = np.repeat(np.arange(N), m)
            place = np.arange(len(e)) - np.repeat(np.cumsum(m) - m, m)
            way = z[e] / np.maximum(np.linalg.norm(z[e], axis=1), 0.3)[:, None]
            big = rg.random(N) ** 5
            y = y[e] - way * (place * 0.009 * rg.uniform(0.6, 1.4, len(e)))[:, None] + rg.normal(0, 0.0022, (len(e), 3))
            z = z[e] * (1.0 - 0.035 * place)[:, None] + rg.normal(0, 0.07, (len(e), 3))
            t0, rad = t0[e], num("size", 1.45) * (0.0006 + 0.0034 * big[e]) * rg.uniform(0.3, 1.2, len(e))
        else:
            z = vc[j] * 0.9 + rg.normal(0, 0.05, (N, 3))
            rad = 0.0011 + 0.0017 * rg.random(N) ** 2
        X, W = np.concatenate([X, y + z * t0[:, None]]), np.concatenate([W, z])
        R, B = np.concatenate([R, rad]), np.concatenate([B, np.full(len(rad), float(kind))])
    wet = np.where(out, wet * np.exp(-(1 / 24.0) / np.where(wet > 0.25, 1.6, 9.0)) - np.clip(fling / 9.6e7, 0, 0.05), wet).clip(0, 1)
    if f >= F0:
        np.savez(path(folder, "drops", f), X=X.astype(np.float32), W=W.astype(np.float32), R=R.astype(np.float32), K=B.astype(np.uint8))
        told.append("%d: %d" % (f, len(X)))
    for _ in range(SUB):  # weight and air drag, until they hit the ground or the water
        W = W - W * (np.minimum(0.24 * np.linalg.norm(W, axis=1) / (R * 1000.0), 60.0) * dt)[:, None]
        W[:, 2] -= 9.81 * dt
        X = X + W * dt
        a, b = [((X[:, k] - G.corner[k]) / G.cell).astype(int).clip(0, G.H.shape[k] - 1) for k in (0, 1)]
        keep = X[:, 2] > np.maximum(G.H[a, b], WATER - 0.02)
        X, W, R, B = X[keep], W[keep], R[keep], B[keep]
say("drops alive at frame", ", ".join(told[::12]))
