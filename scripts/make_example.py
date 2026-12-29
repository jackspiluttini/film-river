"""A small test scene that needs nothing else: a river 5 m wide with boulders and a simple four-legged stand-in wading through it.
python make_example.py FOLDER [cell=.05]     then river.py, finebox.py, join.py, drips.py, render_blender.py"""
import json, os
import numpy as np
from common import options, say

folder, opt = options()
os.makedirs(folder, exist_ok=True)
FIRST, LAST = 1, int(opt.get("last", 72))
scene = dict(
    about="metres, z up, the river flows towards -y, the running water stands at about z = 0",
    lo=[-2.8, 0.0, -0.85],
    hi=[2.8, 8.0, 0.95],
    cell=float(opt.get("cell", 0.05)),
    speed=1.7,
    level=-0.12,
    drop=0.02,
    first=FIRST,
    last=LAST,
    warm_seconds=6,
    fine=dict(lo=[-1.5, 2.3, -0.85], hi=[1.3, 4.9, 0.85], cell=float(opt.get("cell", 0.05)) * 0.45),
    camera=dict(place=[3.6, -1.6, 1.5], look_at=[-0.2, 3.7, 0.0], lens_mm=32),
)
json.dump(scene, open(os.path.join(folder, "scene.json"), "w"), indent=1)

# ---- ground: a bed, two banks, boulders. Any height map works.
cell = 0.02
corner = np.array(scene["lo"][:2]) - 0.1
nx, ny = [int((h - l + 0.8) / cell) for l, h in zip(scene["lo"][:2], scene["hi"][:2])]
x, y = np.meshgrid(corner[0] + cell * np.arange(nx), corner[1] + cell * np.arange(ny), indexing="ij")
rng = np.random.default_rng(4)
H = -0.62 + 0.05 * np.sin(2.1 * x + 0.7 * y) * np.cos(1.3 * y - x) + 0.02 * np.sin(9 * x + 2) * np.sin(8 * y)
side = np.clip((np.abs(x + 0.15 * np.sin(0.8 * y)) - 1.7) / 1.0, 0, 1)
H += 1.05 * side * side * (3 - 2 * side)
#          x     y    top  radius
stones = [(-1.0, 5.9, 0.40, 0.60), (0.9, 5.3, 0.16, 0.48), (0.1, 6.6, 0.02, 0.50), (1.3, 3.0, 0.34, 0.45), (-1.4, 2.1, 0.26, 0.48)]
stones += [(0.3, 1.6, 0.06, 0.42), (1.7, 6.7, 0.42, 0.52), (-1.9, 4.2, 0.45, 0.48)]
stones += [(rng.uniform(-1.6, 1.6), rng.uniform(0.3, 7.8), rng.uniform(-0.5, -0.3), rng.uniform(0.12, 0.28)) for _ in range(45)]
for a, b, top, r in stones:
    e = ((x - a) ** 2 + ((y - b) * 1.15) ** 2) / r**2
    H = np.where(e < 1, np.maximum(H, top - 1.1 * r * (1 - np.sqrt(np.clip(1 - e, 0, 1)))), H)
np.savez(os.path.join(folder, "ground.npz"), H=H.astype(np.float32), corner=corner, cell=cell)


# ---- animal: closed round pieces that overlap (body, neck, head, four legs)
def capsule(a, b, r0, r1, n=14, m=6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    s = np.cross(d, [0, 1.0, 0] if abs(d[1]) < 0.9 else [1.0, 0, 0])
    s /= np.linalg.norm(s)
    t = np.cross(d, s)
    rings = [(a, r0, -np.pi / 2 * (1 - i / m)) for i in range(1, m + 1)] + [(b, r1, np.pi / 2 * i / m) for i in range(m)]
    w = 2 * np.pi * np.arange(n) / n
    P = [a - d * r0] + [c + d * r * np.sin(q) + (s * np.cos(k) + t * np.sin(k)) * r * np.cos(q) for c, r, q in rings for k in w] + [b + d * r1]
    T = [(0, 1 + (k + 1) % n, 1 + k) for k in range(n)]
    for i in range(len(rings) - 1):
        for k in range(n):
            p, q, u, v = 1 + i * n + k, 1 + i * n + (k + 1) % n, 1 + (i + 1) * n + k, 1 + (i + 1) * n + (k + 1) % n
            T += [(p, q, v), (p, v, u)]
    e, z = len(P) - 1, 1 + (len(rings) - 1) * n
    return np.array(P), np.array(T + [(e, z + k, z + (k + 1) % n) for k in range(n)])


def pose(t):
    """t in seconds: wades across the river, 0.45 m/s, against the stream a little"""
    at = np.array([-0.75 + 0.45 * t, 3.55 + 0.05 * t, 0.10 + 0.025 * np.sin(2 * np.pi * 1.1 * t)])
    out = [((-0.32, 0, 0), (0.32, 0, 0.03), 0.20, 0.21), ((0.38, 0, 0.08), (0.62, 0, 0.42), 0.12, 0.085), ((0.62, 0, 0.45), (0.86, 0, 0.40), 0.085, 0.05)]
    for i, (lx, ly) in enumerate([(-0.32, 0.11), (-0.32, -0.11), (0.32, 0.11), (0.32, -0.11)]):
        w = 2 * np.pi * (0.55 * t + (0.0, 0.5, 0.25, 0.75)[i])
        foot = (lx + 0.17 * np.cos(w), ly, -0.60 + 0.15 * max(np.sin(w), 0))
        knee = (lx + 0.09 * np.cos(w) + 0.05, ly, -0.30 + 0.06 * max(np.sin(w), 0))
        out += [((lx, ly, -0.05), knee, 0.075, 0.05), (knee, foot, 0.048, 0.035)]
    return [(np.array(a) + at, np.array(b) + at * [1, 1, 1], r, q) for a, b, r, q in out]


V, T = [], None
for f in range(FIRST - 48, LAST + 2):
    P, Q, n = [], [], 0
    for a, b, r, q in pose((f - FIRST) / 24 if f >= FIRST - 24 else -1.0):
        p, t = capsule(a, b, r, q)
        P.append(p)
        Q.append(t + n)
        n += len(p)
    V.append(np.concatenate(P))
    T = np.concatenate(Q)
np.savez(os.path.join(folder, "animal.npz"), first=FIRST - 48, v=np.array(V, np.float32), t=T.astype(np.int32))
say("example scene in", folder, "| ground", H.shape, "| animal", V[0].shape[0], "points,", len(V), "frames")
