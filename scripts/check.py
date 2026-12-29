"""Short test after a change of the solver: a block of water falls, then a small river runs past a stone.
python check.py     (about 20 seconds)"""
import numpy as np, flip

ok = True


def test(name, good, told):
    global ok
    ok &= bool(good)
    print("OK  " if good else "BAD ", name, "|", told, flush=True)


def ground(f, lo, hi, cell=0.02):
    x, y = [np.arange(lo[i] - 0.1, hi[i] + 1.5, cell) for i in (0, 1)]
    return f(*np.meshgrid(x, y, indexing="ij")), (x[0], y[0]), cell


zero = lambda x, y: np.zeros_like(x)
lo, hi = (0, 0, 0), (1.6, 4.8, 1.6)
s = flip.Flip(lo, hi, 0.05, 2e6, *ground(zero, lo, hi), lambda x, y: np.where(y > 3.4, 1.0, 0.02), zero, -9.0, guide_time=0)
s.fill(True)
s.step(1 / 48)
fast = 0
for _ in range(12):
    s.picture()
    fast = max(fast, s.quick())
x = s.X[: s.N].numpy()
test("falling water", np.isfinite(x).all() and 2 < fast < 6, "fastest %.1f m/s (real: up to about 2 x root(g h) = 6.3)" % fast)
test("solver", s.info["it"] < 20, "%d rounds" % s.info["it"])
lo, hi = (0, 0, -0.1), (3.2, 6.4, 1.1)
stone = lambda x, y: np.maximum(0.0, 0.62 - 2.2 * ((x - 1.6) ** 2 + (y - 3.6) ** 2))
s = flip.Flip(lo, hi, 0.05, 3e6, *ground(stone, lo, hi), lambda x, y: np.full_like(x, 0.45), lambda x, y: np.full_like(x, 1.8), 0.45, slope=0.008, guide_time=2.5)
s.fill(True)
n0, most, least = s.N, 0, 1e9
for f in range(96):
    s.picture()
    if f > 24:
        most, least = max(most, s.N), min(least, s.N)
v = -s.V[: s.N].numpy()[:, 1].mean()
test("river keeps its water", 0.7 < least / n0 and most / n0 < 1.4, "%.0f to %.0f %% of the start" % (100 * least / n0, 100 * most / n0))
test("river flows", 1.0 < v < 2.6, "%.2f m/s, wanted 1.8" % v)
print("everything works" if ok else "SOMETHING IS WRONG")
raise SystemExit(0 if ok else 1)
