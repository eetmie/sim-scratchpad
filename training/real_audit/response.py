import numpy as np, load
from scipy.ndimage import uniform_filter1d
R = load.real_episodes(); S = load.sim_episodes(80)
def pairs(E, lag=0):
    cmd, vel = [], []
    for e in E:
        q = np.unwrap(e["q"], axis=0); t = e["t"]
        v = np.gradient(uniform_filter1d(q, 3, axis=0), t, axis=0)
        c = e["req"]
        if lag: c, v = c[:-lag], v[lag:]
        cmd.append(c); vel.append(np.degrees(v))
    return np.concatenate(cmd), np.concatenate(vel)
print("best delay (frames at 30 Hz) by correlation of command with joint speed, and its sign")
for name, E in (("real", R), ("sim", S)):
    best = []
    for i in range(4):
        cs = [np.corrcoef(*[x[:, i] for x in pairs(E, lag)])[0, 1] for lag in range(0, 15)]
        k = int(np.argmax(np.abs(cs))); best.append((k, round(cs[k], 2)))
    print(f"  {name}: " + ", ".join(f"{a} lag {k} r {c:+.2f}" for a, (k, c) in zip(load.AXES, best)))
print("joint speed deg/s by command bin (sign folded to the axis's own direction), median over frames")
bins = [0, 0.05, 0.15, 0.25, 0.35, 0.5, 0.7, 0.9, 1.01]
for name, E, lag in (("real", R, 4), ("sim", S, 2)):
    c, v = pairs(E, lag)
    for i, a in enumerate(load.AXES):
        sgn = np.sign(np.corrcoef(c[:, i], v[:, i])[0, 1])
        row = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            for d in (1, -1):
                m = (d * c[:, i] >= lo) & (d * c[:, i] < hi) if lo > 0 else (np.abs(c[:, i]) < hi)
                if lo == 0 and d == -1: continue
                row.append(f"{np.median(sgn * d * v[m, i]) if m.sum() > 30 else float('nan'):6.1f}" + ("" if lo == 0 else ("+" if d > 0 else "-")))
        print(f"  {name:4s} {a:5s} n", end=" "); print(" ".join(row))
print("  bins:", ["0-.05"] + [f"{lo}-{hi}(+/-)" for lo, hi in zip(bins[1:-1], bins[2:])])
