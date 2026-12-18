"""Is the sim scoop too fast? Free strokes only, then the real commands replayed through the sim's hydraulics."""
import sys, numpy as np, load
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, "/home/joel/IsaacLab/scripts/sim-scratchpad-act")
CANON = np.array([1, -1, -1, 1]); LAG_R, LAG_S = 3, 4
R = load.real_episodes(); S = load.sim_episodes(400)
def prep(E, lag, convert):
    out = []
    for e in E:
        q = np.degrees(np.unwrap(e["q"], axis=0)); v = np.gradient(uniform_filter1d(q, 5, axis=0), e["t"], axis=0)
        c = e["req"] * (CANON if convert else 1)
        out.append((q[:-lag], c[:-lag], v[lag:]))
    return [np.concatenate(x) for x in zip(*out)]
print("1) free strokes: one arm axis commanded (others |c| < 0.1), joint > 8 deg from today's extremes, median |speed| deg/s")
qr, cr, vr = prep(R, LAG_R, True); qs, cs, vs = prep(S, LAG_S, False)
lo, hi = qr.min(0), qr.max(0)
for i, a in ((1, "lift"), (2, "tilt"), (3, "scoop")):
    others = [j for j in (1, 2, 3) if j != i]
    line = f"   {a:5s}"
    for band in ((0.35, 0.6), (0.6, 0.85), (0.85, 1.01)):
        for d in (1, -1):
            cells = []
            for q, c, v in ((qr, cr, vr), (qs, cs, vs)):
                m = (d * c[:, i] >= band[0]) & (d * c[:, i] < band[1]) & (np.abs(c[:, others]) < 0.1).all(1) & (q[:, i] > lo[i] + 8) & (q[:, i] < hi[i] - 8)
                cells.append(f"{np.median(np.abs(v[m, i])):4.0f}({m.sum():4d})" if m.sum() >= 15 else "   .(   )")
            line += f" | {'+' if d > 0 else '-'}{band[0]:.2f}-{band[1]:.2f} real {cells[0]} sim {cells[1]}"
    print(line)
print()
print("2) real commands through the sim's hydraulic model, 1 s windows from the real pose, |angle change| real vs model")
from hydraulic_motion import HydraulicMotion
OFF = np.array([0, 0, -0.02813, 0.00355])
LIM = np.radians([[-1e4, 1e4], [-52.37, 31.11], [25.32, 146.16], [-120.03, 22.35]])
motion = HydraulicMotion(np.zeros(4), LIM)
res = {1: [], 2: [], 3: []}
for e in R:
    q = np.unwrap(e["q"], axis=0) + OFF; valves = e["req"]  # the robot's native command is the sim valve
    t = e["t"] - e["t"][0]
    for start in range(0, len(t) - 31, 15):
        motion.initial = q[start].copy(); motion.reset()
        sim, k = [q[start].copy()], start
        steps = int(round((t[start + 30] - t[start]) / 0.01))
        for s in range(steps):
            while k + 1 < len(t) and t[k + 1] - t[start] <= s * 0.01: k += 1
            motion.step(np.clip(valves[k], -1, 1).astype(np.float32))
        real_d = np.degrees(q[start + 30] - q[start]); sim_d = np.degrees(motion.position - q[start])
        for i in (1, 2, 3):
            if np.abs(valves[start:start + 30, i]).max() > 0.5: res[i].append((real_d[i], sim_d[i]))
for i, a in ((1, "lift"), (2, "tilt"), (3, "scoop")):
    r, s = np.array(res[i]).T
    big = np.abs(r) > 5
    print(f"   {a:5s} windows {len(r)}: median |real| {np.median(np.abs(r)):5.1f}  |model| {np.median(np.abs(s)):5.1f}  model/real (windows moving > 5 deg) {np.median(np.abs(s[big]) / np.abs(r[big])):.2f}  same direction {np.mean(np.sign(r[big]) == np.sign(s[big])):.0%}")
