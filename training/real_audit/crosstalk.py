"""Real commands through the sim's hydraulics, split by which other valves are active at the same time.
Slew enters only as a command (its angle is gyro-integrated and drifts)."""
import sys, numpy as np, load
sys.path.insert(0, "/home/joel/IsaacLab/scripts/sim-scratchpad-act")
from hydraulic_motion import HydraulicMotion
OFF = np.array([0, 0, -0.02813, 0.00355]); ACTIVE = 0.35
LIM = np.radians([[-1e4, 1e4], [-52.37, 31.11], [25.32, 146.16], [-120.03, 22.35]])
motion = HydraulicMotion(np.zeros(4), LIM)
WARM, WIN, STEP = 15, 30, 6   # frames: 0.5 s warm-up on real commands, 1 s measured window
rows = []
for e in load.real_episodes():
    q = np.unwrap(e["q"], axis=0) + OFF; u = e["req"]; t = e["t"]
    for a in range(0, len(t) - WARM - WIN - 1, STEP):
        motion.initial = q[a].copy(); motion.initial[0] = 0; motion.reset()
        k, s, start_pos = a, 0, None
        end_t = t[a + WARM + WIN]
        while t[a] + s * 0.01 < end_t:
            while k + 1 < len(t) and t[k + 1] <= t[a] + s * 0.01: k += 1
            if start_pos is None and k >= a + WARM: start_pos = motion.position.copy()
            motion.step(np.clip(u[k], -1, 1).astype(np.float32)); s += 1
        b, z = a + WARM, a + WARM + WIN
        rows.append((np.degrees(q[z] - q[b])[1:], np.degrees(motion.position - start_pos)[1:], np.abs(u[b:z]).mean(0)))
real, model, act = (np.array(x) for x in zip(*rows))
names = ("slew", "lift", "tilt", "scoop")
print(f"{len(rows)} windows of 1 s. Per arm joint (commanded |c| > {ACTIVE} on average in the window), by what else was active:")
print(f"   {'joint':5s} {'with':22s} {'n':>4s}  {'real deg':>8s}  {'model deg':>9s}  {'model/real':>10s}  {'corr':>5s}")
for i in (1, 2, 3):
    mine = act[:, i] > ACTIVE
    others = [j for j in range(4) if j != i]
    groups = {"nothing else": mine & (act[:, others] < ACTIVE).all(1)}
    for j in others:
        rest = [x for x in others if x != j]
        groups[f"{names[j]} only"] = mine & (act[:, j] > ACTIVE) & (act[:, rest] < ACTIVE).all(1)
    groups["two or more others"] = mine & ((act[:, others] > ACTIVE).sum(1) >= 2)
    for g, m in groups.items():
        if m.sum() < 8: print(f"   {names[i]:5s} {g:22s} {m.sum():4d}   (too few)"); continue
        r, s_ = real[m, i - 1], model[m, i - 1]
        print(f"   {names[i]:5s} {g:22s} {m.sum():4d}  {np.median(np.abs(r)):8.1f}  {np.median(np.abs(s_)):9.1f}  {np.abs(s_).sum() / np.abs(r).sum():10.2f}  {np.corrcoef(r, s_)[0, 1]:5.2f}")
np.save("crosstalk.npy", dict(real=real, model=model, act=act), allow_pickle=True)
