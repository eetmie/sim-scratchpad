import sys, numpy as np, load
sys.path.insert(0, "/home/joel/IsaacLab/scripts/sim-scratchpad-act")
from hydraulic_motion import HydraulicMotion
WARM, WIN, STEP = 15, 30, 6
LIM = np.radians([[-1e4, 1e4], [-52.37, 31.11], [25.32, 146.16], [-120.03, 22.35]])
motion = HydraulicMotion(np.zeros(4), LIM); OFF = np.array([0, 0, -0.02813, 0.00355])
real, model, act = [], [], []
for e in load.real_episodes()[1:]:              # take 1 had a stuck slew
    q = np.unwrap(e["q"], axis=0) + OFF; u = e["req"]; t = e["t"]
    for a in range(0, len(t) - WARM - WIN - 1, STEP):
        if np.abs(u[a + WARM:a + WARM + WIN, 0]).mean() < 0.35: continue
        motion.initial = q[a].copy(); motion.reset(); k, s, start = a, 0, None
        while t[a] + s * 0.01 < t[a + WARM + WIN]:
            while k + 1 < len(t) and t[k + 1] <= t[a] + s * 0.01: k += 1
            if start is None and k >= a + WARM: start = motion.position[0]
            motion.step(np.clip(u[k], -1, 1).astype(np.float32)); s += 1
        b, z = a + WARM, a + WARM + WIN
        real.append(np.degrees(q[z, 0] - q[b, 0])); model.append(np.degrees(motion.position[0] - start)); act.append(u[b:z, 0].mean())
real, model, act = map(np.array, (real, model, act))
print(f"slew windows {len(real)}: median |real| {np.median(np.abs(real)):.1f} deg, |model| {np.median(np.abs(model)):.1f}, model/real {np.abs(model).sum()/np.abs(real).sum():.2f}, corr {np.corrcoef(real, model)[0,1]:.2f}")
for lo, hi in ((0.35, 0.6), (0.6, 0.9), (0.9, 1.01)):
    m = (np.abs(act) >= lo) & (np.abs(act) < hi)
    print(f"   mean |command| {lo:.2f}-{hi:.2f}: n {m.sum():3d}  model/real {np.abs(model[m]).sum()/np.abs(real[m]).sum():.2f}")
