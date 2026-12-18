import sys, numpy as np, load
sys.path.insert(0, "/home/joel/IsaacLab/scripts/sim-scratchpad-act/training"); sys.path.insert(0, "/home/joel/IsaacLab/scripts/sim-scratchpad-act/training/real_audit")
import scorecard as sc
from scipy.ndimage import uniform_filter1d
CANON = np.array([1, -1, -1, 1])  # native valve -> /excavator/command (kaivuri_adapter native_command_sign)
R = load.real_episodes(); S = load.sim_episodes(400)
for e in R: e["req"] = e["req"] * CANON
def speed_table(E, lag):
    c = np.concatenate([e["req"][:-lag] for e in E])
    v = np.concatenate([np.degrees(np.gradient(uniform_filter1d(np.unwrap(e["q"], axis=0), 3, axis=0), e["t"], axis=0))[lag:] for e in E])
    return c, v
print("median joint speed [deg/s, signed as the sim's +command direction] per command, real (lag 3) | sim (lag 4)")
edges = [-1.01, -0.7, -0.5, -0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35, 0.5, 0.7, 1.01]
cr, vr = speed_table(R, 3); cs, vs = speed_table(S, 4)
sgn = np.sign([np.corrcoef(cs[:, i], vs[:, i])[0, 1] for i in range(4)])
print("  command  " + " ".join(f"{(lo+hi)/2:+5.2f}" for lo, hi in zip(edges[:-1], edges[1:])))
for i, a in enumerate(load.AXES):
    for name, c, v in (("real", cr, vr), ("sim", cs, vs)):
        cells = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (c[:, i] >= lo) & (c[:, i] < hi)
            cells.append(f"{sgn[i] * np.median(v[m, i]):5.1f}" if m.sum() > 30 else "    .")
        print(f"  {a:5s} {name:4s} " + " ".join(cells))
print()
print("command style per episode-minute: reversals/min, small 0.05-0.3 arm %, travel/s, >3 Hz %, cycles/min")
for name, E in (("human (real)", R), ("expert (sim data)", S)):
    rows = [sc.scene(np.degrees(np.unwrap(e["q"], axis=0)), e["req"]) for e in E]
    m = sum(r["minutes"] for r in rows)
    print(f"  {name:18s} {m:5.1f} min  reversals {np.mean([r['reversals_per_min'] for r in rows]):5.1f}  small {100*np.mean([r['small'] for r in rows]):4.1f} %  travel {np.mean([r['travel_per_s'] for r in rows]):4.2f}/s  fast {100*np.mean([r['fast'] for r in rows]):4.1f} %  cycles {sum(r['cycles'] for r in rows)/m:4.2f}/min")
print()
q = np.degrees(np.concatenate([e["q"] for e in R])); qs = np.degrees(np.concatenate([e["q"] for e in S]))
print("angle range min/max deg  real:", [f"{q[:,i].min():.0f}..{q[:,i].max():.0f}" for i in range(4)], " sim:", [f"{qs[:,i].min():.0f}..{qs[:,i].max():.0f}" for i in range(4)])
