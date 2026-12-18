"""How much the sim's sand slows the arm: the expert's sim commands through the free hydraulic model vs the sim's own motion."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
W = Path("/home/joel/IsaacLab/scripts/sim-scratchpad-act"); sys.path[:0] = [str(W), str(W / "training")]
WARM, WIN, STEP, ACTIVE, FPS = 15, 30, 6, 0.35, 30
LIM = np.radians([[-1e4, 1e4], [-52.37, 31.11], [25.32, 146.16], [-120.03, 22.35]])
def episodes(raw):
    from raw_log import read_records
    from raw_to_lerobot import JOINTS
    order = chain = None; out, q, c, z, cmd = [], [], [], [], np.zeros(4)
    for kind, meta, arrays in read_records(raw / "frames.raw"):
        if kind == "layout" and order is None:
            order = [meta["joints"].index(n) for n in JOINTS]
            pairs = eval(meta["transforms"]) if isinstance(meta["transforms"], str) else meta["transforms"]
            chain = [pairs.index(p) for p in (['world', 'lower_carriage'], ['lower_carriage', 'upper_carriage'], ['upper_carriage', 'lift_boom'], ['lift_boom', 'tilt_boom'], ['tilt_boom', 'tool_body'], ['tool_body', 'bucket'])]
        elif kind == "command": cmd = np.asarray(meta["valves"], float)
        elif kind == "exposure":
            m = np.eye(4)
            for k in chain: m = m @ arrays["transforms"][k]
            q.append(arrays["joints"][order]); c.append(cmd); z.append(m[2, 3])
        elif kind in ("episode", "close"):
            if len(q) > 100: out.append((np.array(q), np.array(c), np.array(z)))
            q, c, z = [], [], []
    return out
def room(raw):
    from hydraulic_motion import HydraulicMotion
    motion = HydraulicMotion(np.zeros(4), LIM); rows = []
    for q, c, z in episodes(raw):
        for a in range(0, len(q) - WARM - WIN - 1, STEP):
            motion.initial = q[a].copy(); motion.initial[0] = 0; motion.reset()
            start = None
            for s in range(int((WARM + WIN) / FPS / 0.01)):
                k = a + int(s * 0.01 * FPS)
                if start is None and k >= a + WARM: start = motion.position.copy()
                motion.step(np.clip(c[k], -1, 1).astype(np.float32))
            b, e = a + WARM, a + WARM + WIN
            rows.append((np.degrees(q[e] - q[b])[1:], np.degrees(motion.position - start)[1:], np.abs(c[b:e]).mean(0), z[b:e].min()))
    return rows
if __name__ == "__main__":
    raws = [W / f"logs/dig_test/expert/raw/env_{r}" for r in range(4)]
    with ProcessPoolExecutor(2) as pool: rows = [r for part in pool.map(room, raws) for r in part]
    real, model, act, zs = (np.array(x) for x in zip(*rows))
    print(f"{len(rows)} sim windows; bucket height percentiles 5/30/60/95: {np.percentile(zs, [5, 30, 60, 95]).round(3)}")
    for i, n in enumerate(("lift", "tilt", "scoop")):
        mine = act[:, i + 1] > ACTIVE
        for label, m in (("low (sand)", mine & (zs < np.percentile(zs, 30))), ("high (air)", mine & (zs > np.percentile(zs, 60)))):
            r, s = real[m, i], model[m, i]
            print(f"   {n:5s} {label:11s} n {m.sum():4d}  sim moved {np.median(np.abs(r)):5.1f}  free model {np.median(np.abs(s)):5.1f}  free/sim {np.abs(s).sum()/max(np.abs(r).sum(),1e-9):4.2f}")
