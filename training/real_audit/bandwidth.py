"""How much of a back-and-forth valve command at f Hz the learned hydraulics turn into joint motion."""
import sys, numpy as np
from pathlib import Path
W = Path("/home/joel/IsaacLab/scripts/sim-scratchpad-act"); sys.path.insert(0, str(W))
import pyarrow.parquet as pq
from hydraulic_motion import HydraulicMotion
t = pq.ParquetDataset(sorted(Path("/data/datasets/sand_splat_01/lerobot/data").glob("*/*.parquet"))).read(columns=["observation.state"])
st = np.stack(t["observation.state"].to_numpy()); pose = np.median(st, 0); print("median pose", pose.round(3))
initial = np.array([0.0, *pose[-3:]]) if len(pose) == 3 else np.r_[0.0, pose[1:]]
motion = HydraulicMotion(initial, np.tile([-10.0, 10.0], (4, 1)))
FPS = 30
for amplitude in (0.5, 0.8):
    gains = {}
    for f in (0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8):
        out = []
        for joint in range(4):
            motion.reset(); vel = []
            n = int(8 * 100)
            for k in range(n):
                t_s = (k // (100 // FPS * 1) ) / 100  # commands change at about 30 Hz like the policy
                c = np.zeros(4); c[joint] = amplitude * np.sin(2 * np.pi * f * (np.floor(k / (100 / FPS)) * (1 / FPS)))
                motion.step(c); vel.append(motion.velocity[joint])
            v = np.array(vel[200:]); tt = np.arange(200, n) / 100
            out.append(2 * abs(np.mean(v * np.exp(-2j * np.pi * f * tt))))
        gains[f] = np.array(out)
    base = gains[0.25]
    print(f"amplitude {amplitude}: velocity response relative to 0.25 Hz, slew/lift/tilt/scoop")
    for f, g in gains.items():
        print(f"  {f:5.2f} Hz", (g / base).round(2), "rad/s at peak", g.round(3))
