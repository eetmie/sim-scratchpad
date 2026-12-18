import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path[:0] = ["/home/joel/IsaacLab/scripts/sim-scratchpad-act/training", "/home/joel/IsaacLab/scripts/sim-scratchpad-act"]
import scorecard as sc
from endstops import pressing, SIM
L = Path("/home/joel/IsaacLab/scripts/sim-scratchpad-act/logs")
def one(run):
    f, frames = np.zeros((3, 2)), 0
    for raw in sorted(p for p in (L / run / "raw").glob("env_*") if p.is_dir()):
        for q, c in sc.episodes(raw):
            f += pressing(q, c * np.array([1, -1, -1, 1]), SIM); frames += len(q)   # recorded valves -> command sign
    return run, f / 30 / (frames / 30 / 60)
runs = ["dig_test/expert", "dig_test/cabin_arm", "dig_messy/cabin_arm", "dig_messy/cabin_arm_noisy", "dig_long/cabin_arm", "dig_long/cabin"]
with ProcessPoolExecutor(3) as pool:
    for run, f in pool.map(one, runs):
        print(f"{run:28s} s/min pressing: lift {f[0].round(2)} tilt {f[1].round(2)} scoop {f[2].round(2)}  total {f.sum():.1f}")
