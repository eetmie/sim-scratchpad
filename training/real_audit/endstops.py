"""Seconds per minute a joint sits within 1.5 deg of its end stop while the command still pushes into it (slew left out)."""
import sys, json, numpy as np, load
from pathlib import Path
sys.path.insert(0, "/home/joel/IsaacLab/scripts/sim-scratchpad-act/training"); sys.path.insert(0, "/home/joel/IsaacLab/scripts/sim-scratchpad-act/training/real_audit")
CANON = np.array([1, -1, -1, 1]); OFFSET = np.degrees([0, 0, -0.02813, 0.00355])
SIM = np.array([[0, 0], [-52.37, 31.11], [25.32, 146.16], [-120.03, 22.35]])   # USD limits, deg
SGN = np.array([1, -1, -1, 1])  # sim: +command moves the URDF angle this way
def pressing(q, c, lim, band=1.5):
    out = []
    for i in (1, 2, 3):
        low = (q[:, i] < lim[i, 0] + band) & (SGN[i] * c[:, i] < -0.3)
        high = (q[:, i] > lim[i, 1] - band) & (SGN[i] * c[:, i] > 0.3)
        out.append((low.sum(), high.sum()))
    return np.array(out)  # frames, per joint, (low end, high end)
def main():
    pass
if __name__ == "__main__":
  R = load.real_episodes()
  q = np.concatenate([np.degrees(e["q"]) + OFFSET for e in R]); c = np.concatenate([e["req"] * CANON for e in R])
  real_lim = np.stack([q.min(0), q.max(0)], 1)  # the stops the real machine reached today
  f = pressing(q, c, real_lim); minutes = len(q) / 30 / 60
  print(f"human (real, {minutes:.1f} min) s/min pressing into its own extremes  lift {f[0]/30/minutes}  tilt {f[1]/30/minutes}  scoop {f[2]/30/minutes}   total {f.sum()/30/minutes:.1f}")
  S = load.sim_episodes(400)
  q = np.degrees(np.concatenate([e["q"] for e in S])); c = np.concatenate([e["req"] for e in S]); minutes = len(q) / 30 / 60
  f = pressing(q, c, SIM)
  print(f"expert (sim data, {minutes:.0f} min) s/min                           lift {f[0]/30/minutes}  tilt {f[1]/30/minutes}  scoop {f[2]/30/minutes}   total {f.sum()/30/minutes:.1f}")
