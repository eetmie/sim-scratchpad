"""Arm-in (real valve +) command and arm speed with the teeth below -3 cm, sim test runs against a real drive.

    python loop/tools/arm_pull_response.py logs/loop/results/v3_cabin_arm/policy_clean [--real logs/loop/real_live/X.npz]
Sim command valves are in the real machine's signs (ros2/sensors.py COMMAND_SIGN applied twice)."""
import argparse, sys
import numpy as np
sys.path.insert(0, ".")
from pathlib import Path

from bag_log import read_records, rooms

BINS = [0.05, 0.15, 0.25, 0.35, 0.45, 0.6, 0.8, 1.01]


def sim_rows(run):
    out = []
    for recording in rooms(Path(run)):
        valves, tip, t0, ep = np.zeros(4), np.full(3, np.nan), None, None
        q, c, z = [], [], []
        for kind, meta, arrays in read_records(recording, decode=False):
            if kind == "episode":
                if q: out.append((np.array(q), np.array(c), np.array(z)))
                q, c, z = [], [], []
            elif kind == "command": valves = np.array(meta["valves"])
            elif kind == "depth": tip = arrays["state/fk_xyz_m"].copy()
            elif kind == "exposure": q.append(arrays["joints"].copy()); c.append(valves); z.append(tip[2])
        if q: out.append((np.array(q), np.array(c), np.array(z)))
    cmd, rate, zz = [], [], []
    for q, c, z in out:          # 30 fps, rate over 0.2 s
        k = 3
        r = np.full(len(q), np.nan); r[k:-k] = (q[2 * k:, 2] - q[:-2 * k, 2]) / (2 * k / 30)
        cmd.append(c[:, 2]); rate.append(np.degrees(r)); zz.append(z)
    return np.concatenate(cmd), np.concatenate(rate), np.concatenate(zz), 30.0


def real_rows(path, mode=1):
    d = np.load(path); t, a, m = d["t"], d["ang"], d["model"]
    k = 20
    r = np.full(len(t), np.nan); r[k:-k] = (a[2 * k:, 2] - a[:-2 * k, 2]) / (t[2 * k:] - t[:-2 * k])
    s = m == mode
    return d["app"][s, 2], np.degrees(r)[s], d["xyz"][s, 2], 100.0


def table(name, cmd, rate, z, hz):
    soil = z < -0.03
    pull = soil & (cmd > 0.05)
    print(f"{name}: teeth below -3 cm {soil.sum() / hz:.0f} s; arm-in command there: median {np.median(cmd[pull]):.2f}, "
          f"share under 0.35 {np.mean(cmd[pull] < 0.35):.0%}")
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        s = pull & (cmd >= lo) & (cmd < hi) & np.isfinite(rate)
        print(f"   {lo:.2f}-{hi:.2f}  {s.sum() / hz:6.1f} s  arm {np.median(rate[s]) if s.sum() > 10 else np.nan:5.1f} deg/s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--real", action="append", default=[])
    a = p.parse_args()
    for run in a.runs:
        table(run, *sim_rows(run))
    for r in a.real:
        table(r + " (model driving)", *real_rows(r, 1))
