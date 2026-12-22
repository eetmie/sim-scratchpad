"""Valve activity while the teeth are in the sand (below -3 cm), per stroke: the sim's expert or model against a real drive.

    python loop/tools/scoop_activity.py --sim logs/loop/results/it004/expert_clean --real-native /data/datasets/human-driving-demo001
A stroke is a stretch of at least 1 s below -3 cm. Commands are compared at 30 Hz in the real machine's valve signs.
Reversals count a valve going from beyond +0.1 to beyond -0.1 or back; stop-starts count the arm-in valve falling
under 0.05 from over 0.2 and opening past 0.2 again within the stroke."""
import argparse, glob, json, sys
import numpy as np
sys.path.insert(0, ".")

HZ, LOW = 30.0, -0.03


def strokes(cmd, z):
    s = z < LOW
    idx = np.flatnonzero(np.diff(np.r_[0, s.astype(int), 0]))
    return [(a, b) for a, b in zip(idx[::2], idx[1::2]) if b - a >= HZ]


def reversals(c):
    state, n = 0, 0
    for v in c:
        new = 1 if v > 0.1 else -1 if v < -0.1 else state
        n += state != 0 and new != state
        state = new
    return n


def stop_starts(c):
    n, moving, stopped = 0, False, False
    for v in c:
        if v > 0.2:
            n += stopped
            moving, stopped = True, False
        elif v < 0.05 and moving:
            stopped, moving = True, False
    return n


def summary(name, runs):
    rows = []
    for cmd, z in runs:
        for a, b in strokes(cmd, z):
            c = cmd[a:b]
            pull = c[:, 2][c[:, 2] > 0.05]
            rows.append(((b - a) / HZ, np.median(pull) if len(pull) else 0.0,
                         sum(reversals(c[:, j]) for j in (1, 2, 3)), stop_starts(c[:, 2]),
                         np.abs(np.diff(c[:, 1:], axis=0)).sum() / ((b - a) / HZ)))
    r = np.array(rows)
    print(f"{name}: {len(r)} strokes, median {np.median(r[:, 0]):.1f} s in the sand; arm-in median {np.median(r[:, 1]):.2f}; "
          f"reversals (boom+arm+bucket) {np.median(r[:, 2]):.0f}/stroke; arm stop-starts {np.median(r[:, 3]):.0f}/stroke; "
          f"valve travel {np.median(r[:, 4]):.2f}/s")


def sim_runs(run):
    from pathlib import Path

    from bag_log import read_records, rooms
    out = []
    for f in rooms(Path(run)):
        valves, z, c, zz = np.zeros(4), np.nan, [], []
        for kind, meta, arrays in read_records(f, decode=False):
            if kind == "episode" and c:
                out.append((np.array(c), np.array(zz))); c, zz = [], []
            elif kind == "command": valves = np.array(meta["valves"])
            elif kind == "depth": z = float(arrays["state/fk_xyz_m"][2])
            elif kind == "exposure": c.append(valves); zz.append(z)
        if c: out.append((np.array(c), np.array(zz)))
    return out


def native_runs(root, mode=None):
    out = []
    for ep in sorted(glob.glob(f"{root}/episode-*.ready")):
        t, c, z, m = [], [], [], []
        for line in open(ep + "/samples.jsonl"):
            r = json.loads(line); s = r["status"]
            t.append(r["sample_ns"] / 1e9); c.append(s["applied_action"][:4]); z.append(s["fk_xyz_m"][2])
            m.append(r.get("mode"))
        t, c, z, m = np.array(t), np.array(c), np.array(z), np.array(m)
        keep = np.ones(len(t), bool) if mode is None else m == mode
        g = np.arange(t[0], t[-1], 1 / HZ)
        i = np.clip(np.searchsorted(t, g), 0, len(t) - 1)
        zz = np.where(keep[i], z[i], np.nan)     # other mode's samples never count as sand
        out.append((c[i], zz))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="append", default=[])
    p.add_argument("--real-native", action="append", default=[], help="a session of native takes (all samples)")
    p.add_argument("--real-model", action="append", default=[], help="a vla_live --log recording (model samples)")
    a = p.parse_args()
    for r in a.sim:
        summary(r, sim_runs(r))
    for r in a.real_native:
        summary(r, native_runs(r))
    for r in a.real_model:
        summary(r + " (model)", native_runs(r, "model"))
