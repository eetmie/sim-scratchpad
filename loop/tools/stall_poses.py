"""Pose, commands and bucket tip at every stall over 6 s in the long tests (no images decoded)."""
import sys, json, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from bag_log import read_records, rooms
def longest_still(q, window=8.0):
    best = a = at = 0
    for b in range(len(q)):
        while np.ptp(q[a:b + 1], axis=0).max() > window: a += 1
        if b - a > best: best, at = b - a, a
    return at, at + best
for run in sys.argv[1:]:
    name = run.rstrip("/").split("/")[-1]
    for recording in rooms(Path(run)):
        room = int(recording.name.split("_")[1])
        eps, ep, valves, tip = {}, None, np.zeros(4), np.full(3, np.nan)
        for kind, meta, arrays in read_records(recording, decode=False):
            if kind == "episode": ep = meta["episode"]; eps.setdefault(ep, ([], [], []))
            elif kind == "command": valves = np.array(meta["valves"])
            elif kind == "depth": tip = arrays["state/fk_xyz_m"].copy()
            elif kind == "exposure" and ep is not None:
                q, c, t = eps[ep]; q.append(np.degrees(arrays["joints"])); c.append(valves); t.append(tip)
        for ep, (q, c, t) in eps.items():
            q, c, t = map(np.array, (q, c, t))
            if len(q) < 300: continue
            a, b = longest_still(q)
            if (b - a) / 30 <= 6: continue
            cc = c[a:b]
            print(f"{name:25s} [{room},{ep}] {(b-a)/30:4.0f} s at {a/30:4.0f}-{b/30:3.0f} s  lift {q[a,1]:4.0f} tilt {q[a,2]:4.0f} scoop {q[a,3]:4.0f}  "
                  f"tip x {np.nanmean(t[a:b,0]):.2f} y {np.nanmean(t[a:b,1]):+.2f} z {np.nanmean(t[a:b,2]):+.2f} m  "
                  f"pressing: " + " ".join(f"{n}{'+' if np.mean(cc[:,j]>.3)>.5 else '-' if np.mean(cc[:,j]<-.3)>.5 else '.'}" for j, n in enumerate(("slew","lift","tilt","scoop"))))
