"""Contact sheet of one test scene's longest stall: cabin and arm IR around it, and the commands during it.

usage (from the repo root): stall_sheet.py OUT.png ROOM EPISODE RUN_DIR...
"""
import sys
import numpy as np
import cv2

sys.path.insert(0, ".")
from pathlib import Path
from bag_log import read_records, rooms

out, room, episode, runs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
AXES = ("slew", "lift", "tilt", "scoop")


def longest_still(q, window=8.0):
    best = a = at = 0
    for b in range(len(q)):
        while np.ptp(q[a:b + 1], axis=0).max() > window:
            a += 1
        if b - a > best:
            best, at = b - a, a
    return at, at + best


def load(run):
    q, cmd, cabin, arm, valves, ep = [], [], {}, {}, np.zeros(4), None
    for kind, meta, arrays in read_records(rooms(Path(run))[0].with_name(f"env_{room}")):
        if kind == "episode":
            ep = meta["episode"]
            if ep > episode:
                break
        elif kind == "command":
            valves = np.array(meta["valves"])
        elif kind == "exposure" and ep == episode:
            i = len(q)
            q.append(np.degrees(arrays["joints"]))
            cmd.append(valves)
            if i % 15 == 0:  # keep two small images a second
                cabin[i] = cv2.resize(arrays["ir_cabin"], (256, 192), interpolation=cv2.INTER_AREA)
                arm[i] = cv2.resize(arrays["ir_arm"], (256, 192), interpolation=cv2.INTER_AREA)
    return np.array(q), np.array(cmd), cabin, arm


rows = []
for run in runs:
    name = run.rstrip("/").split("/")[-1]
    q, cmd, cabin, arm = load(run)
    a, b = longest_still(q)
    print(f"{name}: longest stall {(b - a) / 30:.0f} s from {a / 30:.0f} s; pose deg "
          + ", ".join(f"{n} {v:.0f}" for n, v in zip(AXES, q[a])))
    c = cmd[a:b]
    print("   commands during it, share of time beyond the 0.3 dead zone (+ / -): "
          + ", ".join(f"{n} {np.mean(c[:, j] > .3) * 100:.0f}/{np.mean(c[:, j] < -.3) * 100:.0f} %" for j, n in enumerate(AXES)))
    picks = [max(a - 90, 0), a, a + (b - a) // 3, a + 2 * (b - a) // 3, b, min(b + 90, len(q) - 1)]
    labels = ["3 s before", "stall starts", "1/3 in", "2/3 in", "frees", "3 s after"]
    for cams in (cabin, arm):
        tiles = []
        for p, lab in zip(picks, labels):
            k = min(cams, key=lambda i: abs(i - p))
            t = cv2.cvtColor(cams[k], cv2.COLOR_GRAY2BGR)
            cv2.putText(t, f"{name} {lab} {k / 30:.0f}s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .4, (80, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        rows.append(np.hstack(tiles))
cv2.imwrite(out, np.vstack(rows))
print("wrote", out)
