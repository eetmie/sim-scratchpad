"""How often each takeover is shown in training (train.py --repeat), from how it went.

usage (from the repo root): python3 loop/tools/takeover_repeats.py DATASET --finish 40 --out repeats.json

A finished loaded scoop lasts 1-2 s, so it is shown --finish times an epoch. A takeover that opened a bucket holding
--loaded-ml or more to dig elsewhere (how it was done before FinishScoop) shows the wrong thing: 0 times.
"""
import argparse
import collections
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("dataset", type=Path)
parser.add_argument("--finish", type=int, required=True)
parser.add_argument("--loaded-ml", type=float, default=150.0)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

takeovers, times, frames = {}, {}, collections.Counter()
for line in open(args.dataset / "meta/sim_episodes.jsonl"):
    episode = json.loads(line)
    source = Path(episode["source"])
    if source.parent.parent.name != "collect_takeover":
        frames["demonstrations"] += episode["frames"]
        continue
    key = (source, episode["episode"])
    if key not in takeovers:
        for scene in map(json.loads, open(source.parent.parent / f"room_{source.name.split('_')[1]}.jsonl")):
            takeovers[(source, scene["episode"])] = scene["takeovers"]
    # The recording's frame number runs a few behind the test's own.
    near = [t for t in takeovers[key] if abs(t["start_frame"] - episode["first_frame"]) <= 15]
    if len(near) != 1:
        raise SystemExit(f"{len(near)} takeovers match {key} frame {episode['first_frame']}")
    taken, index = near[0], episode["episode_index"]
    kind = "finished" if taken.get("finish") else "fresh"
    if kind == "finished":
        times[index] = args.finish
    elif taken["trigger"] != "empty" and taken["load_ml"] >= args.loaded_ml:
        kind, times[index] = "dumped a load", 0
    frames[kind] += episode["frames"]
    frames[kind + " (episodes)"] += 1
args.out.write_text(json.dumps(times) + "\n")
print(dict(frames))
