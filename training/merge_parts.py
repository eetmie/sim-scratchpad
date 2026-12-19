"""Join LeRobot datasets converted from parts of one collection, with their sim_episodes.jsonl, in the order given.

    uv run python merge_parts.py PART [PART ...] --root /data/datasets/NAME/lerobot --repo-id local/NAME

train.py holds out the last 10 % of the episodes, so put the parts to be trained on as a whole (takeovers) first.
"""

import argparse
import json
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", type=Path, nargs="+")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    args = parser.parse_args()
    if args.root.exists():
        raise FileExistsError(f"{args.root} exists already, not overwriting")
    aggregate_datasets([f"local/{part.name}" for part in args.parts], args.repo_id, roots=args.parts,
                       aggr_root=args.root)
    lines = []
    for part in args.parts:
        for line in open(part / "meta/sim_episodes.jsonl"):
            lines.append({**json.loads(line), "episode_index": len(lines), "part": part.name})
    info = json.loads((args.root / "meta/info.json").read_text())
    if (len(lines), sum(line["frames"] for line in lines)) != (info["total_episodes"], info["total_frames"]):
        raise RuntimeError(f"{len(lines)} episodes listed, the dataset has {info['total_episodes']}")
    (args.root / "meta/sim_episodes.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    print(f"{info['total_episodes']} episodes, {info['total_frames']} frames from {len(args.parts)} parts: {args.root}")


if __name__ == "__main__":
    main()
