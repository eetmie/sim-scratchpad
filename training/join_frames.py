"""Use several folders of unpack_frames.py or noisy_frames.py as one, without copying them.

    uv run python join_frames.py FOLDER [FOLDER ...] --out ../logs/frames/NAME

Give them in the order merge_parts.py joined their datasets; a folder may come more than once, to show it more often.
train.py takes NAME with --frames.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    parts = [json.loads((folder / "frames.json").read_text()) for folder in args.folders]
    if any("parts" in part for part in parts):
        raise ValueError("Join the folders with the arrays themselves, not joined ones")
    args.out.mkdir(parents=True)  # never into an existing folder
    total = sum(part["frames"] for part in parts)
    (args.out / "frames.json").write_text(json.dumps(
        {"frames": total, "parts": [str(folder.resolve()) for folder in args.folders]}, indent=1) + "\n")
    print(f"{total} frames in {len(parts)} parts: {args.out}")


if __name__ == "__main__":
    main()
