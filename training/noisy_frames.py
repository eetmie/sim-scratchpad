"""Unpacked training frames with the real machine's sensor errors (../sensor_noise.py), rebuilt from the recordings.

    uv run python noisy_frames.py /data/datasets/sand_splat_01/lerobot --out ../logs/frames/sand_splat_01_noisy

The same frames in the same order as unpack_frames.py gives, so train.py takes them with --frames and the actions still
come from the dataset. Joint angles change too: they are in state.f32 (slew, lift, tilt, scoop). ``noise.jsonl`` has
every episode's draw.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bag_to_lerobot import read_episodes  # noqa: E402
from inputs import NAMES  # noqa: E402
from robot_dataset import IMAGES  # noqa: E402
from sensor_noise import DEFAULT, load_config  # noqa: E402

SIZE = (240, 320)


def arrays(folder, total, mode):
    shapes = {"cabin": SIZE, "arm": SIZE, "heightmap": (64, 64), "surround": (160, 160)}
    images = {name: np.memmap(folder / f"{name}.u8", np.uint8, mode, shape=(total, *shape))
              for name, shape in shapes.items()}
    return images, np.memmap(folder / "state.f32", np.float32, mode, shape=(total, 4))


def convert(job):
    """Write the dataset episodes that came from one recording; {recorded episode: [(dataset episode, its first frame
    in the dataset, its length, its first frame in the recorded episode), ...]}. A recorded episode gives several when
    parts of it were left out."""
    raw, places, folder, total, config, seed, actions = job
    cv2.setNumThreads(1)
    images, states = arrays(folder, total, "r+")
    draws = []
    for frames, info in read_episodes(raw, noise=config, noise_seed=seed):
        parts, at = sorted(places.get(info["episode"], ()), key=lambda part: part[3]), 0
        for count, (_, seen, state, action) in enumerate(frames):
            while at < len(parts) and count >= parts[at][3] + parts[at][2]:
                at += 1
            if at == len(parts) or count < parts[at][3]:
                continue  # not in the dataset; its frames have to be read all the same
            index = parts[at][1] + count - parts[at][3]
            if not np.array_equal(action, actions[index]):
                raise RuntimeError(f"{raw} episode {info['episode']} frame {count} is not the dataset's")
            for view, key in IMAGES.items():
                name, image = NAMES[view], seen[key]
                if image.shape != images[name].shape[1:]:
                    image = cv2.resize(image, SIZE[::-1], interpolation=cv2.INTER_AREA)
                images[name][index] = image
            states[index] = state
        if parts and count + 1 < parts[-1][3] + parts[-1][2]:
            raise RuntimeError(f"{raw} episode {info['episode']} has only {count + 1} frames, the dataset has more")
        draws += [{"episode_index": part[0], **info["noise"]} for part in parts]
        if len(draws) == sum(map(len, places.values())):
            break
    return draws


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--noise", type=Path, default=DEFAULT, help="Settings file, see ../sensor_noise.py")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--recordings", type=int, help="Only this many, to try it out")
    parser.add_argument("--processes", type=int, default=6)
    args = parser.parse_args()
    info = json.loads((args.dataset / "meta/info.json").read_text())
    total, config = info["total_frames"], load_config(args.noise)
    table = pq.ParquetDataset(sorted((args.dataset / "data").glob("*/*.parquet"))).read(columns=["action"])
    actions = np.stack(table["action"].to_numpy()).astype(np.float32)
    recordings, first = defaultdict(dict), 0
    for line in open(args.dataset / "meta/sim_episodes.jsonl"):
        episode = json.loads(line)
        recordings[episode["source"]].setdefault(episode["episode"], []).append(
            (episode["episode_index"], first, episode["frames"], episode.get("first_frame") or 0))
        first += episode["frames"]
    if first != total:
        raise RuntimeError(f"sim_episodes.jsonl describes {first} frames, the dataset has {total}")
    args.out.mkdir(parents=True)  # never into an existing folder
    images, states = arrays(args.out, total, "w+")
    chosen = list(recordings.items())[:args.recordings]
    jobs = [(Path(raw), places, args.out, total, config, args.seed, actions) for raw, places in chosen]
    started, draws = time.monotonic(), []
    with Pool(args.processes) as pool:
        for done in pool.imap_unordered(convert, jobs):
            draws += done
            print(f"{len(draws)} episodes after {(time.monotonic() - started) / 60:.0f} min", flush=True)
    with open(args.out / "noise.jsonl", "w") as file:
        file.writelines(json.dumps(draw) + "\n" for draw in sorted(draws, key=lambda d: d["episode_index"]))
    if args.recordings is None:
        (args.out / "frames.json").write_text(json.dumps({
            "dataset": str(args.dataset.resolve()), "frames": total, "fps": info["fps"], "noise": config,
            "noise_seed": args.seed, "state": "state.f32",
            "images": {name: {"file": f"{name}.u8", "shape": list(array.shape)} for name, array in images.items()},
        }, indent=1) + "\n")


if __name__ == "__main__":
    main()
