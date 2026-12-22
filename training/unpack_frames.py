"""Unpack a LeRobot dataset's videos into plain arrays on a fast disk, so training does not wait for video decoding.

    uv run python unpack_frames.py /data/datasets/sand_splat_01/lerobot --out ../logs/frames/sand_splat_01

One uint8 file per image, <name>.u8 with the short names of inputs.py, with every dataset frame in order (frame, height, width), one grey channel.
Cameras are reduced to --camera-size; height maps keep their own size. ``frames.json`` describes the files and is
written last: without it the folder is incomplete.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from inputs import MAPS, NAMES


def unpack(job):
    """Decode one video file and write each episode's frames to their place in the array."""
    video, target, shape, size, episodes, fps = job
    cv2.setNumThreads(1)
    array = np.memmap(target, np.uint8, "r+", shape=shape)
    container = av.open(str(video))
    stream = container.streams.video[0]
    stream.thread_count = 1
    written, episodes = 0, sorted(episodes)  # (first video frame, length, first dataset frame)
    current = 0
    for frame in container.decode(stream):
        number = round(float(frame.pts * stream.time_base) * fps)
        while current < len(episodes) and number >= episodes[current][0] + episodes[current][1]:
            current += 1
        if current == len(episodes):
            break
        first, _, place = episodes[current]
        if number < first:
            continue
        image = frame.to_ndarray(format="gray")
        if size is not None and image.shape != size:
            image = cv2.resize(image, size[::-1], interpolation=cv2.INTER_AREA)
        array[place + number - first] = image
        written += 1
    array.flush()
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--camera-size", type=int, nargs=2, default=(240, 320), metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--processes", type=int, default=6)
    args = parser.parse_args()
    info = json.loads((args.dataset / "meta/info.json").read_text())
    files = sorted((args.dataset / "meta/episodes").glob("*/*.parquet"))
    episodes = pq.ParquetDataset(files).read().to_pandas()
    total, fps = info["total_frames"], info["fps"]
    args.out.mkdir(parents=True)  # never into an existing folder
    described, jobs = {}, []
    for key, feature in info["features"].items():
        if feature["dtype"] != "video":
            continue
        name = NAMES[key.rsplit(".", 1)[1]]
        height, width = feature["shape"][:2] if name in MAPS else args.camera_size
        target, shape = args.out / f"{name}.u8", (total, height, width)
        np.memmap(target, np.uint8, "w+", shape=shape).flush()
        described[name] = {"file": target.name, "shape": shape}
        for (chunk, file), group in episodes.groupby([f"videos/{key}/chunk_index", f"videos/{key}/file_index"]):
            video = args.dataset / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
            places = [(round(start * fps), int(length), int(first)) for start, length, first in
                      zip(group[f"videos/{key}/from_timestamp"], group["length"], group["dataset_from_index"])]
            jobs.append((video, target, shape, (height, width), places, fps))
    with Pool(args.processes) as pool:
        written = sum(pool.imap_unordered(unpack, jobs))
    if written != total * len(described):
        raise RuntimeError(f"{written} frames unpacked, expected {total * len(described)}")
    (args.out / "frames.json").write_text(json.dumps({"dataset": str(args.dataset.resolve()), "frames": total,
                                                      "fps": fps, "images": described}, indent=1) + "\n")
    print(f"{total} frames of {', '.join(described)} in {args.out}")


if __name__ == "__main__":
    main()
