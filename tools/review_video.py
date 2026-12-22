"""One plain H.264 MP4 per recorded episode, to watch a --bags dataset on any computer.

    uv run --no-sync python tools/review_video.py logs/datasets/NAME/bags/env_* --out logs/datasets/NAME/review

Cameras on top; below them the two height map images, joint angles and commands: what the LeRobot dataset holds.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bag_to_lerobot import read_episodes  # noqa: E402
from robot_dataset import JOINTS  # noqa: E402

MAP = 320


def text(canvas, words, x, y, size=0.6):
    for colour, width in ((0, 4), (255, 1)):
        cv2.putText(canvas, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, width, cv2.LINE_AA)


def picture(images, state, action, title):
    cameras = np.hstack((images["ir_cabin"], images["ir_arm"]))
    height, width = cameras.shape
    canvas = np.zeros((height + MAP, width), np.uint8)
    canvas[:height] = cameras
    for i, name in enumerate(("front_mm", "surround_mm")):
        canvas[height:, i * MAP:(i + 1) * MAP] = cv2.resize(images[name], (MAP, MAP), interpolation=cv2.INTER_NEAREST)
    for words, x, y in (("cabin", 10, 24), ("arm", width // 2 + 10, 24), ("height map", 10, height + 24),
                        ("surround map", MAP + 10, height + 24), (title, 2 * MAP + 20, height + 30)):
        text(canvas, words, x, y)
    middle, reach = width - 170, 140
    for i, name in enumerate(JOINTS.values()):
        y = height + 85 + 60 * i
        text(canvas, f"{name:6s} {state[i]:7.1f} deg", 2 * MAP + 20, y)
        cv2.rectangle(canvas, (middle - reach, y - 16), (middle + reach, y + 4), 90, 1)
        cv2.rectangle(canvas, (middle, y - 15), (middle + round(reach * float(np.clip(action[i], -1, 1))), y + 3), 230, -1)
    text(canvas, "bars: valve command, -1 to 1", 2 * MAP + 20, height + MAP - 12, 0.5)
    return canvas


def review(recording, out):
    import av

    made = []
    for frames, info in read_episodes(recording):
        title = f"{recording.name} episode {info['episode'] + 1}"
        path = Path(out) / f"{recording.name}_episode_{info['episode'] + 1:03d}.mp4"
        video = stream = None
        for count, (_, images, state, action) in enumerate(frames):
            canvas = picture(images, state, action, f"{title}  {count / 30:5.1f} s")
            if video is None:
                video = av.open(str(path), "w", options={"movflags": "faststart"})
                stream = video.add_stream("libx264", rate=30, options={"crf": "21", "preset": "veryfast"})
                stream.height, stream.width, stream.pix_fmt = *canvas.shape, "yuv420p"
                stream.codec_context.thread_count = 2
            for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format="gray")):
                video.mux(packet)
        if video is not None:
            for packet in stream.encode():
                video.mux(packet)
            video.close()
            made.append((path.name, count + 1, info["result"]))
    return made


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", type=Path, nargs="+", help="Directories of episode bags, or single bags")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the videos")
    args = parser.parse_args()
    args.recordings = [path for path in args.recordings if path.is_dir()]  # env_* also matches the rooms' log files
    args.out.mkdir(parents=True)
    with ProcessPoolExecutor(min(4, len(args.recordings))) as pool:
        for made in pool.map(review, args.recordings, [args.out] * len(args.recordings)):
            for name, frames, result in made:
                print(f"{name}: {frames / 30:.0f} s, success {result.get('success')}, {result.get('container_ml')} ml")


if __name__ == "__main__":
    sys.exit(main())
