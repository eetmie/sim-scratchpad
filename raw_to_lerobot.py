# /// script
# requires-python = "==3.12.*"
# dependencies = ["lerobot[dataset]==0.7.1", "torch", "torchvision", "torchcodec", "av>=15,<16", "zstandard==0.25.0",
#                 "scipy", "threadpoolctl", "pyyaml", "opencv-python-headless"]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# torchcodec = { index = "pytorch-cpu" }
# ///
"""Convert --raw-log recordings straight to one LeRobot v3 dataset, without ROS or bags.

    uv run --script raw_to_lerobot.py logs/datasets/NAME/raw/env_* --root logs/datasets/NAME/lerobot --repo-id local/NAME

uv gives it an environment of its own (CPU torch); the Isaac environment is not used or changed. The features are
those of kaivuri_ir.json, with the values the ROS topics carry:

    observation.images.cabin, .arm           infrared images, grey repeated to three channels
    observation.images.heightmap, .surround  the two height map images, rebuilt from the recorded depth at 5 Hz;
                                             each frame has the latest map at or before it
    observation.state                        slew, lift, tilt, scoop joint angles [rad]
    action                                   the valve command chosen from this frame, /excavator/command signs

Only successful episodes are kept (--all keeps every one). Frames before an episode's first own map are left out, so
no frame shows the previous episode's sand. ``sim_episodes.jsonl`` in the dataset's meta directory says where each
episode came from, with its sand draw and result.

--expert-segments keeps only the frames the expert drove in a --takeover test (dig_test.py), each takeover as an
episode of its own (at least --min-frames long), whatever the scene's result: HG-DAgger data, never the policy's
own frames. ``sim_episodes.jsonl`` then also has the segment's first frame and its trigger.

The recordings are free of sensor noise. --noise adds the real machine's joint, camera mount, depth and infrared errors
(config/noise.json, or --noise FILE), drawn per episode and noted in ``sim_episodes.jsonl``. The episodes and their
order stay the same, so clean and noisy datasets from the same recordings pair up.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from offline_maps import OfflineMapper  # noqa: E402
from raw_log import FORMATS, read_records  # noqa: E402
from ros2.map_contract import height_image  # noqa: E402
from ros2.sensors import COMMAND_SIGN  # noqa: E402
from sensor_noise import DEFAULT, EpisodeNoise, load_config  # noqa: E402

JOINTS = {"revolute_carriage": "slew", "revolute_lift": "lift", "revolute_tilt": "tilt", "revolute_tool": "scoop"}
IMAGES = {"cabin": "ir_cabin", "arm": "ir_arm", "heightmap": "front_mm", "surround": "surround_mm"}


def read_episodes(raw, robot_repo=None, fastdem=None, *, noise=None, noise_seed=0):
    """Yield (frames, info) per episode; ``frames`` is a generator to exhaust before asking for the next episode.

    Each frame is (stamp_ns, images, state, action). ``info["result"]`` is there once the frames are exhausted.
    ``noise`` is a sensor_noise configuration; each episode's draw is then in ``info["noise"]``.
    """
    raw = Path(raw)
    manifest = json.loads((raw / "manifest.json").read_text())
    if manifest["format"] not in FORMATS:
        raise ValueError(f"Recording format {manifest['format']} is not supported (expected one of {FORMATS})")
    if noise is not None and manifest["maps"] != "offline":
        raise ValueError(f"{raw} holds finished height maps, not depth: noise cannot be added to it")
    mapper = OfflineMapper(manifest, robot_repo, fastdem) if manifest["maps"] == "offline" else None
    limit = manifest["profile"]["height_color_limit_m"]
    ends, number = {}, None  # how each episode ended; its record comes after its frames, so look ahead
    for kind, meta, _ in read_records(raw / "frames.raw", decode=False):
        if kind in ("episode", "close"):
            if number is not None:
                ends[number] = meta["event_info"]["end"]
            number = meta.get("episode")
    records = read_records(raw / "frames.raw")
    following = None  # the "episode" record that ended the previous episode

    def frames(info):
        nonlocal following
        frame = action = maps = joints = errors = control = part = None
        info["parts"] = []  # each yielded frame's segment number (DigExpert._mark), or None
        info["controls"] = []  # who drove each yielded frame ("expert", "policy", or None in older recordings)
        if noise is not None:
            errors = EpisodeNoise(noise, noise_seed, raw, info["episode"], manifest)
            info["noise"] = errors.draw

        def finished():
            # Without a command there is no action: only the last frame of a recording that was cut short.
            if frame is not None and maps is not None and action is not None:
                info["controls"].append(control)
                info["parts"].append(part)
                return (frame[0], {**frame[1], **maps}, frame[2], action)
            return None

        for kind, meta, arrays in records:
            if kind == "command":
                action = np.array([v * s for v, s in zip(meta["valves"], COMMAND_SIGN, strict=True)], dtype=np.float32)
                control, part = (meta.get("control"), meta.get("trigger")), meta.get("segment")
            elif kind == "layout":
                joints = [meta["joints"].index(name) for name in JOINTS]
                info["joints"] = joints
            elif kind == "exposure":
                if done := finished():
                    yield done
                joints = joints or info["joints"]
                images, angles = {name: arrays[name] for name in ("ir_cabin", "ir_arm")}, arrays["joints"][joints]
                if errors is not None:
                    images = {name: errors.infrared_image(image) for name, image in images.items()}
                    angles = angles + errors.joint_error(meta["stamp_ns"])
                frame = (meta["stamp_ns"], images, angles.astype(np.float32))
                action = control = None
            elif kind == "maps" or (kind == "depth" and mapper is not None):  # always of the exposure just read
                if meta["stamp_ns"] != frame[0]:
                    raise ValueError(f"{raw}: a map at {meta['stamp_ns']} does not belong to the image at {frame[0]}")
                if errors is not None:
                    meta, arrays = errors.mapper_input(meta, arrays)
                new = mapper.update(meta, arrays) if kind == "depth" else arrays
                maps = {name: height_image(new[name], limit) for name in ("front_mm", "surround_mm")}
            elif kind in ("episode", "close"):
                if done := finished():
                    yield done
                info["result"] = meta["event_info"]["end"]
                following = {**meta, "joints": info["joints"]} if kind == "episode" else None
                return
        if done := finished():
            yield done
        info["result"], following = {"success": False}, None  # cut short

    try:
        for kind, meta, _ in records:  # up to the first episode; a command may come before it
            if kind == "episode":
                following = {**meta, "joints": None}
                break
        while following is not None:
            info = {"source": str(raw.resolve()), "episode": following["episode"], "task": following["task"],
                    "joints": following["joints"], "start": following["event_info"]["start"],
                    "segments": {s["id"]: s for s in ends.get(following["episode"], {}).get("segments", ())}}
            yield frames(info), info
    finally:
        if mapper is not None:
            mapper.reset()


def features(images):
    vector = {"dtype": "float32", "shape": (4,), "names": list(JOINTS.values())}
    return {**{f"observation.images.{name}": {"dtype": "video", "shape": (*images[key].shape, 3),
                                              "names": ["height", "width", "channels"]} for name, key in IMAGES.items()},
            "observation.state": dict(vector), "action": dict(vector)}


SKIP = ("joints", "controls", "parts", "segments")  # info entries left out of sim_episodes.jsonl


def convert(recordings, root, repo_id, *, keep_all=False, robot_repo=None, fastdem=None, episodes=None,
            noise=None, noise_seed=0, expert_segments=False, min_frames=10):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root, dataset, kept, total = Path(root), None, [], 0
    if root.exists():
        raise FileExistsError(f"{root} exists already, not overwriting")
    try:
        for raw in recordings:
            for frames, info in read_episodes(raw, robot_repo, fastdem, noise=noise, noise_seed=noise_seed):
                count, started, first, trigger = 0, time.monotonic(), None, None

                def end_segment():
                    """--expert-segments: keep the takeover just ended if it is long enough."""
                    nonlocal count, total
                    if count >= min_frames:
                        dataset.save_episode()
                        kept.append({"episode_index": len(kept), "frames": count, "first_frame": first,
                                     "trigger": trigger, **{k: v for k, v in info.items() if k not in SKIP}})
                        total += count
                    elif count:
                        dataset.clear_episode_buffer()
                    count = 0

                before, segments, number, skipped = len(kept), info["segments"], None, 0
                for index, (stamp, images, state, action) in enumerate(frames):
                    if expert_segments:
                        control, cause = info["controls"][-1] or (None, None)
                        if control != "expert":
                            end_segment()
                            continue
                        if count == 0:
                            first, trigger = index, cause
                    elif segments:  # keep the good parts; a part left out, or a jump in the sand, splits the episode
                        part = info["parts"][-1]
                        segment = segments.get(part)
                        if segment is None or not segment["keep"]:
                            end_segment()
                            number, skipped = None, skipped + 1
                            continue
                        if part != number and not segment["join"]:
                            end_segment()
                        number = part
                        if count == 0:
                            first, trigger = index, f"{segment['stage']} {part}"
                    if dataset is None:
                        fps = json.loads((Path(raw) / "manifest.json").read_text())["setup"]["ir_hz"]
                        # LeRobot's own video defaults (AV1, CRF 30, key frame every 2nd image: quick random access).
                        # Its live encoder skips images when it falls behind unless told to wait.
                        dataset = LeRobotDataset.create(repo_id, fps, features(images), root=root,
                                                        robot_type="kaivuri_sim", streaming_encoding=True,
                                                        encoder_drop_on_full=False)
                    if count and abs(stamp - last - 1e9 / fps) > 2:
                        raise ValueError(f"{raw}: {(stamp - last) / 1e6:.1f} ms between images at {stamp}")
                    last = stamp
                    dataset.add_frame({"task": info["task"], "observation.state": state, "action": action,
                                       **{f"observation.images.{name}": np.repeat(images[key][..., None], 3, axis=2)
                                          for name, key in IMAGES.items()}})
                    count += 1
                if expert_segments:
                    end_segment()
                    print(f"{Path(raw).name} episode {info['episode']}: "
                          f"{sum(1 for c in info['controls'] if c and c[0] == 'expert')} expert frames, "
                          f"{len(kept) - before} takeovers kept ({len(kept)} in all)", flush=True)
                    if episodes and len(kept) >= episodes:
                        return kept, total
                    continue
                if segments:
                    end_segment()
                    print(f"{Path(raw).name} episode {info['episode']}: {len(kept) - before} parts kept, {skipped} frames "
                          f"left out, {info['result'].get('redigs')} dug again ({info['result'].get('vanished')} vanished "
                          f"loads), {info['result'].get('container_ml')} ml", flush=True)
                    if episodes and len(kept) >= episodes:
                        return kept, total
                    continue
                success = bool(info["result"].get("success"))
                if not count:
                    continue
                if success or keep_all:
                    dataset.save_episode()
                    kept.append({"episode_index": len(kept), "frames": count,
                                 **{k: v for k, v in info.items() if k not in SKIP}})
                    total += count
                else:
                    dataset.clear_episode_buffer()
                print(f"{Path(raw).name} episode {info['episode']}: {count} frames, "
                      f"{'kept' if success or keep_all else 'left out'}, {info['result'].get('container_ml')} ml, "
                      f"{count / fps / (time.monotonic() - started):.1f}x real time", flush=True)
                if episodes and len(kept) >= episodes:
                    return kept, total
    finally:
        if dataset is not None:
            dataset.finalize()
            with open(root / "meta/sim_episodes.jsonl", "w") as file:
                file.writelines(json.dumps(line) + "\n" for line in kept)
    if not kept:
        raise ValueError("No expert segment in these recordings" if expert_segments
                         else "No successful episode in these recordings")
    return kept, total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw", type=Path, nargs="+", help="Directories given to --raw-log")
    parser.add_argument("--root", type=Path, required=True, help="New dataset directory")
    parser.add_argument("--repo-id", required=True, help="Dataset name, e.g. local/sand_v1; nothing is uploaded")
    parser.add_argument("--all", action="store_true", help="Also keep unsuccessful episodes")
    parser.add_argument("--episodes", type=int, help="Stop after this many")
    parser.add_argument("--noise", type=Path, nargs="?", const=DEFAULT, metavar="FILE",
                        help="Add the real machine's sensor noise, set by config/noise.json or the settings FILE changes")
    parser.add_argument("--noise-seed", type=int, default=0, help="Another seed draws other noise (default: 0)")
    parser.add_argument("--robot-repo", type=Path, help="kaivuriprokkis checkout; default: the one recorded with")
    parser.add_argument("--fastdem", type=Path, help="FastDEM executable")
    parser.add_argument("--expert-segments", action="store_true",
                        help="Keep only the expert's takeovers of a --takeover test, one episode each")
    parser.add_argument("--min-frames", type=int, default=10, help="Shortest takeover kept (--expert-segments)")
    args = parser.parse_args()
    args.raw = [path for path in args.raw if path.is_dir()]  # env_* also matches the rooms' log files
    started = time.monotonic()
    kept, total = convert(args.raw, args.root, args.repo_id, keep_all=args.all, robot_repo=args.robot_repo,
                          fastdem=args.fastdem, episodes=args.episodes,
                          noise=load_config(args.noise) if args.noise else None, noise_seed=args.noise_seed,
                          expert_segments=args.expert_segments, min_frames=args.min_frames)
    print(f"{len(kept)} episodes, {total} frames in {time.monotonic() - started:.0f} s: {args.root}")


if __name__ == "__main__":
    sys.exit(main())
