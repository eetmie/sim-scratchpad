# /// script
# requires-python = "==3.12.*"
# dependencies = ["lerobot[dataset]==0.7.1", "torch", "torchvision", "torchcodec", "av>=15,<16", "zstandard==0.25.0",
#                 "rosbags==0.11.11", "mcap==1.7.0", "scipy", "threadpoolctl", "pyyaml", "opencv-python-headless"]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# torchcodec = { index = "pytorch-cpu" }
# ///
"""Convert episode bags, simulated (launch_3dgs.py --bags) or real (robot_to_bag.py), to one LeRobot v3 dataset.

    uv run --script bag_to_lerobot.py logs/datasets/NAME/bags/env_* --root logs/datasets/NAME/lerobot --repo-id local/NAME

uv gives it an environment of its own (CPU torch); the Isaac environment is not used or changed, and no ROS is needed.
The features and units are the real robot's (robot_dataset.py):

    observation.images.cam1, .cam2          infrared images of the arm and the cabin camera, grey repeated to three
                                            channels
    observation.images.heightmap_front,     the two height map images, for the sim rebuilt from the recorded depth at
    observation.images.heightmap_surround   5 Hz; each frame has the latest map at or before it
    observation.state                       slew, lift, tilt, scoop joint angles as the controller has them [deg]
    action                                  the valve demands applied from this frame on, in the controller's signs

Only successful episodes are kept (--all keeps every one). Frames before an episode's first own map are left out, so
no frame shows the previous episode's sand. ``sim_episodes.jsonl`` in the dataset's meta directory says where each
episode came from, with its sand draw and result.

--expert-segments keeps only the frames the expert drove in a --takeover test (dig_test.py), each takeover as an
episode of its own (at least --min-frames long), whatever the scene's result: HG-DAgger data, never the policy's
own frames. ``sim_episodes.jsonl`` then also has the segment's first frame and its trigger.

The recordings are free of sensor noise. --noise adds the real machine's joint, camera mount, depth and infrared errors
(config/noise.json, or --noise FILE), drawn per episode and noted in ``sim_episodes.jsonl``. The episodes and their
order stay the same, so clean and noisy datasets from the same recordings pair up.

--no-images leaves the pictures out, 20 times as fast: enough for training, which takes them from
training/noisy_frames.py.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bag_log import episode_results, read_manifest, read_records  # noqa: E402
from offline_maps import OfflineMapper  # noqa: E402
from robot_dataset import IMAGES, JOINTS, ROBOT_TYPE, native_degrees  # noqa: E402
from ros2.map_contract import height_image  # noqa: E402
from sensor_noise import DEFAULT, EpisodeNoise, load_config  # noqa: E402

FPS = 30  # of a recording that does not say


def read_episodes(recording, robot_repo=None, fastdem=None, *, noise=None, noise_seed=0, pictures=True):
    """Yield (frames, info) per episode; ``frames`` is a generator to exhaust before asking for the next episode.

    Each frame is (stamp_ns, images, state, action). ``info["result"]`` is there once the frames are exhausted.
    ``noise`` is a sensor_noise configuration; each episode's draw is then in ``info["noise"]``. Without ``pictures``
    the same frames come with no images.
    """
    recording, manifest = Path(recording), read_manifest(recording)
    offline, mapless = manifest.get("maps") == "offline", manifest.get("maps") == "none"
    if noise is not None and not offline:
        raise ValueError(f"{recording} holds finished height maps, not depth: noise cannot be added to it")
    mapper = OfflineMapper(manifest, robot_repo, fastdem) if offline and pictures else None
    limit = manifest.get("profile", {}).get("height_color_limit_m", 0.12)
    ends = episode_results(recording)  # an episode's result comes after its frames, so look ahead
    records = read_records(recording, decode=pictures)
    following = None  # the "episode" record that ended the previous episode

    def frames(info):
        nonlocal following
        frame = action = maps = joints = errors = control = part = None
        info["parts"] = []  # each yielded frame's segment number (DigExpert._mark), or None
        info["controls"] = []  # who drove each yielded frame ("expert", "policy", or None in older recordings)
        if noise is not None:
            errors = EpisodeNoise(noise, noise_seed, recording, info["episode"], manifest)
            info["noise"] = errors.draw

        def finished():
            # Without a command there is no action: only the last frame of a recording that was cut short.
            if frame is not None and (maps is not None or mapless) and action is not None:
                info["controls"].append(control)
                info["parts"].append(part)
                return (frame[0], {**frame[1], **(maps or {})}, frame[2], action)
            return None

        for kind, meta, arrays in records:
            if kind == "command":
                action = np.array(meta["valves"], dtype=np.float32)
                control, part = (meta.get("control"), meta.get("trigger")), meta.get("segment")
            elif kind == "layout":
                joints = [meta["joints"].index(name) for name in JOINTS]
                info["joints"] = joints
            elif kind == "exposure":
                if done := finished():
                    yield done
                joints = joints or info["joints"]
                images = {name: arrays[name] for name in ("ir_cabin", "ir_arm")} if pictures else {}
                angles = arrays["joints"][joints]
                if errors is not None:
                    images = {name: errors.infrared_image(image) for name, image in images.items()}
                    angles = angles + errors.joint_error(meta["stamp_ns"])
                frame = (meta["stamp_ns"], images, native_degrees(angles))
                action = control = None
            elif not pictures and kind in ("maps", "depth"):
                maps = {}
            elif kind == "maps" or (kind == "depth" and mapper is not None):
                if meta["stamp_ns"] > frame[0]:
                    raise ValueError(f"{recording}: a map at {meta['stamp_ns']} is newer than its image at {frame[0]}")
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
            info = {"source": str(recording.resolve()), "episode": following["episode"], "task": following["task"],
                    "joints": following["joints"], "start": following["event_info"]["start"],
                    "segments": {s["id"]: s for s in ends.get(following["episode"], {}).get("segments", ())}}
            yield frames(info), info
    finally:
        if mapper is not None:
            mapper.reset()


def features(images):
    vector = {"dtype": "float32", "shape": (4,), "names": list(JOINTS.values())}
    return {**{f"observation.images.{name}": {"dtype": "video", "shape": (*images[key].shape, 3),
                                              "names": ["height", "width", "channels"]}
               for name, key in IMAGES.items() if key in images},
            "observation.state": dict(vector), "action": dict(vector)}


SKIP = ("joints", "controls", "parts", "segments")  # info entries left out of sim_episodes.jsonl


def convert(recordings, root, repo_id, *, keep_all=False, robot_repo=None, fastdem=None, episodes=None,
            noise=None, noise_seed=0, expert_segments=False, min_frames=10, pictures=True):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root, dataset, kept, total = Path(root), None, [], 0
    if root.exists():
        raise FileExistsError(f"{root} exists already, not overwriting")
    try:
        for recording in recordings:
            manifest, recording = read_manifest(recording), Path(recording)
            fps = manifest.get("setup", {}).get("ir_hz", FPS)
            # The sim's clock is exact. The robot's cameras run free: no image may be missing, as its exporter demands.
            slack = 2 if manifest.get("clock_mode") == "fixed" else 0.5e9 / fps
            for frames, info in read_episodes(recording, robot_repo, fastdem, noise=noise, noise_seed=noise_seed,
                                              pictures=pictures):
                count, started, first, trigger, last = 0, time.monotonic(), None, None, None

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
                        # LeRobot's own video defaults (AV1, CRF 30, key frame every 2nd image: quick random access).
                        # Its live encoder skips images when it falls behind unless told to wait.
                        dataset = LeRobotDataset.create(repo_id, fps, features(images), root=root,
                                                        robot_type=ROBOT_TYPE, use_videos=pictures,
                                                        streaming_encoding=pictures, encoder_drop_on_full=False)
                    elif dataset.fps != fps:
                        raise ValueError(f"{recording} has {fps} images a second, the dataset {dataset.fps}")
                    if count and abs(stamp - last - 1e9 / fps) > slack:
                        raise ValueError(f"{recording}: {(stamp - last) / 1e6:.1f} ms between images at {stamp}")
                    last = stamp
                    dataset.add_frame({"task": info["task"], "observation.state": state, "action": action,
                                       **{f"observation.images.{name}": np.repeat(images[key][..., None], 3, axis=2)
                                          for name, key in IMAGES.items() if key in images}})
                    count += 1
                if expert_segments:
                    end_segment()
                    print(f"{recording.name} episode {info['episode']}: "
                          f"{sum(1 for c in info['controls'] if c and c[0] == 'expert')} expert frames, "
                          f"{len(kept) - before} takeovers kept ({len(kept)} in all)", flush=True)
                    if episodes and len(kept) >= episodes:
                        return kept, total
                    continue
                if segments:
                    end_segment()
                    print(f"{recording.name} episode {info['episode']}: {len(kept) - before} parts kept, {skipped} frames "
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
                print(f"{recording.name} episode {info['episode']}: {count} frames, "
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
    parser.add_argument("recordings", type=Path, nargs="+", help="Directories of episode bags, or single bags")
    parser.add_argument("--root", type=Path, required=True, help="New dataset directory")
    parser.add_argument("--repo-id", required=True, help="Dataset name, e.g. local/sand_v1; nothing is uploaded")
    parser.add_argument("--all", action="store_true", help="Also keep unsuccessful episodes")
    parser.add_argument("--episodes", type=int, help="Stop after this many")
    parser.add_argument("--noise", type=Path, nargs="?", const=DEFAULT, metavar="FILE",
                        help="Add the real machine's sensor noise, set by config/noise.json or the settings FILE changes")
    parser.add_argument("--noise-seed", type=int, default=0, help="Another seed draws other noise (default: 0)")
    parser.add_argument("--no-images", action="store_true", help="Only joint angles and commands, for training")
    parser.add_argument("--robot-repo", type=Path, help="kaivuriprokkis checkout; default: the one recorded with")
    parser.add_argument("--fastdem", type=Path, help="FastDEM executable")
    parser.add_argument("--expert-segments", action="store_true",
                        help="Keep only the expert's takeovers of a --takeover test, one episode each")
    parser.add_argument("--min-frames", type=int, default=10, help="Shortest takeover kept (--expert-segments)")
    args = parser.parse_args()
    args.recordings = [path for path in args.recordings if path.is_dir()]  # env_* also matches the rooms' log files
    started = time.monotonic()
    kept, total = convert(args.recordings, args.root, args.repo_id, keep_all=args.all, robot_repo=args.robot_repo,
                          fastdem=args.fastdem, episodes=args.episodes,
                          noise=load_config(args.noise) if args.noise else None, noise_seed=args.noise_seed,
                          expert_segments=args.expert_segments, min_frames=args.min_frames, pictures=not args.no_images)
    print(f"{len(kept)} episodes, {total} frames in {time.monotonic() - started:.0f} s: {args.root}")


if __name__ == "__main__":
    sys.exit(main())
