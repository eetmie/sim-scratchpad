"""Convert native recordings of the real robot to the bags the simulator writes, one per take. The recordings stay.

    uv run --no-sync python robot_to_bag.py /data/datasets/human-driving-demo001 --out logs/bags/demo001 [--depth-hz 5]
        [--maps DIR]   (height maps of takes without their own heightmaps.npz: heightmaps/ of a replayed map dataset)

Everything in a take gets a topic (ros2/LATEST.md lists them) or stays as it was in /excavator/native_sample, one JSON
row per control sample. Joint angles become URDF radians, valve demands get the signs of /excavator/command and depth
becomes millimetres, as the robot's bridge publishes them; the camera's own 0.1 mm is below its noise. Infrared video
from pack_ir.py is copied without decoding it; plain .y8 images are encoded. Stamps are the recorder's host monotonic
clock, not the time of day.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import bag_log
import raw_log
from ros2 import bag_io
from ros2.map_contract import FRONT_FRAME, SURROUND_FRAME, depth_millimetres, height_metres, turned_intrinsics
from ros2.sensors import (
    APPLIED_COMMAND_TOPIC,
    COMMAND_JOINTS,
    COMMAND_SIGN,
    EPISODE_TOPIC,
    NATIVE_SAMPLE_TOPIC,
    RECORDING_TOPIC,
    URDF_OFFSET,
    camera_frame,
    camera_topic,
    ir_frame,
)

CAMERAS = {"cam1": "arm", "cam2": "cabin"}


def infrared(take, camera, height, width):
    """One AV1 image after the other."""
    packed = take / f"{camera}.ir.av1.mkv"
    if packed.is_file():
        yield from raw_log.read_packets(packed)
        return
    encoder = bag_io.VideoEncoder(height, width)
    for image in np.memmap(take / f"{camera}.y8", np.uint8, "r").reshape(-1, height, width):
        yield encoder.encode(image)
    encoder.close()


def depth(take, camera, height, width):
    """One Z16 image after the other, in the camera's own unit."""
    import zstandard

    with open(take / f"{camera}.depth.zst", "rb") as file:
        stream = zstandard.ZstdDecompressor().stream_reader(file, read_across_frames=True)
        while data := stream.read(2 * height * width):
            yield np.frombuffer(data, "<u2").reshape(height, width)


def height_maps(take, number, folder, pair_times):
    """[(time it was available, time of its depth, front, surround)], and where they are from."""
    if (take / "heightmaps.npz").is_file():
        maps = np.load(take / "heightmaps.npz")
        taken = maps["depth_host_ns"].reshape(len(maps["publish_host_ns"]), -1).max(1)
        published = maps["publish_host_ns"].tolist()
        return list(zip(published, taken.tolist(), maps["front_mm"], maps["surround_mm"])), "live"
    if folder is None:
        return [], "none"
    files = [np.load(path) for path in sorted((folder / f"episode-{number:03d}").glob("frame-*.npz"))]
    taken, front, surround = (np.concatenate([file[key] for file in files])
                              for key in ("map_depth_host_ns", "front_mm", "surround_mm"))
    if len(taken) != len(pair_times):
        raise ValueError(f"{folder} has {len(taken)} maps for the {len(pair_times)} images of {take.name}")
    new = np.flatnonzero(np.r_[True, (np.diff(taken, axis=0) != 0).any(1)])  # one per image; most repeat
    return [(pair_times[i], min(int(taken[i].max()), pair_times[i]), front[i], surround[i]) for i in new], "replayed"


def convert(take, number, out, maps=None, depth_hz=None):
    """Write one take, OUT/episode_NNNNNN. Returns a line about it."""
    session, summary = (json.loads(path.read_text()) for path in (take.parent / "session.json", take / "episode.json"))
    rows = [json.loads(line) for line in open(take / "samples.jsonl")]
    pairs = [row for row in rows if "frame_index" in row]
    if len(pairs) != summary["frames"]:
        raise ValueError(f"{take} has {len(pairs)} images, its episode.json says {summary['frames']}")
    calibration = {camera: json.loads((take.parent / f"{camera}.depth.json").read_text())
                   for camera in session.get("depth", ())}
    pair_times = [max(row[camera]["host_monotonic_ns"] for camera in CAMERAS) for row in pairs]
    maps, origin = height_maps(take, number, maps, pair_times)
    sizes = {camera: (pairs[0][camera]["height"], pairs[0][camera]["width"]) for camera in CAMERAS}
    images = {camera: infrared(take, camera, *size) for camera, size in sizes.items()}
    depths = {camera: depth(take, camera, *sizes[camera]) for camera in calibration}
    every, due = 0 if depth_hz is None else 1e9 / depth_hz, 0

    bag, began = bag_io.BagWriter(out / f"episode_{number:06d}"), rows[0]["sample_ns"]

    def event(kind, info, now):
        bag.write_json(EPISODE_TOPIC, {"event": kind, "episode": number, "time_s": now * 1e-9, "task": session["task"],
                                       **info}, now, latched=True)

    bag.write_json(RECORDING_TOPIC, {
        "format": bag_log.FORMAT, "source": "robot", "clock_mode": "host_monotonic", "maps": origin,
        "ir": {"codec": "av1"}, "setup": {"ir_hz": session["fps"], "take": take.name, "summary": summary,
                                          "session": session, "depth_calibration": calibration}}, began, latched=True)
    event("start", {}, began)
    for camera, sensor in calibration.items():
        name, turn, lens = CAMERAS[camera], sensor["rotation_deg"], sensor["depth_intrinsics"]
        # The disparity shift moves the depth image that many columns to the left on the sensor; the SDK leaves it out.
        lens = {**lens, "ppx": lens["ppx"] - sensor.get("disparity_shift", 0)}
        for leaf, intrinsics, frame in (("camera_info", sensor["ir_intrinsics"], ir_frame(name)),
                                        ("depth/camera_info", lens, camera_frame(name))):
            info = bag_io.camera_info_message(turned_intrinsics(intrinsics, turn), began, frame)
            bag.write(camera_topic(name, leaf), "sensor_msgs/msg/CameraInfo", info, began, latched=True)
    measured = 0
    for row in rows:
        now, status = row["sample_ns"], row["status"]
        while maps and maps[0][0] <= now:
            available, taken, front, surround = maps.pop(0)
            for topic, mm, frame in ((bag_log.FRONT_TOPIC, front, FRONT_FRAME),
                                     (bag_log.SURROUND_TOPIC, surround, SURROUND_FRAME)):
                bag.write(topic, "sensor_msgs/msg/Image",
                          bag_io.image_message(height_metres(mm), "32FC1", taken, frame), max(available, began))
        if "frame_index" in row:
            for camera, name in CAMERAS.items():
                bag.write(camera_topic(name, "video"), bag_io.VIDEO, bag_io.video_message(
                    next(images[camera]), row[camera]["host_monotonic_ns"], ir_frame(name)), now)
            pixels = {camera: next(source) for camera, source in depths.items()}
            if now >= due:
                due = max(due + every, now + every / 2)
                for camera, z16 in pixels.items():
                    name, mm = CAMERAS[camera], depth_millimetres(z16, calibration[camera])
                    bag.write(camera_topic(name, "depth/image_raw"), "sensor_msgs/msg/Image", bag_io.image_message(
                        mm, "16UC1", row[f"{camera}_depth"]["host_monotonic_ns"], camera_frame(name)), now)
        if status["host_monotonic_ns"] > measured:
            measured = status["host_monotonic_ns"]
            angles = np.array(status["angles_rad"]) + URDF_OFFSET
            bag.write("/joint_states", "sensor_msgs/msg/JointState",
                      bag_io.joint_state_message(COMMAND_JOINTS, angles, measured), now)
        applied = [v * sign for v, sign in zip(status["applied_action"], COMMAND_SIGN)]
        bag.write(APPLIED_COMMAND_TOPIC, "std_msgs/msg/Float32MultiArray", bag_io.float_array_message(applied), now)
        bag.write_json(NATIVE_SAMPLE_TOPIC, row, now)
    for camera, source in (*images.items(), *depths.items()):
        if next(source, None) is not None:
            raise ValueError(f"{take}: {camera} has more images than samples.jsonl")
    event("end", {"success": summary["reason"] == "save", "reason": summary["reason"]}, now)
    bag.close()
    return f"{bag.writer.path}: {len(pairs)} images, {(now - began) * 1e-9:.0f} s, {origin} maps"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path, help="Directory with session.json and episode-*.ready")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the bags")
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--depth-hz", type=float, help="Keep only this many depth pairs a second (default: all)")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    takes = sorted(args.session.glob("episode-*.ready"))
    if not takes:
        parser.error(f"no episode-*.ready in {args.session}")
    args.out.mkdir(parents=True)
    with ProcessPoolExecutor(min(args.processes, len(takes))) as pool:
        jobs = [pool.submit(convert, take, number, args.out, args.maps, args.depth_hz)
                for number, take in enumerate(takes)]
        for job in jobs:
            print(job.result(), flush=True)


if __name__ == "__main__":
    sys.exit(main())
