"""Copy an episode bag into one that RViz and other plain ROS 2 tools can show: images instead of video, depth in
millimetres, and the height maps with their terrain points, rebuilt from the depth where the simulator left them out.

    uv run --no-sync python bag_to_rviz.py logs/bags/NAME/env_0/episode_000000 --out logs/bags/view

The rest is copied as it is. The copy is several times larger and only for looking at; Foxglove and every tool here
read the original. A simulated bag brings its own /tf. One of the real robot has only joint angles: its poses need
robot_state_publisher.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from bag_log import FRONT_TOPIC, SURROUND_TOPIC, read_manifest, read_records
from offline_maps import OfflineMapper
from ros2 import bag_io
from ros2.map_contract import (
    FRONT_FRAME,
    SURROUND_FRAME,
    depth_millimetres,
    grid_points,
    height_image,
    height_metres,
    maps_metadata,
)
from ros2.sensors import (
    DRIVER_TOPIC,
    EPISODE_TOPIC,
    MAP_INPUT_TOPIC,
    NATIVE_SAMPLE_TOPIC,
    RECORDING_TOPIC,
    camera_frame,
    camera_topic,
    ir_frame,
)

CAMERAS = ("cabin", "arm")
LEFT_OUT = {MAP_INPUT_TOPIC, NATIVE_SAMPLE_TOPIC, FRONT_TOPIC, SURROUND_TOPIC,
            *(camera_topic(name, leaf) for name in CAMERAS for leaf in ("video", "image_raw", "depth/z16"))}
LATCHED = {RECORDING_TOPIC, DRIVER_TOPIC, EPISODE_TOPIC,
           *(camera_topic(name, leaf) for name in CAMERAS for leaf in ("camera_info", "depth/camera_info"))}


def cloud_message(points, stamp_ns, frame):
    field = bag_io.TYPES["sensor_msgs/msg/PointField"]
    points = np.ascontiguousarray(points, "<f4")
    return bag_io.TYPES["sensor_msgs/msg/PointCloud2"](
        bag_io.header(stamp_ns, frame), 1, len(points),
        [field(name, 4 * i, field.FLOAT32, 1) for i, name in enumerate("xyz")],
        False, 12, 12 * len(points), points.reshape(-1).view(np.uint8), True)


def convert(bag, out, robot_repo=None, fastdem=None):
    manifest = read_manifest(bag)
    profile, given = manifest.get("profile"), manifest.get("setup", {}).get("depth_calibration", {})
    sensors = profile["sensors"] if profile else {"arm": given.get("cam1"), "cabin": given.get("cam2")}
    mapper = OfflineMapper(manifest, robot_repo, fastdem) if manifest.get("maps") == "offline" else None
    writer, described = bag_io.BagWriter(out), profile is None

    def image(topic, pixels, encoding, stamp, frame):
        writer.write(topic, "sensor_msgs/msg/Image", bag_io.image_message(pixels, encoding, stamp, frame), stamp)

    limit = profile["height_color_limit_m"] if profile else 0.12

    def maps(arrays, stamp):
        for topic, preview, key, frame in ((FRONT_TOPIC, "/excavator/heightmap/image", "front_mm", FRONT_FRAME),
                                           (SURROUND_TOPIC, "/fastdem/mapping/image", "surround_mm", SURROUND_FRAME)):
            image(topic, height_metres(arrays[key]), "32FC1", stamp, frame)
            image(preview, height_image(arrays[key], limit), "mono8", stamp, frame)
        if profile:
            area = profile["surround"]
            points = grid_points(height_metres(arrays["surround_mm"]), area["xy_m"], area["xy_m"], area["cell_m"])
            writer.write("/fastdem/mapping/cloud", "sensor_msgs/msg/PointCloud2",
                         cloud_message(points, stamp, SURROUND_FRAME), stamp)

    depth = {camera_topic(name, "depth/z16"): name for name in CAMERAS}
    try:
        for topic, kind, stamp, message in bag_io.read_messages(bag):
            if topic in depth:
                name = depth[topic]
                mm = depth_millimetres(bag_io.image_pixels(message), sensors[name])
                image(camera_topic(name, "depth/image_raw"), mm, "16UC1", stamp, camera_frame(name))
            elif topic not in LEFT_OUT:
                writer.write(topic, kind, message, stamp, latched=topic in LATCHED)
        for kind, meta, arrays in read_records(bag):
            stamp = meta.get("stamp_ns")
            if kind == "exposure":
                if not described:
                    described = True
                    writer.write_json("/excavator/maps/metadata",
                                      maps_metadata(profile, manifest["clock_mode"], depth=True), stamp, latched=True)
                for name in CAMERAS:
                    image(camera_topic(name, "image_raw"), arrays[f"ir_{name}"], "mono8", stamp, ir_frame(name))
            elif kind == "maps":
                maps(arrays, stamp)
            elif kind == "depth":
                maps(mapper.update(meta, arrays), stamp)
    finally:
        if mapper is not None:
            mapper.reset()
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag", type=Path, help="One episode's bag directory")
    parser.add_argument("--out", type=Path, required=True, help="New bag directory")
    parser.add_argument("--robot-repo", type=Path, help="kaivuriprokkis checkout (default: the recording's)")
    parser.add_argument("--fastdem-binary", type=Path)
    args = parser.parse_args()
    convert(args.bag, args.out, args.robot_repo, args.fastdem_binary)


if __name__ == "__main__":
    sys.exit(main())
