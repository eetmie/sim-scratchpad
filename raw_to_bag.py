"""Convert a ``launch_3dgs.py --raw-log`` recording to a ROS 2 MCAP bag, without running any ROS nodes.

bash ros2/raw_to_bag.sh RAW_DIR BAG_DIR

Messages come from the live ``ViewerRosBridge``: only its node is replaced, by one that serializes into the bag.
Receipt times are simulation time, as ``ros2 bag record --use-sim-time`` would stamp them.

Infrared images stay compressed: the recording's AV1 packets are copied, not encoded again, to
/excavator/cameras/CAMERA/video as foxglove_msgs/CompressedVideo, one message per image. Foxglove plays them;
``bag_images`` below reads them in Python. RViz and older converters need ``--plain-images``: the usual image_raw
topics, about 100 times larger. Everything is in zstd-compressed MCAP chunks.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from offline_maps import OfflineMapper
from raw_log import FORMATS, read_records
from ros2.viewer_bridge import ViewerRosBridge

VIDEO_TYPE = "foxglove_msgs/msg/CompressedVideo"
VIDEO_DEFINITION = """# A single frame of a compressed video bitstream
builtin_interfaces/Time timestamp
string frame_id
uint8[] data
string format
"""


class BagNode:
    """The few rclpy.Node calls the bridge makes, writing to a bag at the bridge's current clock."""

    def __init__(self, writer):
        from rosbags.typesys import Stores, get_types_from_msg, get_typestore

        self.writer, self.now, self.counts = writer, 1_000_000_000, {}
        self.types = get_typestore(Stores.ROS2_JAZZY)  # the bundled rclpy that serializes the messages
        self.types.register(get_types_from_msg(VIDEO_DEFINITION, VIDEO_TYPE))

    def create_publisher(self, message, topic, qos):
        from rclpy.qos import QoSProfile

        qos = qos if isinstance(qos, QoSProfile) else QoSProfile(depth=qos)
        return BagPublisher(self, topic, f"{message.__module__.split('.')[0]}/msg/{message.__name__}", qos)

    def count_publishers(self, _topic):
        return 1


class BagPublisher:
    """Adds its topic to the bag with the first message, so topics a recording does not use are not listed."""

    def __init__(self, node, topic, kind, qos):
        self.node, self.topic, self.kind, self.qos, self.connection = node, topic, kind, qos, None

    def publish(self, message):
        from rclpy.serialization import serialize_message

        data = serialize_message(message)
        # rclpy can leave unused buffer bytes after the message (JointState without velocities); strict readers refuse it.
        definition = self.node.types.get_msgdef(self.kind)
        _, size = definition.deserialize_cdr_le(data[4:], 0, definition.cls, self.node.types)
        self.write(data[:4 + size])

    def write(self, data):
        if self.connection is None:
            self.connection = self.node.writer.add_connection(self.topic, self.kind, typestore=self.node.types,
                                                              offered_qos_profiles=[bag_qos(self.qos)])
        self.node.writer.write(self.connection, self.node.now, data)
        self.node.counts[self.topic] = self.node.counts.get(self.topic, 0) + 1

    def get_subscription_count(self):
        return 1  # the bag takes every topic it was opened with


def bag_qos(qos):
    from rosbags.interfaces import Qos, QosDurability, QosHistory, QosLiveliness, QosReliability, QosTime

    forever = QosTime(9223372036, 854775807)
    latched = qos.durability.name == "TRANSIENT_LOCAL"
    return Qos(QosHistory.KEEP_LAST, qos.depth, QosReliability.RELIABLE,
               QosDurability.TRANSIENT_LOCAL if latched else QosDurability.VOLATILE,
               forever, forever, QosLiveliness.AUTOMATIC, forever, False)


class BagBridge(ViewerRosBridge):
    def __init__(self, writer, profile, **options):
        self.writer, self.videos = writer, {}
        super().__init__(profile, cloud_hz=0, **options)

    def connect(self, _ros_args):
        from tf2_msgs.msg import TFMessage

        self.node = BagNode(self.writer)
        self.tf_publisher = self.node.create_publisher(TFMessage, "/tf", 100)
        self.tf = self
        self.tf_type = TFMessage

    def sendTransform(self, transforms):
        self.tf_publisher.publish(self.tf_type(transforms=transforms))

    def clock(self, stamp_ns):
        self.node.now = stamp_ns
        super().clock(stamp_ns)

    def image(self, key, pixels, encoding, stamp_ns, frame):
        if not isinstance(pixels, bytes):
            return super().image(key, pixels, encoding, stamp_ns, frame)
        from rclpy.qos import QoSProfile

        if key not in self.videos:
            topic = f"/excavator/cameras/{key.removeprefix('ir_')}/video"
            self.videos[key] = BagPublisher(self.node, topic, VIDEO_TYPE, QoSProfile(depth=1))
        types, stamp = self.node.types, divmod(int(stamp_ns), 1_000_000_000)
        message = types.types[VIDEO_TYPE](timestamp=types.types["builtin_interfaces/msg/Time"](*stamp), frame_id=frame,
                                          data=np.frombuffer(pixels, np.uint8), format="av1")
        self.videos[key].write(types.serialize_cdr(message, VIDEO_TYPE))

    def confirm(self):
        pass  # the bag takes every message at once

    def close(self):
        if self.episode is not None:
            self.event("end", self.episode, self.last_stamp_ns)


def bag_images(bag, topic):
    """Yield (stamp_ns, grey image) from a CompressedVideo topic; needs only rosbags and PyAV, no ROS.

    Images depend on earlier ones, so read from the start. Key frames come every few seconds.
    """
    import av
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore

    types = get_typestore(Stores.ROS2_JAZZY)
    types.register(get_types_from_msg(VIDEO_DEFINITION, VIDEO_TYPE))
    decoder = av.CodecContext.create("libdav1d", "r")
    decoder.thread_count = 1  # no frame delay: each packet returns its image
    with Reader(bag) as reader:
        for connection, _, data in reader.messages([c for c in reader.connections if c.topic == topic]):
            message = types.deserialize_cdr(data, connection.msgtype)
            image, = decoder.decode(av.Packet(message.data.tobytes()))
            yield message.timestamp.sec * 10**9 + message.timestamp.nanosec, image.to_ndarray(format="gray")


def convert(raw, bag, *, depth=False, plain_images=False, robot_repo=None, fastdem=None):
    from rosbags.rosbag2 import CompressionFormat, CompressionMode, StoragePlugin, Writer

    raw = Path(raw)
    manifest = json.loads((raw / "manifest.json").read_text())
    if manifest["format"] not in FORMATS:
        raise ValueError(f"Recording format {manifest['format']} is not supported (expected one of {FORMATS})")
    offline = manifest["maps"] == "offline"
    mapper = OfflineMapper(manifest, robot_repo, fastdem) if offline else None
    layout, info, closed, last = None, {}, False, None
    writer = Writer(Path(bag), version=9, storage_plugin=StoragePlugin.MCAP)
    writer.set_compression(CompressionMode.STORAGE, CompressionFormat.ZSTD)
    with writer:
        bridge = BagBridge(writer, manifest["profile"], clock_mode=manifest["clock_mode"], cameras=True,
                           depth=depth and offline)
        try:
            for kind, meta, arrays in read_records(raw / "frames.raw", decode=plain_images):
                if kind == "command":
                    bridge.publish_command(meta["valves"])
                elif kind == "episode":
                    episode, bridge.task, bridge.event_info = meta["episode"], meta["task"], meta["event_info"]
                elif kind == "layout":
                    layout = meta
                elif kind == "exposure":
                    last = meta["stamp_ns"]
                    bridge.publish_exposure(
                        {"capture_host_unix_ns": meta["host_unix_ns"],
                         "capture_host_monotonic_ns": meta["host_monotonic_ns"]},
                        {"transforms": [(*names, matrix) for names, matrix in
                                        zip(layout["transforms"], arrays["transforms"], strict=True)],
                         "joints": dict(zip(layout["joints"], arrays["joints"].tolist(), strict=True)),
                         "images": {name: (arrays[f"ir_{name}"], intr) for name, intr in layout["intrinsics"].items()}},
                        stamp_ns=last, episode=episode, source_ns=meta["source_ns"])
                elif kind == "depth" and offline:
                    bridge.publish_maps(mapper.update(meta, arrays), meta["stamp_ns"])
                elif kind == "maps" and not offline:
                    bridge.publish_maps({"front_mm": arrays["front_mm"], "surround_mm": arrays["surround_mm"],
                                         "surround_age_frames": arrays["age"]}, meta["stamp_ns"])
                elif kind == "close":
                    bridge.event_info, closed = meta["event_info"], True
            bridge.close()
        finally:
            if mapper is not None:
                mapper.reset()
        info.update(bridge.node.counts)
    if not closed:
        print("WARNING: the recording was not closed; its last episode is marked unsuccessful")
    return info, (last or 1_000_000_000) * 1e-9 - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw", type=Path, help="Directory given to --raw-log")
    parser.add_argument("bag", type=Path, help="New bag directory")
    parser.add_argument("--depth", action="store_true", help="Also write the raw depth topics (offline maps only)")
    parser.add_argument("--plain-images", action="store_true", help="Unpack infrared video to image_raw topics for RViz")
    parser.add_argument("--robot-repo", type=Path, help="kaivuriprokkis checkout; default: the one recorded with")
    parser.add_argument("--fastdem", type=Path, help="FastDEM executable")
    args = parser.parse_args()
    started = time.monotonic()
    counts, duration = convert(args.raw, args.bag, depth=args.depth, plain_images=args.plain_images,
                               robot_repo=args.robot_repo, fastdem=args.fastdem)
    for topic, count in sorted(counts.items()):
        print(f"{count:8d}  {topic}")
    elapsed = time.monotonic() - started
    print(f"{duration:.1f} s of simulation converted in {elapsed:.1f} s ({duration / elapsed:.1f}x real time)")


if __name__ == "__main__":
    sys.exit(main())
