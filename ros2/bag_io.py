"""ROS 2 bags without a ROS installation: messages, video and files. Needs only rosbags, mcap and PyAV.

A process that has the data in its hands writes it straight to an MCAP file with the standard message types and the
topic names of the live system. Nothing goes through DDS, so nothing is dropped and no node has to keep up.

Infrared video is AV1 in foxglove_msgs/CompressedVideo, one image per message. ``pred-struct=1`` makes the encoder
return each image at once: a killed run loses under a second, and no message holds parts of other images, which
Foxglove requires. Everything is in zstd-compressed MCAP chunks.
"""

import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
from rosbags.interfaces import Qos, QosDurability, QosHistory, QosLiveliness, QosReliability, QosTime
from rosbags.rosbag2 import CompressionFormat, CompressionMode, StoragePlugin, Writer
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

VIDEO = "foxglove_msgs/msg/CompressedVideo"
STORE = get_typestore(Stores.ROS2_JAZZY)
STORE.register(get_types_from_msg("""# A single frame of a compressed video bitstream
builtin_interfaces/Time timestamp
string frame_id
uint8[] data
string format
""", VIDEO))
TYPES = STORE.types
# The real robot's quality: about 1.4 grey levels of mean error there, below its sensor noise. One thread per camera.
AV1 = {"crf": "30", "preset": "10", "svtav1-params": "lp=1:pred-struct=1:keyint=60"}
VIDEO_HZ = 30
_FOREVER = QosTime(9223372036, 854775807)


def _qos(latched):
    return Qos(QosHistory.KEEP_LAST, 10, QosReliability.RELIABLE,
               QosDurability.TRANSIENT_LOCAL if latched else QosDurability.VOLATILE,
               _FOREVER, _FOREVER, QosLiveliness.AUTOMATIC, _FOREVER, False)


class BagWriter:
    """One new bag directory. ``latched`` topics are offered to late subscribers when the bag is played."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.writer = Writer(Path(path), version=9, storage_plugin=StoragePlugin.MCAP)  # refuses an existing one
        self.writer.set_compression(CompressionMode.STORAGE, CompressionFormat.ZSTD)
        self.writer.open()
        self.topics = {}

    def write(self, topic, kind, message, stamp_ns, *, latched=False):
        self.write_bytes(topic, kind, STORE.serialize_cdr(message, kind), stamp_ns, latched=latched)

    def write_bytes(self, topic, kind, data, stamp_ns, *, latched=False):
        if topic not in self.topics:
            self.topics[topic] = self.writer.add_connection(topic, kind, typestore=STORE,
                                                            offered_qos_profiles=[_qos(latched)])
        self.writer.write(self.topics[topic], int(stamp_ns), data)

    def write_json(self, topic, value, stamp_ns, *, latched=False):
        self.write(topic, "std_msgs/msg/String", TYPES["std_msgs/msg/String"](json.dumps(value)), stamp_ns,
                   latched=latched)

    def close(self):
        self.writer.close()


def is_bag(path):
    return any(Path(path).glob("*.mcap"))


def read_messages(path, topics=None):
    """(topic, message type, log time, message) of a bag in recording order, for ``topics`` or all of them.

    Read from the start and without the index, so a bag whose recorder was killed gives everything that reached the
    disk.
    """
    from mcap.exceptions import EndOfFile
    from mcap.records import Channel, Message, Schema
    from mcap.stream_reader import StreamReader

    for file in sorted(Path(path).glob("*.mcap")):
        schemas, channels = {}, {}
        with open(file, "rb") as stream:
            try:
                for record in StreamReader(stream).records:
                    if isinstance(record, Schema):
                        schemas[record.id] = record.name
                    elif isinstance(record, Channel):
                        channels[record.id] = record.topic, schemas[record.schema_id]
                    elif isinstance(record, Message):
                        topic, kind = channels[record.channel_id]
                        if topics is None or topic in topics:
                            yield topic, kind, record.log_time, STORE.deserialize_cdr(record.data, kind)
            except EndOfFile:
                print(f"WARNING: {file} was cut short; using everything before that")


# -------------------------------------------------------------------------------------------------- messages


def time_message(stamp_ns):
    return TYPES["builtin_interfaces/msg/Time"](*divmod(int(stamp_ns), 1_000_000_000))


def nanoseconds(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def header(stamp_ns, frame=""):
    return TYPES["std_msgs/msg/Header"](time_message(stamp_ns), frame)


def image_message(pixels, encoding, stamp_ns, frame):
    pixels = np.ascontiguousarray(pixels)
    return TYPES["sensor_msgs/msg/Image"](header(stamp_ns, frame), *pixels.shape, encoding, 0, pixels.strides[0],
                                          pixels.reshape(-1).view(np.uint8))


def image_pixels(message):
    dtype = {"mono8": "u1", "8UC1": "u1", "16UC1": "<u2", "32FC1": "<f4"}[message.encoding]
    return message.data.view(dtype).reshape(message.height, message.width)


def camera_info_message(intrinsics, stamp_ns, frame):
    fx, fy, cx, cy = (float(intrinsics[k]) for k in ("fx", "fy", "cx", "cy"))
    return TYPES["sensor_msgs/msg/CameraInfo"](
        header(stamp_ns, frame), int(intrinsics["height"]), int(intrinsics["width"]), "plumb_bob",
        np.array(intrinsics["coeffs"], float), np.array([fx, 0, cx, 0, fy, cy, 0, 0, 1]), np.eye(3).reshape(-1),
        np.array([fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0]), 0, 0,
        TYPES["sensor_msgs/msg/RegionOfInterest"](0, 0, 0, 0, False))


def joint_state_message(names, positions, stamp_ns):
    empty = np.array([], np.float64)
    return TYPES["sensor_msgs/msg/JointState"](header(stamp_ns), list(names), np.array(positions, np.float64),
                                               empty, empty)


def float_array_message(values, label="slew,lift,tilt,scoop"):
    size = len(values)
    dimension = TYPES["std_msgs/msg/MultiArrayDimension"](label, size, size)
    return TYPES["std_msgs/msg/Float32MultiArray"](TYPES["std_msgs/msg/MultiArrayLayout"]([dimension], 0),
                                                   np.array(values, np.float32))


def transforms_message(transforms, stamp_ns):
    """``transforms`` is a list of (parent, child, 4x4 matrix)."""
    from scipy.spatial.transform import Rotation

    g = "geometry_msgs/msg/"
    turns = Rotation.from_matrix([matrix[:3, :3] for *_, matrix in transforms]).as_quat() if transforms else ()
    return TYPES["tf2_msgs/msg/TFMessage"]([
        TYPES[g + "TransformStamped"](header(stamp_ns, parent), child, TYPES[g + "Transform"](
            TYPES[g + "Vector3"](*map(float, matrix[:3, 3])), TYPES[g + "Quaternion"](*map(float, turn))))
        for (parent, child, matrix), turn in zip(transforms, turns, strict=True)])


def transform_matrices(message):
    """[(parent, child)], and their 4x4 matrices."""
    from scipy.spatial.transform import Rotation

    pairs, matrices = [], np.tile(np.eye(4), (len(message.transforms), 1, 1))
    for matrix, item in zip(matrices, message.transforms):
        p, q = item.transform.translation, item.transform.rotation
        matrix[:3, :3] = Rotation.from_quat((q.x, q.y, q.z, q.w)).as_matrix()
        matrix[:3, 3] = p.x, p.y, p.z
        pairs.append([item.header.frame_id, item.child_frame_id])
    return pairs, matrices


# ----------------------------------------------------------------------------------------------------- video


class VideoEncoder:
    """Grey images to AV1. They are the luma plane itself: a colour conversion would squeeze 0-255 into 16-235."""

    def __init__(self, height, width):
        os.environ.setdefault("SVT_LOG", "1")  # errors only
        import av
        from av.video.reformatter import ColorRange

        self.picture = np.full((height * 3 // 2, width), 128, np.uint8)  # Y, then the neutral U and V
        codec = self.codec = av.CodecContext.create("libsvtav1", "w")
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        codec.time_base, codec.framerate = Fraction(1, VIDEO_HZ), VIDEO_HZ
        codec.color_range = ColorRange.JPEG
        codec.options = AV1
        self.count = 0

    def encode(self, pixels):
        """The bytes of this image."""
        import av

        self.picture[:len(pixels)] = pixels
        frame = av.VideoFrame.from_ndarray(self.picture, format="yuv420p")
        frame.pts, self.count = self.count, self.count + 1
        packets = self.codec.encode(frame)
        if len(packets) != 1 or packets[0].pts != frame.pts:
            raise RuntimeError("The video encoder kept an image back; each message must hold its own")
        return bytes(packets[0])

    def close(self):
        if self.count and self.codec.encode(None):
            raise RuntimeError("The video encoder still held images when it was closed")


def video_message(data, stamp_ns, frame):
    return TYPES[VIDEO](time_message(stamp_ns), frame, np.frombuffer(data, np.uint8), "av1")


class VideoDecoder:
    """The images of one video topic, in order: each depends on the ones before it."""

    def __init__(self):
        import av

        self.codec = av.CodecContext.create("libdav1d", "r")
        self.codec.thread_count = 1  # no frame delay: each packet returns its image

    def decode(self, data):
        import av

        image, = self.codec.decode(av.Packet(bytes(data)))
        return image.to_ndarray(format="gray")  # honours the luma range the stream states
