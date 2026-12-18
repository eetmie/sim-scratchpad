"""ROS-free recording for scripted collection: append each exposure to one file and convert it to a bag later.

``RawLog`` stands in for ``ros2.viewer_bridge.ViewerRosBridge`` in ``launch_3dgs.py --raw-log DIR``. It copies the
arrays the bridge would publish and does no message building, serialization or networking. With ``maps="offline"``
it stores the mapper's inputs (Z16 depth and poses) in place of its results, so FastDEM also runs at conversion.
``raw_to_bag.py`` turns the directory into a ROS 2 bag. No ROS, Kit or USD imports.

DIR/manifest.json describes the run. DIR/frames.raw is a sequence of records: a header (magic, JSON length, payload
length), a JSON object naming the arrays, then their bytes, zstd-compressed if the object says so. With ``ir="av1"``
the infrared images are in DIR/ir_CAMERA.mkv instead, one video frame per exposure in recording order, encoded as on
the real robot; ``read_records`` puts them back. A run that is killed loses an incomplete last record and the few
seconds of images its encoder still held.
"""

import collections
import contextlib
import copy
import json
import os
import struct
import threading
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<4sIQ")
MAGIC = b"RAW1"
FORMAT = 2
FORMATS = (1, 2)  # 1 had neither video nor zstd
# The real robot's settings: about 1.4 grey levels of mean error there, below its sensor noise. One thread per camera.
AV1 = {"crf": "30", "preset": "10", "svtav1-params": "lp=1"}
VIDEO_HZ = 30
ZSTD_LEVEL = 3


class VideoWriter:
    """Grey images as AV1. They are the luma plane itself: a colour conversion would squeeze 0-255 into 16-235."""

    def __init__(self, path, height, width):
        os.environ.setdefault("SVT_LOG", "1")  # errors only
        import av
        from av.video.reformatter import ColorRange

        self.picture = np.full((height * 3 // 2, width), 128, np.uint8)  # Y, then the neutral U and V
        self.container = av.open(str(path), "w", format="matroska")
        self.stream = self.container.add_stream("libsvtav1", rate=VIDEO_HZ, options=AV1)
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"
        self.stream.codec_context.color_range = ColorRange.JPEG
        self.count = 0

    def write(self, pixels):
        import av

        self.picture[:len(pixels)] = pixels
        frame = av.VideoFrame.from_ndarray(self.picture, format="yuv420p")
        frame.pts, self.count = self.count, self.count + 1
        self.container.mux(self.stream.encode(frame))

    def close(self):
        self.container.mux(self.stream.encode(None))
        self.container.close()


def _open_video(path):
    """The video, or an empty context if its recorder was killed before anything reached the disk."""
    import av

    try:
        return av.open(str(path))
    except av.error.InvalidDataError:
        return contextlib.nullcontext()


def read_packets(path):
    """The encoded images of a video; each packet decodes to exactly one image, in order."""
    with _open_video(path) as container:
        for packet in container.demux(video=0) if container else ():
            if packet.size:
                yield bytes(packet)


def read_video(path):
    """Grey images of a video from here or from the robot's pack_ir.py, whose luma does span 16-235."""
    with _open_video(path) as container:
        for frame in container.decode(video=0) if container else ():
            yield frame.to_ndarray(format="gray")  # honours the range the file states


class RecordWriter:
    """Append records to ``path``; with ``video``, arrays named ir_* go to a video of that name beside it."""

    def __init__(self, path, *, video=False):
        import zstandard

        self.path, self.video = Path(path), {} if video else None
        self.file = open(path, "xb", buffering=1 << 20)  # never overwrite a recording
        self.zstd = zstandard.ZstdCompressor(level=ZSTD_LEVEL)
        self.lock = threading.Lock()

    def write(self, kind, meta, arrays=()):
        arrays = {name: np.ascontiguousarray(value) for name, value in dict(arrays).items()}
        with self.lock:
            if self.video is not None and (names := [name for name in arrays if name.startswith("ir_")]):
                for name in names:
                    pixels = arrays.pop(name)
                    if name not in self.video:
                        self.video[name] = VideoWriter(self.path.with_name(f"{name}.mkv"), *pixels.shape)
                    self.video[name].write(pixels)
                meta = {**meta, "video": names}
            fields = [[name, value.dtype.str, list(value.shape)] for name, value in arrays.items()]
            payload = self.zstd.compress(b"".join(value.tobytes() for value in arrays.values())) if arrays else b""
            text = json.dumps({"kind": kind, **meta, "arrays": fields, "zstd": bool(arrays)}).encode()
            self.file.write(HEADER.pack(MAGIC, len(text), len(payload)))
            self.file.write(text)
            self.file.write(payload)

    def close(self):
        try:
            for video in (self.video or {}).values():
                video.close()
        finally:
            self.file.close()


def read_records(path, *, decode=True):
    """Yield (kind, meta, arrays) in recording order; stop with a warning at a truncated tail.

    ``decode=False`` leaves the images of a video as they are stored: the bytes of one AV1 packet each.
    """
    import zstandard

    videos = {}
    with open(path, "rb") as file:
        while header := file.read(HEADER.size):
            start = file.tell() - len(header)
            if len(header) == HEADER.size:
                magic, text_size, size = HEADER.unpack(header)
                if magic != MAGIC:
                    raise ValueError(f"{path}: no record at byte {start}; the file is damaged")
                text, payload = file.read(text_size), file.read(size)
            if len(header) < HEADER.size or len(text) < text_size or len(payload) < size:
                print(f"WARNING: {path} ends in an incomplete record at byte {start}; using everything before it")
                return
            meta, arrays, offset = json.loads(text), {}, 0
            if meta.pop("zstd", False):
                payload = zstandard.decompress(payload)
            for name, dtype, shape in meta.pop("arrays"):
                count = int(np.prod(shape, dtype=int))
                arrays[name] = np.frombuffer(payload, dtype, count, offset).reshape(shape)
                offset += arrays[name].nbytes
            for name in meta.pop("video", ()):
                if name not in videos:
                    videos[name] = (read_video if decode else read_packets)(Path(path).with_name(f"{name}.mkv"))
                if (pixels := next(videos[name], None)) is None:
                    print(f"WARNING: {name}.mkv beside {path} ends before its poses; using everything before that")
                    return
                arrays[name] = pixels
            yield meta.pop("kind"), meta, arrays


class RawLog:
    """The parts of ViewerRosBridge that scripted collection uses, writing records instead of messages."""

    def __init__(self, directory, profile, *, clock_mode, maps="offline", ir="raw", setup=None):
        if maps not in ("offline", "online"):
            raise ValueError("Maps are computed offline or online")
        if ir not in ("av1", "raw"):
            raise ValueError("Infrared images are stored as av1 or raw")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.writer = RecordWriter(directory / "frames.raw", video=ir == "av1")
        (directory / "manifest.json").write_text(json.dumps(
            {"format": FORMAT, "clock_mode": clock_mode, "maps": maps, "ir": {"codec": ir, **(AV1 if ir == "av1" else {})},
             "setup": setup or {}, "profile": profile},
            indent=2) + "\n")
        self.maps_offline = maps == "offline"
        self.task = "calibrated_scene_replay"
        self.event_info = {"start": {}, "end": {"success": False}}
        self.episode_requests = collections.deque()
        self.map_reset_requested = threading.Event()  # never set: there is no reset service
        self.episode = self.last_stamp_ns = self.layout = None
        self.segment = None  # the expert's number for the part of the cycle the next command belongs to

    def next_episode_request(self):
        return self.episode_requests.popleft() if self.episode_requests else None

    def spin(self):
        pass

    def publish_command(self, valves):
        self.writer.write("command", {"valves": [float(v) for v in valves],
                                      **({} if self.segment is None else {"segment": self.segment})})

    def publish_exposure(self, arrays, state, *, stamp_ns, episode, source_ns):
        if self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns:
            raise ValueError("Observation timestamps must increase")
        if episode != self.episode:
            # ``end`` closes the previous episode, ``start`` opens this one, as the bridge's two events do.
            self.writer.write("episode", {"episode": episode, "task": self.task,
                                          "event_info": copy.deepcopy(self.event_info)})
            if self.episode is not None:
                self.event_info["end"] = {"success": False}
            self.episode = episode
        self.last_stamp_ns = stamp_ns
        # Names and intrinsics repeat on every frame; write them only when they change.
        layout = {
            "transforms": [[parent, child] for parent, child, _ in state["transforms"]],
            "joints": list(state["joints"]),
            "intrinsics": {name: intr for name, (_, intr) in state["images"].items()},
        }
        if layout != self.layout:
            self.writer.write("layout", layout)
            self.layout = layout
        self.writer.write(
            "exposure",
            {"stamp_ns": int(stamp_ns), "source_ns": None if source_ns is None else int(source_ns),
             "host_unix_ns": int(arrays["capture_host_unix_ns"]),
             "host_monotonic_ns": int(arrays["capture_host_monotonic_ns"])},
            {"transforms": np.array([matrix for *_, matrix in state["transforms"]], dtype=np.float64),
             "joints": np.array(list(state["joints"].values()), dtype=np.float64),
             **{f"ir_{name}": pixels for name, (pixels, _) in state["images"].items()}},
        )

    def record_depth(self, frame, stamp_ns, episode):
        """What the robot mapper needs to rebuild this frame's maps; call after its exposure."""
        self.writer.write(
            "depth",
            {"stamp_ns": int(stamp_ns), "episode": episode,
             "state": {k: v for k, v in frame.state.items() if not isinstance(v, np.ndarray)}},
            {"base": frame.base,
             **{f"state/{k}": v for k, v in frame.state.items() if isinstance(v, np.ndarray)},
             **{f"pose/{name}": pose for name, pose in frame.poses.items()},
             **{f"z16/{name}": capture["z16"] for name, capture in frame.captures.items()}},
        )

    def publish_maps(self, arrays, stamp_ns):
        age = arrays.get("surround_age_updates", arrays["surround_age_frames"])
        self.writer.write("maps", {"stamp_ns": int(stamp_ns)},
                          {"front_mm": arrays["front_mm"], "surround_mm": arrays["surround_mm"], "age": age})

    def close(self):
        self.writer.write("close", {"event_info": self.event_info})
        self.writer.close()


class Tee:
    """Publish over ROS and record the same frames, to check converted bags against live ones (--ros --raw-log)."""

    def __init__(self, ros, raw):
        self.__dict__.update(ros=ros, raw=raw)

    def __getattr__(self, name):
        return getattr(self.ros, name)

    def __setattr__(self, name, value):
        setattr(self.ros, name, value)

    def publish_command(self, valves):
        self.raw.publish_command(valves)
        self.ros.publish_command(valves)

    def publish_exposure(self, arrays, state, **frame):
        self.raw.task, self.raw.event_info = self.ros.task, copy.deepcopy(self.ros.event_info)
        self.raw.publish_exposure(arrays, state, **frame)
        self.ros.publish_exposure(arrays, state, **frame)

    def publish_maps(self, arrays, stamp_ns):
        self.raw.publish_maps(arrays, stamp_ns)
        self.ros.publish_maps(arrays, stamp_ns)

    def close(self):
        self.raw.event_info = copy.deepcopy(self.ros.event_info)
        self.raw.close()
        self.ros.close()
