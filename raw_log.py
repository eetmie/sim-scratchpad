"""Read the recordings made before the sim wrote bags (bag_log.py): the original takeover clips are in this format.

DIR/manifest.json describes the run. DIR/frames.raw is a sequence of records: a header (magic, JSON length, payload
length), a JSON object naming the arrays, then their bytes, zstd-compressed if the object says so. Infrared images may
be in DIR/ir_CAMERA.mkv instead, one video frame per exposure in recording order.
"""

import contextlib
import json
import struct
from pathlib import Path

import numpy as np

NAME = "frames.raw"
HEADER = struct.Struct("<4sIQ")
MAGIC = b"RAW1"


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
