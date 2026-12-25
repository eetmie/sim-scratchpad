"""LeRobot-style dataset that reads the arrays of unpack_frames.py instead of decoding video."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from image_changes import change_images
from inputs import KEYS, PREFIX, SIZES, STATE, STRIP, STRIP_SIZE, policy_image, policy_state, strip

MAP_ERROR = 0.005  # [m], standard deviation of the height map against the teeth, one draw per sample


def variant_metadata(meta, images):
    """Reduce LeRobotDatasetMetadata (in memory only) to one variant's inputs: its images and no slew. The images need
    not be in the dataset (bag_to_lerobot.py --no-images)."""
    features, stats = meta.info.features, meta.stats
    for key in [key for key in features if key.startswith(PREFIX)]:
        del features[key]
        stats.pop(key, None)
    if "strip" in images:
        features[STRIP], stats[STRIP] = {"dtype": "float32", "shape": (STRIP_SIZE,), "names": None}, {}
    for name in images:
        if name == "strip":
            continue
        key = PREFIX + KEYS[name]
        features[key], stats[key] = {"dtype": "video", "shape": (*SIZES[name], 3),
                                     "names": ["height", "width", "channels"]}, {}
    state = features["observation.state"]
    if list(state["names"]) != ["slew", *STATE]:
        raise ValueError(f"Unexpected joint order {state['names']}")
    features["observation.state"] = {**state, "shape": (len(STATE),), "names": list(STATE)}
    stats["observation.state"] = {name: value if name == "count" else policy_state(value)
                                  for name, value in stats["observation.state"].items()}
    return meta


class Joined:
    """Arrays of several frame folders end to end, read one frame at a time."""

    def __init__(self, arrays):
        self.arrays, self.first = arrays, np.cumsum([0, *map(len, arrays)])

    def __getitem__(self, frame):
        part = int(np.searchsorted(self.first, frame, side="right")) - 1
        return self.arrays[part][frame - self.first[part]]


def frame_parts(folder):
    """The folders with the arrays and their descriptions: ``folder`` itself, or those join_frames.py listed in it."""
    description = json.loads((folder / "frames.json").read_text())
    folders = [Path(part) for part in description["parts"]] if "parts" in description else [folder]
    return description, [(part, json.loads((part / "frames.json").read_text())) for part in folders]


class FrameDataset(torch.utils.data.Dataset):
    """``episodes`` of the dataset. Items are addressed by dataset frame, as EpisodeAwareSampler does; with
    ``stride`` the items are every stride-th frame of the episodes instead, for a held-out set. ``change`` applies
    image_changes.py. Frames of noisy_frames.py bring their own joint angles."""

    image_transforms = None
    absolute_to_relative_idx = None

    def __init__(self, meta, frames, images, episodes, chunk, stride=None, change=False):
        self.meta, self.episodes, self.chunk = meta, list(episodes), chunk
        self.images, self.strip = tuple(name for name in images if name != "strip"), "strip" in images
        self.folder, self.change = Path(frames), change
        self.description, self.parts = frame_parts(self.folder)
        table = pq.ParquetDataset(sorted((Path(meta.root) / "data").glob("*/*.parquet"))).read(
            columns=["observation.state", "action", "index"])
        if not np.array_equal(table["index"].to_numpy(), np.arange(meta.total_frames)):
            raise ValueError("The dataset's frames are not in order")
        if self.description["frames"] != meta.total_frames:
            raise ValueError("The unpacked frames belong to another dataset")
        joints = np.stack(table["observation.state"].to_numpy())
        if all("state" in d for _, d in self.parts):
            joints = np.concatenate([np.fromfile(folder / d["state"], np.float32) for folder, d in self.parts]
                                    ).reshape(joints.shape)
        elif any("state" in d for _, d in self.parts):
            raise ValueError("Some of the joined frames have noisy joint angles and some have none")
        self.joints, self.state = joints, policy_state(joints)
        self.action = np.stack(table["action"].to_numpy()).astype(np.float32)
        first = np.asarray(meta.episodes["dataset_from_index"])
        self.end = np.zeros(meta.total_frames, dtype=np.int64)  # one past the last frame of each frame's episode
        for a, b in zip(first, meta.episodes["dataset_to_index"]):
            self.end[a:b] = b
        ranges = [range(int(first[e]), int(meta.episodes["dataset_to_index"][e])) for e in self.episodes]
        self.num_frames = sum(map(len, ranges))
        self.num_episodes = len(self.episodes)
        self.indices = None if stride is None else np.concatenate([np.arange(r.start, r.stop, stride) for r in ranges])
        self.arrays = None

    def __len__(self):
        return self.num_frames if self.indices is None else len(self.indices)

    def __getstate__(self):  # data loader workers open the arrays themselves
        return {**self.__dict__, "arrays": None}

    def __getitem__(self, item):
        if self.arrays is None:
            self.arrays = {name: Joined([
                np.memmap(folder / d["images"][name]["file"], np.uint8, "r", shape=tuple(d["images"][name]["shape"]))
                for folder, d in self.parts]) for name in (*self.images, *["heightmap"] * self.strip)}
        frame = int(item if self.indices is None else self.indices[item])
        steps = np.arange(frame, frame + self.chunk)
        padded = steps >= self.end[frame]
        images = {name: np.asarray(self.arrays[name][frame]) for name in self.images}
        extra, shift = {}, 0.0
        if self.change:
            images = change_images(images, np.random.default_rng(int(torch.randint(2**62, ()))))
            shift = MAP_ERROR * float(torch.randn(()))
        if self.strip:
            extra[STRIP] = torch.from_numpy(strip(self.arrays["heightmap"][frame], self.joints[frame], shift))
        return {**extra,
                **{PREFIX + KEYS[name]: torch.from_numpy(policy_image(name, image)) for name, image in images.items()},
                "observation.state": torch.from_numpy(self.state[frame].copy()),
                "action": torch.from_numpy(self.action[np.minimum(steps, self.end[frame] - 1)]),
                "action_is_pad": torch.from_numpy(padded)}
