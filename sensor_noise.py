"""Put the real machine's sensor errors on a clean recording while it is converted; REAL_NOISE.md has the numbers.

``config/noise.json`` holds the settings. Every episode draws its own errors, or none (``clean_fraction``):

    joint_offset_deg      SD of a constant error per joint
    joint_noise_deg       SD of a slowly varying error per joint, correlated over joint_noise_seconds
    slew_drift_deg_s      SD of the slew drift rate
    mount_rotation_deg    SD per axis of a constant camera mount error, and mount_shift_mm
    image_scale           [low, high] times the measured depth and infrared noise, drawn log-uniformly
    depth, infrared       whether these images get noise at all
    depth_dropout         [low, high] fraction of depth pixels lost in every image, at edges first

The joint error goes into the policy's state, the mapper's link poses and the camera poses alike, as on the robot, where
all of them come from the same IMUs. Images and actions keep showing what really happened. No ROS, Kit or USD imports.
"""

import json
import zlib
from pathlib import Path

import numpy as np

JOINTS = ("slew", "lift", "tilt", "scoop")  # joint i turns link i: the cabin, the boom, the arm and the bucket
CAMERA_LINKS = {"cabin": 0, "arm": 2}
DEFAULT = Path(__file__).resolve().parent / "config/noise.json"


def load_config(path=DEFAULT):
    """The settings in ``path``; those it leaves out come from config/noise.json."""
    default, given = json.loads(DEFAULT.read_text()), json.loads(Path(path).read_text())
    if unknown := given.keys() - default.keys():
        raise ValueError(f"Unknown noise settings in {path}: {', '.join(sorted(unknown))}")
    config = {**default, **given}
    for name in ("joint_offset_deg", "joint_noise_deg"):
        if unknown := config[name].keys() - set(JOINTS):
            raise ValueError(f"Unknown joints in {name}: {', '.join(sorted(unknown))}")
        config[name] = {**default[name], **config[name]}
        if min(config[name].values()) < 0:
            raise ValueError(f"{name} must not be negative")
    for name in ("slew_drift_deg_s", "mount_rotation_deg", "mount_shift_mm"):
        if config[name] < 0:
            raise ValueError(f"{name} must not be negative")
    if config["joint_noise_seconds"] <= 0:
        raise ValueError("joint_noise_seconds must be positive")
    if not 0 <= config["clean_fraction"] <= 1:
        raise ValueError("clean_fraction must be between 0 and 1")
    if not 0 < config["image_scale"][0] <= config["image_scale"][1]:
        raise ValueError("image_scale must be [low, high] with 0 < low <= high; set depth or infrared to false for none")
    if not 0 <= config["depth_dropout"][0] <= config["depth_dropout"][1] < 1:
        raise ValueError("depth_dropout must be [low, high] between 0 and 1")
    return config


def turn_joints(error, state, poses):
    """The link and camera poses a robot would compute whose joint angles are off by ``error`` [rad]."""
    from scipy.spatial.transform import Rotation

    quaternions = np.array(state["fk_link_quat_wxyz"])  # a copy: some scipy versions refuse read-only arrays
    links = Rotation.from_quat(quaternions, scalar_first=True).as_matrix()
    pivots = np.asarray(state["fk_joint_xyz_m"], dtype=float)
    turned, moved = np.empty_like(links), np.empty_like(pivots)
    turned[0] = Rotation.from_rotvec((0, 0, error[0])).as_matrix() @ links[0]  # on the upright slew axis
    moved[0] = pivots[0]
    for i in range(1, len(JOINTS)):  # on the parent link's y axis, through the child's origin
        turned[i] = turned[i - 1] @ Rotation.from_rotvec((0, error[i], 0)).as_matrix() @ links[i - 1].T @ links[i]
        moved[i] = moved[i - 1] + turned[i - 1] @ links[i - 1].T @ (pivots[i] - pivots[i - 1])

    def carry(link, point):
        return moved[link] + turned[link] @ links[link].T @ (point - pivots[link])

    result = {}
    for name, pose in poses.items():
        link, result[name] = CAMERA_LINKS[name], pose.copy()
        result[name][:3, :3] = turned[link] @ links[link].T @ pose[:3, :3]
        result[name][:3, 3] = carry(link, pose[:3, 3])
    yaw = state["slew_yaw_rad"] + error[0]
    return {**state, "fk_link_quat_wxyz": Rotation.from_matrix(turned).as_quat(scalar_first=True),
            "fk_joint_xyz_m": moved, "fk_xyz_m": carry(3, np.asarray(state["fk_xyz_m"])),
            "slew_yaw_rad": float((yaw + np.pi) % (2 * np.pi) - np.pi)}, result


class EpisodeNoise:
    """One episode's errors. ``draw`` describes them; it depends only on the seed, the recording and the episode."""

    def __init__(self, config, seed, raw, episode, manifest):
        key = "/".join(Path(raw).resolve().parts[-3:])  # session_000/raw/env_0, wherever the dataset was moved to
        rng = self.rng = np.random.default_rng([seed, zlib.crc32(key.encode()), episode])
        self.config, self.sensors = config, manifest["profile"]["sensors"]
        self.depth_divisor = manifest["setup"].get("depth_divisor", 1)
        self.clean = bool(rng.random() < config["clean_fraction"])
        # Everything is drawn also for a clean episode or a zero SD, so one setting does not change another's draw.
        offset, noise = (np.array([config[name][joint] for joint in JOINTS])
                         for name in ("joint_offset_deg", "joint_noise_deg"))
        self.offset = np.deg2rad(rng.normal(size=4) * offset)
        self.drift = np.deg2rad(rng.normal() * config["slew_drift_deg_s"])
        self.mounts = {name: (np.deg2rad(rng.normal(size=3) * config["mount_rotation_deg"]),
                              rng.normal(size=3) * config["mount_shift_mm"] / 1000) for name in CAMERA_LINKS}
        self.scale = float(np.exp(rng.uniform(*np.log(config["image_scale"]))))
        self.dropout = float(rng.uniform(*config["depth_dropout"]))
        self.noise_sd = np.deg2rad(noise)
        self.wander, self.started, self.last = rng.normal(size=4), None, None
        self.error = np.zeros(4)
        self.draw = {"clean": True} if self.clean else {
            "clean": False, "joint_offset_deg": np.rad2deg(self.offset).round(4).tolist(),
            "slew_drift_deg_s": round(float(np.rad2deg(self.drift)), 5),
            "mounts": {name: {"rotation_deg": np.rad2deg(turn).round(4).tolist(),
                              "shift_mm": (shift * 1000).round(3).tolist()}
                       for name, (turn, shift) in self.mounts.items()},
            "image_scale": round(self.scale, 3), "depth_dropout": round(self.dropout, 4)}

    def joint_error(self, stamp_ns):
        """The error [rad] of slew, lift, tilt and scoop at this exposure; call once per exposure, in order."""
        if self.clean:
            return self.error
        if self.started is None:
            self.started = self.last = stamp_ns
        keep = np.exp(-(stamp_ns - self.last) * 1e-9 / self.config["joint_noise_seconds"])
        self.wander = keep * self.wander + np.sqrt(1 - keep**2) * self.rng.normal(size=4)
        self.last = stamp_ns
        self.error = self.offset + self.wander * self.noise_sd
        self.error[0] += self.drift * (stamp_ns - self.started) * 1e-9
        return self.error

    def infrared_image(self, image):
        if self.clean or not self.config["infrared"]:
            return image
        grey = image.astype(np.float32)
        noise = self.rng.standard_normal(image.shape, dtype=np.float32) * np.sqrt(0.05 + 0.0047 * grey)
        return np.clip(np.rint(grey + self.scale * noise), 0, 255).astype(np.uint8)

    def depth_image(self, name, z16):
        from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

        if self.clean or not self.config["depth"]:
            return z16
        unit = self.sensors[name]["depth_scale_m"]
        depth, valid = z16.astype(np.float32) * unit, z16 > 0

        def smooth_field():
            field = gaussian_filter(self.rng.standard_normal(z16.shape, dtype=np.float32), 4.5 / self.depth_divisor,
                                    mode="wrap")  # wrap keeps one SD up to the border
            return field / field.std()

        noise = np.sqrt(0.92) * smooth_field() + np.sqrt(0.08) * self.rng.standard_normal(z16.shape, dtype=np.float32)
        sigma = np.maximum(0.2e-3, 2.9e-3 * depth**2.5)
        result = np.clip(np.rint((depth + self.scale * sigma * noise) / unit), 1, 65535).astype(np.uint16)
        result[~valid] = 0
        if self.dropout and valid.any():
            step = maximum_filter(depth, 3) - minimum_filter(depth, 3) > 0.02 + 0.05 * depth
            score = smooth_field() + 2 * step
            result[valid & (score > np.quantile(score[valid], 1 - self.dropout))] = 0
        return result

    def mapper_input(self, meta, arrays):
        """A recorded "depth" record as the robot's mapper would have got it; the last ``joint_error`` applies."""
        from scipy.spatial.transform import Rotation

        if self.clean:
            return meta, arrays
        state = {**meta["state"], **{k.removeprefix("state/"): v for k, v in arrays.items() if k.startswith("state/")}}
        poses = {k.removeprefix("pose/"): v for k, v in arrays.items() if k.startswith("pose/")}
        state, poses = turn_joints(self.error, state, poses)
        for name, pose in poses.items():
            turn, shift = self.mounts[name]
            pose[:3, 3] += pose[:3, :3] @ shift
            pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(turn).as_matrix()
        images = {k: self.depth_image(k.removeprefix("z16/"), v) for k, v in arrays.items() if k.startswith("z16/")}
        return ({**meta, "state": {k: v for k, v in state.items() if not isinstance(v, np.ndarray)}},
                {"base": arrays["base"], **images, **{f"pose/{k}": v for k, v in poses.items()},
                 **{f"state/{k}": v for k, v in state.items() if isinstance(v, np.ndarray)}})
