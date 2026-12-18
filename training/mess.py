"""What dig_test.py --messy puts between the sim and the policy: a machine that is not quite the one trained on.

    joints   constant errors of the joint angles, slew drift and slow noise, for the policy and the height maps alike
    noise    infrared and depth noise, lost depth pixels
    cameras  both cameras really turned and shifted on their mounts, and height maps that know it only roughly
    light    all lamps much dimmer or much brighter than in training

The sensor errors are the "High" column of ../REAL_NOISE.md, through ../sensor_noise.py; training on
config/noise.json sees smaller ones. The machine, the sand and the valves stay those of the clean test. Every policy
gets the same errors in the same scene. Runs in a room's process.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from sensor_noise import JOINTS, EpisodeNoise, load_config

PARTS = ("joints", "noise", "cameras", "light")
JOINT_OFFSET_DEG, SLEW_DRIFT_DEG_S = 0.7, 0.02
IMAGE_SCALE, DEPTH_DROPOUT = 3.0, 0.1
MOUNT_ROTATION_DEG, MOUNT_SHIFT_MM = 0.5, 3.0  # SD per axis of what the height maps do not know
CAMERA_TURN_DEG, CAMERA_SHIFT_M = 1.5, 0.005  # SD per axis against the cameras of the training data
LIGHT = (0.5, 1.7)  # one or the other, on top of the scene's own 0.6 to 1.4
OPTICAL_TO_USD = np.diag([1.0, -1.0, -1.0, 1.0])


def sensor_errors(parts):
    """The settings of sensor_noise.py for these parts."""
    config = load_config()
    joints, noise, cameras = (part in parts for part in ("joints", "noise", "cameras"))
    config.update(clean_fraction=0, joint_offset_deg=dict.fromkeys(JOINTS, JOINT_OFFSET_DEG * joints),
                  slew_drift_deg_s=SLEW_DRIFT_DEG_S * joints, mount_rotation_deg=MOUNT_ROTATION_DEG * cameras,
                  mount_shift_mm=MOUNT_SHIFT_MM * cameras, image_scale=[IMAGE_SCALE] * 2, depth=noise, infrared=noise,
                  depth_dropout=[DEPTH_DROPOUT] * 2)
    if not joints:
        config["joint_noise_deg"] = dict.fromkeys(JOINTS, 0.0)
    return config


class Mess:
    """One room's errors. ``new_episode`` draws them; they depend only on the seed, the room and the episode."""

    def __init__(self, stage, profile, room, seed, parts):
        from camera_calibration.usd_cameras import cameras
        from pxr import UsdGeom

        self.room, self.seed, self.parts, self.config = room, seed, parts, sensor_errors(parts)
        self.manifest = {"profile": profile, "setup": {"depth_divisor": profile["depth_divisor"]}}
        self.units = UsdGeom.GetStageMetersPerUnit(stage)
        self.mounts = {}
        for name, camera in cameras(stage).items():
            parent = camera.GetPrim().GetParent().GetPath()
            ops = [UsdGeom.Xformable(stage.GetPrimAtPath(f"{parent}/{kind}_{name}")).GetOrderedXformOps()[0]
                   for kind in ("preview_ir", "depth")]
            self.mounts[name] = [(op, np.asarray(op.Get()).T) for op in ops]

    def new_episode(self, episode, lamps):
        from pxr import Gf
        from scipy.spatial.transform import Rotation

        rng = np.random.default_rng((self.seed, self.room, episode, 2))
        self.errors = EpisodeNoise(self.config, self.seed, Path(f"/test/raw/env_{self.room}"), episode, self.manifest)
        self.frames, self.joint_error = 0, np.zeros(4)
        self.draw = {"sensors": self.errors.draw}
        for name, mounts in self.mounts.items():
            turn, shift = rng.normal(size=3) * CAMERA_TURN_DEG, rng.normal(size=3) * CAMERA_SHIFT_M
            if "cameras" not in self.parts:
                continue
            move = np.eye(4)  # in the camera's own right, down, forward axes
            move[:3, :3], move[:3, 3] = Rotation.from_euler("xyz", turn, degrees=True).as_matrix(), shift / self.units
            for op, authored in mounts:
                op.Set(Gf.Matrix4d(*(authored @ OPTICAL_TO_USD @ move @ OPTICAL_TO_USD).T.ravel().tolist()))
            self.draw[name] = {"turn_deg": turn.round(2).tolist(), "shift_mm": (shift * 1000).round(1).tolist()}
        factor = float(rng.choice(LIGHT))
        if "light" in self.parts:
            for lamp in lamps:
                intensity = lamp.GetAttribute("inputs:intensity")
                intensity.Set(intensity.Get() * factor)
            self.draw["light"] = factor

    def joints(self, angles):
        """The policy's slew, lift, tilt and scoop angles [rad]; call once per camera frame."""
        self.joint_error = self.errors.joint_error(round(self.frames * 1e9 / 30))
        self.frames += 1
        return (angles + self.joint_error).astype(np.float32)

    def image(self, name, image):
        return self.errors.infrared_image(image) if name in self.mounts else image

    def mapper_frame(self, frame):
        """A depth_mapping.RobotFrame as the robot's mapper would have got it."""
        state = {k: v for k, v in frame.state.items() if not isinstance(v, np.ndarray)}
        arrays = {"base": frame.base, **{f"state/{k}": v for k, v in frame.state.items() if isinstance(v, np.ndarray)},
                  **{f"pose/{k}": v for k, v in frame.poses.items()},
                  **{f"z16/{k}": v["z16"] for k, v in frame.captures.items()}}
        meta, arrays = self.errors.mapper_input({"state": state}, arrays)

        def group(prefix):
            return {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix)}

        captures = {k: {**frame.captures[k], "z16": z16} for k, z16 in group("z16/").items()}
        return replace(frame, state={**meta["state"], **group("state/")}, poses=group("pose/"), captures=captures)
