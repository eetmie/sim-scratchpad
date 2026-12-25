"""What each policy variant sees, and how raw images become policy inputs. Shared by training and the sim test."""

import cv2
import numpy as np

VARIANTS = {
    "cabin": ("cabin",),
    "cabin_arm": ("cabin", "arm"),
    "cabin_memory": ("cabin", "surround"),  # remembered height map, fixed to the tracks
    "cabin_current": ("cabin", "heightmap"),  # height map of the latest depth images only, in front of the cabin
    "cabin_arm_current": ("cabin", "arm", "heightmap"),
    "cabin_arm_strip": ("cabin", "arm", "strip"),  # of the front map only the strip around the teeth, as numbers
}
MAPS = ("heightmap", "surround")
KEYS = {"cabin": "cam2", "arm": "cam1", "heightmap": "heightmap_front", "surround": "heightmap_surround"}  # in datasets
NAMES = {key: name for name, key in KEYS.items()}
SIZES = {"cabin": (240, 320), "arm": (240, 320), "surround": (256, 256), "heightmap": (256, 256)}  # height, width
STATE = ("lift", "tilt", "scoop")  # of slew, lift, tilt, scoop: the real machine has no slew sensor
PREFIX = "observation.images."
STRIP = "observation.environment_state"  # LeRobot's name for an input that is neither image nor joint
OFFSETS = -0.1875 + 0.025 * np.arange(14)  # strip cells [m] from the teeth, negative towards the cabin
LANES = 26 + np.arange(12).reshape(3, 4)  # front map columns, left to right: 5 cm wide each, the middle one on y = 0
STRIP_SIZE = 2 * len(OFFSETS) * len(LANES) + 2
MAP_X, MAP_CELL, MAP_ZERO, MAP_GREY = 0.9, 0.0125, 128, 112 / 0.12  # config/heightmaps, depth_mapping.map_image


def teeth(joints):
    """Distance from the turning axis and height [m] of the bucket's teeth, in the front map's frame, from slew, lift,
    tilt, scoop [native deg]. The controller's own forward kinematics on level ground (all of human-driving-demo001 to
    1e-6 mm); the real machine leans a little, there its fk_xyz_m is 7 mm lower in the sand."""
    angle = np.cumsum(np.radians(np.asarray(joints, np.float64)[1:])) + (0, 0, 1.63811)
    arm = np.array((0.468, 0.24, 0.1338))
    return 0.0165 + arm @ np.cos(angle), 0.1811 - arm @ np.sin(angle)


def strip(grey, joints, shift=0.0):
    """(STRIP_SIZE,) of the front map (grey, 0 unknown): per lane and offset the sand's height over the teeth [10 cm],
    0 where unknown, then what is known, then the teeth's own distance and height. ``shift`` [m] raises the sand."""
    reach, height = teeth(joints)
    x = reach + OFFSETS[:, None] + np.array((MAP_CELL, -MAP_CELL)) / 2
    row = np.floor((MAP_X - x) / MAP_CELL).astype(int)
    inside = (row >= 0) & (row < len(grey))
    cells = grey[np.clip(row, 0, len(grey) - 1)[None, :, :, None], LANES[:, None, None]].astype(np.float32)
    known = (cells > 0) & inside[None, :, :, None]
    count = known.sum((2, 3))
    sand = ((cells - MAP_ZERO) * known).sum((2, 3)) / np.maximum(count, 1) / MAP_GREY + shift
    over = np.clip((sand - height) / 0.1, -2.5, 2.5) * (count > 0)
    return np.r_[over.ravel(), (count > 0).ravel(), (reach - 0.5) / 0.2, height / 0.2].astype(np.float32)


def policy_image(name, grey):
    """(3, height, width) uint8 from a grey image. Cameras shrink; height maps grow without mixing in unknown cells,
    which are 0: ResNet divides by 32, so a 64-cell map would be 2 x 2 patches."""
    height, width = SIZES[name]
    if grey.shape != (height, width):
        larger = height > grey.shape[0]
        grey = cv2.resize(grey, (width, height), interpolation=cv2.INTER_NEAREST_EXACT if larger else cv2.INTER_AREA)
    return np.repeat(grey[None], 3, axis=0)


def policy_state(joints):
    """Lift, tilt and scoop angle from slew, lift, tilt, scoop, in the same unit."""
    return np.asarray(joints, dtype=np.float32)[..., 1:]
