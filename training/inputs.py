"""What each policy variant sees, and how raw images become policy inputs. Shared by training and the sim test."""

import cv2
import numpy as np

VARIANTS = {
    "cabin": ("cabin",),
    "cabin_arm": ("cabin", "arm"),
    "cabin_memory": ("cabin", "surround"),  # remembered height map, fixed to the tracks
    "cabin_current": ("cabin", "heightmap"),  # height map of the latest depth images only, in front of the cabin
    "cabin_arm_current": ("cabin", "arm", "heightmap"),
}
MAPS = ("heightmap", "surround")
KEYS = {"cabin": "cam2", "arm": "cam1", "heightmap": "heightmap_front", "surround": "heightmap_surround"}  # in datasets
NAMES = {key: name for name, key in KEYS.items()}
SIZES = {"cabin": (240, 320), "arm": (240, 320), "surround": (256, 256), "heightmap": (256, 256)}  # height, width
STATE = ("lift", "tilt", "scoop")  # of slew, lift, tilt, scoop: the real machine has no slew sensor
PREFIX = "observation.images."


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
