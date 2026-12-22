"""The robot's dataset conventions, which every dataset from here follows, so real and simulated episodes mix.

They are those of kaivuriprokkis' tools/export_episodes.py and heightmaps/add_to_native.py: joint angles in degrees as
the controller has them, valve demands in the controller's own signs, and the recorder's camera names. ROS topics stay
in radians and in the signs of /excavator/command on both machines; ros2/sensors.py ties the two together.
"""

import numpy as np

from ros2.sensors import URDF_OFFSET

ROBOT_TYPE = "masi_excavator_native"
JOINTS = {"revolute_carriage": "slew", "revolute_lift": "lift", "revolute_tilt": "tilt", "revolute_tool": "scoop"}
# The dataset's name of every view, and the array of a recording it shows.
IMAGES = {"cam1": "ir_arm", "cam2": "ir_cabin", "heightmap_front": "front_mm", "heightmap_surround": "surround_mm"}


def native_degrees(joints):
    """The controller's angles [deg] from URDF ones [rad]: slew, lift, tilt, scoop in the last axis."""
    return np.rad2deg(np.asarray(joints, dtype=np.float64) - URDF_OFFSET).astype(np.float32)


def urdf_radians(degrees):
    return np.deg2rad(np.asarray(degrees, dtype=np.float64)) + URDF_OFFSET
