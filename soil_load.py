"""Transfer a sampled soil-on-bucket wrench from the sand solver to the hydraulic arm."""

import threading
import time

import numpy as np


class SoilLoad:
    """Last contact wrench, expressed in world axes and measured about the world origin."""

    def __init__(self, rig, *, clock=time.monotonic):
        self.clock = clock
        self._world_transforms = rig.world_transforms
        self._arm = [(parent, frame, axis) for parent, _, frame, _, axis, index in rig.joints
                     if index in (1, 2, 3)]
        if len(self._arm) != 3:
            raise ValueError("Expected lift, tilt and tool joints")
        self._lock = threading.Lock()
        self._sample = None

    def reset(self):
        with self._lock:
            self._sample = None

    def update(self, wrench, sampled_at):
        """Publish the mean [force in N, moment in N·m] and the monotonic pose sample time."""
        wrench = np.asarray(wrench, dtype=np.float64)
        if wrench.shape != (2, 3) or not np.isfinite(wrench).all() or not np.isfinite(sampled_at):
            raise ValueError("Expected a finite world force, moment and acquisition time")
        with self._lock:
            self._sample = (sampled_at, wrench.copy()) if np.any(wrench) else None

    def torques(self, position):
        """Jᵀ times the soil wrench in lift, tilt, tool order [N·m]; no USD calls on the worker."""
        with self._lock:
            sample = self._sample
        # A stalled render loop cannot keep applying an old digging load to free-space motion.
        if sample is None or self.clock() - sample[0] > 0.25:
            return np.zeros(3)
        force, world_moment = sample[1]
        world = self._world_transforms(position)
        torques = np.empty(3)
        for i, (parent, frame, local_axis) in enumerate(self._arm):
            joint = world[parent] @ frame
            axis = joint[:3, :3] @ local_axis
            torques[i] = axis @ (world_moment - np.cross(joint[:3, 3], force))
        return torques
