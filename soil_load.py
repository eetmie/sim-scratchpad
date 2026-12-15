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
                     if index is not None]
        if len(self._arm) != 4:
            raise ValueError("Expected slew, lift, tilt and tool joints")
        self._lock = threading.Lock()
        self._sample = None
        self.gain = np.ones(4)  # per-joint load scale, set by SandController from the sand config
        # The sand never slows a joint below this share of its free speed, so the machine cannot get stuck in it.
        self.min_speed = 0.5

    def reset(self):
        with self._lock:
            self._sample = None

    def update(self, wrench, sampled_at):
        """Publish the mean [force in N, moment in N·m] and the monotonic pose sample time."""
        wrench = np.asarray(wrench, dtype=np.float64)
        if wrench.shape != (2, 3) or not np.isfinite(wrench).all() or not np.isfinite(sampled_at):
            raise ValueError("Expected a finite world force, moment and acquisition time")
        with self._lock:
            if not np.any(wrench):
                self._sample = None
            else:
                # The load follows bucket speed one frame late; unfiltered, a gate slowed past
                # about 60 % alternates between stall and release on every frame.
                previous = self._sample[1] if self._sample else wrench
                self._sample = (sampled_at, previous + 0.3 * (wrench - previous))

    def torques(self, position):
        """Jᵀ times the soil wrench in slew, lift, tilt, tool order [N·m]; no USD calls on the worker."""
        with self._lock:
            sample = self._sample
        # A stalled render loop cannot keep applying an old digging load to free-space motion.
        if sample is None or self.clock() - sample[0] > 0.25:
            return np.zeros(4)
        force, world_moment = sample[1]
        world = self._world_transforms(position)
        torques = np.empty(4)
        for i, (parent, frame, local_axis) in enumerate(self._arm):
            joint = world[parent] @ frame
            axis = joint[:3, :3] @ local_axis
            torques[i] = axis @ (world_moment - np.cross(joint[:3, 3], force))
        return self.gain * torques
