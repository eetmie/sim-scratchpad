"""Rebuild the robot's height maps from the depth in a recording (bag_log.py)."""

import numpy as np


class OfflineMapper:
    """DepthMapping's robot backend on recorded depth: same policy, same FastDEM resets."""

    def __init__(self, manifest, robot_repo=None, fastdem=None):
        from robot_mapping import RobotPolicy, fastdem_binary

        setup, profile = manifest["setup"], manifest["profile"]
        self.policy = RobotPolicy(robot_repo or profile["robot_repo"], setup["dataset"], config=setup["config"],
                                  depth_divisor=setup["depth_divisor"])
        recorded, current = profile["source_sha256"], self.policy.provenance()["source_sha256"]
        changed = sorted(name for name in recorded.keys() | current.keys() if recorded.get(name) != current.get(name))
        if changed:
            raise ValueError(f"The mapper changed since this recording: {', '.join(changed)}. Check out robot "
                             f"revision {profile['robot_revision']} and the settings it was recorded with")
        self.fastdem = fastdem_binary(fastdem, repo=self.policy.repo)
        self.engine = self.episode = self.base = None

    def reset(self):
        if self.engine is not None:
            self.engine.__exit__(None, None, None)
            self.engine = None

    def update(self, meta, arrays):
        from robot_mapping import millimetres

        def group(prefix):
            return {name.split("/", 1)[1]: value for name, value in arrays.items() if name.startswith(prefix + "/")}

        state, poses, images, base = {**meta["state"], **group("state")}, group("pose"), group("z16"), arrays["base"]
        # The launcher clears the map on each new episode, and DepthMapping when the machine has moved.
        if meta["episode"] != self.episode or not np.allclose(base, self.base, atol=1e-5):
            self.reset()
        self.episode, self.base = meta["episode"], base
        if self.engine is None:
            self.engine = self.policy.engine(self.fastdem).__enter__()
        with self.policy.blas.limit(limits=1, user_api="blas"):
            self.policy.set_optical_poses({name: state for name in poses}, poses)
            scans = {name: self.policy.scan(name, image, state) for name, image in images.items()}
            front, surround, age = self.policy.fuse(scans, state["slew_yaw_rad"], self.engine)
        return {"front_mm": millimetres(front), "surround_mm": millimetres(surround), "surround_age_updates": age,
                "surround_age_frames": age, **{f"depth_{name}_z16": image for name, image in images.items()}}
