"""Step the unanchored teleop articulation under gravity between sensor captures."""

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

from camera_calibration.usd_cameras import ROBOT
from hydraulic_motion import DT, JOINTS


def base_is_free(stage):
    anchor = UsdPhysics.FixedJoint.Get(stage, f"{ROBOT}/lower_carriage/FixedJoint")
    return not anchor or not anchor.GetJointEnabledAttr().Get()


class FloatingArticulation:
    def __init__(self, rig):
        import carb.settings
        from omni.physx import get_physx_interface, get_physx_simulation_interface
        from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD

        self.rig = rig
        self.stage = rig.stage
        self.base = self.stage.GetPrimAtPath(f"{rig.root}/lower_carriage")
        self.targets = [
            UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(f"{rig.root}/Joints/{name}"), "angular")
            .GetTargetPositionAttr() for name in JOINTS
        ]
        self.physics = get_physx_interface()
        self.simulation = get_physx_simulation_interface()
        self.stage_id = UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt()
        self.layer = Sdf.Layer.CreateAnonymous("floating-articulation.usda")
        self.stage.GetSessionLayer().subLayerPaths.insert(0, self.layer.identifier)
        self.physics.set_simulation_layer(self.layer.identifier)
        # Sensors need one coherent USD pose per frame. Per-substep USD writes
        # also wake Hydra and invalidate the camera and terrain scene repeatedly.
        self.settings = carb.settings.get_settings()
        self.update_setting = SETTING_UPDATE_TO_USD
        self.previous_writeback = self.settings.get(self.update_setting)
        self.settings.set_bool(self.update_setting, False)
        self.time = 0.
        self.previous = rig.initial.copy()
        self._attach()

    def _attach(self):
        if not self.simulation.attach_stage(self.stage_id):
            raise RuntimeError("PhysX could not attach the floating excavator")

    def reset(self):
        self.simulation.detach_stage()
        self.layer.Clear()
        self.previous = self.rig.initial.copy()
        self.time = 0.
        self._attach()

    def close(self):
        self.simulation.detach_stage()
        self.settings.set_bool(self.update_setting, self.previous_writeback)
        self.stage.GetSessionLayer().subLayerPaths.remove(self.layer.identifier)

    def advance(self, position, elapsed):
        # Match the 100 Hz model clock. Substep rigid contacts at 200 Hz, without
        # letting viewport/Replicator updates advance a second physics clock.
        ticks = min(25, round(elapsed / DT))
        moving = not np.array_equal(self.previous, position)
        with Usd.EditContext(self.stage, self.layer):
            for tick in range(1, ticks + 1):
                if moving:
                    target = self.previous + (position - self.previous) * (tick / ticks)
                    with Sdf.ChangeBlock():
                        for attr, angle in zip(self.targets, np.rad2deg(target)):
                            attr.Set(float(angle))
                for _ in range(2):
                    self.simulation.simulate(DT / 2, self.time)
                    self.simulation.fetch_results()
                    self.time += DT / 2
        if ticks:
            self.physics.update_transformations(False, True)
            self.rig.base = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(self.base)).T.copy()
            self.previous = position.copy()
