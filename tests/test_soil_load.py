import time
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

import scene_sand
from hydraulic_motion import SceneJoints
from soil import Soil, SoilConfig
from soil_load import SoilLoad


def test_carried_weight_and_moment_across_substeps_and_release(monkeypatch):
    soil = Soil(SoilConfig(size=0.2, capacity=1, substeps=4, iterations=2), device="cpu")
    monkeypatch.setattr(scene_sand, "create_soil", lambda device, *, stage, backend: soil)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, scene_sand.BUCKET_PATH).AddTranslateOp().Set((0, 0, 0.3))
    controller = scene_sand.SandController(stage, device="cpu", gamepad=True)
    feedback = Mock()
    feedback.clock = time.monotonic
    density = 1500
    controller.enable_load_feedback(feedback, density)
    # One grain resting on the horizontal segment of the traced bucket floor.
    radius = 0.002
    volume = (radius / 0.535) ** 3
    soil.active[0], soil.radii[0], soil.volumes[0] = 1, radius, volume
    point = np.array([0, 0.045, 0.3 - 0.086])
    soil.positions[0] = point + [0, 0, radius + soil.cfg.bucket_margin]
    soil._upload_particles()
    for interval in (0.03, 1.0):  # second update is capped at three solver ticks
        controller.update(interval, publish=False)
        wrench, stamp = feedback.update.call_args.args
        assert stamp <= time.monotonic()
        gravity = np.array([0, 0, -9.81]) * density * volume
        np.testing.assert_allclose(wrench[0], gravity, rtol=0.005, atol=1e-8)
        np.testing.assert_allclose(wrench[1], np.cross(point, gravity), rtol=0.005, atol=1e-8)
    controller.reset()
    feedback.reset.assert_called()
    feedback.update.reset_mock()
    controller.update(0.03, publish=False)
    feedback.update.assert_not_called()
    controller.close()


def test_floor_contact_does_not_load_bucket():
    soil = Soil(SoilConfig(size=0.2, capacity=1, substeps=2), device="cpu")
    soil.enable_bucket_impulse(1500)
    soil.active[0], soil.radii[0], soil.volumes[0] = 1, 0.003, (0.003 / 0.535) ** 3
    soil.positions[0] = [0, 0, soil.cfg.ground + soil.radii[0]]
    soil._upload_particles()
    soil.step([0, 0, 0.3, 0, 0, 0, 1], 0.02)
    assert soil.contact_stats.numpy()[0, 0] > 0
    np.testing.assert_array_equal(soil.bucket_impulse.numpy(), 0)


def test_world_wrench_matches_virtual_work_at_a_slewed_pose_and_expires():
    path = Path(__file__).resolve().parents[1] / "demo_env.usd"
    stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadNone)
    stage.Load("/World/excavator_bucket")
    rig = SceneJoints(stage)
    feedback = SoilLoad(rig)
    q = rig.initial.copy() + [0.87, 0.04, -0.07, 0.09]
    force, couple = np.array([3, -4, 8]), np.array([-1, 0.3, 0.5])
    tool_point = np.array([0.03, 0.07, -0.085, 1.0])
    point = (rig.world_transforms(q)[scene_sand.BUCKET_PATH] @ tool_point)[:3]
    wrench = np.array([force, np.cross(point, force) + couple])
    feedback.update(wrench, time.monotonic())
    actual = feedback.torques(q)
    eps = 1e-6
    for i, dq in enumerate(np.eye(4) * eps):
        minus = rig.world_transforms(q - dq)[scene_sand.BUCKET_PATH]
        plus = rig.world_transforms(q + dq)[scene_sand.BUCKET_PATH]
        linear = ((plus - minus) @ tool_point)[:3] / (2 * eps)
        angular = Rotation.from_matrix(plus[:3, :3] @ minus[:3, :3].T).as_rotvec() / (2 * eps)
        np.testing.assert_allclose(actual[i], linear @ force + angular @ couple, atol=1e-6)
    feedback.update(wrench, time.monotonic() - 0.251)
    np.testing.assert_array_equal(feedback.torques(q), 0)
    feedback.update(wrench, time.monotonic())
    feedback.reset()
    np.testing.assert_array_equal(feedback.torques(q), 0)


def test_load_gain_scales_each_joint_and_filter_damps_a_frame_to_frame_alternation():
    stage = Usd.Stage.Open(str(Path(__file__).resolve().parents[1] / "demo_env.usd"), load=Usd.Stage.LoadNone)
    stage.Load("/World/excavator_bucket")
    rig = SceneJoints(stage)
    load = SoilLoad(rig, clock=lambda: 0.0)
    wrench = np.array([[3.0, 1.0, -8.0], [0.5, -2.0, 0.3]])
    load.update(wrench, 0.0)  # the first sample passes unfiltered
    reference = load.torques(rig.initial)
    load.gain = np.array([1.5, 2.0, 1.0, 0.5])
    np.testing.assert_allclose(load.torques(rig.initial), reference * [1.5, 2.0, 1.0, 0.5])
    load.gain = np.ones(4)
    swings = []
    for scale in (0.2, 1.0, 0.2, 1.0, 0.2, 1.0):
        load.update(scale * wrench, 0.0)
        swings.append(load.torques(rig.initial)[1] / reference[1])
    # A raw sample would swing by 0.8 of the reference; the filter settles near the mean.
    assert np.ptp(swings[-2:]) < 0.3
    assert 0.4 < np.mean(swings[-2:]) < 0.8
    load.update(np.zeros((2, 3)), 0.0)
    np.testing.assert_array_equal(load.torques(rig.initial), np.zeros(4))
