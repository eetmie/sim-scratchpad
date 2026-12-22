"""Control timing, joint-frame geometry and compact camera calibration."""

import time
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from hydraulic_motion import DT, EndStopGuard, HydraulicMotion, HydraulicSoilGate, MotionWorker, SceneJoints
from ir_views import scaled_camera
from launch_3dgs import parse_arguments

ROOT = Path(__file__).resolve().parents[1]


def test_gamepad_cli_and_replay_are_separate():
    args = parse_arguments(["--mode", "gamepad"])
    assert args.depth_maps and not args.nodynamics and not args.show_viewport
    assert args.replay is None and args.ir_width == 224
    assert parse_arguments(["--mode", "gamepad", "--nodynamics"]).nodynamics
    assert parse_arguments(["--replay", "custom.json"]).mode == "replay"
    live = parse_arguments(["--mode", "gamepad", "--ros", "--ros-cameras"])
    assert (live.ros_time, live.ir_width) == ("wall", 224)
    remap = ["-r", "/excavator/command:=/test/command"]
    assert parse_arguments(["--headless", "--mode", "gamepad", "--ros", "--ros-args", *remap]).ros_args == remap
    assert parse_arguments(["--mode", "gamepad", "--no-soil-load"]).no_soil_load
    stall = parse_arguments(["--mode", "gamepad", "--soil-stall-nm", "22", "12", "8", "3"]).soil_stall_nm
    assert stall == [22, 12, 8, 3]
    for argv in (["--nodynamics"], ["--ir-width", "0"], ["--mode", "replay", "--no-soil-load"],
                 ["--mode", "gamepad", "--soil-stall-nm", "inf", "12", "8", "3"]):
        with pytest.raises(SystemExit):
            parse_arguments(argv)


def test_preview_preserves_projected_pixel_centres_and_original_calibration():
    info = {
        "intrinsics": {
            "width": 640,
            "height": 480,
            "fx": 390.0,
            "fy": 385.0,
            "cx": 323.0,
            "cy": 237.0,
            "coeffs": [0.1, 0, 0, 0, 0],
        }
    }
    intr = scaled_camera(info, 224)["intrinsics"]
    assert (intr["width"], intr["height"]) == (224, 168)
    point = np.array([0.1, -0.2]) / 0.8
    full = point * [390, 385] + [323, 237]
    small = point * [intr["fx"], intr["fy"]] + [intr["cx"], intr["cy"]]
    np.testing.assert_allclose(small, (full + 0.5) * 0.35 - 0.5)
    assert info["intrinsics"]["width"] == 640


def scene():
    from pxr import Usd

    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    stage.Load("/World/excavator_bucket")
    stage.SetEditTarget(stage.GetSessionLayer())
    return stage


def test_joint_fk_reconstructs_initial_cad_pose_and_keeps_pins_connected():
    from pxr import UsdGeom

    stage = scene()
    rig = SceneJoints(stage)
    initial = rig.transforms(rig.initial)
    for path, matrix in initial.items():
        expected = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetLocalTransformation()
        np.testing.assert_allclose(matrix, expected, atol=7e-7)
    q = rig.initial + [0.3, 0.1, -0.2, 0.2]
    rig.apply(q)
    cache = UsdGeom.XformCache()
    for parent, child, pframe, cinverse, _, _ in rig.joints:
        p = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))).T
        c = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(child))).T
        np.testing.assert_allclose((p @ pframe)[:3, 3], (c @ np.linalg.inv(cinverse))[:3, 3], atol=1e-8)
    rig.apply(rig.initial)
    for path, matrix in initial.items():
        np.testing.assert_allclose(UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetLocalTransformation(), matrix)


def test_limit_contact_has_zero_velocity_and_reset_clears_state():
    motion = HydraulicMotion(np.zeros(4), np.array([[-0.02, 0.02]] * 4), dynamics=False)
    for _ in range(10):
        motion.step(np.ones(4))
    np.testing.assert_allclose(motion.position, [0.02] * 4)
    np.testing.assert_array_equal(motion.velocity, 0)
    motion.step(-np.ones(4))
    assert np.all(motion.position[:4] < 0.02)
    motion.reset()
    np.testing.assert_array_equal(motion.position, 0)
    with pytest.raises(ValueError, match="finite"):
        motion.step([float("nan")] * 4)


def test_partial_basin_contact_reports_the_velocity_used_by_the_model():
    class Floor:
        def limit(self, position, target):
            result = target.copy()
            result[1] = min(result[1], 0.002)
            return result

    motion = HydraulicMotion(np.zeros(4), np.array([[-1, 1]] * 4), dynamics=False, contact=Floor())
    def predict_velocity(position, velocity, valves):
        assert position[3] == velocity[3] == 0
        return np.r_[0.5 * valves, -0.5]

    motion.arm_model = SimpleNamespace(predict_velocity=predict_velocity)
    motion.step([0, 1, 0, 0])
    assert motion.position.shape == motion.velocity.shape == (4,)
    assert motion.position[1] == pytest.approx(0.002)
    assert motion.velocity[1] == pytest.approx(0.002 / DT)
    motion.step([0, 1, 0, 0])
    assert motion.velocity[1] == 0
    motion.step([0, -1, 0, 0])
    assert motion.position[1] < 0.002
    assert motion.velocity[1] == pytest.approx(-0.5)


@pytest.mark.parametrize("gain", [1.0, 0.06])
def test_load_gate_slows_loaded_joints_and_resets(gain):
    torque = np.array([0., -9. / gain, 0., 0.])
    feedback = SimpleNamespace(torques=lambda position: torque, min_speed=0.0)
    gate = HydraulicSoilGate(feedback, [22, 12, 8, 3], load_gain=gain)
    rig = SceneJoints(scene())
    motion = HydraulicMotion(rig.initial, rig.limits, dynamics=False, soil_gate=gate)
    history = []

    def predict(position, velocity, valves):
        history.append(velocity.copy())
        return [0.5, 0.25, 0.125, 0.01]

    motion.arm_model = SimpleNamespace(predict_velocity=predict, reset=lambda: None)
    for _ in range(2):
        motion.step([0.25, 1, 1, 1])
        np.testing.assert_allclose(motion.velocity, [0.2, 0.25, 0.25, 0.125])
    np.testing.assert_allclose(history[1], [0.5, 0.25, 0.125, 0.0])
    assert gate.report()["slowed_ticks"] == 2
    np.testing.assert_allclose(gate.report()["peak_abs_solver_torque_nm"], np.abs(torque))
    np.testing.assert_allclose(gate.report()["peak_abs_torque_nm"], [0, 9, 0, 0])
    torque[:] = 0
    motion.reset()
    motion.step([0.25, 1, 1, 1])
    np.testing.assert_array_equal(history[-1], 0)
    np.testing.assert_allclose(motion.velocity, [0.2, 0.5, 0.25, 0.125])


def test_load_far_past_stall_still_leaves_half_the_free_speed():
    load = np.array([-110., -60., -40., -15.])  # five times the stall
    feedback = SimpleNamespace(torques=lambda position: load, min_speed=0.5)
    gate = HydraulicSoilGate(feedback, [22, 12, 8, 3])
    rig = SceneJoints(scene())
    motion = HydraulicMotion(rig.initial, rig.limits, dynamics=False, soil_gate=gate)
    motion.arm_model = SimpleNamespace(predict_velocity=lambda *_: [0.5, 0.25, 0.125, 0.0], reset=lambda: None)
    for _ in range(50):
        motion.step([0.25, 1, 1, 1])
    np.testing.assert_allclose(motion.velocity, [0.1, 0.25, 0.125, 0.0625])
    np.testing.assert_allclose(gate.report()["min_speed_factor"], 0.5)


def test_a_joint_pushed_into_its_end_stop_rests_there_until_the_valve_lets_go():
    guard = EndStopGuard([[-1, 1]] * 3)
    position = np.array([0.999, -1.0, 0.0])
    still, bounce = np.array([0.5, 0.3, 0.2]), np.array([-0.4, 0.3, 0.2])
    # The boom still travels its last step, the arm is held at the stop it is pushed into, the bucket moves freely.
    np.testing.assert_array_equal(guard.apply(position, still, np.array([1, -1, 1])), [0.5, 0, 0.2])
    np.testing.assert_array_equal(guard.apply(position, bounce, np.array([1, -1, 1])), [0, 0, 0.2])
    np.testing.assert_array_equal(guard.apply(position, bounce, np.array([0, 1, 1])), bounce)


def test_stall_torque_depends_on_the_joint_direction():
    load = np.array([-8., -8., -8., -8.])  # opposes positive motion only
    feedback = SimpleNamespace(torques=lambda position: load, min_speed=0.0)
    stall = ((16, 16), (10, 32), (12, 16), (6, 10))
    gate = HydraulicSoilGate(feedback, stall)
    np.testing.assert_allclose(gate.apply(np.zeros(4), np.ones(4)), np.sqrt(1 - np.array([0.5, 0.25, 0.5, 0.8])))
    load *= -1
    gate.reset()
    expected = -np.sqrt(1 - np.array([0.5, 0.8, 2 / 3, 1]))
    np.testing.assert_allclose(gate.apply(np.zeros(4), -np.ones(4)), expected, atol=1e-6)
    assert gate.report()["stall_nm"] == [list(pair) for pair in stall]


def test_worker_advances_while_main_thread_waits_for_a_slow_frame():
    motion = HydraulicMotion(np.zeros(4), np.array([[-10, 10]] * 4), dynamics=False)
    worker = MotionWorker(motion)
    worker.sample([1, 0, 0, 0])
    worker.start()
    try:
        time.sleep(0.35)  # no render/input callbacks during this interval
        state, motion_time = worker.sample_timed([1, 0, 0, 0])
    finally:
        worker.close()
    assert state[0] > 0.08  # at least ten updates, not one update per render
    assert state[0] == pytest.approx(motion_time * 0.8)
    assert worker.error is None
    assert motion.position[0] == pytest.approx(motion.steps * DT * 0.8)


def test_worker_returns_reset_pose_while_the_model_is_resetting(monkeypatch):
    motion = HydraulicMotion(np.zeros(4), np.array([[-10, 10]] * 4), dynamics=False)
    motion.step([1, 0, 0, 0])
    worker = MotionWorker(motion)
    resetting, resume = Event(), Event()
    reset_model = motion.reset

    def wait_to_reset():
        resetting.set()
        assert resume.wait(2)
        reset_model()

    monkeypatch.setattr(motion, "reset", wait_to_reset)
    position, motion_time = worker.sample_timed(reset=True)
    np.testing.assert_array_equal(position, motion.initial)
    worker.start()
    try:
        assert resetting.wait(2)
        position, pending_time = worker.sample_timed()
        assert pending_time == motion_time
        np.testing.assert_array_equal(position, motion.initial)
    finally:
        resume.set()
        worker.close()


def test_worker_reports_model_failure():
    motion = HydraulicMotion(np.zeros(4), np.array([[-10, 10]] * 4), dynamics=False)
    worker = MotionWorker(motion)
    worker.sample([float("nan")] * 4)
    worker.start()
    worker.thread.join(timeout=2)
    worker.close()
    with pytest.raises(RuntimeError, match="worker failed"):
        worker.sample(np.zeros(4))
    assert worker.report()["error"]


def test_ros_valves_validate_direction_and_expire_on_the_control_thread(monkeypatch):
    from types import SimpleNamespace

    from ros2 import viewer_bridge
    from ros2.sensors import COMMAND_TIMEOUT_S

    bridge = viewer_bridge.ViewerRosBridge.__new__(viewer_bridge.ViewerRosBridge)
    clock = [1.0]
    monkeypatch.setattr(viewer_bridge, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    bridge.receive_valves(SimpleNamespace(data=[0.5, 0.4, -0.3, -0.2]))
    assert bridge.valves() == (0.5, -0.4, 0.3, -0.2)
    clock[0] += COMMAND_TIMEOUT_S / 2
    for bad in ([0.0] * 3, [float("nan")] * 4, [1.1] * 4):
        bridge.receive_valves(SimpleNamespace(data=bad))
    assert bridge.valves() == (0.5, -0.4, 0.3, -0.2)

    motion = HydraulicMotion(np.zeros(4), np.array([[-10, 10]] * 4), dynamics=False)
    worker = MotionWorker(motion, valve_source=bridge.valves)
    worker.start()
    try:
        deadline = time.monotonic() + 2
        while not worker.sample()[0] and time.monotonic() < deadline:
            time.sleep(DT)
        assert worker.sample()[0] > 0
        clock[0] += COMMAND_TIMEOUT_S
        assert bridge.valves() == (0.0,) * 4
        steps = motion.steps
        while motion.steps < steps + 3 and time.monotonic() < deadline:
            time.sleep(DT)
        assert motion.steps >= steps + 3
        np.testing.assert_array_equal(motion.velocity, 0)
    finally:
        worker.close()
