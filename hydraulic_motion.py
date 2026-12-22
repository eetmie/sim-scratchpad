"""Fixed-rate hydraulic motion and USD joint kinematics for the sensor demo.

The external project's learned forward models are the free-space dynamics. USD
receives their integrated state after optional soil loading, joint limits and basin hard stops.
Only the main thread touches USD or Kit input. The worker owns model history.
"""

import importlib.util
import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from actuator_repo import actuator_checkout

ROOT = Path(__file__).resolve().parent
ARM_JOINTS = ("revolute_lift", "revolute_tilt", "revolute_tool")
SLEW = "revolute_carriage"
JOINTS = (SLEW, *ARM_JOINTS)
# Folders of the learned valve models in the actuator checkout: the released ones, else those of its older branches.
ARM_MODELS = ("model_booms", "actuator_pivot")
SLEW_MODELS = ("model_slew", "slew")
DT = 0.01
# Slew, boom, arm and bucket stall torques [N·m] as (negative, positive) joint direction: (slew, slew),
# (lower, lift), (push, pull), (dump, curl). Rounded from pull-scale readings on the real machine at 20-25 bar:
# slew 5, lift 6.6, push 4.1, pull 6.3, dump 6.7, curl 12 kg, times 9.81 and the distance from the joint,
# assuming the scale was at the bucket teeth in a mid-reach pose. The weaker direction gives about 0.6 of the
# stronger (push/pull 0.65, dump/curl 0.56: less piston area on the rod side), so lower = 0.6 x lift, unmeasured.
STALL_NM = ((22.0, 22.0), (20.0, 32.0), (12.0, 18.0), (6.0, 10.0))
GAMEPAD_DEADZONE = 0.30  # Direct valve teleop in Isaac-hydraulic-actuator/sim.py.


def load_source(path, name):
    """Import the external implementation without changing sys.path or copying it."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EndStopGuard:
    """Hold a joint at the end stop its own valve pushes into; closing or reversing the valve frees it at once.

    The learned models never saw the machine held against a stop and would bounce off it.
    """

    def __init__(self, limits, threshold=0.05):
        self.limits = np.asarray(limits)  # [joints, 2] in rad
        self.threshold = threshold  # valve opening that counts as pushing
        self.reset()

    def reset(self):
        self.latched = np.zeros(len(self.limits))

    def apply(self, position, velocity, command):
        pushing = np.where(np.abs(command) > self.threshold, np.sign(command), 0)
        self.latched[self.latched != pushing] = 0
        self._latch(pushing, position - 1e-6, position + 1e-6)
        held = np.where(self.latched != 0, 0.0, velocity)
        # The step that reaches the stop still goes through; the joint is held from the next one on.
        proposed = position + held * DT
        self._latch(pushing, proposed, proposed)
        return held

    def _latch(self, pushing, lowest, highest):
        at_stop = ((pushing < 0) & (lowest <= self.limits[:, 0])) | ((pushing > 0) & (highest >= self.limits[:, 1]))
        self.latched[at_stop] = pushing[at_stop]


class HydraulicSoilGate:
    """Slow each joint under load as its valve does: the oil flow falls with the root of the pressure that is left.

    A load that opposes the motion, as a share ``rho`` of the joint's stall torque in that direction, leaves
    ``sqrt(1 - rho)`` of the free speed. The learned models never see the load and keep their free-motion history.
    """

    LAG = 0.03  # [s] over which a joint gets its speed back after a load; a rising load slows it at once
    SMOOTH = 0.02  # [rad/s] below this the direction of motion fades out

    def __init__(self, feedback, stall_nm, *, load_gain=1.0):
        if not np.isfinite(load_gain) or load_gain < 0:
            raise ValueError("load_gain must be finite and nonnegative")
        # One value per joint means the same in both directions.
        self.stall = np.broadcast_to(np.asarray(stall_nm, dtype=float).reshape(4, -1), (4, 2)).copy()
        if not (self.stall > 0).all():
            raise ValueError("Stall torques must be positive")
        self.load_gain = load_gain
        self.feedback = feedback
        self.rho = np.zeros(4)
        self.slowed_ticks = 0
        self.min_speed_factor = np.ones(4)
        self.peak_abs_solver_torque_nm = np.zeros(4)
        self.peak_abs_torque_nm = np.zeros(4)

    def reset(self):
        self.rho[:] = 0

    def apply(self, position, free_velocity):
        solver_torque = self.feedback.torques(position)
        torque = self.load_gain * solver_torque
        if not np.isfinite(torque).all():
            raise FloatingPointError(f"Non-finite soil load on the joints: {torque}")
        stall = np.where(free_velocity > 0, self.stall[:, 1], self.stall[:, 0])
        target = np.clip(-torque * np.tanh(free_velocity / self.SMOOTH) / stall, 0, 1)
        self.rho = np.maximum(target, self.rho + DT / (self.LAG + DT) * (target - self.rho))
        factor = np.maximum(np.sqrt(1 - self.rho), self.feedback.min_speed)
        self.peak_abs_solver_torque_nm = np.maximum(self.peak_abs_solver_torque_nm, np.abs(solver_torque))
        self.peak_abs_torque_nm = np.maximum(self.peak_abs_torque_nm, np.abs(torque))
        self.min_speed_factor = np.minimum(self.min_speed_factor, factor)
        self.slowed_ticks += int(np.any((factor < 0.99) & (np.abs(free_velocity) > 0.02)))
        return free_velocity * factor

    def report(self):
        return {
            "stall_nm": self.stall.tolist(),
            "load_gain": self.load_gain,
            "peak_abs_solver_torque_nm": self.peak_abs_solver_torque_nm.tolist(),
            "peak_abs_torque_nm": self.peak_abs_torque_nm.tolist(),
            "min_speed_factor": self.min_speed_factor.tolist(),
            "slowed_ticks": self.slowed_ticks,
        }


class HydraulicMotion:
    """Integrate the four revolute joints of the fixed-base bucket asset in USD radians."""

    def __init__(self, initial, limits, *, dynamics=True, repo=None, contact=None, soil_gate=None):
        self.initial = np.asarray(initial, dtype=np.float64).copy()
        self.limits = np.asarray(limits, dtype=np.float64)
        if self.initial.shape != (4,) or self.limits.shape != (4, 2):
            raise ValueError("Expected four motion channels and four joint limits")
        self.contact = contact
        self.soil_gate = soil_gate
        self.arm_model = self.slew_model = self.guard = None
        self.inference_ms = deque(maxlen=10000)
        self.steps = self.velocity_clips = self.limit_hits = self.basin_contact_steps = 0
        self.peak_raw_velocity = 0.0
        if dynamics:
            repo = actuator_checkout(repo)
            import torch

            # Small single-sample networks are faster on one CPU thread; leave the GPU to RTX.
            torch.set_num_threads(1)
            net = load_source(repo / "actuators/hydraulic_actuator.py", "viewer_hydraulic_net").HydraulicActuatorNet

            def model(directories, positions, commands, joints):
                paths = [repo / "models" / name for name in directories]
                path = next((path for path in paths if path.is_dir()), paths[0])
                meta = json.loads((path / "model_meta.json").read_text())
                if (
                    meta["q_cols"] != positions
                    or meta["u_cols"] != commands
                    or meta["simulation_joint_names"] != joints
                ):
                    raise ValueError(f"Unsupported actuator channel contract: {path}")
                return net(path, device="cpu", sim_dt=DT)

            self.arm_model = model(
                ARM_MODELS,
                ["joint_pos_boom", "joint_pos_arm", "joint_pos_bucket", "carriage_pitch"],
                ["combined_cmd_lift", "combined_cmd_tilt", "combined_cmd_scoop"],
                [*ARM_JOINTS, "revolute_carriage_pitch"],
            )
            self.slew_model = model(SLEW_MODELS, ["joint_pos_slew"], ["combined_cmd_rotate"], [SLEW])
            self.guard = EndStopGuard(self.limits[1:4])
        self.reset()

    def reset(self):
        self.position = self.initial.copy()
        self.velocity = np.zeros_like(self.position)
        self._model_velocity = self.velocity
        if self.soil_gate is not None:
            self.soil_gate.reset()
        for model in (self.arm_model, self.slew_model):
            if model is not None:
                model.reset()
        if self.guard is not None:
            self.guard.reset()

    def arm_velocity(self, position, velocity, valves):
        # The dev checkpoint includes carriage pitch from the base IMU. The rigid base
        # has zero pitch and rate relative to its mount; only its three arm axes are driven.
        return self.arm_model.predict_velocity(np.append(position, 0), np.append(velocity, 0), valves)[:3]

    def step(self, command):
        """Advance exactly 10 ms, independent of rendering and wall-clock delays."""
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (4,) or not np.isfinite(command).all() or np.any(np.abs(command) > 1):
            raise ValueError("Expected four finite valve demands in [-1, 1], slew/lift/tilt/tool")
        started = time.perf_counter()
        velocity = command * [0.8, 0.5, 0.5, 0.5]
        if self.arm_model is not None:
            velocity[1:] = self.arm_velocity(self.position[1:], self._model_velocity[1:], command[1:])
        if self.slew_model is not None:
            velocity[:1] = self.slew_model.predict_velocity(self.position[:1], self._model_velocity[:1], command[:1])
        self.inference_ms.append((time.perf_counter() - started) * 1000)
        if not np.isfinite(velocity).all():
            raise FloatingPointError(f"Non-finite hydraulic prediction at step {self.steps}: {velocity}")
        self.peak_raw_velocity = max(self.peak_raw_velocity, float(np.max(np.abs(velocity))))
        self.velocity_clips += int(np.any(np.abs(velocity) > 2.0))
        velocity = np.clip(velocity, -2.0, 2.0)  # same bound as the actuator project's demo
        if self.guard is not None:
            velocity[1:4] = self.guard.apply(self.position[1:4], velocity[1:4], command[1:4])
        free = velocity
        if self.soil_gate is not None:
            velocity = self.soil_gate.apply(self.position, free)
        proposed = self.position + DT * velocity
        target = np.clip(proposed, self.limits[:, 0], self.limits[:, 1])
        at_limit = proposed != target
        self.limit_hits += int(np.any(at_limit))
        self.velocity = np.where(at_limit, 0, velocity)
        # Only the pressure gate keeps free-motion history. Limits and basin stops
        # retain their original feedback, including partial travel on a blocked axis.
        self._model_velocity = self.velocity if self.soil_gate is None else np.where(at_limit, 0, free)
        if self.contact is not None:
            accepted = self.contact.limit(self.position, target)
            blocked = accepted != target
            self.basin_contact_steps += int(np.any(blocked))
            # Feed the learned model the motion actually made during a partial contact step.
            self.velocity[blocked] = (accepted[blocked] - self.position[blocked]) / DT
            self._model_velocity[blocked] = self.velocity[blocked]
            target = accepted
        self.position = target
        self.steps += 1
        return self.position.copy()


class MotionWorker:
    """100 Hz worker with bounded catch-up; a render stall never changes model dt."""

    def __init__(self, motion, *, valve_source=None):
        self.motion = motion
        self.valve_source = valve_source
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.command = np.zeros(4)
        self.position = motion.position.copy()
        self.position_tick = motion.steps
        self.reset_pending = False
        self.error = None
        self.dropped_s = 0.0
        self.lateness_ms = deque(maxlen=10000)
        self.started = self.finished = None
        self.thread = threading.Thread(target=self._run, name="hydraulic-100hz", daemon=True)

    def start(self):
        self.started = time.perf_counter()
        self.thread.start()

    def _run(self):
        try:
            if self.motion.arm_model is not None:
                import torch

                # OpenMP's thread limit is local to the calling thread on Windows.
                torch.set_num_threads(1)
            due = time.perf_counter() + DT
            while not self.stop.is_set():
                if self.stop.wait(max(0, due - time.perf_counter())):
                    break
                now = time.perf_counter()
                late = max(0, now - due)
                self.lateness_ms.append(late * 1000)
                # Catch up ordinary frame jitter, but never replay seconds of old input.
                if late > 0.25:
                    self.dropped_s += late - 0.25
                    due = now - 0.25
                with self.lock:
                    command, reset = self.command.copy(), self.reset_pending
                    if reset:
                        self.position = self.motion.initial.copy()
                    self.reset_pending = False
                if reset:
                    self.motion.reset()
                    due = now
                # Check network command freshness on every control tick, even during a render stall.
                position = self.motion.step(self.valve_source() if self.valve_source is not None else command)
                with self.lock:
                    if not self.reset_pending:
                        self.position, self.position_tick = position, self.motion.steps
                due += DT
        except BaseException as error:
            self.error = error
        finally:
            self.finished = time.perf_counter()

    def sample(self, command=None, reset=False):
        return self.sample_timed(command, reset)[0]

    def sample_timed(self, command=None, reset=False):
        """Read the pose and its model time from the same worker snapshot."""
        if self.error is not None:
            raise RuntimeError("Hydraulic control worker failed") from self.error
        with self.lock:
            if command is not None:
                self.command = np.asarray(command, dtype=np.float32).copy()
            self.reset_pending |= reset
            position = self.motion.initial if self.reset_pending else self.position
            return position.copy(), self.position_tick * DT

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("Hydraulic worker did not stop")

    def report(self):
        elapsed = (self.finished or time.perf_counter()) - self.started if self.started else 0
        return {
            "model_dt_s": DT,
            "model_steps": self.motion.steps,
            "wall_s": elapsed,
            "simulated_s": self.motion.steps * DT,
            "achieved_hz": self.motion.steps / elapsed if elapsed else 0,
            "dropped_wall_s": self.dropped_s,
            "inference_ms": percentiles(self.motion.inference_ms),
            "scheduling_lateness_ms": percentiles(self.lateness_ms),
            "velocity_clip_steps": self.motion.velocity_clips,
            "joint_limit_steps": self.motion.limit_hits,
            "basin_contact_steps": self.motion.basin_contact_steps,
            "soil_load": self.motion.soil_gate.report() if self.motion.soil_gate is not None else None,
            "peak_raw_velocity_rad_s": self.motion.peak_raw_velocity,
            "error": repr(self.error) if self.error else None,
        }


class SteppedWorker(MotionWorker):
    """MotionWorker without its thread, for scripted collection: each sample advances exactly one camera frame
    of model time, however long the frame took to render. The valves get each command ``delay`` ticks late,
    with Gaussian ``noise`` on the open ones; both are set per episode."""

    def __init__(self, motion, fps):
        super().__init__(motion)
        self.fps, self.frames = fps, 0
        self.delay, self.noise, self.rng = 0, 0.0, np.random.default_rng()
        self.queue = deque()

    def start(self):
        self.started = time.perf_counter()

    def sample_timed(self, command=None, reset=False):
        if reset:
            self.motion.reset()
            self.queue.clear()
        else:
            command = np.zeros(4) if command is None else np.asarray(command, dtype=float)
            command = np.clip(command + self.rng.normal(0, self.noise, 4) * (command != 0), -1, 1)
            self.frames += 1
            ticks = int(self.frames / (self.fps * DT)) - int((self.frames - 1) / (self.fps * DT))
            for _ in range(ticks):
                self.queue.append(command)
                self.motion.step(self.queue.popleft() if len(self.queue) > self.delay else np.zeros(4))
        self.finished = time.perf_counter()
        return self.motion.position.copy(), self.motion.steps * DT


def percentiles(values):
    return dict(zip(("median", "p95", "max"), map(float, np.percentile(list(values), [50, 95, 100])))) if values else {}


class SceneJoints:
    """USD joint-frame forward kinematics for the four physical revolute joints."""

    def __init__(self, stage):
        from camera_calibration.usd_cameras import ROBOT

        from pxr import UsdGeom, UsdPhysics

        self.stage, self.ops, self.joints = stage, {}, []
        self.root = ROBOT
        self.refresh_base()
        cache = UsdGeom.XformCache()
        self.initial = np.zeros(len(JOINTS))
        self.limits = np.empty((len(JOINTS), 2))
        for name in (*JOINTS, "fix_tool"):
            joint = UsdPhysics.Joint.Get(stage, f"{ROBOT}/Joints/{name}")
            if not joint:
                raise ValueError(f"Missing scene joint: {name}")
            parent, child = str(joint.GetBody0Rel().GetTargets()[0]), str(joint.GetBody1Rel().GetTargets()[0])
            frames = []
            for pos, quat in (
                (joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                (joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()),
            ):
                frame = np.eye(4)
                frame[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
                frame[:3, 3] = pos
                frames.append(frame)
            axis, index = None, None
            if name in JOINTS:
                index = JOINTS.index(name)
                revolute = UsdPhysics.RevoluteJoint(joint)
                axis = np.eye(3)["XYZ".index(revolute.GetAxisAttr().Get())]
                p = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))).T
                c = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(child))).T
                relative = np.linalg.inv(p @ frames[0]) @ c @ frames[1]
                self.initial[index] = Rotation.from_matrix(relative[:3, :3]).as_rotvec() @ axis
                self.limits[index] = np.deg2rad(
                    [revolute.GetLowerLimitAttr().Get(), revolute.GetUpperLimitAttr().Get()]
                )
            self.joints.append((parent, child, frames[0], np.linalg.inv(frames[1]), axis, index))

    def refresh_base(self):
        """Read the machine's placement again, after it was moved in USD."""
        from pxr import UsdGeom

        cache = UsdGeom.XformCache()
        root = self.stage.GetPrimAtPath(self.root)
        self.root_inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(root)).T)
        self.base = np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(f"{self.root}/lower_carriage"))).T

    def world_transforms(self, position):
        world = {f"{self.root}/lower_carriage": self.base}
        for parent, child, parent_frame, child_inverse, axis, index in self.joints:
            rotation = np.eye(4)
            if index is not None:
                rotation[:3, :3] = Rotation.from_rotvec(axis * position[index]).as_matrix()
            world[child] = world[parent] @ parent_frame @ rotation @ child_inverse
        return world

    def transforms(self, position):
        world = self.world_transforms(position)
        return {child: (self.root_inverse @ world[child]).T for _, child, *_ in self.joints}

    def apply(self, position):
        from scene_motion import apply_transforms

        apply_transforms(self.stage, self.transforms(position), self.ops)


class Gamepad:
    """Same valve signs/stick assignment as Isaac-hydraulic-actuator/sim.py."""

    def __init__(self):
        import omni.appwindow

        from kit_input import KitInput, apply_deadzone

        self.window = omni.appwindow.get_default_app_window()
        self.source = KitInput(self.window)
        self.deadzone = apply_deadzone
        self.previous_reset = False

    def read(self):
        s = self.source
        s.gamepad = self.window.get_gamepad(0)  # allow connecting the controller after launch
        axes = [-s.stick("left_x"), s.stick("right_y"), -s.stick("left_y"), -s.stick("right_x")]
        command = np.array([self.deadzone(value, GAMEPAD_DEADZONE) for value in axes])
        down = s.button("b") or s.key("r")
        reset, self.previous_reset = down and not self.previous_reset, down
        return command, reset
