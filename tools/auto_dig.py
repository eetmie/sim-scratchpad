"""Scripted scoop along a real dig's teeth path, through the valve interface, for videos and batch trials over sand settings.

Run from this checkout in the Isaac Lab Python environment:

    uv run --no-sync python tools/auto_dig.py --seed 3 --video logs/auto_dig/seed3.mp4
    uv run --no-sync python tools/auto_dig.py --trials 200 --out logs/auto_dig/trials.jsonl

A trial needs no Isaac Sim application; only ``--video`` starts one. The digger sees joint angles
and commands the four valves, so the learned hydraulics and the sand load slow it like an operator.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FRAME_TICKS = 3  # 100 Hz control ticks per 30 ms sand frame, as in the live viewer
DEAD_VALVE = 0.30  # the learned arm valves barely move below this opening
VIDEO_VIEW = ((-0.12, 0.30, 0.50), (0.55, 0.03, -0.06))


# One real teleoperated scoop, replayed through this scene's kinematics: teeth travel towards the machine [m],
# depth as a share of the deepest point, and bucket floor angle below horizontal [deg]. The teeth are
# deepest just after entry and rise while the bucket curls; this is an arc, not a flat-bottomed drag.
REAL_SCOOP = ((0.035, 0.92, 36), (0.06, 0.76, 26), (0.10, 0.73, 15), (0.14, 0.67, 3), (0.17, 0.59, -5),
              (0.21, 0.57, -6), (0.255, 0.38, -15), (0.27, 0.13, -25))


class AutoDig:
    """Follow a real scoop's teeth path below the local sand surface, then curl, lift, swing and dump."""

    def __init__(self, rig, surface=None, *, reach=0.09, depth=0.06, floor_clearance=0.012, swing_deg=28.0):
        """``surface(xy)`` gives the sand height; ``depth`` is the deepest cut below it [m]."""
        from scene_sand import BUCKET_PATH, CUT_EDGE, DEPTH, PIT_CENTER, rim_height

        self.rig, self.bucket, self.edge = rig, BUCKET_PATH, CUT_EDGE
        base = rig.base[:3, 3]
        offset = PIT_CENTER - base[:2]
        self.azimuth, centre = math.atan2(offset[1], offset[0]), float(np.hypot(*offset))
        rim = float(rim_height(PIT_CENTER))
        self.rim, self.bottom = rim, rim - DEPTH + floor_clearance
        far = centre + reach

        def cut(travel, below):  # height of a point cut ``below`` the sand there, never into the pit floor
            # Measure from the highest sand within 3 cm along the path, so a ridge between two
            # path points is not cut deeper than asked.
            heading = np.array((math.cos(self.azimuth), math.sin(self.azimuth)))
            sand = rim if surface is None else max(
                float(surface(base[:2] + (far - travel + step) * heading)) for step in np.linspace(-0.03, 0.03, 7))
            return max(sand - below, self.bottom)

        self.entry = cut(0, 0)
        # (radius, height, bucket floor angle below horizontal [deg], swing [deg]); the teeth lead when it is steep.
        task = [
            ("approach", [(far, self.entry + 0.08, 55, 0)]),
            ("penetrate", [(far, self.entry + 0.02, 55, 0), (far - 0.02, cut(0.02, depth), 45, 0)]),
            ("scoop", [(far - travel, cut(travel, share * depth), angle, 0) for travel, share, angle in REAL_SCOOP]),
        ]
        guess = rig.initial.copy()
        self.phases, self.ik_error = [], 0.0
        for name, points in task:
            targets = []
            for point in points:
                guess, error = self._solve(point, guess)
                self.ik_error = max(self.ik_error, error)
                targets.append(guess.copy())
            self.phases.append((name, targets))
        # The rest is one joint at a time, as an operator does it: curl the bucket shut and leave it,
        # raise the boom, swing, open the bucket, and go back to the start.
        limits = rig.limits
        curl = guess.copy()
        curl[3] = min(curl[3] + math.radians(self.teeth(curl)[1] + 75), limits[3, 1])
        lift = curl.copy()
        lift[1] = least_squares(lambda boom: self.teeth(np.array((lift[0], boom[0], *lift[2:])))[0][2] - (rim + 0.20),
                                lift[1], bounds=(limits[1, 0], limits[1, 1])).x[0]
        swing = lift.copy()
        swing[0] += math.radians(swing_deg)
        dump = swing.copy()
        dump[3] = max(dump[3] - math.radians(60 - self.teeth(dump)[1]), limits[3, 0])
        self.phases += [("curl", [curl]), ("lift", [lift]), ("swing", [swing]), ("dump", [dump]),
                        ("return", [self.phases[0][1][0]])]
        self.reset()

    def teeth(self, position):
        """World position of the cutting edge and its floor angle below horizontal [deg]."""
        matrix = self.rig.world_transforms(position)[self.bucket]
        floor = matrix[:3, 1]
        return matrix[:3, :3] @ self.edge + matrix[:3, 3], math.degrees(math.atan2(-floor[2], np.hypot(*floor[:2])))

    def _solve(self, point, guess):
        radius, height, angle, swing = point
        heading = self.azimuth + math.radians(swing)
        base = self.rig.base[:3, 3]
        goal = np.array((base[0] + radius * math.cos(heading), base[1] + radius * math.sin(heading), height))
        slew = guess[0] + (heading - self.azimuth) - (self._swing if hasattr(self, "_swing") else 0.0)

        def residual(arm):
            position, floor = self.teeth(np.array((slew, *arm)))
            return (*(position - goal), 0.002 * (floor - angle))

        limits = self.rig.limits[1:]
        if not hasattr(self, "_swing"):  # find the slew angle that points the teeth along the pit heading
            def aim(q):
                position, floor = self.teeth(q)
                return (*(position - goal), 0.002 * (floor - angle))
            lower = np.array((-math.pi, *limits[:, 0])); upper = np.array((math.pi, *limits[:, 1]))
            start = np.clip(np.array((self.azimuth, *guess[1:])), lower + 1e-3, upper - 1e-3)
            solution = least_squares(aim, start, bounds=(lower, upper))
            self._swing = 0.0
            self._slew0 = solution.x[0]
            result = solution.x
        else:
            slew = self._slew0 + math.radians(swing)
            solution = least_squares(residual, np.clip(guess[1:], limits[:, 0] + 1e-3, limits[:, 1] - 1e-3),
                                     bounds=(limits[:, 0], limits[:, 1]))
            result = np.array((slew, *solution.x))
        return result, float(np.linalg.norm(self.teeth(result)[0] - goal))

    def reset(self):
        self.phase = self.index = self.ticks = 0
        self._moving = np.ones(4, dtype=bool)
        self.timeouts, self.phase_ticks = [], {}

    @property
    def done(self):
        return self.phase >= len(self.phases)

    def command(self, position):
        """Valve demands slew/lift/tilt/tool in [-1, 1] for the current joint angles."""
        if self.done:
            return np.zeros(4)
        name, targets = self.phases[self.phase]
        error = targets[self.index] - position
        last = self.index == len(targets) - 1
        self.ticks += 1
        # A phase that the sand stalls is abandoned after its time budget, so a trial reports the struggle and still ends.
        reached = np.abs(error).max() < 0.03
        if reached or self.ticks > 600 + 150 * len(targets):
            if not last and reached:
                self.index += 1
            else:
                if not reached:
                    self.timeouts.append(name)
                self.phase_ticks[name] = self.ticks
                self.phase, self.index, self.ticks = self.phase + 1, 0, 0
            return self.command(position)
        # A joint coasts up to a degree after its valve closes. Open the valve just past its dead zone
        # near the target, and once a joint has arrived leave it alone until it is clearly off again;
        # a stiff gain with a tight band made the loaded bucket bounce around every target.
        self._moving = np.abs(error) > np.where(self._moving, 0.01, 0.02)
        valves = np.where(self._moving, np.sign(error) * np.clip(DEAD_VALVE + 2.0 * np.abs(error), 0, 1), 0.0)
        valves[0] = np.clip(2.0 * error[0], -1, 1)  # the slew has no dead zone
        return valves


def trial(stage, *, seed=None, config=None, device=None, on_frame=None, backend="pbd"):
    """Run one scoop on a fresh sand bed and report what the sand let the machine do."""
    from hydraulic_motion import DT
    from launch_3dgs import create_motion, parse_arguments
    from scene_sand import BUCKET_PATH, SandController, rim_height

    options = {"config": config, "seed": seed}
    sand = SandController(stage, device=device, gamepad=True, backend=backend,
                          **{name: value for name, value in options.items() if value is not None})
    try:
        rig, worker, _ = create_motion(
            parse_arguments(["--mode", "gamepad", "--headless", "--frames", "1"]), stage, None, None, sand)
        motion = worker.motion
        motion.soil_gate.feedback.clock = lambda: motion.steps * DT
        sand.reset()
        soil = sand.soil
        bed = soil.height.copy()

        def surface(xy):  # the bed before the dig
            ix, iy = np.clip(((xy - soil.origin) / soil.cfg.cell).astype(int), 0, soil.n - 1)
            return bed[iy, ix]

        digger = AutoDig(rig, surface)
        deepest, carried, phase = 0.0, 0.0, None
        while not digger.done and motion.steps < 12000:
            for _ in range(FRAME_TICKS):
                motion.step(digger.command(motion.position))
            sand.update(FRAME_TICKS * DT, rig.world_transforms(motion.position)[BUCKET_PATH].T, publish=False)
            name = digger.phases[digger.phase][0] if not digger.done else "done"
            if name in ("penetrate", "scoop"):
                teeth = digger.teeth(motion.position)[0]
                deepest = max(deepest, float(surface(teeth[:2]) - teeth[2]))
            if phase == "swing" and name != "swing":  # sand still in the raised bucket after the swing
                active = soil.active != 0
                grains = soil.positions[active]
                raised = grains[:, 2] > rim_height(grains[:, :2]) + 0.05
                carried = float(soil.volumes[active][raised].sum() * 1e6)
            phase = name
            if on_frame is not None:
                on_frame(rig, motion, sand, name)
        cut = np.maximum(bed - soil.height, 0)[soil.block]
        gate = motion.soil_gate.report()
        return {
            "seed": seed, "soil": sand.parameters, "terrain": sand.sampled.get("terrain"),
            "finished": digger.done, "seconds": motion.steps * DT, "timeouts": digger.timeouts,
            "phase_seconds": {name: ticks * DT for name, ticks in digger.phase_ticks.items()},
            "ik_error_mm": digger.ik_error * 1000,
            "deepest_below_surface_mm": deepest * 1000,
            "cut_ml": float(cut.sum(dtype=np.float64) * soil.cfg.cell**2 * 1e6), "carried_ml": carried,
            "peak_torque_nm": gate["peak_abs_torque_nm"], "min_speed_factor": gate["min_speed_factor"],
            "volume_drift_ml": abs(soil.volume() - soil.initial_volume) * 1e6,
        }
    finally:
        sand.close()


def record(path, seed, config, size=(960, 720)):
    """Render one trial from a fixed overview camera into an MP4."""
    import cv2

    from launch_3dgs import create_app

    app = create_app(True)
    try:
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        context = omni.usd.get_context()
        if not context.open_stage(str(ROOT / "demo_env.usd")):
            raise RuntimeError("Could not open demo_env.usd")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        app.reset_render_settings()
        camera = UsdGeom.Camera.Define(stage, "/AutoDigCamera")
        camera.CreateFocalLengthAttr(18.0)
        camera.CreateClippingRangeAttr((0.01, 100.0))
        eye, target = VIDEO_VIEW
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
        product = rep.create.render_product("/AutoDigCamera", size, force_new=True)
        color = rep.annotators.get("LdrColor", device="cpu")
        color.attach(product.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The environment's OpenCV has no MP4 encoder; pipe raw frames to the system ffmpeg.
        writer = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(1 / (2 * FRAME_TICKS * 0.01)), "-i", "-", "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE)
        frames = [0]

        def on_frame(rig, motion, sand, phase):
            frames[0] += 1
            if frames[0] % 2:
                return
            rig.apply(motion.position)
            sand.publish()
            image = None
            for _ in range(200):  # the first frames arrive before the host buffer exists
                rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=False)
                image = np.asarray(color.get_data())
                if image.shape == (size[1], size[0], 4):
                    break
            else:
                raise RuntimeError("The video camera did not render")
            bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
            cv2.putText(bgr, f"{phase}  {motion.steps * 0.01:5.1f} s", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
            writer.stdin.write(bgr.tobytes())

        try:
            report = trial(stage, seed=seed, config=config, on_frame=on_frame)
        finally:
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("ffmpeg could not write the video")
        # Closing Kit ends the process, so report first.
        print(json.dumps({key: value for key, value in report.items() if key != "terrain"}), flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()  # closing Kit exits the process before Python would report it
        raise
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, help="Random terrain and soil for a single trial, or the first of --trials.")
    parser.add_argument("--sand-config", type=Path)
    parser.add_argument("--video", type=Path, help="Render this one trial to an MP4 (starts Isaac Sim).")
    parser.add_argument("--trials", type=int, default=1, help="Seeds seed, seed+1, ... each on a fresh bed.")
    parser.add_argument("--out", type=Path, help="Append one JSON line per trial.")
    parser.add_argument("--device", help="Warp soil device, e.g. cpu or cuda:0.")
    parser.add_argument("--soil-backend", choices=("pbd", "mpm"), default="pbd")
    args = parser.parse_args()
    if args.video:
        record(args.video, args.seed, args.sand_config)
    else:
        from pxr import Usd

        reports = []
        for index in range(args.trials):
            stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
            stage.Load("/World/excavator_bucket")
            stage.SetEditTarget(stage.GetSessionLayer())
            seed = None if args.seed is None and args.trials == 1 else (args.seed or 0) + index
            reports.append(trial(stage, seed=seed, config=args.sand_config, device=args.device,
                                 backend=args.soil_backend))
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("a") as stream:
                    stream.write(json.dumps(reports[-1]) + "\n")
            summary = {key: reports[-1][key] for key in ("seed", "finished", "seconds", "timeouts",
                                                         "deepest_below_surface_mm", "cut_ml", "carried_ml")}
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
