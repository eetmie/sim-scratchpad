"""Scripted scoop along a real dig's teeth path, through the valve interface, for videos and batch trials over sand settings.

Run from this checkout in the Isaac Lab Python environment:

    uv run --no-sync python tools/auto_dig.py --seed 3 --video logs/auto_dig/seed3.mp4
    uv run --no-sync python tools/auto_dig.py --trials 200 --out logs/auto_dig/trials.jsonl

A trial needs no Isaac Sim application; only ``--video`` starts one. The digger sees joint angles
and commands the four valves, so the learned hydraulics and the sand load slow it like an operator.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dig_expert import AutoDig  # noqa: E402

FRAME_TICKS = 3  # 100 Hz control ticks per 30 ms sand frame, as in the live viewer
VIDEO_VIEW = ((-0.12, 0.30, 0.50), (0.55, 0.03, -0.06))
EXPERT_VIEW = ((0.95, 0.85, 0.80), (0.25, 0.30, -0.05))  # pit and container both in view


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


def expert_session(stage, *, seed=None, minutes=3.0, cycles=10, config=None, on_frame=None, variety=None,
                   backend="pbd"):
    """Run DigExpert episodes as launch_3dgs --expert does, without ROS, for ``minutes`` of model time."""
    from collections import deque

    from dig_expert import DigExpert
    from hydraulic_motion import DT, SteppedWorker
    from launch_3dgs import create_motion, parse_arguments
    from scene_sand import BUCKET_PATH, SandController

    seed = int(np.random.default_rng().integers(1 << 31)) if seed is None else seed
    sand = SandController(stage, gamepad=True, seed=seed, backend=backend, **({"config": config} if config else {}))
    try:
        rig, threaded, _ = create_motion(parse_arguments(["--mode", "gamepad", "--headless", "--frames", "1"]), stage,
                                         lambda: (None, False), None, sand)
        worker = SteppedWorker(threaded.motion, 30)
        motion = worker.motion
        motion.soil_gate.feedback.clock = lambda: motion.steps * DT
        requests = deque()
        expert = DigExpert(stage, rig, worker, sand, requests, cycles=cycles, seed=seed)
        if variety:
            expert.vary(**variety)
        reports, episode, previous = [], 0, None
        while motion.steps * DT < minutes * 60:
            command, _ = expert()
            reset = bool(requests)
            if reset:
                reports.append({"episode": episode, "outcome": requests.popleft(), **expert.result,
                                "scene": expert.sampled["scene"]})
                print(json.dumps({key: reports[-1][key] for key in ("episode", "outcome", "container_ml",
                                                                     "timeouts", "stalls", "boom_reliefs",
                                                                     "unclear_plans")}), flush=True)
                episode += 1
            position, model_time = worker.sample_timed(command, reset)
            if reset or previous is None:
                sand.reset()
            else:
                sand.update(model_time - previous, rig.world_transforms(position)[BUCKET_PATH].T, publish=False)
            previous = model_time
            if on_frame is not None:
                phase = expert.plan.phases[expert.plan.phase][0] if expert.plan and not expert.plan.done else "plan"
                on_frame(rig, motion, sand, f"episode {episode}  cycle {expert.cycle + 1}/{cycles}  {phase}")
        return reports
    finally:
        sand.close()


def record(path, seed, config, size=(960, 720), *, minutes=None, cycles=10, speed=10, variety=None, backend="pbd",
           infrared=False):
    """Render one trial, or ``minutes`` of expert episodes at ``speed`` times real time, into an MP4.

    ``infrared`` puts the arm and cabin cameras' infrared pictures beside the overview.
    """
    import cv2

    from launch_3dgs import create_app

    app = create_app(True, synchronized_cameras=True)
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
        eye, target = VIDEO_VIEW if minutes is None else EXPERT_VIEW
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
        product = rep.create.render_product("/AutoDigCamera", size, force_new=True)
        color = rep.annotators.get("LdrColor", device="cpu")
        color.attach(product.path)
        views = None
        if infrared:
            from ir_views import IRViews

            views = IRViews(stage, 640)
        side = size[1] // 2 * 4 // 3 if infrared else 0  # two 4:3 pictures over each other
        path.parent.mkdir(parents=True, exist_ok=True)
        # The environment's OpenCV has no MP4 encoder; pipe raw frames to the system ffmpeg.
        writer = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0] + side}x{size[1]}",
             "-r", str(1 / (2 * FRAME_TICKS * 0.01) if minutes is None else 30), "-i", "-",
             "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE)
        frames = [0]

        def on_frame(rig, motion, sand, phase):
            frames[0] += 1
            if frames[0] % (2 if minutes is None else speed):
                return
            rig.apply(motion.position)
            sand.publish()
            image = None
            for _ in range(200):  # the first frames arrive before the host buffer exists
                rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=False)
                image = np.asarray(color.get_data())
                if image.shape == (size[1], size[0], 4) and (views is None or views.read()):
                    break
            else:
                raise RuntimeError("The video camera did not render")
            bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
            label = f"{phase}  {motion.steps * 0.01:5.1f} s" + ("" if minutes is None else f"  ({speed}x)")
            cv2.putText(bgr, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if views is not None:
                small = [cv2.resize(views.images[name], (side, size[1] // 2), interpolation=cv2.INTER_AREA)
                         for name in ("arm", "cabin")]
                bgr = np.hstack((bgr, cv2.cvtColor(np.vstack(small), cv2.COLOR_GRAY2BGR)))
            writer.stdin.write(bgr.tobytes())

        try:
            if minutes is None:
                report = trial(stage, seed=seed, config=config, on_frame=on_frame, backend=backend)
            else:
                report = {"episodes": expert_session(stage, seed=seed, minutes=minutes, cycles=cycles, config=config,
                                                     variety=variety, on_frame=on_frame, backend=backend)}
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
    parser.add_argument("--soil-backend", choices=("pbd", "mpm", "mpm-explicit"), default="pbd")
    parser.add_argument("--expert-minutes", type=float,
                        help="Run the dig-carry-pour expert over random episodes for this much model time; "
                             "with --video, render it at 10x.")
    parser.add_argument("--cycles", type=int, default=10, help="Expert dig cycles per episode.")
    parser.add_argument("--ir", action="store_true", help="With --video: the arm and cabin infrared pictures beside it.")
    parser.add_argument("--variety", type=json.loads, help="DigExpert.vary settings for the expert video, as JSON")
    args = parser.parse_args()
    if args.video:
        record(args.video, args.seed, args.sand_config, minutes=args.expert_minutes, cycles=args.cycles,
               variety=args.variety, backend=args.soil_backend, infrared=args.ir)
    elif args.expert_minutes:
        from pxr import Usd

        stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
        for path in ("/World/excavator_bucket", "/World/container"):
            stage.Load(path)
        stage.SetEditTarget(stage.GetSessionLayer())
        reports = expert_session(stage, seed=args.seed, minutes=args.expert_minutes, cycles=args.cycles,
                                 config=args.sand_config, variety=args.variety, backend=args.soil_backend)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text("".join(json.dumps(report) + "\n" for report in reports))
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
