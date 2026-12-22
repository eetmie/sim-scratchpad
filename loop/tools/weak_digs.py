"""Find and film the expert's weak scoops: the load in the bucket after every lift, and what the cut did.

    /home/joel/IsaacLab/.venv/bin/python loop/tools/weak_digs.py stats --seed 520000 --minutes 20 --out FILE.jsonl
    /home/joel/IsaacLab/.venv/bin/python loop/tools/weak_digs.py film --seed 1 --episode 4 --below 450 --out DIR

``stats`` runs without Isaac Sim. ``film`` repeats one episode's scene (runs of one seed differ a little) at 3x until
the container gets less than --below ml, and keeps the fullest run too.
"""

import argparse
import json
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


def load_ml(sand):
    from scene_sand import _CAVITY, HALF_WIDTH

    soil, bucket = sand.soil, np.asarray(sand.previous_transform)
    active = soil.active != 0
    local = (np.c_[soil.positions[active], np.ones(int(active.sum()))] @ np.linalg.inv(bucket))[:, :3]
    inside = (np.abs(local[:, 0]) <= HALF_WIDTH) & (local[:, 1:] @ _CAVITY[:, :2].T + _CAVITY[:, 2] <= 0).all(1)
    return float(soil.volumes[active][inside].sum()) * 1e6


class Session:
    def __init__(self, stage, seed, cycles=2, config=None, backend="pbd"):
        from dig_expert import DigExpert
        from hydraulic_motion import DT, SteppedWorker
        from launch_3dgs import create_motion, parse_arguments
        from scene_sand import BUCKET_PATH, SandController

        self.DT, self.bucket = DT, BUCKET_PATH
        self.sand = SandController(stage, gamepad=True, seed=seed, config=config, backend=backend)
        self.rig, threaded, _ = create_motion(
            parse_arguments(["--mode", "gamepad", "--headless", "--frames", "1"]), stage, lambda: (None, False), None,
            self.sand)
        self.worker = SteppedWorker(threaded.motion, 30)
        self.motion = self.worker.motion
        self.motion.soil_gate.feedback.clock = lambda: self.motion.steps * DT
        self.requests = deque()
        self.expert = DigExpert(stage, self.rig, self.worker, self.sand, self.requests, cycles=cycles, seed=seed)

    def episode(self, on_frame=None):
        """One episode from a fresh bed; (result, one row per cycle)."""
        expert, rows, seen, previous = self.expert, [], None, None
        planned = None  # the plan whose cut is being measured, with the sand as it was before it
        self.worker.sample_timed(None, True)
        self.sand.reset()
        while True:
            command, _ = expert()
            if self.requests:
                return {**expert.result, "outcome": self.requests.popleft()}, rows
            position, now = self.worker.sample_timed(command, False)
            if previous is not None:
                self.sand.update(now - previous, self.rig.world_transforms(position)[self.bucket].T, publish=False)
            previous = now
            plan = expert.plan
            phase = plan.phases[plan.phase][0] if plan is not None and not plan.done else "plan"
            if plan is not None and plan is not planned:
                planned, before = plan, self.sand.soil.height.copy()
                deepest, floor, begun = 0.0, 1.0, now
            if plan is not None and phase in ("penetrate", "scoop", "curl"):
                from scene_sand import CUT_EDGE

                matrix = self.rig.world_transforms(position)[self.bucket]
                teeth, soil = matrix[:3, :3] @ CUT_EDGE + matrix[:3, 3], self.sand.soil
                ix, iy = np.clip(((teeth[:2] - soil.origin) / soil.cfg.cell).astype(int), 0, soil.n - 1)
                deepest = max(deepest, float(before[iy, ix] - teeth[2]))
                floor = min(floor, float(teeth[2] - soil.base[iy, ix]))
            if phase == "swing" and seen is not plan:
                seen = plan
                rows.append({"cycle": expert.cycle, "load_ml": round(load_ml(self.sand)), "reliefs": plan.reliefs,
                             "lift_deg": round(float(np.degrees(abs(plan.lift_offset))), 1), "stalls": plan.stalls,
                             "entry_over_rim_m": round(plan.entry - plan.rim, 3), "deepest_cm": round(100 * deepest, 1),
                             "floor_cm": round(100 * floor, 1), "seconds": round(now - begun, 1),
                             "soil": {k: round(float(v), 2) for k, v in self.sand.parameters.items()}})
            if on_frame is not None:
                on_frame(phase, now)


def stats(args):
    from dig_expert import AutoDig
    from pxr import Usd

    if args.depth:
        AutoDig.__init__.__kwdefaults__["depth"] = args.depth

    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    for path in ("/World/excavator_bucket", "/World/container"):
        stage.Load(path)
    stage.SetEditTarget(stage.GetSessionLayer())
    session, args.out = Session(stage, args.seed, config=args.sand), Path(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as file:
        while session.motion.steps * session.DT < args.minutes * 60:
            result, rows = session.episode()
            print(json.dumps(result), flush=True)
            for row in rows:
                file.write(json.dumps({**row, "outcome": result["outcome"]}) + "\n")
            file.flush()


def film(args):
    import cv2

    from launch_3dgs import create_app

    app = create_app(True)
    try:
        import omni.replicator.core as rep
        import omni.usd
        from auto_dig import EXPERT_VIEW
        from pxr import Gf, UsdGeom

        context = omni.usd.get_context()
        context.open_stage(str(ROOT / "demo_env.usd"))
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        app.reset_render_settings()
        camera = UsdGeom.Camera.Define(stage, "/AutoDigCamera")
        camera.CreateFocalLengthAttr(18.0)
        camera.CreateClippingRangeAttr((0.01, 100.0))
        eye, target = EXPERT_VIEW
        camera.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
        product = rep.create.render_product("/AutoDigCamera", (960, 720), force_new=True)
        color = rep.annotators.get("LdrColor", device="cpu")
        color.attach(product.path)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        session = Session(stage, args.seed)
        expert, sand = session.expert, session.sand
        sand_rng = sand._rng
        for _ in range(args.episode):  # draw what the earlier episodes drew
            sand.reset()
            for _ in range(expert.cycles):
                expert.rng.permutation(4)
            expert.randomize()
        states = expert.rng.bit_generator.state, sand_rng.bit_generator.state
        for run in range(args.runs):
            expert.rng.bit_generator.state, sand_rng.bit_generator.state = states
            path, frames = out / f"run{run}.mp4", [0]
            writer = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "960x720", "-r", "30",
                 "-i", "-", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

            def on_frame(phase, now):
                frames[0] += 1
                if frames[0] % 3:
                    return
                session.rig.apply(session.motion.position)
                sand.publish()
                for _ in range(200):
                    rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=False)
                    image = np.asarray(color.get_data())
                    if image.shape == (720, 960, 4):
                        break
                bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
                plan = expert.plan
                relief = f"  boom relief {np.degrees(abs(plan.lift_offset)):.1f} deg" if plan and plan.reliefs else ""
                cv2.putText(bgr, f"scoop {expert.cycle + 1}/{expert.cycles}  {phase}  in bucket {load_ml(sand):.0f} ml"
                            f"{relief}  (3x)", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                writer.stdin.write(bgr.tobytes())

            # The episode ends by drawing the next scene, so put this one back for the next run.
            placed = {p: expert.authored[p] for p in expert.authored}
            before = {str(op.GetAttr().GetPath()): op.Get() for p in placed for op in placed[p][0].values()}
            result, rows = session.episode(on_frame)
            writer.stdin.close()
            writer.wait()
            print("RUN", run, json.dumps({**result, "rows": rows}), flush=True)
            for name, value in before.items():
                stage.GetAttributeAtPath(name).Set(value)
            session.rig.refresh_base()
            if session.motion.contact is not None:
                from world_contact import WorldColliders

                session.motion.contact.obstacles = WorldColliders(stage)
            if result["container_ml"] < args.below:
                break
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("stats", "film"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--below", type=float, default=450)
    parser.add_argument("--depth", type=float, help="Deepest cut to plan instead of the expert's own [m] (stats)")
    parser.add_argument("--sand", help="A sand config with the settings to change (stats)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    (stats if args.what == "stats" else film)(args)


if __name__ == "__main__":
    main()
