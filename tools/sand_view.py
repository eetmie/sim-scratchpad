"""Render the sand headless after an optional random start and scripted dig, without ROS or a gamepad.

Run from this checkout in the Isaac Lab Python environment, for example
``uv run --no-sync python tools/sand_view.py --seed 3 --dig --out logs/sand_view``.
It writes one PNG per view plus the soil grid heights, so sand looks can be compared by eye.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

# Free cameras as (position, target) in stage metres; "photo" resembles the phone reference pictures.
VIEWS = {
    "photo": ((-0.12, 0.30, 0.50), (0.55, 0.03, -0.06)),
    "close": ((0.18, -0.22, 0.22), (0.55, 0.06, -0.04)),
    "top": ((0.52, 0.06, 0.95), (0.521, 0.06, 0.0)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "logs/sand_view")
    parser.add_argument("--seed", type=int, help="Random terrain and soil from the sand config.")
    parser.add_argument("--sand-config", type=Path)
    parser.add_argument("--dig", action="store_true",
                        help="Dig and dump one scoop with the compare_soil_load valve stroke before rendering.")
    parser.add_argument("--views", nargs="+", default=["photo", "close", "top", "cabin", "arm"],
                        choices=[*VIEWS, "cabin", "arm", "perspective"])
    parser.add_argument("--size", type=int, nargs=2, default=(960, 720), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--ir-width", type=int, default=640, help="Also save the calibrated IR views; 0 skips them.")
    parser.add_argument("--set", nargs="+", default=[], metavar="PRIM.ATTRIBUTE=JSON", dest="overrides",
                        help="Try USD attribute values for this run, e.g. /Environment/kattovalo_simple.inputs:intensity=9000.")
    parser.add_argument("--rebuild-material", action="store_true",
                        help="Re-author the sand materials from the current code for this run; the scene file is untouched.")
    parser.add_argument("--save", action="store_true",
                        help="Write the current code's sand materials and any --set values into demo_env.usd and exit.")
    args = parser.parse_args()

    from launch_3dgs import create_app, create_motion, parse_arguments, save_snapshot

    def restyle(stage):
        """Re-author the sand materials from the current code."""
        from pxr import UsdGeom

        from sand_texture import create_sand_material
        from scene_sand import PIT_PATH, configure_grains

        texture = stage.GetPrimAtPath(f"{PIT_PATH}/Material/ColorTexture").GetAttribute("inputs:file").Get()
        create_sand_material(stage, f"{PIT_PATH}/Material", texture.path)
        configure_grains(stage, UsdGeom.Points.Get(stage, f"{PIT_PATH}/MovingGrains"))

    def apply_overrides(stage):
        for override in args.overrides:
            target, value = override.split("=", 1)
            path, name = target.split(".", 1)
            attribute = stage.GetPrimAtPath(path).GetAttribute(name)
            if not attribute:
                raise ValueError(f"No attribute {target}")
            value = json.loads(value)
            attribute.Set(type(attribute.Get())(*value) if isinstance(value, list) else value)

    if args.save:  # without Kit, which would also write its own render settings into the file
        from pxr import Usd

        stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
        restyle(stage)
        apply_overrides(stage)
        stage.GetRootLayer().Save()
        print("Saved the sand materials and --set values to demo_env.usd")
        return
    app = create_app(True, synchronized_cameras=True)
    try:
        import omni.usd
        from omni.kit.viewport.utility import get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        from camera_calibration.usd_cameras import cameras
        from scene_sand import BUCKET_PATH, SandController

        context = omni.usd.get_context()
        if not context.open_stage(str(ROOT / "demo_env.usd")):
            raise RuntimeError("Could not open demo_env.usd")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if args.rebuild_material:
            restyle(stage)
        apply_overrides(stage)
        app.reset_render_settings()
        viewport = get_active_viewport()
        viewport.resolution = tuple(args.size)
        options = {"config": args.sand_config, "seed": args.seed}
        sand = SandController(stage, gamepad=True, **{k: v for k, v in options.items() if v is not None})
        sand.reset()
        report = {"soil": sand.parameters, "sampled": sand.sampled}
        args.out.mkdir(parents=True, exist_ok=True)
        heights = {"start": sand.soil.height.copy()}
        if args.dig:
            from compare_soil_load import STROKE
            from hydraulic_motion import DT

            rig, worker, _ = create_motion(
                parse_arguments(["--mode", "gamepad", "--headless", "--frames", "1"]), stage, None, None, sand)
            motion = worker.motion
            motion.soil_gate.feedback.clock = lambda: motion.steps * DT
            # Dump beside the hole, swing back to face it and raise the bucket out of the cameras' way.
            clear = (("back", 100, (-0.50, 0, 0, 0)), ("raise", 150, (0, -1, -1, 0)), ("rest", 100, (0, 0, 0, 0)))
            for _, ticks, valve in (*STROKE, *clear):
                for start in range(0, ticks, 3):
                    batch = min(3, ticks - start)
                    for _ in range(batch):
                        motion.step(valve)
                    sand.update(batch * DT, rig.world_transforms(motion.position)[BUCKET_PATH].T, publish=False)
            rig.apply(motion.position)
            sand.publish()
            report["dig_volume_drift_ml"] = abs(sand.soil.volume() - sand.soil.initial_volume) * 1e6
        heights["end"] = sand.soil.height.copy()
        np.savez_compressed(args.out / "heights.npz", block=sand.soil.block, **heights)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        rig_cameras = cameras(stage)
        for name in args.views:
            if name in rig_cameras:
                viewport.camera_path = rig_cameras[name].GetPath()
            else:
                viewport.camera_path = "/OmniverseKit_Persp"
                view = ViewportCameraState(viewport=viewport)
                if name == "perspective":
                    saved = stage.GetRootLayer().customLayerData["cameraSettings"]["Perspective"]
                    position, target = saved["position"], saved["target"]
                else:
                    position, target = VIEWS[name]
                view.set_position_world(position, False)
                view.set_target_world(target, True)
            for _ in range(60):  # let the real-time path tracer converge on the new view
                app.update()
            save_snapshot(app, viewport, args.out / f"{name}.png")
        if args.ir_width:
            from PIL import Image

            from ir_views import IRViews

            import omni.replicator.core as rep

            ir = IRViews(stage, args.ir_width)
            for _ in range(40):  # new render products need a few frames before their host buffers exist
                rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            if not ir.read():
                raise RuntimeError("The IR views did not render")
            for name, image in ir.images.items():
                Image.fromarray(image).save(args.out / f"ir_{name}.png")
            ir.close()
        sand.close()
        print(json.dumps(report))
    except BaseException:
        import traceback

        traceback.print_exc()  # closing Kit exits the process before Python would report it
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
