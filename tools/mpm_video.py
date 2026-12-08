"""Render particle frames saved by ``tools/mpm_probe.py --save-frames`` in the demo scene.

    uv run --no-sync python tools/mpm_video.py logs/mpm_probe out.mp4 [--raw]

By default the particles are shown through the demo's own sand surface (texture, shadows, loose grains);
``--raw`` draws every particle as a sphere.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def skin_frame(sand, points, spacing, column=0.012):
    """Show MPM particles through the demo's sand surface: the bed as its height field, the rest as grains.

    A particle belongs to the bed if sand reaches it from the pit floor without a gap. The bucket's
    plates leave such a gap, so its load and anything falling are drawn as loose grains.
    """
    from scipy.ndimage import map_coordinates

    from scene_sand import DEPTH, PIT_CENTER, PIT_SIZE, local_xy, rim_height

    soil = sand.soil
    pit = (np.abs(local_xy(np.dstack((soil.cx, soil.cy)))) < PIT_SIZE / 2).all(axis=2)
    ys, xs = np.nonzero(pit)
    x0, y0 = soil.cx[ys.min(), xs.min()], soil.cy[ys.min(), xs.min()]
    floor = float(rim_height(PIT_CENTER)) - DEPTH
    shape = (int((soil.cy[ys.max(), 0] - y0) / column) + 3, int((soil.cx[0, xs.max()] - x0) / column) + 3)
    ix = np.floor((points[:, 0] - x0) / column + 0.5).astype(int)
    iy = np.floor((points[:, 1] - y0) / column + 0.5).astype(int)
    iz = np.floor((points[:, 2] - floor) / (1.5 * spacing)).astype(int)  # thinner than a bucket plate's gap
    inside = (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (iy < shape[0]) & (iz >= 0) & (iz < 64)
    occupied = np.zeros((*shape, 64), bool)
    occupied[iy[inside], ix[inside], iz[inside]] = True
    top = np.cumprod(occupied, axis=2).sum(axis=2)
    bed = inside.copy()
    bed[inside] = iz[inside] < top[iy[inside], ix[inside]]
    height = np.full(shape, floor + 0.005, np.float32)  # an emptied column shows the pit floor
    np.maximum.at(height, (iy[bed], ix[bed]), points[bed, 2] + spacing / 2)
    filled = np.zeros(shape, bool)
    filled[iy[inside], ix[inside]] = True
    window = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    coordinates = np.array(((soil.cy[window] - y0) / column, (soil.cx[window] - x0) / column))
    surface = map_coordinates(height, coordinates, order=1, mode="nearest")
    # Columns no particle ever reaches (the rim and beyond) keep the surface they had.
    reached = map_coordinates(filled.astype(np.float32), coordinates, order=0, mode="nearest") > 0
    soil.height[window] = np.where(pit[window] & reached, np.maximum(surface, soil.base[window] + 0.005),
                                   soil.height[window])
    soil.version += 1
    loose = np.flatnonzero(~bed & (points[:, 2] > floor))
    if len(loose) > len(soil.active):  # the grain pool is bounded; draw an even sample
        loose = loose[:: len(loose) // len(soil.active) + 1]
    soil.active[:] = 0
    soil.active[: len(loose)] = 1
    soil.positions[: len(loose)] = points[loose]
    soil.radii[: len(loose)] = 0.8 * spacing
    sand.publish()


def main(run, path, skin=True, size=(960, 720)):
    from auto_dig import FRAME_TICKS, VIDEO_VIEW
    from launch_3dgs import create_app

    frames = np.load(run / "frames.npy", mmap_mode="r")
    meta = np.load(run / "frames_meta.npz")
    app = create_app(True)
    try:
        import cv2
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom, Vt

        from hydraulic_motion import SceneJoints
        from scene_sand import PIT_PATH, SandController

        context = omni.usd.get_context()
        if not context.open_stage(str(ROOT / "demo_env.usd")):
            raise RuntimeError("Could not open demo_env.usd")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        app.reset_render_settings()
        rig = SceneJoints(stage)
        sand = grains = None
        if skin:
            sand = SandController(stage)
            sand.reset()
        else:
            UsdGeom.Imageable(stage.GetPrimAtPath(f"{PIT_PATH}/Sand")).MakeInvisible()
            grains = UsdGeom.Points.Get(stage, f"{PIT_PATH}/MovingGrains")
            # Spheres a little wider than their spacing, so the bed has no see-through gaps.
            widths = np.full(frames.shape[1], 1.6 * float(meta["width"]), np.float32)
            grains.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths))
            grains.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)
        camera = UsdGeom.Camera.Define(stage, "/MpmCamera")
        camera.CreateFocalLengthAttr(18.0)
        camera.CreateClippingRangeAttr((0.01, 100.0))
        eye, target = VIDEO_VIEW
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
        color = rep.annotators.get("LdrColor", device="cpu")
        color.attach(rep.create.render_product("/MpmCamera", size, force_new=True).path)
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(1 / (2 * FRAME_TICKS * 0.01)), "-i", "-", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        for index, points in enumerate(frames):
            rig.apply(meta["q"][index])
            if skin:
                skin_frame(sand, np.asarray(points), float(meta["width"]))
            else:
                grains.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points)))
                grains.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array((points.min(0), points.max(0)), np.float32)))
            for _ in range(200):  # the first frames arrive before the host buffer exists
                rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=False)
                image = np.asarray(color.get_data())
                if image.shape == (size[1], size[0], 4):
                    break
            else:
                raise RuntimeError("The video camera did not render")
            bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
            cv2.putText(bgr, f"MPM{' skinned' if skin else ''}  {meta['phase'][index]}  {index * 2 * FRAME_TICKS * 0.01:5.1f} s", (16, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.stdin.write(bgr.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("ffmpeg could not write the video")
        print("wrote", path, flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()  # closing Kit exits the process before Python would report it
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), skin="--raw" not in sys.argv)
