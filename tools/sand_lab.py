"""Compare the sand backends on one identical bucket path: how they look and what they cost.

    P="uv run --no-sync python tools/sand_lab.py"
    $P sim pbd mpm              # no Isaac Sim: replay the path, print the cost of each frame, save snapshots
    $P shots pbd mpm            # Isaac Sim: render them side by side, MPM with the current mpm_skin.py
    $P film mpm --drive 3 9 60  # Isaac Sim: record the operator's real driving, take 3 from 9 s for 60 s
    $P film mpm --drive 4 3 60 --views cabin --beside   # the same through the robot's own camera, next to its footage
    $P film mpm --views close   # Isaac Sim: run it live, print frame times with rendering, write a video

The bucket follows the scripted valve stroke without sand load, so every backend gets the same motion. Snapshots live
in ``logs/sand_lab/NAME``; NAME is the backend, or anything given as ``NAME=BACKEND`` to keep several versions.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, maximum_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
OUT = ROOT / "logs/sand_lab"
FPS = 30
DRIVE = Path("/data/datasets/human-driving-demo001")  # the operator on the real machine
DRIVE_MAPS = DRIVE.with_name(DRIVE.name + "-maps") / "cabin-arm-fused/heightmaps"  # its sand, from the depth cameras
REAL_PIT = ((0.27, 0.77), (-0.14, 0.47))  # [m] x and y of the sand in those maps, inside the box as it stood that day
ROBOT_CAMERAS = {"arm": "cam1", "cabin": "cam2"}  # view: recording
# Seconds into the path at which a snapshot is kept.
MOMENTS = {"cut": 5.6, "carry": 8.0, "pour": 10.4, "after": 15.0}
VIEWS = {
    "photo": ((-0.12, 0.30, 0.50), (0.55, 0.03, -0.06)),
    "close": ((0.18, -0.22, 0.22), (0.55, 0.06, -0.04)),
    "low": ((0.30, 0.42, 0.10), (0.55, 0.05, -0.03)),
}
FOLLOW = (-0.26, 0.24, 0.26)  # [m] film --views follow: the camera rides this far from the bucket, looking into it


def open_stage():
    from pxr import Usd

    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    for path in ("/World/excavator_bucket", "/World/container"):
        stage.Load(path)
    stage.SetEditTarget(stage.GetSessionLayer())
    return stage


def bucket_path(stage, sand):
    """Joint angles and bucket matrices at ``FPS``, from the free (unloaded) valve model."""
    from compare_soil_load import STROKE
    from hydraulic_motion import DT
    from launch_3dgs import create_motion, parse_arguments
    from scene_sand import BUCKET_PATH

    cache = OUT / "path.npz"
    if cache.is_file():
        saved = np.load(cache)
        return saved["q"], saved["matrix"]
    rig, worker, _ = create_motion(
        parse_arguments(["--mode", "gamepad", "--headless", "--frames", "1", "--no-soil-load"]), stage, None, None, sand
    )
    motion, ticks = worker.motion, []
    clear = (("back", 100, (-0.50, 0, 0, 0)), ("raise", 150, (0, -1, -1, 0)), ("rest", 100, (0, 0, 0, 0)))
    for name, count, valve in (*STROKE, *clear):
        for _ in range(100 if name == "idle" else count):  # the full idle only shows a resting bed
            motion.step(valve)
            ticks.append(motion.position.copy())
    times = (np.arange(len(ticks)) + 1) * DT
    at = np.arange(1 / FPS, times[-1], 1 / FPS)
    q = np.array([np.interp(at, times, column) for column in np.transpose(ticks)]).T
    matrix = np.array([rig.world_transforms(p)[BUCKET_PATH].T for p in q])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, q=q, matrix=matrix)
    return q, matrix


def real_path(rig, take, start, seconds):
    """The operator's joint angles from the real machine, kept off the pit's hard floor.

    The recorded angles are in the sim's joint convention, and the digs land inside this scene's pit as they are; only
    the teeth go up to a centimetre deeper than its floor, which a slightly higher boom takes back.
    """
    from scene_sand import BUCKET_PATH, CUT_EDGE, DEPTH, rim_height

    episode = sorted(DRIVE.glob("*/samples.jsonl"))[take - 1]
    times, angles = [], []
    with episode.open() as lines:
        for line in lines:
            sample = json.loads(line)
            times.append(sample["episode_ns"] * 1e-9)
            angles.append(sample["status"]["angles_rad"])
    at = start + np.arange(round(seconds * FPS)) / FPS
    q = np.array([np.interp(at, times, column) for column in np.transpose(angles)]).T
    q = gaussian_filter1d(q, 1.0, axis=0)  # inertial sensor noise, not motion

    def buckets():
        return np.array([rig.world_transforms(p)[BUCKET_PATH].T for p in q])

    teeth = (np.r_[CUT_EDGE, 1.0] @ buckets())[:, :3]
    short = np.maximum(0.006 - (teeth[:, 2] - rim_height(teeth[:, :2]) + DEPTH), 0)
    q[:, 1] -= gaussian_filter1d(maximum_filter1d(short, 9), 3) / np.linalg.norm(teeth[:, :2], axis=1)
    return q, buckets()


def real_sand(sand, take, start):
    """Fill the pit to the sand surface the robot had mapped at that moment of the recording."""
    from scene_sand import PIT_SIZE, local_xy, rim_height
    from world_contact import object_stamp

    frame, soil = round(start * FPS), sand.soil
    chunk = np.load(DRIVE_MAPS / f"episode-{take - 1:03d}" / f"frame-{frame // 150 * 150:06d}.npz")
    known = chunk["surround_mm"][frame % 150]  # 1 cm cells; the row falls with x and the column with y, from +0.8 m
    at = 0.795 - 0.01 * np.arange(160)
    (x0, x1), (y0, y1) = REAL_PIT
    sandy = (known > -32768) & ((at > x0) & (at < x1))[:, None] & ((at > y0) & (at < y1))
    nearest = distance_transform_edt(~sandy, return_distances=False, return_indices=True)
    surface = gaussian_filter(known[tuple(nearest)] * 1e-3, 1.0)
    row, column = (np.clip(np.rint((0.795 - c) / 0.01).astype(int), 0, 159) for c in (soil.cx, soil.cy))
    xy = np.dstack((soil.cx, soil.cy))
    wall = np.clip((PIT_SIZE / 2 - np.abs(local_xy(xy))).min(-1), 0, None)
    top = rim_height(xy) + np.minimum(surface[row, column], 0.5 * wall)  # the maps count from the box's rim
    soil.reset(top=top, stamp=object_stamp(sand.stage, soil.cx, soil.cy))


def beside(film_path, view, take, start, seconds):
    """The recording and the film of the same moment, side by side."""
    import subprocess

    real = sorted(DRIVE.glob("*/samples.jsonl"))[take - 1].with_name(f"{ROBOT_CAMERAS[view]}.ir.av1.mkv")
    path = film_path.with_name(f"{film_path.stem}_beside.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(seconds), "-i", str(real),
                    "-i", str(film_path), "-filter_complex",
                    "[0]fps=30,scale=640:480,format=yuv420p[a];[1]scale=640:480[b];[a][b]hstack=shortest=1",
                    "-c:v", "libx264", "-crf", "20", str(path)], check=True)
    print(path, flush=True)


def minute_path(rig):
    """Five digs in a minute: the single stroke at different slew angles, later ones pouring over earlier holes."""
    from scene_sand import BUCKET_PATH

    stroke = np.load(OUT / "path.npz")["q"][36:315]  # written by "sim"; without its idle start and its retreat
    frames = []
    for slew in (0.0, -0.34, 0.17, -0.17, 0.0):
        turned = stroke + (slew, 0, 0, 0)
        if frames:  # travel back over the sand with the bucket raised, reaching the next dig last
            start, raised = frames[-1], turned[0] - (0, 0.12, 0, 0)
            for a, b, count in ((start, raised, 60), (raised, turned[0], 15)):
                ease = 0.5 - 0.5 * np.cos(np.pi * (np.arange(count) + 1) / count)
                frames.extend(a + ease[:, None] * (b - a))
        frames.extend(turned)
    q = np.array(frames)
    return q, np.array([rig.world_transforms(p)[BUCKET_PATH].T for p in q])


def spread(values):
    # With rendering, judge by the mean: Isaac Sim's own update takes 7 or 18 ms by turns, and the median jumps between.
    return {"mean": round(float(np.mean(values)), 2), "median": round(float(np.median(values)), 2),
            "p95": round(float(np.percentile(values, 95)), 2), "max": round(float(np.max(values)), 1)}


def simulate(name, backend, seconds=None):
    import warp as wp
    from scene_sand import SandController

    stage = open_stage()
    sand = SandController(stage, gamepad=True, backend=backend)
    sand.reset()
    filled = sand._initial_height
    q, matrix = bucket_path(stage, sand)
    sand.soil.enable_bucket_impulse(1500.0)  # the live demo always measures the load
    if seconds:
        q, matrix = q[: int(seconds * FPS)], matrix[: int(seconds * FPS)]
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    keep = {min(round(t * FPS), len(q) - 1): moment for moment, t in MOMENTS.items()}
    update, publish, busy = [], [], []
    sand.update(1 / FPS, matrix[0], publish=False)
    sand.publish()
    if backend != "pbd":
        np.savez_compressed(folder / "rest.npz", particles=sand.soil.state.particle_q.numpy(), filled=filled)
    for frame, pose in enumerate(matrix):
        if frame in keep and backend != "pbd":
            before = sand.soil.state.particle_q.numpy()
        started = time.perf_counter()
        changed = sand.update(1 / FPS, pose, publish=False)
        wp.synchronize()
        stepped = time.perf_counter()
        if changed:
            sand.publish()
        done = time.perf_counter()
        update.append((stepped - started) * 1000)
        publish.append((done - stepped) * 1000)
        busy.append(bool(changed))
        if frame in keep:
            soil, extra = sand.soil, {}
            if backend != "pbd":
                extra = {"particles": soil.state.particle_q.numpy(), "held": soil.was_inside.numpy(),
                         "before": before, "bucket": soil.previous_pose, "spacing": soil.spacing}
            np.savez_compressed(folder / f"{keep[frame]}.npz", q=q[frame], pose=pose, height=soil.height,
                                active=soil.active, positions=soil.positions, radii=soil.radii, **extra)
    busy = np.array(busy)
    total = np.array(update) + np.array(publish)
    report = {"name": name, "backend": backend, "frames": len(q), "busy_frames": int(busy.sum()),
              "sim_ms": spread(np.array(update)[busy]), "publish_ms": spread(np.array(publish)[busy]),
              "frame_ms": spread(total[busy]), "share_over_33ms": round(float((total[busy] > 1000 / FPS).mean()), 3),
              "volume_drift_ml": round(abs(sand.soil.volume() - sand.soil.initial_volume) * 1e6, 3)}
    np.savez(folder / "timing.npz", update=update, publish=publish, busy=busy)
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    sand.close()


def shots(names, moments, views, size, out):
    from launch_3dgs import create_app, save_snapshot

    app = create_app(True)
    try:
        import omni.usd
        from omni.kit.viewport.utility import get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        import warp as wp
        from PIL import Image, ImageDraw

        from hydraulic_motion import SceneJoints
        from mpm_skin import Skin
        from scene_sand import SandController

        skins = {}
        context = omni.usd.get_context()
        if not context.open_stage(str(ROOT / "demo_env.usd")):
            raise RuntimeError("Could not open demo_env.usd")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        app.reset_render_settings()
        viewport = get_active_viewport()
        viewport.resolution = tuple(size)
        viewport.camera_path = "/OmniverseKit_Persp"
        rig = SceneJoints(stage)
        sand = SandController(stage, gamepad=True)  # only its drawing is used
        sand.reset()
        for name in names:
            for moment in moments:
                saved = np.load(OUT / name / f"{moment}.npz")
                soil = sand.soil
                if "particles" in saved:
                    if name not in skins:
                        rest = np.load(OUT / name / "rest.npz")
                        skins[name] = Skin(soil, float(saved["spacing"]), len(rest["particles"]))
                        skins[name].calibrate(wp.array(rest["particles"], dtype=wp.vec3), wp.zeros(
                            len(rest["particles"]), dtype=int), rest["filled"])
                    skins[name].before.assign(saved["before"])
                    skins[name].draw(wp.array(saved["particles"], dtype=wp.vec3), wp.array(saved["held"], dtype=int),
                                     saved["bucket"])
                else:
                    soil.drawn_grains = soil.positions[:0], soil.radii[:0]  # takes away the load of an MPM version
                    soil.load_surface = None
                    if sand._load is not None:
                        sand.publish()
                    soil.drawn_grains = None
                    count = min(len(saved["active"]), len(soil.active))
                    soil.height[:] = saved["height"]
                    soil.active[:] = 0
                    for target, key in ((soil.active, "active"), (soil.positions, "positions"), (soil.radii, "radii")):
                        target[:count] = saved[key][:count]
                    soil.version += 1
                rig.apply(saved["q"])
                sand.publish()
                for view in views:
                    camera = ViewportCameraState(viewport=viewport)
                    camera.set_position_world(VIEWS[view][0], False)
                    camera.set_target_world(VIEWS[view][1], True)
                    for _ in range(40):  # let the path tracer converge
                        app.update()
                    save_snapshot(app, viewport, OUT / name / f"{moment}_{view}.png")
        width, height = size
        for view in views:
            sheet = Image.new("RGB", (width * len(names), (height + 28) * len(moments)), (24, 24, 24))
            draw = ImageDraw.Draw(sheet)
            for row, moment in enumerate(moments):
                for column, name in enumerate(names):
                    image = Image.open(OUT / name / f"{moment}_{view}.png").convert("RGB")
                    sheet.paste(image, (column * width, row * (height + 28) + 28))
                    draw.text((column * width + 10, row * (height + 28) + 8), f"{name} - {moment}", fill="white")
            path = out.with_name(f"{out.stem}_{view}.png")
            sheet.save(path)
            print(path, flush=True)
        sand.close()
    except BaseException:
        import traceback

        traceback.print_exc()  # closing Kit exits the process before Python would report it
        raise
    finally:
        app.close()


def film(name, backend, view, size, minute=False, drive=None, compare=False):
    """Replay the path live in Isaac Sim: time whole frames with rendering, then record a video of a second pass."""
    from launch_3dgs import create_app

    app = create_app(True, synchronized_cameras=True)
    try:
        import subprocess

        import omni.usd
        from omni.kit.viewport.utility import capture_viewport_to_buffer, get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState

        from hydraulic_motion import SceneJoints
        from scene_sand import SandController

        context = omni.usd.get_context()
        if not context.open_stage(str(ROOT / "demo_env.usd")):
            raise RuntimeError("Could not open demo_env.usd")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        app.reset_render_settings()
        viewport = get_active_viewport()
        viewport.resolution = tuple(size)
        viewport.camera_path = "/OmniverseKit_Persp"
        camera = ViewportCameraState(viewport=viewport)

        turned = False
        if view in ROBOT_CAMERAS:
            from camera_calibration.usd_cameras import cameras, describe

            robot_camera = cameras(stage)[view]
            viewport.camera_path = robot_camera.GetPath()
            turned = describe(robot_camera)["image_rotation_deg"] == 180

        def aim(bucket):
            if view in ROBOT_CAMERAS:
                return
            position, target = (bucket + FOLLOW, bucket - (0, 0, 0.04)) if view == "follow" else VIEWS[view]
            camera.set_position_world(tuple(map(float, position)), False)
            camera.set_target_world(tuple(map(float, target)), True)

        sand = SandController(stage, gamepad=True, backend=backend)
        sand.soil.enable_bucket_impulse(1500.0)
        cached = np.load(OUT / "path.npz")  # written by "sim"
        q, matrix = cached["q"], cached["matrix"]
        rig = SceneJoints(stage)
        if minute:
            q, matrix = minute_path(rig)
        if drive:
            q, matrix = real_path(rig, int(drive[0]), *drive[1:])

        def play(after_frame=None):
            sand.reset()
            if drive:
                real_sand(sand, int(drive[0]), drive[1])
            rig.apply(q[0])
            sand.update(1 / FPS, matrix[0])
            aim(matrix[0][3, :3])
            for _ in range(30):
                app.update()
            times = []
            for pose, transform in zip(q, matrix):
                started = time.perf_counter()
                rig.apply(pose)
                sand.update(1 / FPS, transform)
                if view == "follow":
                    aim(transform[3, :3])
                app.update()
                times.append((time.perf_counter() - started) * 1000)
                if after_frame:
                    after_frame()
            return np.array(times)

        times = np.zeros(1) if minute or drive else play()
        print(json.dumps({"name": name, "frame_with_render_ms": spread(times),
                          "share_over_33ms": round(float((times > 1000 / FPS).mean()), 3)}), flush=True)
        path = OUT / f"{name}_{view}{'_minute' if minute else '_drive' if drive else ''}.mp4"
        encoder = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{size[0]}x{size[1]}",
             "-r", str(FPS), "-i", "-",
             *(("-vf", "hflip,vflip") if turned else ()), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "20", str(path)],
            stdin=subprocess.PIPE)

        def record():
            frames = []

            def keep(buffer, length, width, height, _format):
                import ctypes

                ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
                ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
                frames.append(ctypes.string_at(ctypes.pythonapi.PyCapsule_GetPointer(buffer, None), length))

            capture_viewport_to_buffer(viewport, keep)
            for _ in range(20):
                if frames:
                    break
                app.update()
            encoder.stdin.write(frames[0])

        play(record)
        encoder.stdin.close()
        encoder.wait()
        print(path, flush=True)
        if compare:
            beside(path, view, int(drive[0]), *drive[1:])
        sand.close()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("sim", "shots", "film"))
    parser.add_argument("names", nargs="+", metavar="NAME[=BACKEND]")
    parser.add_argument("--seconds", type=float, help="sim: stop early")
    parser.add_argument("--minute", action="store_true", help="film: record five digs instead of timing one")
    parser.add_argument("--drive", type=float, nargs=3, metavar=("TAKE", "START", "SECONDS"),
                        help="film: replay the operator's recorded driving")
    parser.add_argument("--moments", nargs="+", default=list(MOMENTS), choices=list(MOMENTS))
    parser.add_argument("--views", nargs="+", default=["photo", "close"],
                        choices=[*VIEWS, "follow", *ROBOT_CAMERAS],
                        help="follow and the robot's own cameras: film only")
    parser.add_argument("--beside", action="store_true",
                        help="film --drive: also put the robot camera's recording next to the film")
    parser.add_argument("--size", type=int, nargs=2, default=(800, 600))
    parser.add_argument("--out", type=Path, default=OUT / "sheet.png")
    args = parser.parse_args()
    if args.what == "sim":
        for entry in args.names:
            name, _, backend = entry.partition("=")
            simulate(name, backend or name, args.seconds)
    elif args.what == "film":
        if len(args.names) > 1:
            parser.error("film records one version per run; Isaac Sim starts once per process")
        name, _, backend = args.names[0].partition("=")
        if args.beside and not (args.drive and args.views[0] in ROBOT_CAMERAS):
            parser.error("--beside needs --drive and --views cabin or arm")
        film(name, backend or name, args.views[0], args.size, args.minute, args.drive, args.beside)
    else:
        shots([n.partition("=")[0] for n in args.names], args.moments, args.views, args.size, args.out)


if __name__ == "__main__":
    main()
