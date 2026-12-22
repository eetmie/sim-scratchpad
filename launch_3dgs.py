"""Calibrated camera/map demo with pose replay or learned hydraulic gamepad motion."""

import argparse
import asyncio
import bisect
import json
import logging
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path

logger = logging.getLogger(__name__)


def create_app(headless: bool, *, sensor_only: bool = False, synchronized_cameras: bool = False):
    """Start Isaac Sim using the desktop application's versioned shader caches."""
    from isaacsim import SimulationApp

    extra_args = [
        "--/rtx/shaderDb/shaderCachePath="
        "${omni_global_cache}/shaders/shadercache/${kit_version_short}/${kit_git_hash}/${config}",
        "--/rtx/shaderDb/driverShaderCachePath="
        "${omni_global_cache}/shaders/nv_shadercache/${kit_version_short}/${kit_git_hash}",
    ]
    if synchronized_cameras:
        # Finish the paused pose's render before reading its depth and IR buffers.
        extra_args.extend(
            [
                "--/rtx/hydra/supportMultiTickRate=false",
                "--/app/hydraEngine/waitIdle=true",
                "--/app/updateOrder/checkForHydraRenderComplete=1000",
            ]
        )
    return SimulationApp(
        {
            "headless": headless,
            "disable_viewport_updates": sensor_only,
            "multi_gpu": False,
            "renderer": "RealTimePathTracing",
            "extra_args": extra_args,
        }
    )


def ros_arguments(parser):
    parser.add_argument("--ros", action="store_true", help="Publish local robot maps, TF and /clock over ROS 2.")
    parser.add_argument(
        "--uncapped", action="store_true", help="Capture each ROS frame as soon as possible, preserving its data clock."
    )
    parser.add_argument(
        "--raw-log", type=Path, metavar="DIR",
        help="With --expert: record to DIR without ROS; raw_to_bag.py converts it to a bag. "
             "Adding --ros does both, to compare the two bags.",
    )
    parser.add_argument(
        "--raw-maps", choices=("offline", "online"), default="offline",
        help="offline: --raw-log stores depth and the converter runs FastDEM; online: map while recording.",
    )
    parser.add_argument(
        "--raw-ir", choices=("av1", "raw"), default="av1",
        help="av1: --raw-log stores the infrared images as video with the real robot's settings; raw: exact pixels.",
    )
    parser.add_argument("--ros-teleop", action="store_true",
                        help="Receive gamepad valves over ROS even with the Isaac viewport open.")
    parser.add_argument("--ros-cameras", action="store_true", help="Also render/publish calibrated mono8 IR images.")
    parser.add_argument(
        "--ros-depth", action="store_true", help="Also publish raw depth, converted to ROS millimetres."
    )
    parser.add_argument(
        "--ros-cloud-hz", type=float, help="Optional cap on the subscribed terrain cloud; default: every map, 0: off."
    )
    parser.add_argument(
        "--ros-time",
        choices=("auto", "fixed", "wall"),
        default="auto",
        help="auto: preserve replay exposure times, otherwise fixed map cadence; wall: live host cadence.",
    )
    parser.add_argument("--ros-start-delay", type=float, default=3.0, help="ROS discovery grace period before capture.")
    parser.add_argument(
        "--ros-args", nargs=argparse.REMAINDER, help="Trailing ROS 2 arguments, including topic remaps."
    )


def validate_ros_arguments(parser, args):
    if args.ros_teleop and not (args.ros and args.mode == "gamepad"):
        parser.error("--ros-teleop requires --ros and --mode gamepad")
    if args.expert is not None:
        if not ((args.ros or args.raw_log) and args.mode == "gamepad") or args.ros_teleop or args.expert < 1:
            parser.error("--expert CYCLES (at least 1) requires --ros or --raw-log, and --mode gamepad, "
                         "without --ros-teleop")
        args.ros_time = "fixed"  # one camera frame of model time per rendered frame, however slow the render
        if args.sand_seed is None:  # every episode draws new sand; the seed makes the session repeatable
            import random

            args.sand_seed = random.randrange(1 << 31)
    elif args.episodes is not None:
        parser.error("--episodes requires --expert")
    if args.ros or args.raw_log:
        args.depth_maps = True
        if args.mapping != "robot":
            parser.error("--ros and --raw-log require the robot mapping backend (FastDEM)")
    elif args.ros_cameras or args.ros_depth or args.ros_time != "auto" or args.uncapped or args.ros_args is not None:
        parser.error("--ros-cameras, --ros-depth, --ros-time, --ros-args and --uncapped require --ros")
    if any(not math.isfinite(v) or v < 0 for v in (args.ros_start_delay, args.ros_cloud_hz) if v is not None):
        parser.error("ROS cloud frequency and discovery delay must be finite and nonnegative")


def start_ros(args, stage, depth_mapping, replay, app):
    if not (args.ros or args.raw_log):
        return None
    from ros2.map_contract import FrameClock
    from ros2.viewer_scene import ViewerScene

    hz = depth_mapping.robot_policy.policy["capture"]["ir_fps"] if args.expert else depth_mapping.profile["map_hz"]
    clock = FrameClock(args.ros_time, hz, [f["timestamp_ns"] for f in replay] if replay else ())
    raw = None
    if args.raw_log:
        from raw_log import RawLog, Tee

        raw = RawLog(args.raw_log, depth_mapping.profile, clock_mode=clock.mode,
                     maps="online" if args.ros else args.raw_maps, ir=args.raw_ir,
                     setup={"dataset": args.dataset and str(args.dataset), "config": args.config and str(args.config),
                            "depth_divisor": args.depth_divisor, "ir_hz": hz, "seed": args.sand_seed})
        logger.info("Raw recording to %s; maps %s", args.raw_log.resolve(), "offline" if raw.maps_offline else "online")
        if not args.ros:
            return RosFrames(depth_mapping, ViewerScene(stage), raw, clock, headless=args.headless, raw=raw)
    from ros2.viewer_bridge import ViewerRosBridge

    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
    if not manager.is_extension_enabled("isaacsim.ros2.bridge"):
        raise RuntimeError("Could not enable Isaac's ROS 2 bridge; check the ROS launch environment")
    app.update()
    bridge = ViewerRosBridge(
        depth_mapping.profile,
        clock_mode=clock.mode,
        cameras=args.ros_cameras,
        depth=args.ros_depth,
        cloud_hz=args.ros_cloud_hz,
        ros_args=["--ros-args", *args.ros_args] if args.ros_args is not None else [],
    )
    try:
        scene = ViewerScene(stage)
        logger.info("ROS maps enabled; clock=%s, IR=%s, raw depth=%s", clock.mode, args.ros_cameras, args.ros_depth)
        discovery_deadline = time.monotonic() + args.ros_start_delay
        while app.is_running() and time.monotonic() < discovery_deadline:
            bridge.clock(1_000_000_000)
            bridge.spin()
            app.update()
        return RosFrames(depth_mapping, scene, Tee(bridge, raw) if raw else bridge, clock, headless=args.headless, raw=raw)
    except BaseException:
        bridge.close()
        raise


class RosFrames:
    """Render on the Kit thread. One ordered worker can map and publish during the next render."""

    def __init__(self, mapping, scene, bridge, clock, *, headless, raw=None):
        self.mapping, self.scene, self.bridge, self.clock, self.raw = mapping, scene, bridge, clock, raw
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="ros-mapping") if headless else None
        self.pending = None
        self.count = 0
        self.mapping.wait_for_map = self.wait

    def update(self, episode, source_ns):
        frame = self.mapping.capture_robot()
        if frame is None:
            return False
        start = time.perf_counter()
        snapshot = self.scene.sample(frame.arrays, self.mapping.ir_views)
        frame.timings["ros_scene_ms"] = (time.perf_counter() - start) * 1000
        stamp = self.clock.stamp(self.count, int(frame.arrays["capture_host_monotonic_ns"]))
        frame.arrays["ros_stamp_ns"] = stamp
        self.wait()
        if self.pool is None:
            self._publish(frame, snapshot, stamp, episode, source_ns)
        else:
            self.pending = self.pool.submit(self._publish, frame, snapshot, stamp, episode, source_ns)
        self.count += 1
        return True

    def _publish(self, frame, snapshot, stamp, episode, source_ns):
        self.mapping.map_robot(frame)
        start = time.monotonic()
        self.bridge.publish(frame.arrays, snapshot, stamp_ns=stamp, episode=episode, source_ns=source_ns)
        end = time.monotonic()
        frame.timings.update(ros_publish_ms=(end - start) * 1000, capture_to_publish_ms=(end - frame.started) * 1000)
        self.mapping.record_robot_frame(frame)

    def wait(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def close(self):
        try:
            if self.pool is not None:
                self.pool.shutdown(wait=True)
            self.wait()
        finally:
            self.bridge.close()


class LiveSensors:
    """Pace IR exposures in wall time and map the depth from the first exposure due per map period."""

    def __init__(self, mapping, ros):
        self.mapping, self.ros = mapping, ros
        self.ir_hz = mapping.robot_policy.policy["capture"]["ir_fps"]
        self.map_hz = mapping.capture_hz
        self.origin = None
        self.slot = self.map_slot = -1
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="live-mapping")
        self.pending = None
        self.ir_stamps = deque(maxlen=10000)
        self.map_stamps = deque(maxlen=10000)
        self.mapping.wait_for_map = self.wait

    @classmethod
    def for_viewer(cls, mapping, ros):
        if not (mapping and mapping.ir_views and mapping.robot_policy and mapping.capture_hz):
            return None
        if ros and not (ros.clock.mode == "wall"
                        or ros.clock.mode == "fixed" and ros.clock.hz == mapping.robot_policy.policy["capture"]["ir_fps"]):
            return None
        if not 0 < mapping.capture_hz <= mapping.robot_policy.policy["capture"]["ir_fps"]:
            return None
        live = cls(mapping, ros)
        logger.info("Live sensor targets: %g Hz IR, %g Hz depth/maps", live.ir_hz, live.map_hz)
        return live

    def pace(self):
        if self.ros and self.ros.clock.mode == "fixed":  # scripted collection: the next exposure, no waiting
            self.slot += 1
            return
        if self.origin is None:
            self.origin = time.monotonic()
        next_slot = self.slot + 1
        delay = self.origin + next_slot / self.ir_hz - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.slot = max(next_slot, math.floor((time.monotonic() - self.origin) * self.ir_hz))

    def update(self, episode, source_ns):
        map_slot = math.floor(self.slot * self.map_hz / self.ir_hz)
        frame = None
        if map_slot > self.map_slot:
            frame = self.mapping.capture_robot(force=True)
            self.map_slot = map_slot
        else:
            self.mapping.capture(with_depth=False)
        arrays = frame.arrays if frame is not None else self.mapping.capture_clock
        acquired = int(arrays["capture_host_monotonic_ns"])
        self.ir_stamps.append(acquired)
        snapshot = stamp = None
        if self.ros:
            start = time.perf_counter()
            snapshot = self.ros.scene.sample(arrays, self.mapping.ir_views)
            stamp = self.ros.clock.stamp(self.ros.count, acquired)
            self.ros.count += 1
            if frame is not None:
                arrays["ros_stamp_ns"] = stamp
                frame.timings["ros_scene_ms"] = (time.perf_counter() - start) * 1000
        if frame is not None:
            self.map_stamps.append(acquired)
        if self.ros or frame is not None:
            self.wait()
            self.pending = self.pool.submit(self._publish, frame, arrays, snapshot, stamp, episode, source_ns)
        elif self.pending is not None and self.pending.done():
            self.wait()
        return True

    def _publish(self, frame, arrays, snapshot, stamp, episode, source_ns):
        if self.ros:
            start = time.monotonic()
            if frame is not None:
                # ROS services need executor callbacks; DDS image publication proceeds on every exposure.
                self.ros.bridge.spin()
            self.ros.bridge.publish_exposure(arrays, snapshot, stamp_ns=stamp, episode=episode, source_ns=source_ns)
            if frame is not None:
                frame.timings["ros_exposure_ms"] = (time.monotonic() - start) * 1000
        if frame is not None:
            if self.ros and self.ros.raw:
                self.ros.raw.record_depth(frame, stamp, episode)
                if self.ros.raw.maps_offline:
                    self.mapping.sample_count += 1
                    return
            self.mapping.map_robot(frame)
            if self.ros:
                start = time.monotonic()
                self.ros.bridge.publish_maps(arrays, stamp)
                end = time.monotonic()
                frame.timings.update(
                    ros_map_publish_ms=(end - start) * 1000, capture_to_publish_ms=(end - frame.started) * 1000
                )
            self.mapping.record_robot_frame(frame)

    def wait(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def close(self):
        try:
            self.wait()
        finally:
            self.pool.shutdown()
            self.mapping.wait_for_map = None

    def report(self):
        from hydraulic_motion import percentiles

        report = {}
        for name, stamps in (("ir", self.ir_stamps), ("map", self.map_stamps)):
            # The first exposure initializes the renderer and host buffers.
            intervals = [(b - a) * 1e-6 for a, b in pairwise(list(stamps)[1:])]
            if intervals:
                report[name] = {"hz": 1000 * len(intervals) / sum(intervals), "period_ms": percentiles(intervals)}
        return report


def parse_arguments(argv: list[str] | None = None):
    from heightmap_config import configuration_arguments
    from robot_mapping import mapping_arguments
    from scene_motion import DEMO_REPLAY

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=("perspective", "cabin", "arm"), default="perspective")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="Close after this many frames; 0 keeps the window open.")
    parser.add_argument("--snapshot", type=Path, help="Save the initial viewport as a PNG after rendering 120 frames.")
    parser.add_argument("--depth-maps", action="store_true", help="Capture D435i depth and build terrain maps.")
    configuration_arguments(parser)
    parser.add_argument("--depth-out", type=Path, default=Path("logs/depth_mapping"))
    parser.add_argument("--ground-z", type=float, help="Override the profile's ground reference in stage metres.")
    parser.add_argument(
        "--mode", choices=("replay", "gamepad"), help="Camera/map demo: exact pose replay or gamepad valve control."
    )
    parser.add_argument("--replay", type=Path, help="Replay file for --mode replay; defaults to bundled motion.")
    parser.add_argument(
        "--nodynamics", action="store_true", help="Gamepad: direct joint speeds instead of arm/slew MLPs."
    )
    parser.add_argument("--no-splat", action="store_true",
                        help="Leave the scanned room out: much faster, and the sand keeps an even light.")
    parser.add_argument(
        "--actuator-repo", type=Path, help="Isaac-hydraulic-actuator checkout (default: sibling checkout)."
    )
    parser.add_argument("--soil-backend", choices=("pbd", "mpm", "mpm-explicit"), default="pbd",
                        help="pbd: textured grains near the bucket; "
                             "mpm: the whole pit as a Newton MPM continuum (CUDA); "
                             "mpm-explicit: the same with frictional sand that heaps up (CUDA).")
    parser.add_argument("--sand-config", type=Path,
                        help="Soil parameters, starting terrain shapes and random ranges that replace parts of config/sand.json.")
    parser.add_argument("--expert", type=int, metavar="CYCLES",
                        help="Scripted collection: dig_expert.DigExpert digs, carries and pours CYCLES times per "
                             "episode on a fixed 30 Hz clock, then draws a new scene. Needs --ros and --mode gamepad.")
    parser.add_argument("--episodes", type=int, help="Stop after this many episodes (with --expert).")
    parser.add_argument("--expert-variety", metavar="JSON",
                        help="With --expert: DigExpert.vary settings, e.g. '{\"starts\": 0.5, \"empties\": 0.12}'.")
    parser.add_argument("--task", default="move the sand into the container",
                        help="Task text on each episode's start event, for the LeRobot dataset (gamepad mode).")
    parser.add_argument("--sand-seed", type=int,
                        help="Draw new terrain and soil parameters from the config's ranges on every reset.")
    load = parser.add_mutually_exclusive_group()
    load.add_argument("--no-soil-load", action="store_true",
                      help="Drive the digging demo with the free-motion MLPs for comparison.")
    load.add_argument("--soil-stall-nm", type=float, nargs=4, metavar=("SLEW", "BOOM", "ARM", "BUCKET"),
                      help="Stall torque in N m per joint, both directions; default hydraulic_motion.STALL_NM.")
    parser.add_argument(
        "--ir-width", type=int, help="IR image width (demo 224, ROS cameras 640), preserving field of view."
    )
    parser.add_argument(
        "--depth-divisor",
        type=int,
        choices=(1, 2, 4),
        help="Divide native depth width/height and adjust the mapper's pixel stride. IR size is independent.",
    )
    parser.add_argument("--show-viewport", action="store_true",
                        help="Also render the scene viewport during headless sensor runs.")
    mapping_arguments(parser)
    ros_arguments(parser)
    args = parser.parse_args(argv)
    if args.replay:
        if args.mode == "gamepad":
            parser.error("--replay cannot be used with --mode gamepad")
        args.mode = "replay"
    if args.mode:
        args.depth_maps = True
    if args.mode == "replay":
        args.replay = args.replay or DEMO_REPLAY
    if args.raw_log is not None:  # from here on the same settings as the ROS collection it replaces
        if args.expert is None:
            parser.error("--raw-log requires --expert")
        args.ros_cameras = True
    if args.mode == "gamepad" and (args.ros or args.raw_log) and args.ros_time == "auto":
        args.ros_time = "wall"
    if args.nodynamics and args.mode != "gamepad":
        parser.error("--nodynamics applies to --mode gamepad")
    if (args.soil_stall_nm is not None or args.no_soil_load) and (args.mode != "gamepad" or args.nodynamics):
        parser.error("Soil load options require --mode gamepad with hydraulic dynamics")
    if args.soil_stall_nm and not all(math.isfinite(x) and x > 0 for x in args.soil_stall_nm):
        parser.error("--soil-stall-nm requires four positive finite torques")
    if (args.sand_config or args.sand_seed is not None) and not args.mode:
        parser.error("--sand-config and --sand-seed require --mode")
    if args.depth_divisor is None:
        live_view = (args.mode and not (args.ros or args.raw_log)) or (args.ros_cameras and args.ros_time == "wall")
        args.depth_divisor = (
            2
            if live_view
            and args.mapping == "robot"
            and not (args.dataset or args.config or args.ros_depth or args.uncapped)
            else 1
        )
    if args.ir_width is None:
        args.ir_width = 640 if args.ros_cameras and args.mode != "gamepad" else 224
    if args.ir_width < 16:
        parser.error("--ir-width must be at least 16")
    validate_ros_arguments(parser, args)
    if args.frames < 0 or (args.headless and not args.frames and not (args.ros or args.raw_log)):
        parser.error("Use --frames > 0, --ros or --raw-log for headless operation; --frames must not be negative")
    return args


def save_snapshot(app, viewport, path):
    from omni.kit.viewport.utility import capture_viewport_to_file

    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    capture = capture_viewport_to_file(viewport, str(path))
    pending = asyncio.ensure_future(capture.wait_for_result(completion_frames=30))
    deadline = time.monotonic() + 60
    while (not pending.done() or not path.is_file()) and app.is_running() and time.monotonic() < deadline:
        app.update()
    if not pending.done():
        pending.cancel()
        raise TimeoutError("Viewport capture did not finish within 60 seconds")
    pending.result()
    if not path.is_file():
        raise RuntimeError(f"Viewport capture did not write {path}")
    logger.info("Saved viewport to %s", path)


def create_motion(args, stage, command_source, bridge, sand=None, *, floating=False):
    from basin_contact import BasinContact
    from hydraulic_motion import Gamepad, HydraulicMotion, HydraulicSoilGate, MotionWorker, SceneJoints, STALL_NM

    joints = SceneJoints(stage)
    soil_gate = None
    if sand is not None and not args.nodynamics and not args.no_soil_load:
        from soil_load import SoilLoad

        feedback = SoilLoad(joints)
        stall_nm = args.soil_stall_nm or STALL_NM
        soil_gate = HydraulicSoilGate(args.actuator_repo, feedback, stall_nm)
        sand.enable_load_feedback(feedback)
        logger.info("Soil load slew/boom/arm/bucket stall torques %s N m (experimental)", stall_nm)
    motion = HydraulicMotion(joints.initial, joints.limits, dynamics=not args.nodynamics,
                             repo=args.actuator_repo, contact=None if floating else BasinContact(joints), soil_gate=soil_gate)
    if not floating:
        joints.apply(motion.position)
    valve_source = None
    if command_source is None:
        if bridge is not None and (args.headless or args.ros_teleop):
            valve_source = bridge.start_teleop()
            logger.info("Teleop receiving ROS valve commands")
        elif not args.headless:
            gamepad = Gamepad()
            command_source = gamepad.read
            logger.info("%s", gamepad.source.description)
            logger.info("Gamepad: left X slew, left Y tilt, right Y lift, right X bucket; B/R resets.")
    logger.info("Dynamics: %s; fixed 100 Hz CPU control", "direct speeds" if args.nodynamics else "arm + slew MLP")
    return joints, MotionWorker(motion, valve_source=valve_source), command_source


def configure_display(args, stage):
    from omni.kit.viewport.utility import get_active_viewport

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("Isaac Sim did not create a viewport")
    if not args.headless:
        viewport.resolution = (512, 512)  # Kit's Icon preset for the scene viewport.
    if args.camera == "perspective":
        from omni.kit.viewport.utility.camera_state import ViewportCameraState

        viewport.camera_path = "/OmniverseKit_Persp"
        overview = stage.GetRootLayer().customLayerData["cameraSettings"]["Perspective"]
        view = ViewportCameraState(viewport=viewport)
        view.set_position_world(overview["position"], False)
        view.set_target_world(overview["target"], True)
        for attribute in ("horizontalAperture", "verticalAperture", "focalLength"):
            view.usd_camera.GetPrim().GetAttribute(attribute).Set(overview[attribute])
    else:
        from camera_calibration.usd_cameras import cameras

        viewport.camera_path = cameras(stage)[args.camera].GetPath()
    logger.info("Scene viewport %s at %s", viewport.camera_path, viewport.resolution)
    return viewport


def main(argv: list[str] | None = None, *, command_source=None) -> None:
    from robot_mapping import fastdem_binary, robot_checkout
    from scene_motion import apply_transforms, load_replay

    args = parse_arguments(argv)
    if args.depth_maps and args.mapping == "robot":
        args.robot_repo = robot_checkout(args.robot_repo)
        args.fastdem = fastdem_binary(args.fastdem, repo=args.robot_repo)
    replay = load_replay(args.replay) if args.replay else None
    if replay:
        replay_times = [(f["timestamp_ns"] - replay[0]["timestamp_ns"]) * 1e-9 for f in replay]
        replay_duration = replay_times[-1] + (replay_times[1] if len(replay) > 1 else 0.2)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    root = Path(__file__).resolve().parent
    stage_path = root / "demo_env.usd"
    splat_path = root / "assets/room_cutout_sh0.usdz"
    if not stage_path.is_file() or not splat_path.is_file():
        raise FileNotFoundError("Expected demo_env.usd and assets/room_cutout_sh0.usdz in this checkout")
    with splat_path.open("rb") as asset:
        if asset.read(4) != b"PK\x03\x04":
            raise ValueError(f"Expected the packaged room scan at {splat_path}")

    sensor_only = args.headless and args.depth_maps and not (args.show_viewport or args.snapshot)
    app = create_app(args.headless, sensor_only=sensor_only, synchronized_cameras=bool(args.mode or args.ros))
    depth_mapping = None
    ros_frames = None
    live = None
    worker = None
    expert = None
    articulation = None
    sand = None
    sand_step_ms, sand_publish_ms = deque(maxlen=10000), deque(maxlen=10000)
    sand_step_total = sand_publish_total = 0.0
    cleanup = ExitStack()
    cleanup.callback(lambda: app.close(exit_code=exit_code))
    frame_ms = deque(maxlen=10000)
    exit_code = 0
    try:
        import omni.timeline
        import omni.usd

        context = omni.usd.get_context()
        if not context.open_stage(str(stage_path)):
            raise RuntimeError(f"Could not open {stage_path}")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        from floating_base import base_is_free

        floating = args.mode == "gamepad" and base_is_free(stage)
        splats = [prim for prim in stage.Traverse() if prim.GetTypeName() == "ParticleField3DGaussianSplat"]
        if not splats:
            raise RuntimeError("The room's Gaussian splat payload did not load")
        if args.no_splat:  # before the first update: the renderer keeps a splat it has already drawn
            for prim in splats:
                prim.SetActive(False)
        app.reset_render_settings()
        app.update()
        viewport = None if sensor_only else configure_display(args, stage)

        if args.mode:
            from scene_sand import SandController

            options = {"config": args.sand_config, "seed": args.sand_seed}
            sand = SandController(stage, gamepad=args.mode == "gamepad", backend=args.soil_backend,
                                  **{name: value for name, value in options.items() if value is not None})
            logger.info("Soil backend: %s", args.soil_backend)
            cleanup.callback(sand.close)

        if args.depth_maps:
            from depth_mapping import DepthMapping

            depth_mapping = DepthMapping(
                stage,
                args.dataset,
                args.depth_out,
                args.ground_z,
                panel=False,
                depth_divisor=args.depth_divisor,
                ir_width=args.ir_width if args.ros_cameras or (args.mode and not args.ros) else None,
                robot_repo=args.robot_repo,
                fastdem=args.fastdem,
                mapping=args.mapping,
                config=args.config,
                uncapped=args.uncapped,
                anchor_map=floating,
            )
            cleanup.callback(depth_mapping.close)
            logger.info("D435i depth and terrain maps enabled; save directory: %s", args.depth_out.resolve())

        ros_frames = start_ros(args, stage, depth_mapping, replay, app)
        if ros_frames is not None and not replay:
            ros_frames.bridge.task = args.task
        if ros_frames:
            cleanup.callback(ros_frames.close)
        if args.mode == "gamepad":
            joints, worker, command_source = create_motion(
                args, stage, command_source if args.expert is None else (lambda: (None, False)),
                ros_frames.bridge if ros_frames else None, sand, floating=floating
            )
            if args.expert is not None:
                from dig_expert import DigExpert
                from hydraulic_motion import DT, SteppedWorker

                worker = SteppedWorker(worker.motion, ros_frames.clock.hz)
                if worker.motion.soil_gate is not None:
                    worker.motion.soil_gate.feedback.clock = lambda: worker.motion.steps * DT
                expert = command_source = DigExpert(stage, joints, worker, sand, ros_frames.bridge.episode_requests,
                                                    cycles=args.expert, seed=args.sand_seed)
                if args.expert_variety:
                    expert.vary(**json.loads(args.expert_variety))
                logger.info("Expert collection: %d cycles per episode, seed %d, variety %s", args.expert, args.sand_seed,
                            args.expert_variety)
            if floating:
                from floating_base import FloatingArticulation

                articulation = FloatingArticulation(joints)
                cleanup.callback(articulation.close)
                logger.info("Lower carriage free: gravity and PhysX contacts drive the base; terrain frame is level.")
        live = LiveSensors.for_viewer(depth_mapping, ros_frames)
        if live:
            cleanup.callback(live.close)
        stream = live or ros_frames

        logger.info("Opened %s; Gaussian splats: %s", stage_path,
                    "hidden" if args.no_splat else [str(prim.GetPath()) for prim in splats])
        logger.info(
            "Display: %s. Close the Isaac Sim window to exit.",
            "scene viewport disabled" if sensor_only else str(viewport.camera_path),
        )
        timeline = omni.timeline.get_timeline_interface() if sand is not None or ros_frames is not None else None
        previous_motion_time = None
        frame = 0
        episode = 0  # gamepad mode: one per reset; replay numbers its loops instead
        replay_started, previous_loop, replay_ops = time.monotonic(), 0, {}
        while app.is_running() and (not args.frames or frame < args.frames):
            frame_started = time.perf_counter()
            if live:
                live.pace()
            if timeline and timeline.is_playing():
                raise RuntimeError("Keep physics paused while capturing kinematic USD poses")
            pose_reset = False
            if worker is not None:
                command, pose_reset = command_source() if command_source is not None else (None, False)
                if expert is not None:  # published after the last frame's clock: the action paired with that frame
                    stream.wait()
                    if expert.collecting:
                        ros_frames.bridge.segment = expert.segment
                    ros_frames.bridge.publish_command(command)
                requested = ros_frames.bridge.next_episode_request() if ros_frames is not None else None
                if requested or pose_reset:  # the operator's keep/discard, or B/R in the Isaac window (a keep)
                    pose_reset = True
                    episode += 1
                    logger.info("Episode %d starts (the last one: %s)", episode, requested or "keep")
                    if ros_frames is not None:
                        ros_frames.bridge.event_info["end"] = {"success": requested != "discard",
                                                               **(expert.result if expert is not None else {})}
                    if args.episodes and episode >= args.episodes:
                        break
                position, motion_time = worker.sample_timed(command, pose_reset)
                if articulation is None:
                    joints.apply(position)
                elif pose_reset:
                    articulation.reset()
                elif previous_motion_time is not None:
                    articulation.advance(position, motion_time - previous_motion_time)
                if pose_reset:
                    depth_mapping.clear()
            if ros_frames is not None and not live:
                ros_frames.bridge.spin()
            if ros_frames is not None and ros_frames.bridge.map_reset_requested.is_set():
                ros_frames.bridge.map_reset_requested.clear()
                depth_mapping.clear()
            if replay:
                if ros_frames is not None and ros_frames.clock.mode == "replay":
                    loop, index = divmod(ros_frames.count, len(replay))
                else:
                    elapsed = time.monotonic() - replay_started
                    loop = int(elapsed / replay_duration)
                    index = max(0, bisect.bisect_right(replay_times, elapsed % replay_duration) - 1)
                pose_reset = loop != previous_loop
                if pose_reset:
                    depth_mapping.clear()
                previous_loop = loop
                apply_transforms(stage, replay[index]["transforms"], replay_ops)
                motion_time = replay_times[index]
            if sand is not None:
                if pose_reset or previous_motion_time is None:
                    sand.reset()
                    if ros_frames is not None and not replay:  # the next start event records this episode's sand
                        ros_frames.bridge.event_info["start"] = {"soil": dict(sand.parameters),
                                                                 "terrain": sand.sampled.get("terrain"),
                                                                 **(expert.sampled if expert is not None else {})}
                    if args.sand_seed is not None:
                        logger.info("Random sand: %s", json.dumps(sand.sampled))
                elif motion_time > previous_motion_time:
                    started = time.perf_counter()
                    changed = sand.update(motion_time - previous_motion_time, publish=False)
                    stepped = time.perf_counter()
                    sand_step_ms.append((stepped - started) * 1000)
                    sand_step_total += sand_step_ms[-1]
                    if changed:
                        sand.publish()
                        sand_publish_ms.append((time.perf_counter() - stepped) * 1000)
                        sand_publish_total += sand_publish_ms[-1]
                previous_motion_time = motion_time
            frame += 1
            # A depth capture already pumps Kit and renders through Replicator.
            # Service the ordinary viewport only when no capture was due.
            if stream:
                captured = stream.update(loop if replay else episode, replay[index]["timestamp_ns"] if replay else None)
            else:
                captured = depth_mapping is not None and depth_mapping.update()
            if not captured:
                app.update()
            if worker is not None and worker.started is None:
                # Exclude shader/camera initialization from the live control timing.
                worker.start()
                report_start, report_frame, report_samples = time.monotonic(), frame, depth_mapping.sample_count
            frame_ms.append((time.perf_counter() - frame_started) * 1000)
            now = time.monotonic()
            if worker is not None and now - report_start >= 5:
                elapsed = now - report_start
                report = worker.report()
                inference = report["inference_ms"].get("p95", 0)
                status = (
                    f"Control {report['achieved_hz']:.1f} Hz | MLP p95 {inference:.2f} ms | "
                    f"{'IR' if live else 'viewer loop'} {(frame - report_frame) / elapsed:.1f} Hz | "
                    f"maps {(depth_mapping.sample_count - report_samples) / elapsed:.1f} Hz | "
                    f"dropped {report['dropped_wall_s']:.3f} s | clips {report['velocity_clip_steps']} | "
                    f"basin contact ticks {report['basin_contact_steps']}"
                )
                frames = frame - report_frame
                logger.info("%s | sand %.1f ms step, %.1f ms publish per frame",
                            status, sand_step_total / frames, sand_publish_total / frames)
                sand_step_total = sand_publish_total = 0.0
                report_start, report_frame, report_samples = now, frame, depth_mapping.sample_count
            if args.snapshot and frame == min(args.frames or 120, 120):
                save_snapshot(app, viewport, args.snapshot)
        if sand is not None:
            from hydraulic_motion import percentiles

            logger.info("Sand timing (ms): step=%s, publish=%s", percentiles(sand_step_ms), percentiles(sand_publish_ms))
        if live and worker is None:
            (args.depth_out / "sensor_rates.json").write_text(json.dumps(live.report(), indent=2) + "\n")
        if depth_mapping is not None:
            depth_mapping.save()
            logger.info("Saved D435i depth and terrain maps to %s", args.depth_out.resolve())
    except BaseException:
        logger.exception("3DGS viewer failed")
        exit_code = 1
        raise
    finally:
        with cleanup:
            if worker is not None:
                worker.close()
                from hydraulic_motion import percentiles

                report = worker.report()
                report.update(
                    render_loop_ms=percentiles(frame_ms),
                    sensor_rates=live.report() if live else {},
                    dynamics=not args.nodynamics,
                    soil_backend=args.soil_backend,
                    viewport_enabled=not sensor_only,
                    ir_width=args.ir_width,
                )
                args.depth_out.mkdir(parents=True, exist_ok=True)
                (args.depth_out / "control_performance.json").write_text(json.dumps(report, indent=2) + "\n")
                logger.info("Control timing: %s", json.dumps(report))


if __name__ == "__main__":
    main()
