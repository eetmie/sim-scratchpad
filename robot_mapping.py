"""One adapter to the robot's projection, masking, fusion and FastDEM code.

Used by the Isaac viewer, paired depth comparisons and offline filter benchmarks.
The robot checkout owns the algorithms. The live simulator uses checked-in settings;
recorded comparisons explicitly select the dataset and robot checkout's settings.
"""

import copy
import functools
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from heightmap_config import STREAMS, configuration_files, reduced_depth_sensor
from mapping_sources import named_checkouts, robot_source
from threadpoolctl import ThreadpoolController

ROOT = Path(__file__).resolve().parent


@functools.lru_cache(maxsize=1)
def blas_controller():
    # Enumerating Kit's loaded DLLs on every scan costs far more than mapping.
    return ThreadpoolController()


def mapping_arguments(parser):
    parser.add_argument(
        "--mapping",
        choices=("robot", "preview"),
        default="robot",
        help="Robot filters + FastDEM (default), or the legacy preview",
    )
    parser.add_argument(
        "--robot-repo",
        type=Path,
        help="kaivuriprokkis checkout; defaults to KAIVURI_REPO or discovery by repository name",
    )
    parser.add_argument(
        "--fastdem", type=Path, help="FastDEM executable (default: scratchpad build, then the robot checkout)"
    )


def robot_checkout(path=None):
    return robot_source(path, near=ROOT.parent)


def fastdem_binary(path=None, *, repo=None):
    executable = "fastdem_replay.exe" if os.name == "nt" else "fastdem_replay"
    builds = ("build-mingw", "build", "build/Release") if os.name == "nt" else ("build",)
    path = path or os.environ.get("FASTDEM_EXE")
    if path is not None:
        candidates = [Path(path).expanduser()]
    else:
        candidates = [
            ROOT / directory / build / executable
            for directory in (".cache/fastdem", "logs/fastdem")
            for build in builds
        ]
        repo = repo or os.environ.get("KAIVURI_REPO")
        robot_repos = [Path(repo)] if repo else named_checkouts("kaivuriprokkis", near=ROOT.parent)
        candidates.extend(checkout / "native_stack/tools/heightmap_bench" / executable for checkout in robot_repos)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = ", ".join(map(str, candidates))
    raise FileNotFoundError(f"FastDEM not found: {searched}. Build it with build_fastdem.py or pass --fastdem PATH")


@functools.lru_cache(maxsize=4)
def load_robot_mapper(repo):
    repo = robot_checkout(repo)
    tools = repo / "native_stack/tools"
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("robot_heightmap_mapper", tools / "heightmap_bench/mapper.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def millimetres(height):
    result = np.full(height.shape, -32768, np.int16)
    known = np.isfinite(height)
    result[known] = np.clip(np.rint(height[known] * 1000), -32767, 32767).astype(np.int16)
    return result


class RobotPolicy:
    def __init__(
        self, repo, dataset=None, session=0, *, config=None, empirical_correction=False, overrides=None, depth_divisor=1
    ):
        metadata, files = configuration_files(dataset, session, config=config)
        self.metadata = json.loads(metadata.read_text(encoding="utf-8"))
        self.repo = robot_checkout(repo)
        self.mapper = load_robot_mapper(self.repo)
        native = self.repo / "native_stack"
        if dataset is None:
            pipeline = metadata.parent / "pipeline.json"
            arm_model = (metadata.parent / self.metadata["arm_model"]).resolve()
            self.config = metadata.parent / "fastdem.yaml"
            self.tool_tip = self.metadata["tool_tip_m"]
        else:
            pipeline = native / "config/heightmap_pipeline.json"
            arm_model = native / "config/arm_model.npz"
            self.config = native / "tools/heightmap_bench/fastdem.yaml"
            self.tool_tip = None
        self.sources = {
            "tools/heightmap_bench/mapper.py": native / "tools/heightmap_bench/mapper.py",
            "tools/sand_height.py": native / "tools/sand_height.py",
            "pipeline": pipeline,
            "arm_model": arm_model,
            "fastdem_config": self.config,
            "heightmaps": metadata,
            **{f"camera/{name}": files[key] for name, key in STREAMS.items()},
        }
        self.policy = json.loads(pipeline.read_text(encoding="utf-8"))
        self.policy["projection"].update(overrides or {})
        self.projection = SimpleNamespace(**self.policy["projection"], arm_model=str(arm_model))
        self.mapper.sh.load_arm(self.projection)
        self.arm = self.mapper.sh.ARM
        self.blas = blas_controller()
        self.calibration = copy.deepcopy(self.metadata["calibration"])
        if not empirical_correction:
            self.calibration["depth_correction"] = {}
        if depth_divisor == 1:
            self.projector = self.mapper.DepthProjector(self.calibration, files, self.projection)
        else:
            self.projection.stride = max(1, round(self.projection.stride / depth_divisor))
            # The robot projector builds rays from calibration files at construction.
            with tempfile.TemporaryDirectory() as directory:
                scaled = {}
                for key, original in files.items():
                    sensor = reduced_depth_sensor(json.loads(original.read_text()), depth_divisor)
                    scaled[key] = Path(directory) / f"{key}.depth.json"
                    scaled[key].write_text(json.dumps(sensor))
                self.projector = self.mapper.DepthProjector(self.calibration, scaled, self.projection)
        self.revision = subprocess.check_output(["git", "-C", str(self.repo), "rev-parse", "HEAD"], text=True).strip()

    def provenance(self):
        return {
            "backend": "robot",
            "robot_repo": str(self.repo),
            "robot_revision": self.revision,
            "pipeline": self.policy,
            "calibration": self.calibration,
            "source_sha256": {
                name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in self.sources.items()
            },
            "map_age_units": "accepted paired map updates; 65535 means unknown",
        }

    def set_optical_poses(self, states, poses):
        """Use actual simulated camera poses, expressed in the same frame as FK.

        Resolve both mounts before scanning either camera, including camera-body exclusion.
        """
        for name, key in STREAMS.items():
            rotation, translation = self.mapper.sh.link_pose(states[name], self.projector.mounts[key].link)
            actual = poses[name]
            mount = self.projector.mounts[key]
            replacement = self.mapper.sh.Mount(
                mount.link,
                rotation.T @ actual[:3, :3],
                rotation.T @ (actual[:3, 3] - translation),
                mount.n,
                mount.d,
            )
            self.projector.mounts[key] = replacement
            self.projector.all_mounts[key] = replacement

    def scan(self, name, image, state):
        # The upstream module uses one global arm model; keep independent sweep profiles isolated.
        self.mapper.sh.ARM = self.arm
        with self.blas.limit(limits=1, user_api="blas"):
            return self.projector.scan(STREAMS[name], image.astype("<u2", copy=False).tobytes(), state)

    def fuse(self, scans, yaw, engine):
        with self.blas.limit(limits=1, user_api="blas"):
            return self.mapper.update(
                engine,
                [scans[name] for name in STREAMS],
                yaw,
                self.projection.arm_min_view_deg,
                self.projection.arm_min_forward_m,
            )

    def engine(self, path=None):
        return self.mapper.FastDEM(fastdem_binary(path, repo=self.repo), self.config)


def machine_height(stage):
    """How high the machine's root is placed in the stage [m]."""
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath("/World/excavator_bucket") if stage is not None else None
    if not prim:
        return 0.0
    return float(np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation())[3, 2])


class UsdRobotPose:
    """Translate live USD poses to the robot's level frame and FK status contract."""

    def __init__(self, stage, repo, ground_z, *, tip=None):
        self.stage, self.ground_z = stage, ground_z
        self.rest = machine_height(stage)
        if tip is None:
            import yaml

            config = robot_checkout(repo) / "configuration_files/profiles/jetson/control_config.yaml"
            tip = yaml.safe_load(config.read_text())["robot"]["tool"]["parent_to_tip_xyz"]
        self.tip = np.asarray(tip, dtype=float)
        if self.tip.shape != (3,) or not np.isfinite(self.tip).all():
            raise ValueError("Tool tip must contain three finite coordinates in metres")

    def level(self):
        """The robot's height zero in the stage [m]. It belongs to the robot, so it follows a machine placed higher;
        with a ``map_base`` the machine rocks on its tracks instead, and the zero stays."""
        return self.ground_z + machine_height(self.stage) - self.rest

    def sample(self, camera_poses, *, map_base=None):
        from scipy.spatial.transform import Rotation

        from pxr import UsdGeom

        root = "/World/excavator_bucket"
        cache = UsdGeom.XformCache()
        world = {
            name: np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(f"{root}/{name}"))).T
            for name in ("lower_carriage", "upper_carriage", "lift_boom", "tilt_boom", "tool_body")
        }
        base = world.pop("lower_carriage")
        # A floating robot can translate as it rocks on its tracks. Register all
        # exposures in one level grid while retaining the actual link and camera poses.
        ground = self.level()
        if map_base is not None:
            base, ground = map_base, self.ground_z
        base_quaternion = Rotation.from_matrix(base[:3, :3]).as_quat(scalar_first=True)
        yaw = 2 * np.arctan2(base_quaternion[3], base_quaternion[0])
        c, s = np.cos(yaw), np.sin(yaw)
        stage_to_native = np.eye(4)
        stage_to_native[:3, :3] = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
        stage_to_native[:3, 3] = -stage_to_native[:3, :3] @ [base[0, 3], base[1, 3], ground]
        links = np.stack([stage_to_native @ matrix for matrix in world.values()])
        quaternions = Rotation.from_matrix(links[:, :3, :3]).as_quat(scalar_first=True)
        # Match the controller's swing/twist extraction; Euler heading includes a tilt-dependent yaw error.
        slew = 2 * np.arctan2(quaternions[0, 3], quaternions[0, 0])
        state = {
            "fk_valid": True,
            "imu_healthy": True,
            "fk_cabin_tilt": True,
            "fk_joint_xyz_m": links[:, :3, 3],
            "fk_link_quat_wxyz": quaternions,
            "fk_xyz_m": links[3, :3, :3] @ self.tip + links[3, :3, 3],
            "slew_yaw_rad": float((slew + np.pi) % (2 * np.pi) - np.pi),
        }
        return state, {name: stage_to_native @ matrix for name, matrix in camera_poses.items()}, base, stage_to_native
