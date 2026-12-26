"""The measured sand opening in demo_env.usd and its bucket-driven soil simulation."""

import math

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import ConvexHull
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from sand_random import LOAD_GAINS, SOIL_PARAMETERS, load_config, random_soil, random_terrain, terrain_surface
from soil import HALF_WIDTH, PROFILE
from world_contact import COLLISION_SCOPE, WorldColliders, object_stamp

PIT_PATH = "/Environment/SandPit"
MAT_PATH = f"{COLLISION_SCOPE}/floor"
BUCKET_PATH = "/World/excavator_bucket/bucket"
PIT_CENTER = np.array((0.5167369417714368, 0.056699967024014))
PIT_SIZE = np.array((0.5344393589769836, 0.6302390215610124))
PIT_YAW_DEG = -0.22269140437795298
# Slopes and height [m] of the frame and the carpet, level since tools/level_room.py. The scan agrees within 4 mm.
RIM_PLANE = np.array((0.0, 0.0, -0.0116864))
ROOM_FLOOR_PLANE = np.array((0.0, 0.0, -0.0796436))
MAT_BOUNDS = np.array(((-0.35, -0.80), (1.10, 0.92)))
MAT_THICKNESS = 0.02
DEPTH = 0.080  # edge to floor, measured by hand 2026-12-23
RIM_WIDTH = 0.010  # Wooden border in the scan fit.
OVERLAP = 0.0015
MAX_FRAME_DT = 0.25
PLATFORM_EDGE = 0.19  # stage x just inside the platform's edge facing the pit [m]
SLOT_ENDS = 0.07  # the slot runs this far past the pit's corners, to the end of the platform's slide [m]
CUT_EDGE = np.array((0.0, 0.093, -0.085))  # middle of the bucket's cutting edge, from soil.PROFILE
_mouth = PROFILE[-1] - PROFILE[0]
_out = np.array((-_mouth[1], _mouth[0])) / np.linalg.norm(_mouth)
_out *= -np.sign(_out @ (PROFILE.mean(axis=0) - PROFILE[0]))
# Half-planes (a, b, c with a*y + b*z + c <= 0) of the bucket cavity plus a 3 cm heap above its mouth.
_CAVITY = ConvexHull(np.vstack((PROFILE, PROFILE[[0, -1]] + 0.03 * _out))).equations
CUT_SPEED = 0.02  # [m/s] below this the cutting resistance fades, so a parked bucket is not pushed
FINE_GRAIN_COLOR = (0.84, 0.58, 0.32)  # shortcut: MPM's finer grains shade each other more, fitted by eye as well
GRAIN_COLOR = (0.36, 0.24, 0.13)  # shortcut: brighter than the bed to offset shadows between spheres, fitted by eye to one render
_yaw = math.radians(PIT_YAW_DEG)
_rotation = np.array(((math.cos(_yaw), -math.sin(_yaw)), (math.sin(_yaw), math.cos(_yaw))))


def local_xy(xy):
    return (np.asarray(xy) - PIT_CENTER) @ _rotation


def rim_height(xy):
    return np.asarray(xy) @ RIM_PLANE[:2] + RIM_PLANE[2]


def room_floor_height(xy):
    return np.asarray(xy) @ ROOM_FLOOR_PLANE[:2] + ROOM_FLOOR_PLANE[2]


def texture_uv(xy):
    return (local_xy(xy) / PIT_SIZE + 0.5).astype(np.float32)


def _uv_coordinates(points):
    local = np.column_stack((local_xy(points[:, :2]), points[:, 2]))
    top = (local[:, :2] / PIT_SIZE + 0.5).astype(np.float32)
    depth = points[:, 2] - rim_height(points[:, :2])
    side_x, side_y = top.copy(), top.copy()
    side_x[:, 0] = depth / PIT_SIZE[0] + 0.5
    side_y[:, 1] = depth / PIT_SIZE[1] + 0.5
    return local, np.stack((side_x, side_y, top))


def _projection_axes(local, corners):
    a, b, c = (local[column] for column in corners.T)
    # From the side a face shows sand from the middle of the photo, lighter or darker than around it. On loose slopes
    # that made flakes, so only faces over 60 degrees are drawn from there; from above they stretch at most twice.
    return (np.abs(np.cross(b - a, c - a)) * (1.0, 1.0, math.sqrt(3))).argmax(axis=1)


def surface_uv(points, faces, counts=None):
    """Return indexed face-varying UVs using the least-stretched axis of each face."""
    indices = np.asarray(faces).ravel()
    if not len(indices):
        return np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=np.int32)
    local, values = _uv_coordinates(points)
    if counts is None:
        axes = np.repeat(_projection_axes(local, indices.reshape(-1, 3)), 3)
    else:
        counts = np.asarray(counts)
        starts = np.r_[0, np.cumsum(counts[:-1])]
        axes = np.repeat(_projection_axes(local, indices[starts[:, None] + np.arange(3)]), counts)
    return values.reshape(-1, 2), (indices + axes * len(points)).astype(np.int32)


def set_surface_uv(mesh, points, faces, counts=None):
    values, indices = surface_uv(points, faces, counts)
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    uv.Set(Vt.Vec2fArray.FromNumpy(values))
    uv.SetIndices(Vt.IntArray.FromNumpy(indices))


def corners():
    half = PIT_SIZE / 2 + OVERLAP
    xy = np.array(((-1, -1), (1, -1), (1, 1), (-1, 1))) * half
    xy = xy @ _rotation.T + PIT_CENTER
    return np.column_stack((xy, rim_height(xy)))


def _mesh(stage, path, points, faces, counts=None, normals=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    points = np.ascontiguousarray(points, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    vt_points = Vt.Vec3fArray.FromNumpy(points)
    mesh.GetPointsAttr().Set(vt_points)
    mesh.GetFaceVertexCountsAttr().Set(
        Vt.IntArray(len(faces) // 3, 3) if counts is None else Vt.IntArray(counts)
    )
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.GetExtentAttr().Set(
        UsdGeom.PointBased.ComputeExtent(vt_points) if len(points) else Vt.Vec3fArray(((0, 0, 0), (0, 0, 0)))
    )
    if normals is not None:
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype=np.float32)))
    set_surface_uv(mesh, points, faces, counts)
    return mesh


def _initial_fill():
    half = PIT_SIZE / 2 + OVERLAP
    nx, ny = np.ceil(2 * half / 0.005).astype(int) + 1
    xx, yy = np.meshgrid(np.linspace(-half[0], half[0], nx), np.linspace(-half[1], half[1], ny))
    xy = np.column_stack((xx.ravel(), yy.ravel())) @ _rotation.T + PIT_CENTER
    points = np.column_stack((xy, rim_height(xy)))
    ids = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]
    faces = np.stack((a, b, c, a, c, d), axis=-1).ravel()
    normal = np.array((-RIM_PLANE[0], -RIM_PLANE[1], 1.0))
    normals = np.tile(normal / np.linalg.norm(normal), (len(points), 1))
    return points, faces, normals


def build_mat_collider(stage):
    """Match the soil's carpet support, leaving the basin open to its own bottom."""
    UsdGeom.Scope.Define(stage, COLLISION_SCOPE).MakeInvisible()
    lo, hi = MAT_BOUNDS
    outer = np.array(((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])))
    xy = np.vstack((outer, corners()[:, :2]))
    top = np.column_stack((xy, room_floor_height(xy)))
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        face = (i, j, j + 4, i + 4)
        faces.extend((face, tuple(k + 8 for k in reversed(face)),
                      (i, i + 8, j + 8, j), (i + 4, j + 4, j + 12, i + 12)))
    mat = _mesh(stage, MAT_PATH, np.vstack((top, top - (0, 0, MAT_THICKNESS))), faces, counts=[4] * 16)
    UsdPhysics.CollisionAPI.Apply(mat.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mat.GetPrim()).CreateApproximationAttr("none")
    mat.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    return mat


def configure_grains(stage, grains):
    # RTX 6.2 fails to build textured Points when it treats the texcoord as uniform.
    material = UsdShade.Material.Define(stage, f"{PIT_PATH}/GrainMaterial")
    surface = UsdShade.Shader.Define(stage, f"{material.GetPath()}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(GRAIN_COLOR)
    surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set((0., 0., 0.))  # lit like the bed
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.)
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(grains.GetPrim()).Bind(material)
    grains.SetWidthsInterpolation(UsdGeom.Tokens.vertex)


def build(stage, texture_asset_path):
    """Author an open, 8 cm deep collider and a textured initial fill; do not save the stage."""
    from sand_texture import create_sand_material

    pit = UsdGeom.Xform.Define(stage, PIT_PATH)
    top = corners()
    bottom = top - (0, 0, DEPTH)
    # Normals face into the open basin so collision triangles support its contents.
    faces = np.array(((0, 1, 2, 3), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)))
    basin = _mesh(stage, f"{PIT_PATH}/Basin", np.vstack((bottom, top)), faces, counts=[4] * 5)
    UsdPhysics.CollisionAPI.Apply(basin.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(basin.GetPrim()).CreateApproximationAttr("none")
    points, indices, normals = _initial_fill()
    sand = _mesh(stage, f"{PIT_PATH}/Sand", points, indices, normals=normals)
    grains = UsdGeom.Points.Define(stage, f"{PIT_PATH}/MovingGrains")
    grains.CreatePointsAttr(Vt.Vec3fArray())
    grains.CreateWidthsAttr(Vt.FloatArray())
    grains.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    configure_grains(stage, grains)
    material = create_sand_material(stage, f"{PIT_PATH}/Material", texture_asset_path)
    for geom in (sand, basin):
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(material)
    prim = pit.GetPrim()
    prim.CreateAttribute("sand:depth", Sdf.ValueTypeNames.Double, custom=True).Set(DEPTH)
    build_mat_collider(stage)
    return pit


def create_soil(device=None, *, stage=None, backend="pbd"):
    """Use a soil solver with the measured opening and its sloping rim; ``backend`` is pbd, mpm or mpm-explicit."""
    import warp as wp
    import soil as solver

    if device is None:
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
    if wp.get_device(device).is_cuda:
        # Pay the kernel load at startup, before the first synchronized capture.
        wp.load_module(module=solver, device=device)
    floor = float(room_floor_height(PIT_CENTER))
    # config/sand.json matches the recorded compact scoop; 6 mm parcels avoid saturating the bounded pool on that cut.
    material = {name: value for name, value in load_config(backend=backend)["soil"].items()
                if name in solver.SoilConfig.__dataclass_fields__}
    if backend not in ("pbd", "mpm", "mpm-explicit"):
        raise ValueError(f"Unknown soil backend {backend!r}; expected pbd, mpm or mpm-explicit")
    if backend == "mpm":
        from soil_mpm import MpmSoil as soil_class
    elif backend == "mpm-explicit":
        from soil_explicit import ExplicitSoil as soil_class
    else:
        soil_class = solver.Soil
    soil = soil_class(solver.SoilConfig(cell=0.006, floor=floor, ground=floor, capacity=12000,
                                        substeps=4, iterations=4, **material),
                      device=device)
    xy = np.dstack((soil.cx, soil.cy))
    local = np.abs(local_xy(xy))
    half = PIT_SIZE / 2 + OVERLAP
    soil.block = np.all(local < half, axis=-1)
    lip = np.all(local < half + math.ceil(RIM_WIDTH / soil.cfg.cell) * soil.cfg.cell, axis=-1)
    rim = rim_height(xy).astype(np.float32)
    # Only the narrow wooden lip supports grains at rim height; spills fall to the carpet.
    outside = np.where(lip, rim, room_floor_height(xy))
    soil.plain = np.where(soil.block, rim - DEPTH, outside).astype(np.float32)
    if stage is not None:
        WorldColliders(stage).raise_ground(soil.cx, soil.cy, soil.plain)
        # The colliders leave a 4 cm slot between the machine's platform and the frame; the scan is solid there.
        offset = local_xy(xy)
        slot = (offset[..., 0] < -half[0]) & (soil.cx > PLATFORM_EDGE) & (np.abs(offset[..., 1]) < half[1] + SLOT_ENDS)
        soil.plain[slot] = np.maximum(soil.plain, rim)[slot]
    soil.reset(top=rim, stamp=None if stage is None else object_stamp(stage, soil.cx, soil.cy))
    return soil


class _BedTopology:
    """Cache occupied triangles and separately track height-dependent bridges across solid steps."""

    def __init__(self, soil, occupied, tucked=None):
        """``tucked``: dry wall cells the drawn sand runs on into, see SandController._tuck."""
        self.occupied, self.tucked = occupied, tucked
        self.indices = soil.indices
        rows, cols = np.nonzero(occupied)
        self.faces = None
        self.keep_steps = None
        if not len(rows):
            self.window = None
            self.used = np.empty(0, dtype=np.int32)
            self.faces = np.empty((0, 3), dtype=np.int32)
            return
        # The outer ring provides central differences for normals at the wet edge.
        y0, x0 = max(0, rows.min() - 2), max(0, cols.min() - 2)
        y1, x1 = min(soil.n, rows.max() + 3), min(soil.n, cols.max() + 3)
        self.window = np.s_[y0:y1, x0:x1]
        wet = occupied[self.window]
        wet_cells = wet[:-1, :-1] | wet[:-1, 1:] | wet[1:, :-1] | wet[1:, 1:]
        cells = soil.indices.reshape(soil.n - 1, soil.n - 1, 2, 3)[y0:y1-1, x0:x1-1]
        indices = cells[wet_cells].reshape(-1, 3)
        triangles = (indices // soil.n - y0) * (x1 - x0) + (indices % soil.n - x0)
        self.threshold = 2 * soil.cfg.cell
        drawn = np.any(wet.ravel()[triangles], axis=1)
        inside = np.zeros(len(triangles), dtype=bool)  # sand up to and into a wall, all at the sand's own height
        if tucked is not None:
            inner = tucked[self.window].ravel()[triangles]
            inside = np.any(inner, axis=1) & np.all(inner | wet.ravel()[triangles], axis=1)
        self.candidates, inside = triangles[drawn | inside], inside[drawn | inside]
        support = soil.base[self.window].ravel()[self.candidates]
        self.steps = np.flatnonzero((np.ptp(support, axis=1) > self.threshold) & ~inside)
        self.tops = support[self.steps].max(axis=1)

    def update(self, points):
        corners = points[self.candidates[self.steps], 2]
        # Sand higher than the step slopes down onto it; without those triangles one looks into the heap.
        keep = (np.ptp(corners, axis=1) <= self.threshold) | (corners.min(axis=1) >= self.tops - 1e-5)
        if self.faces is not None and np.array_equal(keep, self.keep_steps):
            return False
        self.keep_steps = keep
        valid = np.ones(len(self.candidates), dtype=bool)
        valid[self.steps] = keep
        triangles = self.candidates[valid]
        used = np.zeros(len(points), dtype=bool)
        used[triangles] = True
        self.used = np.flatnonzero(used)
        remap = np.empty(len(points), dtype=np.int32)
        remap[self.used] = np.arange(len(self.used), dtype=np.int32)
        self.faces = remap[triangles]
        return True


class _BedTexture:
    """Update UV coordinates for moved vertices and projection choices for their incident faces."""

    def __init__(self, points, faces):
        self.points = points
        self.local, self.values = _uv_coordinates(points)
        self.axes = _projection_axes(self.local, faces)
        self.indices = (faces + self.axes[:, None] * len(points)).astype(np.int32)

    def update(self, points, faces):
        changed = (
            (points[:, 0] != self.points[:, 0])
            | (points[:, 1] != self.points[:, 1])
            | (points[:, 2] != self.points[:, 2])
        )
        if not changed.any():
            return False, False
        self.points = points
        self.local[changed], self.values[:, changed] = _uv_coordinates(points[changed])
        dirty = changed[faces[:, 0]] | changed[faces[:, 1]] | changed[faces[:, 2]]
        axes = _projection_axes(self.local, faces[dirty])
        projection_changed = not np.array_equal(axes, self.axes[dirty])
        if projection_changed:
            self.axes[dirty] = axes
            self.indices[dirty] = faces[dirty] + axes[:, None] * len(points)
        return True, projection_changed


class SandController:
    """Publish resting soil and moving grains into a disposable session layer."""

    def __init__(self, stage, device=None, *, gamepad=False, config=None, seed=None, backend="pbd"):
        """``config`` replaces config/sand.json; a ``seed`` draws new terrain and soil on every reset.

        ``backend`` "mpm" simulates the whole pit as a Newton MPM continuum instead of PBD grains (CUDA only);
        "mpm-explicit" does so with frictional grains that heap up as real sand does.
        """
        self.stage = stage
        self.gamepad = gamepad
        self.step_hz = 60 if gamepad else 120
        self.bucket = UsdGeom.Xformable(stage.GetPrimAtPath(BUCKET_PATH))
        if not self.bucket:
            raise ValueError(f"Missing bucket: {BUCKET_PATH}")
        self.previous_transform = self.bucket.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        self.backend = backend
        self.soil = create_soil(device, stage=stage, backend=backend)
        self.feedback = None
        self._carry = 0.0
        self.config = load_config(config, backend)
        self.parameters = dict(self.config["soil"])
        if config is not None:
            self.set_soil(**self.parameters)
        self._rng = None if seed is None else np.random.default_rng(seed)
        self.keep_pit = False  # the next reset leaves the pit's sand as it lies and only clears the rest
        self.sampled = {}
        self._reset_publication()
        self._initial_height = self.soil.height.copy()
        base = np.lib.stride_tricks.sliding_window_view(np.pad(self.soil.base, 1, mode="edge"), (3, 3))
        self._support_edges = np.ptp(base, axis=(-2, -1)) > 2 * self.soil.cfg.cell
        self.layer = Sdf.Layer.CreateAnonymous("sand-runtime.usda")
        session = stage.GetSessionLayer()
        session.subLayerPaths = [self.layer.identifier, *session.subLayerPaths]

    def _reset_publication(self):
        self._published_version = None
        self._topology = None
        self._texture = None
        self._sand = None
        self._grains = None
        self._load = None
        self._uv = None
        self._grain_widths = None

    def enable_load_feedback(self, feedback, bulk_density=None):
        """Return the shell reaction to the arm, by default with the configured bulk density [kg/m³]."""
        if bulk_density is not None:
            self.parameters["bulk_density"] = bulk_density
        self.soil.enable_bucket_impulse(self.parameters["bulk_density"])
        self.feedback = feedback
        self._set_load_parameters()
        self.feedback.reset()

    def _set_load_parameters(self):
        self.feedback.gain = np.array([self.parameters[name] for name in LOAD_GAINS])
        self.feedback.min_speed = self.parameters["min_soil_speed"]

    def set_soil(self, **parameters):
        """Change soil parameters between steps; config/sand.json lists the names."""
        unknown = sorted(set(parameters) - set(SOIL_PARAMETERS))
        if unknown:
            raise ValueError(f"Unknown soil parameter {unknown}; expected some of {list(SOIL_PARAMETERS)}")
        self.parameters.update(parameters)
        for name, value in parameters.items():
            if hasattr(self.soil.cfg, name):
                setattr(self.soil.cfg, name, float(value))
        self.soil.plan_dt = None  # recorded kernel launches capture friction and cohesion
        if self.feedback is not None:
            self._set_load_parameters()
            if "bulk_density" in parameters:
                self.soil.enable_bucket_impulse(self.parameters["bulk_density"])

    def reset(self, terrain=None):
        """Restore the fill and reseed from the bucket's applied pose.

        ``terrain`` is a sand_random terrain dict. Without it, a seeded controller draws new terrain
        and soil parameters, and an unseeded one uses the config's terrain or else the saved flat fill.
        ``sampled`` records what was applied.
        """
        self.sampled = {}
        if terrain is None and self._rng is not None:
            ranges = self.config.get("randomize", {})
            self.sampled["soil"] = random_soil(self._rng, ranges.get("soil", {}))
            self.set_soil(**self.sampled["soil"])
            terrain = random_terrain(self._rng, PIT_SIZE / 2, ranges.get("terrain", {}))
        terrain = terrain or self.config.get("terrain")
        top = self._initial_height
        if self.keep_pit:
            self.keep_pit = False
            self.sampled["terrain"], top = {"kept": True}, self._left_over()
        elif terrain:
            self.sampled["terrain"] = terrain
            xy = np.dstack((self.soil.cx, self.soil.cy))
            top = rim_height(xy) + terrain_surface(terrain, local_xy(xy), PIT_SIZE / 2, DEPTH, self.soil.cfg.cell)
        # Objects such as the container are stamped where they stand now, so a moved one is picked up.
        self.soil.reset(top=top, stamp=object_stamp(self.stage, self.soil.cx, self.soil.cy))
        self._carry = 0.0
        self.previous_transform = self.bucket.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        self._clear_layer()
        self._reset_publication()
        if self.feedback is not None:
            self.feedback.reset()
        if terrain:
            self.publish()  # the saved scene only holds the flat fill

    def _left_over(self):
        """The pit's surface now, as a fill height. The drawn bed lies a few millimetres over the sand it stands for:
        lowered by that much, so that the pit gains nothing from one take to the next."""
        soil, area = self.soil, self.soil.cfg.cell**2
        surface = np.maximum(soil.height, soil.base)
        low, high = corners()[:, :2].min(0), corners()[:, :2].max(0)
        volume = soil.volume_inside((*low, -np.inf), (*high, np.inf)) if self.backend != "pbd" else math.inf
        thick = (surface - soil.base)[soil.block]
        lower = min(np.linspace(0.0, 0.02, 201), key=lambda d: abs(np.maximum(thick - d, 0).sum() * area - volume))
        return np.where(soil.block, np.maximum(surface - lower, soil.base), soil.plain)

    def _clear_layer(self):
        """Back to the saved scene, without making or removing a prim: batched collection copies only values."""
        if self._load is None:
            self.layer.Clear()
            return
        paths = []
        self.layer.Traverse(Sdf.Path.absoluteRootPath, paths.append)
        load = self._load.GetPath()
        with Sdf.ChangeBlock():
            for path in paths:
                if path.IsPrimPropertyPath() and not path.HasPrefix(load):
                    del self.layer.GetPrimAtPath(path.GetPrimPath()).properties[path.name]
        with Usd.EditContext(self.stage, self.layer):
            self._load.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)

    def close(self):
        session = self.stage.GetSessionLayer()
        session.subLayerPaths = [p for p in session.subLayerPaths if p != self.layer.identifier]

    def update(self, delta_time, matrix=None, *, publish=True):
        """Step toward the applied USD pose and report whether the render geometry changed."""
        if not np.isfinite(delta_time) or delta_time <= 0:
            return False
        sampled_at = self.feedback.clock() if self.feedback is not None else None
        matrix = (
            self.bucket.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            if matrix is None else Gf.Matrix4d(*np.asarray(matrix, dtype=float).ravel())
        )
        if self.soil.resting and matrix == self.previous_transform:
            self._carry = 0.0
            if self.feedback is not None:
                self.feedback.reset()
            return False
        # A fixed soil tick: the grains' push on the bucket scales with the tick length, so a tick
        # that followed the frame rate made the same dig several times heavier in a fast viewer.
        self._carry += min(delta_time, MAX_FRAME_DT)
        steps = int(self._carry * self.step_hz + 1e-9)
        if not steps:
            return False  # the bucket's motion waits, with its start pose, for the next whole tick
        self._carry -= steps / self.step_hz
        delta_time = steps / self.step_hz
        previous_position = np.asarray(self.previous_transform.ExtractTranslation())
        translation = np.asarray(matrix.ExtractTranslation())
        previous_quaternion = Gf.Transform(self.previous_transform).GetRotation().GetQuat()
        quaternion = Gf.Transform(matrix).GetRotation().GetQuat()
        version = self.soil.version
        for step in range(steps):
            t = (step + 1) / steps
            position = (1 - t) * previous_position + t * translation
            rotation = Gf.Slerp(t, previous_quaternion, quaternion)
            pose = np.array((*position, *rotation.GetImaginary(), rotation.GetReal()), dtype=np.float32)
            self.soil.step(pose, delta_time / steps)
        if self.backend != "pbd":
            self.soil.draw()  # once per frame: the particle copy and the bed fit cost more than a step
        cut = self._cutting_wrench(self.previous_transform, matrix, delta_time)
        after = np.asarray(matrix)
        self.previous_transform = matrix
        changed = self.soil.version != version or self.soil.active.any()
        if self.feedback is not None:
            if changed:
                # All substeps share a fixed moment origin. Read once per active frame.
                wrench = self.soil.bucket_impulse.numpy() / delta_time
                self.feedback.update(wrench + cut + self._carried_weight(after, wrench[0, 2]), sampled_at)
                self.soil.bucket_impulse.zero_()
            else:
                self.feedback.reset()
        if changed and publish:
            self.publish()
        return changed

    def _cutting_wrench(self, before, after, delta_time):
        """Passive earth pressure on the buried cutting edge [N, N·m about the world origin].

        The grains alone resist in proportion to bucket speed, so a slow push met almost nothing.
        This term depends on how deep the edge is under the sand ahead of it, not on speed:
        0.5 * density * g * Kp * depth^2 * width, with Kp = tan^2(45 deg + repose / 2).
        """
        gain = self.parameters.get("cut_resistance", 0.0)
        if not gain or self.backend != "pbd":  # the continuum already resists the cut; this term was fitted to it
            return np.zeros((2, 3))
        before, after = np.asarray(before), np.asarray(after)
        edge = np.append(CUT_EDGE, 1.0)
        velocity = ((edge @ after) - (edge @ before))[:3] / delta_time
        speed = float(np.linalg.norm(velocity))
        if speed < 1e-6:
            return np.zeros((2, 3))
        heading = velocity / speed
        soil, half = self.soil, 0.8 * HALF_WIDTH
        depth_squared = 0.0
        for x in (-half, 0.0, half):
            point = (np.array((x, *CUT_EDGE[1:], 1.0)) @ after)[:3]
            ahead = point[:2] + 0.02 * heading[:2]  # the bed under the bucket is already in its grains
            ix, iy = np.clip(((ahead - soil.origin) / soil.cfg.cell).astype(int), 0, soil.n - 1)
            depth_squared += float(np.clip(soil.height[iy, ix] - point[2], 0, DEPTH)) ** 2 / 3
        passive = math.tan(math.radians(45 + self.parameters["repose"] / 2)) ** 2
        force = (-heading * gain * 0.5 * self.parameters["bulk_density"] * 9.81 * passive * depth_squared
                 * 2 * HALF_WIDTH * math.tanh(speed / CUT_SPEED))
        return np.array((force, np.cross((edge @ after)[:3], force)))

    def _carried_weight(self, bucket, reported):
        """The part of the load's weight that the grain impulses leave out [N, N·m about the world origin].

        Only grains touching the shell push on it, so a full bucket reported about half its load:
        the grains stacked on them are held up by position corrections, which carry no momentum.
        ``reported`` is the vertical force the impulses already gave.
        """
        soil = self.soil
        active = soil.active != 0
        local = (np.c_[soil.positions[active], np.ones(active.sum())] @ np.linalg.inv(bucket))[:, :3]
        inside = (np.abs(local[:, 0]) <= HALF_WIDTH) & (local[:, 1:] @ _CAVITY[:, :2].T + _CAVITY[:, 2] <= 0).all(axis=1)
        mass = soil.volumes[active][inside] * self.parameters["bulk_density"]
        weight = 9.81 * float(mass.sum())
        # shortcut: sand still resting on the bed counts as carried while the bucket is buried; the
        # error is at most one bucketful during the scoop. Track support if digging loads need to be exact.
        missing = float(np.clip(weight + reported, 0, weight))
        if not missing:
            return np.zeros((2, 3))
        force = np.array((0.0, 0.0, -missing))
        centre = (mass[:, None] * soil.positions[active][inside]).sum(axis=0) / mass.sum()
        return np.array((force, np.cross(centre, force)))

    def _tuck(self, occupied):
        """Wall cells of an object that the sand inside it is drawn into, and at what height [m].

        The bed ends at the last cell before a wall, and between that and the wall one looked through a gap of up to a
        centimetre onto the container's floor. Lower sand runs on level inside the wall, for two cells, as a wall that
        runs askew to the grid can lie that far off; higher sand slopes down onto the wall.
        """
        soil = self.soil
        tucked, level = np.zeros_like(occupied), np.full(occupied.shape, -np.inf, np.float32)
        rows, cols = np.nonzero(soil.footprint)
        if not len(rows):
            return tucked, level
        window = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        held, top = (occupied & soil.footprint)[window], soil.base[window] - 1e-3
        wall = soil.footprint[window] & ~held
        sand = np.where(held, soil.height[window], -np.inf)
        first = maximum_filter(sand, 3)
        into = wall & np.isfinite(first)
        sand[into] = np.minimum(first, top)[into]
        second = maximum_filter(np.where(first < top, sand, -np.inf), 3)
        deeper = wall & ~into & np.isfinite(second) & (second < top)
        sand[deeper] = second[deeper]
        tucked[window], level[window] = into | deeper, sand
        return tucked, level

    def _publish_bed(self):
        soil = self.soil
        occupied = soil.height - soil.base > 1e-6
        tucked, level = self._tuck(occupied)
        layout = self._topology
        new_layout = (
            layout is None or layout.indices is not soil.indices or not np.array_equal(occupied, layout.occupied)
            or not np.array_equal(tucked, layout.tucked)
        )
        if new_layout:
            layout = _BedTopology(soil, occupied, tucked)
            self._topology = layout
        topology_changed = new_layout
        if layout.window is None:
            points = normals = np.empty((0, 3), dtype=np.float32)
        else:
            window = layout.window
            height = soil.render_height(window=window)
            edges = self._support_edges[window]
            height[edges] = soil.height[window][edges]
            height[tucked[window]] = level[window][tucked[window]]
            points, normals = soil.mesh_vertices(height, window, cropped=True)
            topology_changed |= layout.update(points)
            points, normals = points[layout.used], normals[layout.used]
        mesh, faces = self._sand, layout.faces
        if topology_changed:
            self._texture = _BedTexture(points, faces)
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(len(faces), 3))
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
            mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if len(points) else UsdGeom.Tokens.invisible)
            moved = projection_changed = True
        else:
            moved, projection_changed = self._texture.update(points, faces)
        if moved:
            vertices = Vt.Vec3fArray.FromNumpy(points)
            mesh.GetPointsAttr().Set(vertices)
            extent = UsdGeom.PointBased.ComputeExtent(vertices) if len(points) else Vt.Vec3fArray(((0, 0, 0),) * 2)
            mesh.GetExtentAttr().Set(extent)
            self._uv.Set(Vt.Vec2fArray.FromNumpy(self._texture.values.reshape(-1, 2)))
        # A neighbor outside the authored surface can still affect an edge vertex's normal.
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
        if projection_changed:
            self._uv.SetIndices(Vt.IntArray.FromNumpy(self._texture.indices.ravel()))

    def _publish_load(self):
        """The sand in the bucket as one textured surface (MPM only)."""
        surface = self.soil.load_surface
        self._load.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible if surface is None else UsdGeom.Tokens.inherited)
        if surface is None:
            return
        points, normals, faces, uv = surface
        vertices = Vt.Vec3fArray.FromNumpy(points)
        self._load.GetFaceVertexCountsAttr().Set(Vt.IntArray(len(faces), 3))
        self._load.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
        self._load.GetPointsAttr().Set(vertices)
        self._load.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
        self._load.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(vertices))
        self._load_uv.Set(Vt.Vec2fArray.FromNumpy((uv / PIT_SIZE + 0.5).astype(np.float32)))

    def publish(self):
        soil = self.soil
        with Usd.EditContext(self.stage, self.layer):
            if self._sand is None:
                self._sand = UsdGeom.Mesh.Define(self.stage, f"{PIT_PATH}/Sand")
                self._sand.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                self._sand.CreateDoubleSidedAttr(True)
                self._sand.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                self._uv = UsdGeom.PrimvarsAPI(self._sand).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
                )
                self._grains = UsdGeom.Points.Get(self.stage, f"{PIT_PATH}/MovingGrains")
                self._load = None
            # From the first frame on, although it is empty; see _clear_layer.
            if self._load is None and self.backend != "pbd":
                self._load = UsdGeom.Mesh.Define(self.stage, f"{PIT_PATH}/Load")
                self._load.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                self._load.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                self._load.CreateDoubleSidedAttr(True)
                self._load.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                self._load_uv = UsdGeom.PrimvarsAPI(self._load).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
                )
                material = UsdShade.MaterialBindingAPI(self._sand).ComputeBoundMaterial()[0]
                UsdShade.MaterialBindingAPI.Apply(self._load.GetPrim()).Bind(material)
                grains = UsdShade.Shader.Get(self.stage, f"{PIT_PATH}/GrainMaterial/Surface")
                grains.GetInput("diffuseColor").Set(FINE_GRAIN_COLOR)
            # Notify Hydra once, after points, normals, topology and UVs agree.
            with Sdf.ChangeBlock():
                if self._published_version != soil.version:
                    self._publish_bed()
                    self._published_version = soil.version
                if soil.drawn_grains is not None:
                    self._publish_load()
                    positions, radii = soil.drawn_grains
                else:
                    ids = np.flatnonzero(soil.active)
                    positions, radii = soil.positions[ids], soil.radii[ids]
                self._grains.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(positions))
                widths = 2 * radii
                if self._grain_widths is None or not np.array_equal(widths, self._grain_widths):
                    if self._grain_widths is None or bool(len(widths)) != bool(len(self._grain_widths)):
                        visibility = UsdGeom.Tokens.inherited if len(radii) else UsdGeom.Tokens.invisible
                        self._grains.GetVisibilityAttr().Set(visibility)
                    self._grains.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths))
                    self._grain_widths = widths
                if len(radii):
                    radius = radii[:, None]
                    bounds = np.stack(((positions - radius).min(axis=0), (positions + radius).max(axis=0)))
                    self._grains.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))
