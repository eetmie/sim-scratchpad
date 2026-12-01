"""The measured sand opening in demo_env.usd and its bucket-driven soil simulation."""

import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

PIT_PATH = "/Environment/SandPit"
MAT_PATH = "/Environment/MatCollider"
BUCKET_PATH = "/World/excavator_bucket/bucket"
PIT_CENTER = np.array((0.5167369417714368, 0.056699967024014))
PIT_SIZE = np.array((0.5344393589769836, 0.6302390215610124))
PIT_YAW_DEG = -0.22269140437795298
RIM_PLANE = np.array((-0.018406044150753337, -0.01904001697741707, -0.030295659283885567))
# Measured from the surrounding carpet Gaussians, with 1.55 mm RMS residual.
ROOM_FLOOR_PLANE = np.array((-0.037432980162641516, -0.014878385337558447, -0.08865694398865069))
MAT_BOUNDS = np.array(((-0.35, -0.80), (1.10, 0.92)))
MAT_THICKNESS = 0.02
DEPTH = 0.073
RIM_WIDTH = 0.010  # Wooden border in the scan fit.
OVERLAP = 0.0015
MAX_FRAME_DT = 0.25
GAMEPAD_MAX_TICK = 1 / 30
GAMEPAD_TICK_BUDGET = 3
GRAIN_COLOR = (0.47, 0.29, 0.18)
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
    return np.abs(np.cross(b - a, c - a)).argmax(axis=1)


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
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0., 0., 0.))
    surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(GRAIN_COLOR)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.)
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(grains.GetPrim()).Bind(material)
    grains.SetWidthsInterpolation(UsdGeom.Tokens.vertex)


def build(stage, texture_asset_path):
    """Author an open, 7.3 cm deep collider and a textured initial fill; do not save the stage."""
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


def create_soil(device=None):
    """Use the existing soil solver with the measured opening and its sloping rim."""
    import warp as wp
    import soil as solver

    if device is None:
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
    if wp.get_device(device).is_cuda:
        # Pay the kernel load at startup, before the first synchronized capture.
        wp.load_module(module=solver, device=device)
    floor = float(room_floor_height(PIT_CENTER))
    # Match the recorded compact scoop; 6 mm parcels avoid saturating the bounded pool on that cut.
    soil = solver.Soil(solver.SoilConfig(cell=0.006, floor=floor, ground=floor, capacity=12000,
                                        substeps=4, iterations=4, friction=0.95, cohesion=0.8, repose=58.0),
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
    soil.reset(top=rim)
    return soil


class _BedTopology:
    """Cache occupied triangles and separately track height-dependent bridges across solid steps."""

    def __init__(self, soil, occupied):
        self.occupied = occupied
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
        self.candidates = triangles[np.any(wet.ravel()[triangles], axis=1)]
        self.threshold = 2 * soil.cfg.cell
        span = np.ptp(soil.base[self.window].ravel()[self.candidates], axis=1)
        self.steps = np.flatnonzero(span > self.threshold)

    def update(self, points):
        keep = np.ptp(points[self.candidates[self.steps], 2], axis=1) <= self.threshold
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

    def __init__(self, stage, device=None, *, gamepad=False):
        self.stage = stage
        self.gamepad = gamepad
        self.step_hz = 60 if gamepad else 120
        self.bucket = UsdGeom.Xformable(stage.GetPrimAtPath(BUCKET_PATH))
        if not self.bucket:
            raise ValueError(f"Missing bucket: {BUCKET_PATH}")
        self.previous_transform = self.bucket.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        self.soil = create_soil(device)
        self.feedback = None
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
        self._uv = None
        self._grain_widths = None

    def enable_load_feedback(self, feedback, bulk_density=1500.0):
        """Return the shell reaction to the arm with the soil2d reference bulk density [kg/m³]."""
        self.soil.enable_bucket_impulse(bulk_density)
        self.feedback = feedback
        self.feedback.reset()

    def reset(self):
        """Restore the saved fill and reseed from the bucket's applied pose."""
        self.soil.reset(top=self._initial_height)
        self.previous_transform = self.bucket.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        self.layer.Clear()
        self._reset_publication()
        if self.feedback is not None:
            self.feedback.reset()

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
            if self.feedback is not None:
                self.feedback.reset()
            return False
        previous_position = np.asarray(self.previous_transform.ExtractTranslation())
        translation = np.asarray(matrix.ExtractTranslation())
        previous_quaternion = Gf.Transform(self.previous_transform).GetRotation().GetQuat()
        quaternion = Gf.Transform(matrix).GetRotation().GetQuat()
        # Preserve the measured bucket velocity on slow render frames. Compressing
        # 100 ms of slew into 50 ms doubled its apparent speed to carried grains.
        delta_time = min(delta_time, MAX_FRAME_DT)
        steps = max(1, math.ceil(delta_time * self.step_hz))
        if self.gamepad:
            steps = max(min(steps, GAMEPAD_TICK_BUDGET), math.ceil(delta_time / GAMEPAD_MAX_TICK))
        version = self.soil.version
        for step in range(steps):
            t = (step + 1) / steps
            position = (1 - t) * previous_position + t * translation
            rotation = Gf.Slerp(t, previous_quaternion, quaternion)
            pose = np.array((*position, *rotation.GetImaginary(), rotation.GetReal()), dtype=np.float32)
            self.soil.step(pose, delta_time / steps)
        self.previous_transform = matrix
        changed = self.soil.version != version or self.soil.active.any()
        if self.feedback is not None:
            if changed:
                # All substeps share a fixed moment origin. Read once per active frame.
                self.feedback.update(self.soil.bucket_impulse.numpy() / delta_time, sampled_at)
                self.soil.bucket_impulse.zero_()
            else:
                self.feedback.reset()
        if changed and publish:
            self.publish()
        return changed

    def _publish_bed(self):
        soil = self.soil
        occupied = soil.height - soil.base > 1e-6
        layout = self._topology
        new_layout = (
            layout is None or layout.indices is not soil.indices or not np.array_equal(occupied, layout.occupied)
        )
        if new_layout:
            layout = _BedTopology(soil, occupied)
            self._topology = layout
        topology_changed = new_layout
        if layout.window is None:
            points = normals = np.empty((0, 3), dtype=np.float32)
        else:
            window = layout.window
            height = soil.render_height(window=window)
            edges = self._support_edges[window]
            height[edges] = soil.height[window][edges]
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
            # Notify Hydra once, after points, normals, topology and UVs agree.
            with Sdf.ChangeBlock():
                if self._published_version != soil.version:
                    self._publish_bed()
                    self._published_version = soil.version
                ids = np.flatnonzero(soil.active)
                positions, radii = soil.positions[ids], soil.radii[ids]
                self._grains.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(positions))
                widths = 2 * radii
                if self._grain_widths is None or not np.array_equal(widths, self._grain_widths):
                    if self._grain_widths is None or bool(len(widths)) != bool(len(self._grain_widths)):
                        visibility = UsdGeom.Tokens.inherited if len(ids) else UsdGeom.Tokens.invisible
                        self._grains.GetVisibilityAttr().Set(visibility)
                    self._grains.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths))
                    self._grain_widths = widths
                if len(ids):
                    radius = radii[:, None]
                    bounds = np.stack(((positions - radius).min(axis=0), (positions + radius).max(axis=0)))
                    self._grains.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))
