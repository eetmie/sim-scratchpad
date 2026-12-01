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
GAMEPAD_FRAME_DT = 0.05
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


def surface_uv(points, faces, counts=None):
    """Return indexed face-varying UVs using the least-stretched axis of each face."""
    indices = np.asarray(faces).ravel()
    if not len(indices):
        return np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=np.int32)
    counts = np.full(len(indices) // 3, 3) if counts is None else np.asarray(counts)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    local = np.column_stack((local_xy(points[:, :2]), points[:, 2]))
    corners = local[indices]
    normals = np.cross(corners[starts + 1] - corners[starts], corners[starts + 2] - corners[starts])
    axes = np.repeat(np.abs(normals).argmax(axis=1), counts)
    top = (local[:, :2] / PIT_SIZE + 0.5).astype(np.float32)
    depth = points[:, 2] - rim_height(points[:, :2])
    side_x, side_y = top.copy(), top.copy()
    # shortcut: hard projection joins retain one texture lookup; blend projections if joins become visible.
    side_x[:, 0] = depth / PIT_SIZE[0] + 0.5
    side_y[:, 1] = depth / PIT_SIZE[1] + 0.5
    return np.vstack((side_x, side_y, top)), (indices + axes * len(points)).astype(np.int32)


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
    from sensor_demo import soil as solver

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


class SandController:
    """Publish resting soil and moving grains into a disposable session layer."""

    def __init__(self, stage, device=None, *, gamepad=False):
        self.stage = stage
        self.frame_dt = GAMEPAD_FRAME_DT if gamepad else MAX_FRAME_DT
        self.step_hz = 60 if gamepad else 120
        self.bucket = UsdGeom.Xformable(stage.GetPrimAtPath(BUCKET_PATH))
        if not self.bucket:
            raise ValueError(f"Missing bucket: {BUCKET_PATH}")
        self.previous_transform = self.bucket.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        self.soil = create_soil(device)
        self._initial_height = self.soil.height.copy()
        base = np.lib.stride_tricks.sliding_window_view(np.pad(self.soil.base, 1, mode="edge"), (3, 3))
        self._support_edges = np.ptp(base, axis=(-2, -1)) > 2 * self.soil.cfg.cell
        self.layer = Sdf.Layer.CreateAnonymous("sand-runtime.usda")
        session = stage.GetSessionLayer()
        session.subLayerPaths = [self.layer.identifier, *session.subLayerPaths]

    def reset(self):
        """Restore the saved fill and reseed from the bucket's applied pose."""
        self.soil.reset(top=self._initial_height)
        self.previous_transform = self.bucket.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        self.layer.Clear()

    def close(self):
        session = self.stage.GetSessionLayer()
        session.subLayerPaths = [p for p in session.subLayerPaths if p != self.layer.identifier]

    def update(self, delta_time, matrix=None, *, publish=True):
        """Step toward the applied USD pose and report whether the render geometry changed."""
        if not np.isfinite(delta_time) or delta_time <= 0:
            return False
        matrix = (
            self.bucket.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            if matrix is None else Gf.Matrix4d(*np.asarray(matrix, dtype=float).ravel())
        )
        if self.soil.resting and matrix == self.previous_transform:
            return False
        previous_position = np.asarray(self.previous_transform.ExtractTranslation())
        translation = np.asarray(matrix.ExtractTranslation())
        previous_quaternion = Gf.Transform(self.previous_transform).GetRotation().GetQuat()
        quaternion = Gf.Transform(matrix).GetRotation().GetQuat()
        # The gamepad clock includes the last render's solver time, so bound its catch-up to three ticks.
        delta_time = min(delta_time, self.frame_dt)
        steps = max(1, math.ceil(delta_time * self.step_hz))
        version = self.soil.version
        for step in range(steps):
            t = (step + 1) / steps
            position = (1 - t) * previous_position + t * translation
            rotation = Gf.Slerp(t, previous_quaternion, quaternion)
            pose = np.array((*position, *rotation.GetImaginary(), rotation.GetReal()), dtype=np.float32)
            self.soil.step(pose, delta_time / steps)
        self.previous_transform = matrix
        changed = self.soil.version != version or self.soil.active.any()
        if changed and publish:
            self.publish()
        return changed

    def publish(self):
        soil = self.soil
        height = soil.render_height()
        # Smoothing across a solid step would raise floor piles into the air.
        height[self._support_edges] = soil.height[self._support_edges]
        points, indices, normals = soil.mesh(height=height)
        occupied = soil.height - soil.base > 1e-6
        wet_cells = occupied[:-1, :-1] | occupied[:-1, 1:] | occupied[1:, :-1] | occupied[1:, 1:]
        triangles = indices.reshape(soil.n - 1, soil.n - 1, 2, 3)[wet_cells].reshape(-1, 3)
        triangles = triangles[np.any(occupied.ravel()[triangles], axis=1)]
        # Do not stretch a sand sheet from a hard rim down to a separate pile on the floor.
        bridge = np.ptp(soil.base.ravel()[triangles], axis=1) > 2 * soil.cfg.cell
        bridge[bridge] = np.ptp(points[triangles[bridge], 2], axis=1) > 2 * soil.cfg.cell
        triangles = triangles[~bridge].ravel()
        used_points = np.zeros(occupied.size, dtype=bool)
        used_points[triangles] = True
        used = np.flatnonzero(used_points)
        remap = np.empty(occupied.size, dtype=np.int32)
        remap[used] = np.arange(len(used), dtype=np.int32)
        compact = remap[triangles]
        with Usd.EditContext(self.stage, self.layer):
            sand = _mesh(self.stage, f"{PIT_PATH}/Sand", points[used], compact, normals=normals[used])
            sand.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if len(used) else UsdGeom.Tokens.invisible)
            ids = np.flatnonzero(soil.active)
            grains = UsdGeom.Points.Get(self.stage, f"{PIT_PATH}/MovingGrains")
            grains.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(soil.positions[ids])))
            grains.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(2 * soil.radii[ids])))
            grains.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if len(ids) else UsdGeom.Tokens.invisible)
            if len(ids):
                positions = soil.positions[ids]
                radius = soil.radii[ids, None]
                bounds = np.stack(((positions - radius).min(axis=0), (positions + radius).max(axis=0)))
                grains.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(bounds)))
