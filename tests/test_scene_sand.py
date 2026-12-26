"""The measured basin must hold a real, volume-conserving soil bed without changing the saved scene."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Gf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade

from scene_sand import (
    BUCKET_PATH,
    DEPTH,
    CUT_EDGE,
    MAX_FRAME_DT,
    MAT_PATH,
    MAT_THICKNESS,
    PIT_CENTER,
    PIT_PATH,
    PIT_SIZE,
    RIM_WIDTH,
    OVERLAP,
    SandController,
    build,
    corners,
    create_soil,
    local_xy,
    rim_height,
    room_floor_height,
    surface_uv,
    texture_uv,
)

ROOT = Path(__file__).resolve().parents[1]


def test_saved_enlarged_pit_matches_the_measured_opening_and_runtime():
    from PIL import Image

    fit = json.loads((ROOT / "assets/sand/sand_pit_fit.json").read_text())
    np.testing.assert_allclose(PIT_CENTER, fit["center_xy_m"])
    np.testing.assert_allclose(PIT_SIZE, fit["size_xy_m"])
    assert DEPTH == fit["depth_m"]
    assert RIM_WIDTH == fit["outside_support"]["rim_band_width_m"]
    saved = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    scan_path = "/Environment/_dgs_40k_1m_sh3"
    saved.Load(scan_path)
    scan = saved.GetPrimAtPath(scan_path)
    assert scan.GetTypeName() == "ParticleField3DGaussianSplat"
    assert len(scan.GetAttribute("positions").Get()) == fit["gaussian_count"]
    ops = UsdGeom.Xformable(scan).GetOrderedXformOps()
    assert [op.GetOpName() for op in ops] == ["xformOp:transform:irRoomRegistration"]
    np.testing.assert_array_equal(np.asarray(ops[0].Get()), fit["retained_to_world"])
    assert scan.GetAttribute("radiance:sphericalHarmonicsDegree").Get() == 0
    assert len(scan.GetAttribute("radiance:sphericalHarmonicsCoefficients").Get()) == fit["gaussian_count"]
    room_file = ROOT / "assets/sand" / fit["scan_asset"]
    assert room_file.stat().st_size < 50 * 1024**2
    with room_file.open("rb") as archive:
        assert archive.read(4) == b"PK\x03\x04"
        archive.seek(0)
        assert hashlib.file_digest(archive, "sha256").hexdigest() == fit["scan_sha256"]
    basin = UsdGeom.Mesh.Get(saved, f"{PIT_PATH}/Basin")
    points = np.asarray(basin.GetPointsAttr().Get())
    np.testing.assert_allclose(points[4:], corners(), atol=1e-7)
    np.testing.assert_allclose(points[:4], corners() - (0, 0, DEPTH), atol=1e-7)
    texture_path = ROOT / "assets/sand/sand_color_matched.png"
    texture = UsdShade.Shader.Get(saved, f"{PIT_PATH}/Material/ColorTexture")
    assert Path(texture.GetInput("file").Get().resolvedPath).resolve() == texture_path
    grains = UsdGeom.Points.Get(saved, f"{PIT_PATH}/MovingGrains")
    material, _ = UsdShade.MaterialBindingAPI(grains).ComputeBoundMaterial()
    assert material.GetPath() == f"{PIT_PATH}/GrainMaterial"
    assert grains.GetWidthsInterpolation() == UsdGeom.Tokens.vertex
    sand = UsdGeom.Mesh.Get(saved, f"{PIT_PATH}/Sand")
    assert UsdGeom.PrimvarsAPI(sand).GetPrimvar("st").IsIndexed()
    with Image.open(texture_path) as image:
        np.testing.assert_allclose(np.array(image.size) * 0.0005, PIT_SIZE, atol=0.001)


def scene():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/Environment")
    bucket = UsdGeom.Xform.Define(stage, BUCKET_PATH)
    bucket.AddTranslateOp().Set((0.52, 0.06, float(rim_height(PIT_CENTER)) + 0.051))
    build(stage, "./sand_color.png")
    return stage, bucket


@pytest.mark.parametrize("saved", (False, True))
def test_mat_is_a_closed_static_collider_at_the_soil_floor_with_an_open_pit(saved):
    stage = (Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
             if saved else scene()[0])
    mat = UsdGeom.Mesh.Get(stage, MAT_PATH)
    assert mat
    prim = mat.GetPrim()
    assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "none"
    assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
    assert mat.ComputeVisibility() == UsdGeom.Tokens.invisible
    points = np.asarray(mat.GetPointsAttr().Get())
    quads = np.asarray(mat.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)
    assert points.shape == (16, 3) and quads.shape == (16, 4)
    np.testing.assert_allclose(points[:8, 2], room_floor_height(points[:8, :2]), atol=1e-8)
    np.testing.assert_allclose(points[:8] - points[8:], np.tile((0, 0, MAT_THICKNESS), (8, 1)), atol=1e-8)
    np.testing.assert_allclose(points[4:8, :2], corners()[:, :2], atol=1e-7)
    edges = np.sort(np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    triangles = points[quads[:, ((0, 1, 2), (0, 2, 3))].reshape(-1, 3)]
    a, b, c = triangles.transpose(1, 0, 2)
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0
    # Vertical rays must hit the mat on every side, and pass through the entire pit opening.
    v, w = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
    cross = lambda x, y: x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
    area = cross(v, w)
    flat = abs(area) > 1e-10
    for direction in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        from scene_sand import _rotation
        for outside in (False, True) if any(direction) else (False,):
            offset = (PIT_SIZE / 2 + 0.06) if outside else PIT_SIZE * 0.4
            xy = PIT_CENTER + (np.array(direction) * offset) @ _rotation.T
            delta = xy - a[flat, :2]
            u, t = cross(delta, w[flat]) / area[flat], cross(v[flat], delta) / area[flat]
            hit = (u >= 0) & (t >= 0) & (u + t <= 1)
            heights = (a[flat, 2] + u * (b[flat, 2] - a[flat, 2]) + t * (c[flat, 2] - a[flat, 2]))[hit]
            if outside:
                assert heights.max() == pytest.approx(float(room_floor_height(xy)), abs=1e-7)
            else:
                assert not len(heights)


def test_saved_scene_and_new_builds_have_no_test_cubes():
    saved = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    fresh, _ = scene()
    build(fresh, "./sand_color.png")
    for stage in (saved, fresh):
        assert not stage.GetPrimAtPath("/World/Cube")
        assert not stage.GetPrimAtPath("/World/SandCube")


def test_open_basin_has_exact_depth_inward_normals_and_saved_fill():
    stage, _ = scene()
    basin = UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Basin")
    points = np.asarray(basin.GetPointsAttr().Get())
    np.testing.assert_allclose(points[4:, 2] - points[:4, 2], DEPTH, atol=1e-8)
    np.testing.assert_allclose(points[4:, 2], rim_height(points[4:, :2]), atol=1e-8)
    assert basin.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(basin).GetApproximationAttr().Get() == "none"
    indices = np.asarray(basin.GetFaceVertexIndicesAttr().Get()).reshape(5, 4)
    centroid = points.mean(axis=0)
    for face in indices:
        a, b, c = points[face[:3]]
        assert np.dot(np.cross(b - a, c - a), centroid - points[face].mean(axis=0)) > 0
    assert not np.any(np.all(indices >= 4, axis=1))  # no lid across the opening
    sand = UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Sand")
    top = np.asarray(sand.GetPointsAttr().Get())
    np.testing.assert_allclose(top[:, 2], rim_height(top[:, :2]), atol=1e-8)
    assert not sand.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert len(sand.GetFaceVertexIndicesAttr().Get()) > 1000
    for mesh in (basin, sand):
        uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
        assert uv.GetInterpolation() == UsdGeom.Tokens.faceVarying
        assert uv.IsIndexed()
        assert len(uv.ComputeFlattened()) == len(mesh.GetFaceVertexIndicesAttr().Get())
    indices = np.asarray(sand.GetFaceVertexIndicesAttr().Get())
    np.testing.assert_allclose(np.asarray(UsdGeom.PrimvarsAPI(sand).GetPrimvar("st").ComputeFlattened()),
                               texture_uv(top[:, :2])[indices])
    wall_uv = np.asarray(UsdGeom.PrimvarsAPI(basin).GetPrimvar("st").ComputeFlattened()).reshape(-1, 4, 2)
    for face in wall_uv:
        assert abs(np.linalg.det((face[1:3] - face[0]).T)) > 0.001


@pytest.mark.parametrize("axis", (0, 1))
@pytest.mark.parametrize("slope", (-50., -3., 3., 50.))
def test_steep_faces_keep_grain_scale_instead_of_stretching(axis, slope):
    from scene_sand import _rotation

    xy = np.array(((0., 0.), (0.001, 0.), (0., 0.001)))
    world = xy @ _rotation.T + PIT_CENTER
    points = np.column_stack((world, rim_height(world) + slope * xy[:, axis]))
    uv, indices = surface_uv(points, np.array((0, 1, 2)))
    uv = uv[indices]
    _, tangent = np.linalg.qr((points[1:] - points[0]).T)
    mapping = ((uv[1:] - uv[0]) * PIT_SIZE).T @ np.linalg.inv(tangent)
    scale = np.linalg.svd(mapping, compute_uv=False)
    assert scale.min() > 0.55
    assert scale.max() < 1.05
    old = texture_uv(world)
    old_mapping = ((old[1:] - old[0]) * PIT_SIZE).T @ np.linalg.inv(tangent)
    assert np.linalg.svd(old_mapping, compute_uv=False).min() < 0.34


@pytest.mark.parametrize("axis", (0, 1))
def test_loose_slopes_stay_on_the_photo_as_seen_from_above(axis):
    from scene_sand import _rotation

    xy = np.array(((0., 0.), (0.001, 0.), (0., 0.001)))
    world = xy @ _rotation.T + PIT_CENTER
    points = np.column_stack((world, rim_height(world) + 1.5 * xy[:, axis]))  # 56 degrees
    uv, indices = surface_uv(points, np.array((0, 1, 2)))
    np.testing.assert_allclose(uv[indices], texture_uv(world), atol=1e-5)


@pytest.mark.parametrize("sand, closed", ((0.075, True), (0.05, False)))
def test_a_heap_over_the_rim_is_closed_but_no_sheet_hangs_from_a_dry_one(sand, closed):
    from scene_sand import _BedTopology

    n, cell = 12, 0.006
    y, x = np.mgrid[:n, :n]
    a = (y * n + x)[:-1, :-1]
    quads = np.stack((a, a + 1, a + n + 1, a, a + n + 1, a + n), axis=-1)
    base = np.where(x < n // 2, 0.0, 0.07)
    height = np.where(x < n // 2, sand + 0.02 * (sand > 0.07), np.maximum(base, sand))
    soil = SimpleNamespace(n=n, base=base, indices=quads.reshape(-1, 3), cfg=SimpleNamespace(cell=cell))
    layout = _BedTopology(soil, height - base > 1e-6)
    points = np.dstack((x * cell, y * cell, height))[layout.window].reshape(-1, 3)
    layout.update(points)
    corners = points[layout.used][layout.faces][..., 0] / cell
    assert ((corners.min(axis=1) < n // 2 - 0.5) & (corners.max(axis=1) > n // 2 - 0.5)).any() == closed


def test_texture_mapping_handles_empty_and_degenerate_faces():
    uv, indices = surface_uv(np.empty((0, 3)), np.empty(0, np.int32))
    assert uv.shape == (0, 2) and indices.size == 0
    points = np.tile((*PIT_CENTER, float(rim_height(PIT_CENTER))), (3, 1))
    uv, indices = surface_uv(points, np.array((0, 1, 2)))
    assert np.isfinite(uv[indices]).all()


def test_published_texture_remaps_new_slopes_and_stop_restores_saved_uvs():
    stage, _ = scene()
    saved = stage.GetRootLayer().ExportToString()
    controller = SandController(stage, device="cpu")
    try:
        x = controller.soil.cx
        controller.soil.height[controller.soil.block & (x < PIT_CENTER[0])] -= 0.06
        controller.publish()
        sand = UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Sand")
        points = np.asarray(sand.GetPointsAttr().Get())
        indices = np.asarray(sand.GetFaceVertexIndicesAttr().Get())
        uv = UsdGeom.PrimvarsAPI(sand).GetPrimvar("st")
        assert uv.GetInterpolation() == UsdGeom.Tokens.faceVarying
        assert uv.IsIndexed()
        actual = np.asarray(uv.ComputeFlattened())
        assert len(actual) == len(indices)
        assert np.isfinite(actual).all()
        assert np.count_nonzero(np.abs(actual - texture_uv(points[:, :2])[indices]) > 0.01) > 20
        assert stage.GetRootLayer().ExportToString() == saved
    finally:
        controller.close()
    assert stage.GetRootLayer().ExportToString() == saved


def test_soil_matches_measured_sloping_rim_and_depth():
    soil = create_soil(device="cpu")
    xy = np.dstack((soil.cx, soil.cy))
    rim = rim_height(xy)
    np.testing.assert_allclose(soil.base[soil.block], rim[soil.block] - DEPTH, atol=1e-8)
    np.testing.assert_allclose(soil.height[soil.block], rim[soil.block], atol=1e-8)
    np.testing.assert_array_equal(soil.height[~soil.block], soil.base[~soil.block])
    measured = soil.block.sum() * soil.cfg.cell**2 * DEPTH
    assert soil.volume() == pytest.approx(measured, abs=1e-8)
    assert np.max(np.abs(local_xy(xy[soil.block])), axis=0)[0] < PIT_SIZE[0] / 2 + 0.002


def test_custom_ground_is_used_on_initial_reset():
    from soil import Soil, SoilConfig

    soil = Soil(SoilConfig(cell=0.05, size=2, floor=-0.2, ground=-0.127, capacity=1), device="cpu")
    np.testing.assert_allclose(soil.height[soil.block], -0.127, atol=1e-8)
    assert soil.volume() > 0


@pytest.mark.parametrize("side", ((-1, 0), (1, 0), (0, -1), (0, 1)))
def test_empty_basin_stops_falling_and_sideways_grains_without_losing_volume(side):
    soil = create_soil(device="cpu")
    soil.height[:] = soil.base
    soil.active[:2] = 1
    soil.radii[:2] = 0.002
    soil.volumes[:2] = 1e-7
    soil.positions[0] = (*PIT_CENTER, float(rim_height(PIT_CENTER)) + 0.02)
    # Place one grain just inside each wall, moving toward it below the brim.
    from scene_sand import _rotation
    edge = (np.array(side) * (PIT_SIZE / 2 - 0.005)) @ _rotation.T + PIT_CENTER
    soil.positions[1] = (*edge, float(rim_height(edge)) - 0.04)
    soil.velocities[1, :2] = (0.3 * np.array(side)) @ _rotation.T
    soil._upload_particles()
    initial = soil.volume()
    for _ in range(40):
        soil.step([0, 0, 1, 0, 0, 0, 1], 1 / 120)
        moving = soil.active != 0
        points = soil.positions[moving]
        assert np.all(points[:, 2] >= rim_height(points[:, :2]) - DEPTH + soil.radii[moving] - 5e-5)
        below_rim = points[:, 2] < rim_height(points[:, :2]) - 0.002
        # The wall is sampled on a 5 mm grid, so its lateral location has half-cell accuracy.
        assert np.all(np.abs(local_xy(points[below_rim, :2])) <= PIT_SIZE / 2 + OVERLAP + soil.cfg.cell / 2)
    assert soil.volume() == pytest.approx(initial, abs=1e-12)
    assert np.any(soil.height[soil.block] > soil.base[soil.block])


def test_spilled_sand_falls_to_the_scanned_floor_and_conserves_volume():
    from scene_sand import _rotation

    soil = create_soil(device="cpu")
    offsets = np.array(((-1, 0), (1, 0), (0, -1), (0, 1))) * (PIT_SIZE / 2 + 0.10)
    xy = offsets @ _rotation.T + PIT_CENTER
    ix = np.floor((xy[:, 0] - soil.origin) / soil.cfg.cell).astype(int)
    iy = np.floor((xy[:, 1] - soil.origin) / soil.cfg.cell).astype(int)
    grid_xy = np.column_stack((soil.cx[iy, ix], soil.cy[iy, ix]))
    np.testing.assert_allclose(soil.base[iy, ix], room_floor_height(grid_xy), atol=1e-8)
    soil.active[:4] = 1
    soil.radii[:4] = 0.002
    soil.volumes[:4] = 1e-7
    soil.positions[:4] = np.column_stack((xy, rim_height(xy) + 0.025))
    soil._upload_particles()
    initial = soil.volume()
    for step in range(90):
        soil.step([0, 0, 1, 0, 0, 0, 1], 1 / 120)
        if step == 19:
            assert soil.active[:4].all()
            assert np.all(soil.positions[:4, 2] < rim_height(xy) - 0.02)
    assert not soil.active[:4].any()
    assert np.any(soil.height[~soil.block] > soil.base[~soil.block] + 1e-5)
    assert soil.volume() == pytest.approx(initial, abs=1e-8)


def test_authored_world_colliders_support_spilled_sand_and_survive_reset():
    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    stage.Load("/World/excavator_bucket")
    controller = SandController(stage, device=os.environ.get("SOIL_TEST_DEVICE", "cpu"))
    try:
        soil = controller.soil
        poses = []
        cache = UsdGeom.XformCache()
        for name in ("truck", "robot_base", "slide"):
            prim = stage.GetPrimAtPath(f"/Environment/collisions/{name}")
            assert UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible
            assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            normal = np.cross(matrix[0, :3], matrix[1, :3])
            for offset in (-0.25, 0.25):
                top = np.array([0, offset, 0.5, 1]) @ matrix
                col, row = np.floor((top[:2] - soil.origin) / soil.cfg.cell).astype(int)
                delta_xy = [soil.cx[row, col] - top[0], soil.cy[row, col] - top[1]]
                expected = top[2] - normal[:2] @ delta_xy / normal[2]
                assert soil.base[row, col] == pytest.approx(expected, abs=1e-7)
                poses.append((soil.cx[row, col], soil.cy[row, col], expected))
        count = len(poses)
        soil.active[:count], soil.radii[:count], soil.volumes[:count] = 1, 0.002, 1e-7
        soil.positions[:count] = np.asarray(poses) + [0, 0, 0.025]
        soil._upload_particles()
        initial = soil.volume()
        for _ in range(90):
            soil.step([0, 0, 1, 0, 0, 0, 1], 1 / 120)
        assert not soil.active[:count].any()
        for x, y, _ in poses:
            near = (soil.cx - x)**2 + (soil.cy - y)**2 < 0.04**2
            assert (soil.height[near] > soil.base[near]).any()
        assert soil.volume() == pytest.approx(initial, abs=1e-8)
        base = soil.base.copy()
        controller.reset()
        np.testing.assert_array_equal(soil.base, base)
    finally:
        controller.close()


def test_floor_pile_stays_on_floor_without_a_sheet_connecting_it_to_the_rim():
    from scene_sand import _rotation

    stage, _ = scene()
    controller = SandController(stage, device="cpu")
    try:
        soil = controller.soil
        target = np.array((PIT_SIZE[0] / 2 + OVERLAP + 3 * soil.cfg.cell, 0)) @ _rotation.T + PIT_CENTER
        distance = (soil.cx - target[0])**2 + (soil.cy - target[1])**2
        j, k = np.unravel_index(distance.argmin(), distance.shape)
        soil.height[j, k] += 0.004
        controller.publish()
        mesh = UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Sand")
        points = np.asarray(mesh.GetPointsAttr().Get())
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        floor = points[:, 2] < rim_height(points[:, :2]) - 0.03
        assert floor.any()
        assert np.all(points[floor, 2] < room_floor_height(points[floor, :2]) + 0.008)
        assert np.max(np.ptp(points[faces, 2], axis=1)) < 0.015
        assert stage.GetRootLayer().ExportToString().find("sand-runtime") == -1
    finally:
        controller.close()


@pytest.mark.parametrize("gamepad", (False, True))
def test_bucket_moves_real_sand_and_reset_restores_fill(gamepad):
    stage, bucket = scene()
    saved = stage.GetRootLayer().ExportToString()
    surface = UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Sand")
    saved_points = surface.GetPointsAttr().Get()
    session = list(stage.GetSessionLayer().subLayerPaths)
    controller = SandController(stage, device="cpu", gamepad=gamepad)
    initial = controller.soil.volume()
    try:
        controller.update(1 / 30)
        assert controller.soil.active.sum() > 0
        assert controller.soil.volume() == pytest.approx(initial, abs=1e-7)
        assert np.any(controller.soil.height[controller.soil.block] < rim_height(
            np.column_stack((controller.soil.cx[controller.soil.block], controller.soil.cy[controller.soil.block]))
        ) - 0.002)
        grains = UsdGeom.Points.Get(stage, f"{PIT_PATH}/MovingGrains")
        assert len(grains.GetPointsAttr().Get()) == controller.soil.active.sum()
        assert grains.GetVisibilityAttr().Get() == UsdGeom.Tokens.inherited
        assert stage.GetRootLayer().ExportToString() == saved
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            bucket.GetOrderedXformOps()[0].Set((0.62, 0.06, 0.25))
        controller.reset()
        assert controller.previous_transform == bucket.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        assert controller.soil.volume() == pytest.approx(initial, abs=1e-7)
        assert not controller.soil.active.any()
        assert surface.GetPointsAttr().Get() == saved_points
        assert len(grains.GetPointsAttr().Get()) == 0
        assert grains.ComputeVisibility() == UsdGeom.Tokens.invisible
    finally:
        controller.close()
    assert list(stage.GetSessionLayer().subLayerPaths) == session
    assert stage.GetRootLayer().ExportToString() == saved


def test_drained_pit_hides_the_bed_but_keeps_airborne_grains():
    stage, _ = scene()
    controller = SandController(stage, device="cpu")
    try:
        controller.soil.height[:] = controller.soil.base
        controller.soil.active[0] = 1
        controller.soil.radii[0] = 0.002
        controller.soil.positions[0] = (*PIT_CENTER, float(rim_height(PIT_CENTER)) + 0.1)
        controller.publish()
        sand = UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Sand")
        assert sand.GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible
        assert len(sand.GetPointsAttr().Get()) == 0
        assert np.isfinite(np.asarray(sand.GetExtentAttr().Get())).all()
        grains = UsdGeom.Points.Get(stage, f"{PIT_PATH}/MovingGrains")
        assert len(grains.GetPointsAttr().Get()) == 1
        assert np.asarray(grains.GetWidthsAttr().Get()) == pytest.approx([0.004])
        assert not UsdGeom.PrimvarsAPI(grains).GetPrimvar("st")
        material, _ = UsdShade.MaterialBindingAPI(grains).ComputeBoundMaterial()
        shader, _, _ = material.ComputeSurfaceSource()
        assert not shader.GetInput("emissiveColor").HasConnectedSource()
        assert grains.GetVisibilityAttr().Get() == UsdGeom.Tokens.inherited
        assert np.isfinite(np.asarray(grains.GetExtentAttr().Get())).all()
    finally:
        controller.close()


def test_grain_only_publications_skip_the_bed_and_reset_invalidates_it(monkeypatch):
    from unittest.mock import Mock

    stage, _ = scene()
    controller = SandController(stage, device="cpu")
    bed = Mock(wraps=controller._publish_bed)
    monkeypatch.setattr(controller, "_publish_bed", bed)
    controller.soil.active[0] = 1
    controller.soil.radii[0] = 0.003
    controller.soil.positions[0] = (0.50, 0.0, 0.25)
    controller.publish()
    controller.soil.positions[0, 2] += 0.03
    controller.publish()
    assert bed.call_count == 1
    grains = UsdGeom.Points.Get(stage, f"{PIT_PATH}/MovingGrains")
    np.testing.assert_array_equal(np.asarray(grains.GetPointsAttr().Get())[0], controller.soil.positions[0])
    controller.soil.version += 1
    controller.publish()
    assert bed.call_count == 2
    controller.reset()
    assert not len(grains.GetPointsAttr().Get())
    controller.publish()
    assert bed.call_count == 3
    controller.close()


@pytest.mark.parametrize("at_grid_edge", (False, True))
def test_cropped_bed_matches_full_grid_vertices_normals_and_topology(at_grid_edge):
    stage, _ = scene()
    controller = SandController(stage, device="cpu")
    soil = controller.soil
    if at_grid_edge:
        soil.height[:] = soil.base
        soil.height[-1, :3] += (0.009, 0.004, 0.001)
    else:
        soil.height[soil.block & (soil.cx < 0.52)] -= 0.06
    height = soil.render_height()
    height[controller._support_edges] = soil.height[controller._support_edges]
    points, indices, normals = soil.mesh(height)
    faces = indices.reshape(-1, 3)
    occupied = soil.height.ravel() - soil.base.ravel() > 1e-6
    faces = faces[occupied[faces].any(axis=1)]
    threshold = 2 * soil.cfg.cell
    crosses_step = np.ptp(soil.base.ravel()[faces], axis=1) > threshold
    spans_gap = np.ptp(points[faces, 2], axis=1) > threshold
    used, remapped = np.unique(faces[~(crosses_step & spans_gap)].ravel(), return_inverse=True)
    controller.publish()
    mesh = UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Sand")
    np.testing.assert_array_equal(np.asarray(mesh.GetPointsAttr().Get()), points[used])
    np.testing.assert_array_equal(np.asarray(mesh.GetNormalsAttr().Get()), normals[used])
    np.testing.assert_array_equal(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), remapped.ravel())
    controller.close()


def test_changing_hole_spill_and_rim_bridge_match_a_fresh_publication():
    stage, _ = scene()
    controller = SandController(stage, device="cpu")
    reference_stage, _ = scene()
    reference = SandController(reference_stage, device="cpu")
    soil = controller.soil
    mesh = UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Sand")
    expected = UsdGeom.Mesh.Get(reference_stage, f"{PIT_PATH}/Sand")
    attrs = ("points", "normals", "extent", "faceVertexCounts", "faceVertexIndices",
             "primvars:st", "primvars:st:indices", "visibility")

    def compare():
        soil.version += 1
        controller.publish()
        reference.reset()
        reference.soil.height[:] = soil.height
        reference.publish()
        for name in attrs:
            assert mesh.GetPrim().GetAttribute(name).Get() == expected.GetPrim().GetAttribute(name).Get(), name

    try:
        compare()
        hole = (soil.cx - PIT_CENTER[0])**2 + (soil.cy - PIT_CENTER[1])**2 < 0.06**2
        soil.height[hole] = soil.base[hole]
        soil.height[-1, -1] += 0.009
        compare()
        row = np.abs(soil.cy[:, 0] - PIT_CENTER[1]).argmin()
        col = np.flatnonzero(soil.block[row])[0]
        soil.height[:] = soil.base
        soil.height[row, col] += DEPTH
        compare()
        full_count = len(mesh.GetFaceVertexCountsAttr().Get())
        # Keep exactly one occupied vertex while the faces across the raised rim disappear.
        soil.height[row, col] -= 0.04
        compare()
        assert len(mesh.GetFaceVertexCountsAttr().Get()) < full_count
        soil.height[row, col] += 0.04
        compare()
        assert len(mesh.GetFaceVertexCountsAttr().Get()) == full_count
        soil.height[:] = soil.base
        compare()
    finally:
        reference.close()
        controller.close()


@pytest.mark.parametrize("explicit_matrix", (False, True))
@pytest.mark.parametrize("gamepad,short_steps,stall_steps,limit", (
    (False, 4, 30, MAX_FRAME_DT),
    (True, 2, 15, MAX_FRAME_DT),
))
def test_bucket_frame_motion_is_spread_across_physics_substeps(explicit_matrix, gamepad, short_steps, stall_steps, limit):
    stage, bucket = scene()
    controller = SandController(stage, device="cpu", gamepad=gamepad)
    sampled = []
    controller.soil.step = lambda pose, dt: sampled.append((pose.copy(), dt))
    try:
        matrix = None
        if explicit_matrix:
            matrix = np.eye(4)
            matrix[3, :3] = (0.62, 0.06, 0.01)
        else:
            bucket.GetOrderedXformOps()[0].Set((0.62, 0.06, 0.01))
        controller.update(1 / 30, matrix=matrix)
        assert len(sampled) == short_steps
        expected = np.linspace(0.52, 0.62, short_steps + 1)[1:]
        np.testing.assert_allclose([pose[0] for pose, _ in sampled], expected, atol=1e-7)
        assert sum(dt for _, dt in sampled) == pytest.approx(1 / 30)
        sampled.clear()
        controller.update(0.1, matrix=matrix)
        assert len(sampled) == (6 if gamepad else 12)
        assert sum(dt for _, dt in sampled) == pytest.approx(0.1)
        sampled.clear()
        controller.update(10, matrix=matrix)
        assert len(sampled) == stall_steps
        assert sum(dt for _, dt in sampled) == pytest.approx(limit)
    finally:
        controller.close()


@pytest.mark.parametrize("display_args, sensor_only", (
    ([], False), (["--headless"], True), (["--headless", "--snapshot", "scene.png"], False),
))
def test_paused_replay_publishes_sand_before_capture_and_refills_on_wrap(
    monkeypatch, tmp_path, display_args, sensor_only
):
    import sys
    from threading import Event
    from types import SimpleNamespace
    from unittest.mock import Mock

    import depth_mapping
    import launch_3dgs
    import scene_sand

    stage, bucket = scene()
    stage.DefinePrim("/Environment/Scan", "ParticleField3DGaussianSplat")
    app = SimpleNamespace(
        reset_render_settings=lambda: None, update=lambda: None, is_running=lambda: True, close=lambda **kwargs: None
    )
    timeline = SimpleNamespace(is_playing=lambda: False)
    context = SimpleNamespace(open_stage=lambda path: True, get_stage=lambda: stage)
    omni = SimpleNamespace(
        timeline=SimpleNamespace(get_timeline_interface=lambda: timeline),
        usd=SimpleNamespace(get_context=lambda: context),
    )
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.timeline", omni.timeline)
    monkeypatch.setitem(sys.modules, "omni.usd", omni.usd)
    start = Mock(return_value=app)
    viewport = Mock(return_value=SimpleNamespace(camera_path="/OmniverseKit_Persp"))
    snapshot = Mock()
    monkeypatch.setattr(launch_3dgs, "create_app", start)
    monkeypatch.setattr(launch_3dgs, "configure_display", viewport)
    monkeypatch.setattr(launch_3dgs, "save_snapshot", snapshot)
    monkeypatch.setattr(launch_3dgs.LiveSensors, "for_viewer", lambda *args: None)

    def bucket_x():
        return bucket.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[0]

    events = []
    sand = SimpleNamespace(
        reset=lambda: events.append(("refill", bucket_x())),
        update=lambda dt, *, publish: events.append(("step", bucket_x(), dt, publish)) or True,
        publish=lambda: events.append(("publish", bucket_x())),
        close=lambda: events.append(("close sand",)),
    )
    mapping = SimpleNamespace(clear=lambda: events.append(("clear map",)), save=lambda: None, close=lambda: None)
    bridge = SimpleNamespace(spin=lambda: None, map_reset_requested=Event())
    stream = SimpleNamespace(clock=SimpleNamespace(mode="replay"), bridge=bridge, count=0, close=lambda: None)

    def capture(episode, stamp):
        events.append(("capture", bucket_x(), episode, stamp))
        stream.count += 1
        if stream.count == 1:
            bridge.map_reset_requested.set()
        return True

    stream.update = capture
    monkeypatch.setattr(scene_sand, "SandController", lambda stage, *, gamepad, backend: sand)
    depth = Mock(return_value=mapping)
    monkeypatch.setattr(depth_mapping, "DepthMapping", depth)
    monkeypatch.setattr(launch_3dgs, "start_ros", lambda *args: stream)
    poses = []
    for x, stamp in ((0.4, 0), (0.5, 125_000_000), (0.6, 250_000_000)):
        matrix = np.eye(4)
        matrix[3, :3] = (x, 0.06, 0.01)
        poses.append({"timestamp_ns": stamp, "transforms": {BUCKET_PATH: matrix.tolist()}})
    plan = tmp_path / "poses.json"
    plan.write_text(json.dumps({"views": {"cabin": poses}}))
    launch_3dgs.main([*display_args, "--frames", "4", "--replay", str(plan), "--mapping", "preview"])
    assert start.call_args.kwargs["sensor_only"] is sensor_only
    assert viewport.called is not sensor_only
    assert snapshot.called == ("--snapshot" in display_args)
    assert depth.call_args.kwargs["panel"] is False
    assert depth.call_args.kwargs["ir_width"] == 224
    assert events == [
        ("refill", 0.4), ("capture", 0.4, 0, 0),
        ("clear map",), ("step", 0.5, 0.125, False), ("publish", 0.5), ("capture", 0.5, 0, 125_000_000),
        ("step", 0.6, 0.125, False), ("publish", 0.6), ("capture", 0.6, 0, 250_000_000),
        ("clear map",), ("refill", 0.4), ("capture", 0.4, 1, 0), ("close sand",),
    ]


def test_saved_sand_is_lit_so_slopes_and_the_arm_shade_it():
    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    for path in (f"{PIT_PATH}/Sand", f"{PIT_PATH}/MovingGrains"):
        material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()
        shader, _, _ = material.ComputeSurfaceSource()
        emissive = shader.GetInput("emissiveColor")
        assert not emissive.HasConnectedSource() and tuple(emissive.Get()) == (0, 0, 0)
        diffuse = shader.GetInput("diffuseColor")
        assert diffuse.HasConnectedSource() or max(diffuse.Get()) > 0


def test_terrain_shapes_land_where_asked_and_the_start_neither_spills_nor_drifts(tmp_path):
    stage, _ = scene()
    config = tmp_path / "sand.json"
    config.write_text(json.dumps({"terrain": {"level": -0.01, "shapes": [
        {"type": "hill", "x": 0.05, "y": -0.12, "height": 0.04, "radius": 0.06},
        {"type": "hole", "x": -0.05, "y": 0.10, "height": 0.04, "radius": 0.09, "flat": 0.3},
        {"type": "hill", "x": 0.26, "y": 0.0, "height": 0.05, "radius": 0.05},  # against the far wall
    ]}}))
    controller = SandController(stage, device="cpu", config=config)
    try:
        controller.reset()
        soil = controller.soil
        xy = np.dstack((soil.cx, soil.cy))
        local, surface = local_xy(xy), soil.height - rim_height(xy)

        def at(x, y):
            return surface.ravel()[np.argmin(np.hypot(local[..., 0] - x, local[..., 1] - y))]

        assert at(0.05, -0.12) == pytest.approx(0.03, abs=0.004)
        assert at(-0.05, 0.10) == pytest.approx(-0.05, abs=0.004)
        assert at(-0.20, -0.25) == pytest.approx(-0.01, abs=0.002)
        # Nothing starts on the rim or the carpet, and the published bed is the shaped one.
        assert np.array_equal(soil.height[~soil.block], soil.base[~soil.block])
        assert surface[soil.block].min() >= -DEPTH + 0.005 - 1e-6
        published = np.asarray(UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Sand").GetPointsAttr().Get())
        assert np.ptp(published[:, 2] - rim_height(published[:, :2])) > 0.06
        before = soil.height.copy()
        clear = np.eye(4)
        clear[3, :3] = (*PIT_CENTER, 0.5)  # a bucket well above the sand, so only the bed could move
        controller.update(0.1, clear, publish=False)
        np.testing.assert_allclose(soil.height, before, atol=1e-6)
    finally:
        controller.close()


def test_seeded_resets_redraw_terrain_and_soil_reproducibly():
    def episodes(seed):
        stage, _ = scene()
        controller = SandController(stage, device="cpu", seed=seed)
        feedback = SimpleNamespace(reset=lambda: None, clock=lambda: 0.0)
        controller.enable_load_feedback(feedback)
        result = []
        for _ in range(2):
            controller.reset()
            sampled = controller.sampled
            for name, value in sampled["soil"].items():
                low, high = controller.config["randomize"]["soil"][name]
                assert low <= value <= high
            assert controller.soil.cfg.repose == sampled["soil"]["repose"]
            assert controller.soil.bulk_density == sampled["soil"]["bulk_density"]
            np.testing.assert_array_equal(
                feedback.gain,
                [sampled["soil"][name] for name in ("load_slew", "load_boom", "load_arm", "load_bucket")])
            result.append((json.dumps(sampled, sort_keys=True), controller.soil.height.copy()))
        controller.close()
        return result

    first, again, other = episodes(7), episodes(7), episodes(8)
    assert first[0][0] != first[1][0] and not np.array_equal(first[0][1], first[1][1])
    for (spec_a, height_a), (spec_b, height_b) in zip(first, again):
        assert spec_a == spec_b
        np.testing.assert_array_equal(height_a, height_b)
    assert first[0][0] != other[0][0]


def test_the_drawn_load_is_in_the_scene_from_the_first_frame():
    stage, _ = scene()
    controller = SandController(stage, device="cpu")
    try:
        controller.backend = "mpm-explicit"  # what publishing goes by; the sand itself would need CUDA
        controller._sand = None
        controller.publish()
        load = UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Load")
        assert load and load.GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible
        prims = {str(p.GetPath()) for p in stage.Traverse()}
        points = np.array(((0, 0, 0), (0.01, 0, 0), (0, 0.01, 0)), np.float32)
        controller.soil.drawn_grains = np.empty((0, 3), np.float32), np.empty(0, np.float32)
        controller.soil.load_surface = points, points, np.array(((0, 1, 2),), np.int32), points[:, :2]
        controller.publish()
        assert load.GetVisibilityAttr().Get() == UsdGeom.Tokens.inherited
        resynced = []
        listener = Tf.Notice.Register(
            Usd.Notice.ObjectsChanged, lambda notice, _: resynced.extend(map(str, notice.GetResyncedPaths())), stage)
        controller.soil.drawn_grains = None
        controller.reset()  # the next episode
        controller.publish()
        listener.Revoke()
        assert load.GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible
        assert not [path for path in resynced if "." not in path]
        assert {str(p.GetPath()) for p in stage.Traverse()} == prims
    finally:
        controller.close()


def test_each_soil_backend_gets_its_own_load_on_the_arm(tmp_path):
    from sand_random import load_config

    pbd, explicit = load_config(), load_config(backend="mpm-explicit")
    assert "backends" not in explicit and explicit["soil"]["load_arm"] < pbd["soil"]["load_arm"]
    assert explicit["soil"]["repose"] == pbd["soil"]["repose"]
    for config in (pbd, explicit):
        low, high = config["randomize"]["soil"]["load_arm"]
        assert low < config["soil"]["load_arm"] < high
    path = tmp_path / "sand.json"
    path.write_text('{"soil": {"load_arm": 3.0}}')
    assert load_config(path, "mpm-explicit")["soil"]["load_arm"] == 3.0


def test_sand_settings_reject_misspelled_names(tmp_path):
    from sand_random import load_config

    stage, _ = scene()
    controller = SandController(stage, device="cpu")
    with pytest.raises(ValueError, match="frction"):
        controller.set_soil(frction=0.5)
    controller.close()
    for text in ('{"soil": {"repos": 30}}', '{"terrain": {"shapes": [{"type": "hill", "hight": 0.1}]}}',
                 '{"randomize": {"terrain": {"hils": [0, 1]}}}', '{"terain": {}}'):
        path = tmp_path / "bad.json"
        path.write_text(text)
        with pytest.raises(ValueError, match="Unknown"):
            load_config(path)


def test_a_heap_rises_well_above_the_rim_near_the_pit_middle():
    from sand_random import random_terrain, terrain_surface

    half = PIT_SIZE / 2
    ranges = {"heaps": [1, 1], "heap_height": [0.12, 0.12], "heap_radius": [0.2, 0.2]}
    terrain = random_terrain(np.random.default_rng(3), half, ranges)
    (heap,) = terrain["shapes"]
    assert np.all(np.abs((heap["x"], heap["y"])) <= half / 2)
    xy = np.stack(np.meshgrid(*(np.linspace(-h, h, 101) for h in half)), axis=-1)
    assert terrain_surface(terrain, xy, half, DEPTH, 0.005).max() > 0.1
    assert not random_terrain(np.random.default_rng(3), half, {})["shapes"]  # no heap unless asked for


def test_cutting_resistance_follows_depth_not_speed():
    stage, _ = scene()
    controller = SandController(stage, device="cpu")
    try:
        soil = controller.soil  # flat here, so any cell near the centre gives the surface height
        ix, iy = ((PIT_CENTER - soil.origin) / soil.cfg.cell).astype(int)
        surface = float(soil.height[iy, ix])

        def force(edge_depth, travel):
            after = np.eye(4)
            after[3, :3] = (*PIT_CENTER, surface - edge_depth)
            after[3, :3] -= CUT_EDGE
            before = after.copy()
            before[3, 0] += travel  # the bucket was further out and is pulled towards the machine
            return controller._cutting_wrench(before, after, 0.03)[0]

        shallow, deep, fast = force(0.02, 0.003), force(0.04, 0.003), force(0.04, 0.006)
        assert not force(-0.01, 0.003).any()  # edge above the sand
        assert deep[0] > 0 and abs(deep[1]) < 1e-9  # pushes back against the pull
        assert deep[0] == pytest.approx(4 * shallow[0], rel=0.05)
        assert fast[0] == pytest.approx(deep[0], rel=0.02)
        assert not force(0.04, 0.0).any()  # a parked bucket is not pushed
    finally:
        controller.close()


def test_a_carried_load_weighs_what_it_should():
    stage, _ = scene()
    controller = SandController(stage, device="cpu")
    try:
        soil = controller.soil
        bucket = np.eye(4)
        bucket[3, :3] = (0.5, 0.0, 0.3)
        soil.active[:3] = 1
        soil.volumes[:3] = 1e-4
        soil.positions[:2] = bucket[3, :3] + (0.0, 0.03, -0.06)  # inside the cavity
        soil.positions[2] = bucket[3, :3] + (0.2, 0.03, -0.06)  # beside the bucket
        weight = 2 * 1e-4 * controller.parameters["bulk_density"] * 9.81
        force, moment = controller._carried_weight(bucket, 0.0)
        np.testing.assert_allclose(force, (0, 0, -weight))
        np.testing.assert_allclose(moment, np.cross(soil.positions[0], force), atol=1e-9)
        # Only the share the grain impulses did not already report is added.
        assert controller._carried_weight(bucket, -0.25 * weight)[0][2] == pytest.approx(-0.75 * weight)
        assert not controller._carried_weight(bucket, -2 * weight).any()
    finally:
        controller.close()


def test_a_kept_pit_goes_on_as_it_was_left_and_only_once():
    stage, _ = scene()
    controller = SandController(stage, device="cpu", seed=5)
    try:
        controller.reset()
        soil = controller.soil
        aside = np.linalg.norm(local_xy(np.dstack((soil.cx, soil.cy))), axis=-1)
        soil.height[soil.block] = soil.base[soil.block] + np.clip(0.01 + 0.4 * aside, 0, 0.05)[soil.block]  # a hollow
        soil.height[0, 0] += 0.03  # spilled beside the pit
        left = soil.height.copy()
        controller.keep_pit = True
        controller.reset()
        np.testing.assert_allclose(soil.height[soil.block], left[soil.block], atol=1e-4)
        assert soil.height[0, 0] == soil.base[0, 0]  # the rest is cleared
        assert controller.sampled["terrain"] == {"kept": True}
        controller.reset()  # and the next one is new
        assert "level" in controller.sampled["terrain"]
        assert np.abs(soil.height[soil.block] - left[soil.block]).max() > 0.01
    finally:
        controller.close()


@pytest.mark.parametrize(
    "level, yaw, shift", ((0.0, 35.0, (-0.05, 0.03, 0)), (0.06, 83.0, (-0.081, 0.038, 0))),
    ids=("under-the-wall-top", "heaped-over-it"),
)
def test_sand_in_the_turned_container_is_drawn_right_up_to_its_walls(level, yaw, shift):
    """The camera looks steeply over the front wall: any gap behind it shows the container's floor."""
    from matplotlib.tri import Triangulation

    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    for path in ("/World/excavator_bucket", "/World/container"):
        stage.Load(path)
    stage.SetEditTarget(stage.GetSessionLayer())
    root = UsdGeom.Xformable(stage.GetPrimAtPath("/World/container"))
    turn = Gf.Rotation((0, 0, 1), yaw)
    before = UsdGeom.XformCache().GetLocalToWorldTransform(root.GetPrim())
    pivot = before.ExtractTranslation()
    after = before * Gf.Matrix4d(1).SetTranslate(-pivot) * Gf.Matrix4d(turn, pivot + Gf.Vec3d(*shift))
    parent = UsdGeom.XformCache().GetParentToWorldTransform(root.GetPrim())
    root.MakeMatrixXform().Set(after * parent.GetInverse())
    controller = SandController(stage, device="cpu")
    try:
        soil = controller.soil
        inside = soil.footprint & (soil.base < -0.003)  # its floor and the sloping end, not the walls
        assert inside.sum() > 1000
        soil.height[inside] = level
        controller.publish()
        mesh = UsdGeom.Mesh.Get(stage, f"{PIT_PATH}/Sand")
        points = np.asarray(mesh.GetPointsAttr().Get())
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        covered = Triangulation(points[:, 0], points[:, 1], faces).get_trifinder()
        assert (covered(soil.cx[inside], soil.cy[inside]) >= 0).all()
        # Up to 3 mm from the inner faces of the walls, given for the container as the scene file has it.
        x0, y0, x1, y1 = -0.141, 0.507, 0.045, 0.765
        along = np.linspace(0.03, 0.97, 200)
        x, y = x0 + (x1 - x0) * along, y0 + (y1 - y0) * along
        strip = np.concatenate([np.c_[x, 0 * x + y0], np.c_[x, 0 * x + y1], np.c_[0 * y + x0, y], np.c_[0 * y + x1, y]])
        strip = np.insert(strip, 2, ((0,), (1,)), axis=1) @ np.asarray(before.GetInverse() * after)
        assert (covered(*strip[:, :2].T) >= 0).mean() > 0.98
        assert points[:, 2].max() < level + 0.01  # and no wall carries a sheet of sand
    finally:
        controller.close()
