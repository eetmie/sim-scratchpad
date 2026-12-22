from itertools import product

import numpy as np
from pxr import Usd, UsdGeom

from world_contact import OBJECTS, WorldColliders, object_stamp

FLOOR, RIM = 0.004, 0.12  # top of the tub's floor and of its walls [m]


def open_tub(stage, centre=(0.3, -0.2), size=(0.29, 0.22), wall=0.002, yaw=31):
    """An open box with 2 mm walls, thinner than a soil cell, turned off the grid axes."""
    root = UsdGeom.Xform.Define(stage, OBJECTS[0])
    root.AddTranslateOp().Set((*centre, 0.0))
    root.AddRotateZOp().Set(yaw)
    half = np.array(size) / 2
    parts = {"floor": ((0, 0, FLOOR / 2), (*size, FLOOR))}
    for side, (axis, extent) in product((-1, 1), enumerate(half)):
        middle = [0.0, 0.0, RIM / 2]
        middle[axis] = side * (extent - wall / 2)
        scale = [size[0], size[1], RIM]
        scale[axis] = wall
        parts[f"wall_{axis}_{side + 1}"] = (middle, scale)
    for name, (middle, scale) in parts.items():
        cube = UsdGeom.Cube.Define(stage, f"{OBJECTS[0]}/{name}")
        cube.CreateSizeAttr(1)
        cube.AddTranslateOp().Set(tuple(middle))
        cube.AddScaleOp().Set(tuple(scale))
    return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(root.GetPrim())), half


def test_stamp_keeps_a_thin_walled_tub_open_and_closed_around():
    stage = Usd.Stage.CreateInMemory()
    matrix, half = open_tub(stage)
    cell = 0.006
    yy, xx = np.mgrid[:200, :200]
    x, y = (xx + 0.5) * cell - 0.3, (yy + 0.5) * cell - 0.8
    stamp = object_stamp(stage, x, y)
    # Cell centres in the tub's own frame.
    local = (np.dstack((x, y)) - matrix[3, :2]) @ matrix[:2, :2].T
    inner = (np.abs(local) < half - 2 * cell).all(axis=2)
    outside = (np.abs(local) > half + cell).any(axis=2)
    np.testing.assert_allclose(stamp[inner], FLOOR, atol=1e-4)  # open: sand can fall onto the inner floor
    assert np.isnan(stamp[outside]).all()
    # Closed: every 4-connected path from inside to outside crosses a rim cell.
    reach = inner & ~(stamp > RIM - 1e-3)
    for _ in range(100):
        grown = reach.copy()
        grown[1:] |= reach[:-1]
        grown[:-1] |= reach[1:]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown &= ~(stamp > RIM - 1e-3)
        if (grown == reach).all():
            break
        reach = grown
    assert not (reach & outside).any()


def test_arm_stops_at_object_walls_slides_on_their_floor_and_they_do_not_raise_the_fixed_ground():
    stage = Usd.Stage.CreateInMemory()
    matrix, half = open_tub(stage, yaw=0)
    world = WorldColliders(stage)
    assert len(world.ground) == 0
    probe = np.array(list(product((-0.002, 0.002), repeat=3))) + (0.3 + half[0] + 0.01, -0.2, 0.06)
    assert world.hits(probe, probe - (0.02, 0, 0), 0)  # pushed sideways into the wall
    assert not world.hits(probe, probe + (0.02, 0, 0), 0)  # moving away from it
    inside = probe - (half[0] + 0.05, 0, 0.06 - FLOOR - 0.003)  # just above the tub floor, clear of the walls
    assert not world.hits(inside, inside + (0.03, 0, -0.005), 0)  # pressed into the floor while dragged: it gives


def scene_container():
    from pathlib import Path

    stage = Usd.Stage.Open(str(Path(__file__).parents[1] / "demo_env.usd"))
    cell = 0.006
    yy, xx = np.mgrid[:400, :400]
    x, y = (xx + 0.5) * cell - 1.2, (yy + 0.5) * cell - 1.2
    return stage, x, y, object_stamp(stage, x, y)


def test_scene_container_collides_as_a_few_boxes_with_a_flat_floor():
    stage, x, y, stamp = scene_container()
    assert len(WorldColliders(stage).triangles) < 200  # its visible mesh has 18,872
    inner = (np.abs(x + 0.048) < 0.09) & (y > 0.54) & (y < 0.76)
    assert np.ptp(stamp[inner]) < 1e-6
    # The boxes stand where the visible mesh does.
    from world_contact import _triangles

    mesh = stage.GetPrimAtPath("/World/container/Container_mesh")
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh))
    corners = (_triangles(mesh) @ matrix[:3, :3] + matrix[3, :3]).reshape(-1, 3)
    on = np.isfinite(stamp)
    np.testing.assert_allclose((x[on].min(), y[on].min()), corners.min(axis=0)[:2], atol=0.006)
    np.testing.assert_allclose((x[on].max(), y[on].max(), stamp[on].max()), corners.max(axis=0), atol=0.006)


def test_grains_on_the_container_rim_are_not_drawn_as_planks_across_it():
    from scene_sand import _BedTopology
    from soil import Soil, SoilConfig

    _, x, y, stamp = scene_container()
    soil = Soil(SoilConfig(cell=0.006, floor=-0.08, ground=-0.08), device="cpu")
    np.testing.assert_allclose(soil.cx, x, atol=1e-6)
    soil.block[:] = False
    soil.plain[:] = -0.08
    soil.reset(top=-0.08, stamp=stamp)
    heap = (np.hypot(x + 0.048, y - 0.55) < 0.05) & (soil.base < -0.03)
    soil.height[heap] = -0.03
    rim = (np.abs(x + 0.048) < 0.02) & (np.abs(soil.base - 0.0055) < 1e-4)
    soil.height[rim] += 0.004
    assert rim.any()
    occupied = soil.height - soil.base > 1e-6
    layout = _BedTopology(soil, occupied)
    points, _ = soil.mesh_vertices(soil.height[layout.window], layout.window, cropped=True)
    layout.update(points)
    triangles = points[layout.used][layout.faces]
    assert len(triangles) > 100
    assert np.ptp(triangles[..., :2], axis=1).max() < 1.01 * soil.cfg.cell
