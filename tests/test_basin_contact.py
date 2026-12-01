from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from basin_contact import _hits_basin
from launch_3dgs import create_motion
from scene_sand import BUCKET_PATH, DEPTH, OVERLAP, PIT_SIZE, RIM_WIDTH, rim_height


@pytest.mark.parametrize("axis,sign", list(product(range(2), (-1, 1))))
def test_border_blocks_from_above_and_either_side(axis, sign):
    vertices = np.array(list(product((-0.001, 0.001), repeat=3)))
    edges = np.argwhere(np.triu(np.count_nonzero(vertices[:, None] != vertices, axis=2) == 1, 1))
    normal = np.eye(3)[axis] * sign
    edge = PIT_SIZE[axis] / 2 + OVERLAP
    lip = vertices + normal * (edge + RIM_WIDTH / 2)
    inside = lip - normal * RIM_WIDTH - [0, 0, 0.025]
    outside = inside + normal * (2 * RIM_WIDTH)
    assert not _hits_basin(inside, inside, edges, 1e-7)
    assert not _hits_basin(outside, outside, edges, 1e-7)
    assert _hits_basin(inside, outside, edges, 1e-7)
    assert _hits_basin(outside, inside, edges, 1e-7)
    assert _hits_basin(lip + [0, 0, 0.01], lip - [0, 0, 0.01], edges, 1e-7)
    assert not _hits_basin(inside + [0, 0, 0.04], outside + [0, 0, 0.04], edges, 1e-7)
    # A long sloping boom can strike the lip with both ends clear.
    boom = inside + (vertices[:, axis] > 0)[:, None] * (outside - inside + [0, 0, 0.032])
    assert _hits_basin(boom, boom, edges, 1e-7)


def test_tool_can_lift_from_submicron_floor_clearance():
    tooth = np.array([[0.0, 0.0, -DEPTH + 2e-7]])
    assert not _hits_basin(tooth, tooth + [0, 0, 0.002], np.empty((0, 2), int), bow=5e-5)


def test_diagonal_boom_clears_an_exterior_corner_until_its_middle_touches():
    outer = PIT_SIZE / 2 + OVERLAP + RIM_WIDTH
    boom = np.array([[-0.02, 0.04, -0.03], [0.04, -0.02, -0.03]])
    boom[:, :2] += outer
    edges = np.array([[0, 1]])
    assert not _hits_basin(boom, boom, edges, 1e-7)
    assert _hits_basin(boom, boom - [0.015, 0.015, 0], edges, 1e-7)


def test_gamepad_digs_to_floor_holds_and_can_reverse_or_clear_the_wall():
    path = Path(__file__).resolve().parents[1] / "demo_env.usd"
    stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadNone)
    stage.Load("/World/excavator_bucket")
    stage.SetEditTarget(stage.GetSessionLayer())
    args = SimpleNamespace(nodynamics=True, actuator_repo=None, headless=True)
    rig, worker, _ = create_motion(args, stage, command_source=None, bridge=None)
    motion = worker.motion
    mesh = UsdGeom.Mesh.Get(stage, BUCKET_PATH + "/colliders/Mesh")
    vertices = np.asarray(mesh.GetPointsAttr().Get())

    def lowest():
        rig.apply(motion.position)
        matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
        xyz = vertices @ matrix[:3, :3] + matrix[3, :3]
        return (xyz[:, 2] - rim_height(xyz[:, :2])).min()

    for _ in range(130):
        motion.step([0, 1, 0, 0])
    assert -DEPTH <= lowest() < -DEPTH + 0.001
    at_floor = motion.position.copy()
    for _ in range(10):
        np.testing.assert_array_equal(motion.step([0, 1, 0, 0]), at_floor)
    assert motion.velocity[1] == 0
    assert worker.report()["basin_contact_steps"] >= 10
    for _ in range(12):
        motion.step([0, -1, 0, 0])
    assert -DEPTH + 0.01 < lowest() < -0.01
    for _ in range(130):
        motion.step([1, 0, 0, 0])
    at_wall = motion.position.copy()
    assert 0 < at_wall[0] < 1 and motion.velocity[0] == 0
    np.testing.assert_array_equal(motion.step([1, 0, 0, 0]), at_wall)
    assert motion.step([-1, 0, 0, 0])[0] < at_wall[0]
    for _ in range(60):
        motion.step([0, -1, 0, 0])
    assert lowest() > 0
    for _ in range(100):
        motion.step([1, 0, 0, 0])
    assert motion.position[0] > at_wall[0] + 0.5
    motion.reset()
    np.testing.assert_array_equal(motion.position, rig.initial)
