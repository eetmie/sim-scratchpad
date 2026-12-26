import math
from types import SimpleNamespace

import numpy as np

from dig_expert import (
    CLEANED, LIGHTS, SCOOP_LENGTH, WALL_CLEARANCE, DigExpert, apart, dig_sites, near_walls, turned)
from hydraulic_motion import SteppedWorker
from scene_sand import DEPTH, PIT_SIZE, local_xy, rim_height


class CountingMotion:
    def __init__(self):
        self.steps, self.applied, self.position = 0, [], np.zeros(4)

    def step(self, command):
        self.steps += 1
        self.applied.append(np.array(command))
        return self.position

    def reset(self):
        pass


def test_each_frame_advances_its_share_of_ticks_and_commands_arrive_late():
    motion = CountingMotion()
    worker = SteppedWorker(motion, 30)
    worker.delay = 2
    command = np.array((0.5, -0.5, 0.0, 1.0))
    times = [worker.sample_timed(command)[1] for _ in range(30)]
    assert motion.steps == 100  # one second of 10 ms ticks per 30 frames, however long each frame took
    assert all(abs(t - (frame + 1) / 30) <= 0.01 for frame, t in enumerate(times))
    assert not np.any(motion.applied[0]) and not np.any(motion.applied[1])
    np.testing.assert_array_equal(motion.applied[2], command)


def test_the_fullest_swath_is_first_and_every_swath_stays_inside_the_pit():
    rig = SimpleNamespace(base=np.eye(4))
    mound = np.array((math.cos(math.radians(10)), math.sin(math.radians(10)))) * 0.55

    def height_at(xy):
        xy = np.asarray(xy)
        return rim_height(xy) - DEPTH + 0.03 + 0.05 * np.exp(-np.sum((xy - mound) ** 2, axis=-1) / 0.05**2)

    sites = dig_sites(rig, height_at)
    azimuth, far, _ = sites[0]
    heading = np.array((math.cos(azimuth), math.sin(azimuth)))
    path = far - np.linspace(0, SCOOP_LENGTH, 20)[:, None] * 1.0
    assert np.min(np.linalg.norm(path * heading - mound, axis=1)) < 0.03  # the scoop runs through the mound
    for azimuth, far, _ in sites:
        ends = np.array([(far - travel) * np.array((math.cos(azimuth), math.sin(azimuth)))
                         for travel in (0, SCOOP_LENGTH)])
        assert np.all(np.abs(local_xy(ends)) < PIT_SIZE / 2)


def test_low_points_keep_clear_of_the_walls_but_may_touch_the_floor():
    from basin_contact import _INNER, _OUTER

    wall = _INNER[0]
    assert not near_walls(np.array([[0.0, 0.0, -DEPTH]]))  # on the pit floor
    assert near_walls(np.array([[wall - WALL_CLEARANCE / 2, 0.0, -0.03]]))  # beside the wall, below the rim
    assert near_walls(np.array([[wall + 0.005, 0.0, WALL_CLEARANCE / 2]]))  # just above the rim
    assert not near_walls(np.array([[wall, 0.0, 2 * WALL_CLEARANCE]]))  # well above the rim
    assert not near_walls(np.array([[_OUTER[0] + 2 * WALL_CLEARANCE, 0.0, -0.03]]))  # outside the box


def test_valves_ramp_from_dead_zone_instead_of_jumping():
    from dig_expert import DEAD_VALVE, VALVE_RISE, AutoDig

    plan = AutoDig.__new__(AutoDig)
    plan._valves = np.zeros(4)
    first = plan._smooth(np.array((0.5, 0.7, -0.7, 0.0)), 1)
    assert np.allclose(first, (VALVE_RISE, DEAD_VALVE + VALVE_RISE, -DEAD_VALVE - VALVE_RISE, 0.0))
    for _ in range(100):
        last = plan._smooth(np.array((0.5, 0.7, -0.7, 0.0)), 1)
    assert np.allclose(last, (0.5, 0.7, -0.7, 0.0))


def test_the_wide_light_never_hides_the_small_one():
    from pxr import Usd, UsdGeom, UsdLux

    stage, expert = Usd.Stage.Open("demo_env.usd", load=Usd.Stage.LoadNone), DigExpert.__new__(DigExpert)
    stage.SetEditTarget(stage.GetSessionLayer())
    expert.stage, expert.rng, expert.authored, expert.intensity = stage, np.random.default_rng(1), {}, {}
    lights = [UsdLux.RectLight.Get(stage, path) for path in LIGHTS]
    for path, light in zip(LIGHTS, lights):
        ops = {op.GetOpName(): op for op in UsdGeom.Xformable(light).GetOrderedXformOps()}
        expert.authored[path] = ops, {name: op.Get() for name, op in ops.items()}
        expert.intensity[path] = light.GetIntensityAttr().Get()
    for _ in range(30):
        expert._draw_lights()
        wide, small = (UsdGeom.XformCache().GetLocalToWorldTransform(light.GetPrim())[3][2] for light in lights)
        assert small < wide - 0.005  # the wide one is an opaque panel, which would hide the small one


def test_one_spot_is_dug_empty_before_the_next():
    expert = DigExpert.__new__(DigExpert)
    expert.rng, expert.spot = np.random.default_rng(0), 0.2
    step = math.radians(2.5)
    sites = [(0.5, 0.7, 0.08), (0.2 + step, 0.7, 0.05), (0.2, 0.7, 0.04), (0.2, 0.6, CLEANED / 2), (-0.3, 0.7, 0.03)]
    assert expert._next_spot(sites) == [1, 2, 0, 3, 4]  # the fullest swath at this spot, the others only as a way out
    empty = [(0.5, 0.7, 0.08), (-0.3, 0.7, 0.075), (0.0, 0.7, 0.05), (0.2, 0.7, CLEANED / 2)]
    orders = [expert._next_spot(empty) for _ in range(20)]
    assert expert.spot is None and {order[0] for order in orders} == {0, 1}  # any of the fullest ones
    assert all(sorted(order) == [0, 1, 2, 3] for order in orders)


def test_a_take_ends_when_only_sand_out_of_reach_is_left(monkeypatch):
    expert = DigExpert.__new__(DigExpert)
    expert.rig, expert._height_at = None, lambda: None
    fullest = 0.10
    monkeypatch.setattr("dig_expert.dig_sites", lambda rig, height_at: [(0.0, 0.7, fullest)])
    expert.digs = [[0.0, 70, 4.0, 500], [None, None, None, 300]]
    assert not expert._exhausted()  # plenty left, and a fallback plan says nothing about the sand
    expert.digs.append([0.0, 70, 1.6, 160])
    assert expert._exhausted()  # 10 cm somewhere, but the expert already had to go where there was next to none
    fullest, expert.digs = 0.02, []
    assert expert._exhausted()


def test_outlines_turn_about_their_pivot_and_know_when_they_touch():
    box = np.array(((0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)))
    np.testing.assert_allclose(turned(box, np.zeros(2), 90.0, (5.0, 0.0)), ((5, 0), (5, 2), (4, 2), (4, 0)), atol=1e-9)
    assert apart(box, box + (2.1, 0), 0.05) and not apart(box, box + (2.1, 0), 0.2)
    diamond = turned(box, box.mean(0), 45.0, (1.9, 1.4))
    assert apart(box, diamond, 0.05)  # only a slanted edge separates them
    assert not apart(box, turned(box, box.mean(0), 45.0, (1.0, 0.5)), 0.0)
