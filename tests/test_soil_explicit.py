import math

import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="the explicit MPM soil needs CUDA")

AWAY = np.array((-0.3, -0.6, 0.8, 0, 0, 0, 1.0))


def loose_soil(monkeypatch, height, repose=35.0):
    """A soil filled to ``height(x, y)`` without first relaxing slopes that are too steep."""
    from soil import SoilConfig
    from soil_explicit import ExplicitSoil

    soil = ExplicitSoil(SoilConfig(cell=0.006, floor=-0.12, ground=-0.12, repose=repose))
    monkeypatch.setattr(soil, "_relax", lambda: False)
    monkeypatch.setattr(soil, "_settle", lambda: None)
    soil.reset(top=height(soil.cx, soil.cy))
    return soil


def run(soil, pose, steps):
    for _ in range(steps):
        soil.step(pose, 1 / 60)
        soil.draw()


@pytest.mark.parametrize("repose", (25.0, 35.0))
def test_trench_walls_fall_to_the_friction_angle(monkeypatch, repose):
    monkeypatch.setattr("soil_explicit.COHESION", 0.0)  # it holds sand up a few degrees steeper
    soil = loose_soil(monkeypatch, lambda x, y: np.where(x < 0.55, 0.0, -0.119), repose)
    count = soil.model.particle_count
    run(soil, AWAY, 240)
    q = soil.state.particle_q.numpy()
    assert np.isfinite(q).all() and len(q) == count
    middle = q[np.abs(q[:, 1]) < 0.15]
    x = np.arange(0.28, 0.84, 0.024)
    columns = [middle[np.abs(middle[:, 0] - at) < 0.008, 2] for at in x]
    top = np.array([np.percentile(column, 98) if len(column) else -0.12 for column in columns])
    slope = np.degrees(np.arctan((top[:-2] - top[2:]) / 0.048))
    assert abs(slope.max() - repose) < 6  # a one-cell ledge may or may not fall before the sand sleeps
    assert soil.resting


def test_bucket_holds_its_load_and_feels_its_weight(monkeypatch):
    from soil import HALF_WIDTH, PROFILE
    from soil_explicit import _mark_held

    soil = loose_soil(monkeypatch, lambda x, y: np.full_like(x, -0.08))
    soil.enable_bucket_impulse(1500.0)

    def swing(k):  # mouth up, then up, sideways and round, as when carrying
        turn = 0.6 * min(k / 90, 1.0)
        rotation = Rotation.from_euler("z", turn) * Rotation.from_euler("x", 45, degrees=True)
        return np.r_[0.55 + 0.1 * math.sin(turn), 0.1 * turn, 0.2 + 0.05 * turn, rotation.as_quat()]

    pose = swing(0)
    low, high = np.r_[-HALF_WIDTH, PROFILE.min(0)] + 0.003, np.r_[HALF_WIDTH, PROFILE.max(0)]
    axes = [np.arange(a, b, soil.spacing) for a, b in zip(low, high)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    points = Rotation.from_quat(pose[3:]).apply(points) + pose[:3]
    q = soil.state.particle_q.numpy()
    q[:len(points)] = points
    soil.state.particle_q.assign(q)
    soil.ends.assign(np.array((pose, pose), np.float32))
    wp.launch(_mark_held, len(q), inputs=[soil.state.particle_q, soil.ends, soil.skin.profile, soil.was_inside],
              device=soil.device)
    rim = pose[2] + Rotation.from_quat(pose[3:]).apply(np.c_[np.zeros(len(PROFILE)), PROFILE])[[0, -1], 2].min()
    inside = (soil.was_inside.numpy() == 1) & (q[:, 2] < rim - 0.015)  # nothing to spill
    q[:len(points)][~inside[:len(points)]] = (0.0, 0.0, 0.0)
    soil.state.particle_q.assign(q)

    for k in range(120):
        soil.step(swing(k), 1 / 60)
    held = soil.was_inside.numpy()
    assert held[inside].mean() > 0.97
    soil.bucket_impulse.zero_()
    for k in range(120, 150):
        soil.step(swing(k), 1 / 60)
    force = soil.bucket_impulse.numpy()[0] * 2
    weight = soil.was_inside.numpy().sum() * soil.particle_volume * 1500.0 * 9.81
    assert force[2] == pytest.approx(-weight, rel=0.08)
    assert np.abs(force[:2]).max() < 0.08 * weight


def test_digging_leaves_the_far_sand_alone_and_none_goes_through_the_steel():
    from scene_sand import PIT_CENTER, create_soil

    soil = create_soil("cuda:0", backend="mpm-explicit")
    before, level = soil.state.particle_q.numpy(), soil.height.copy()
    x, y = PIT_CENTER
    top = float(before[:, 2].max())
    for k in range(40):
        down = min(1.0, k / 20) * 0.05
        soil.step(np.array((x, y - 0.0015 * k, top + 0.086 - down, 0, 0, 0, 1)), 1 / 60)
        soil.draw()
    after = soil.state.particle_q.numpy()
    moved = np.linalg.norm(after - before, axis=1)
    distance = np.linalg.norm(before[:, :2] - PIT_CENTER, axis=1)
    assert np.isfinite(after).all() and moved[distance < 0.04].max() > 0.01
    assert (moved[distance > 0.3] == 0).all()
    far = np.linalg.norm(np.dstack((soil.cx, soil.cy)) - PIT_CENTER, axis=-1) > 0.33
    assert np.abs(soil.height - level)[far].max() < 1e-4
    assert after[:, 2].min() > soil.base.min() - 1e-3


def test_grains_slide_down_a_wall_instead_of_hanging_on_it(monkeypatch):
    # A bin of 20 cm with walls 18 mm thick, like the container's, in which single grains fall along every side.
    soil = loose_soil(monkeypatch, lambda x, y: np.full_like(x, -0.105))
    out = np.maximum(np.abs(soil.cx - 0.55), np.abs(soil.cy))
    soil.plain[:] = np.where((out > 0.1) & (out < 0.118), 0.0, -0.12)
    soil.reset(top=-0.105)
    q = soil.state.particle_q.numpy()
    side = np.linspace(-0.09, 0.09, 13)
    beside = 0.1 - 0.004
    grains = np.array([(0.55 + a, b, -0.03) for t in side
                       for a, b in ((t, beside), (t, -beside), (beside, t), (-beside, t))], np.float32)
    q[:len(grains)] = grains
    soil.state.particle_q.assign(q)
    run(soil, AWAY, 60)
    height = soil.state.particle_q.numpy()[:len(grains), 2]
    assert height.max() < -0.09  # on the sand at the bottom


def test_sand_in_a_box_is_counted_by_its_particles(monkeypatch):
    soil = loose_soil(monkeypatch, lambda x, y: np.full_like(x, -0.06))
    everywhere = np.full(3, np.inf)
    assert soil.volume_inside(-everywhere, everywhere) == pytest.approx(soil.volume())
    # Two boxes over the same 20 x 20 cm: sand 6 cm deep (the fill may be a particle layer short), and the air above it.
    low, high = (0.45, -0.1, -np.inf), (0.65, 0.1, 0.5)
    assert soil.volume_inside(low, high) == pytest.approx(0.2 * 0.2 * 0.06, rel=0.12)
    assert soil.volume_inside((0.45, -0.1, 0.0), high) == 0


def test_a_grain_clinging_to_a_wall_draws_no_spike():
    from mpm_skin import limit_at_walls

    cell, rows, cols = 0.006, 20, 20
    x = np.arange(cols) * cell
    base = np.tile(np.where(np.arange(cols) < 4, 0.12, 0.0), (rows, 1))
    slope = np.where(base > 0, base, 0.09 - 0.6 * x)  # sand resting against the wall
    found = slope.copy()
    found[10, 4] = 0.13
    out = wp.empty((rows, cols), dtype=float, device="cuda:0")
    wp.launch(limit_at_walls, out.shape, inputs=[
        wp.array(found, dtype=float, device="cuda:0"), wp.array(base, dtype=float, device="cuda:0"), 0.003, cell, out,
    ], device="cuda:0")
    out = out.numpy()
    assert out[10, 4] < slope[10, 4] + 0.006
    others = np.ones_like(base, dtype=bool)
    others[10, 4] = False
    np.testing.assert_allclose(out[others], slope[others], atol=1e-6)
