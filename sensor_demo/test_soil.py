"""Physical checks without Kit, the robot asset, or a display.

SOIL_TEST_DEVICE=cuda:0 selects the GPU; CPU is the default.
"""

import os

import numpy as np
import pytest
import warp as wp
from soil import Soil, SoilConfig, finish

pytestmark = pytest.mark.kitless
DEVICE = os.environ.get("SOIL_TEST_DEVICE", "cpu")


def test_pool_exhaustion_conserves_volume_and_reset_restores_block():
    """A full particle pool must leave unconverted ground intact, including partial layers."""
    soil = Soil(SoilConfig(cell=0.02, capacity=32, substeps=2, iterations=3), device=DEVICE)
    initial_volume = soil.volume()
    initial_height = soil.height.copy()
    for z in (0.01, -0.02, -0.05):
        soil.step([0.5, 0, z, 0, 0, 0, 1], 1 / 60)
    assert soil.saturated
    assert 0 < soil.active.sum() <= 32
    assert soil.volume() == pytest.approx(initial_volume, abs=1e-7)
    assert soil.height.min() >= soil.cfg.floor - 1e-6
    soil.reset()
    assert not soil.active.any()
    np.testing.assert_array_equal(soil.height, initial_height)


@pytest.mark.parametrize("material", ({}, {"friction": 0.95, "cohesion": 0.8, "repose": 58.0}),
                         ids=("dry", "room_sand"))
def test_lift_tip_and_settle_preserve_volume_without_ejecting_soil(material):
    """A moving open bucket carries soil upward, then releases it to settle on supported ground."""
    soil = Soil(SoilConfig(cell=0.02, capacity=1000, substeps=6, iterations=5, **material), device=DEVICE)
    pose = np.array([0.5, 0, 0.01, 0, 0, 0, 1], np.float32)
    soil.step(pose, 1 / 60)
    activated = soil.active.sum()
    activated_volume = soil.volumes[soil.active != 0].sum()
    assert activated > 0
    carried = False
    for step in range(300):
        pose[2] = 0.01 + min(step / 45, 1) * 0.45
        angle = np.pi * np.clip((step - 60) / 45, 0, 1)
        pose[3], pose[6] = np.sin(angle / 2), np.cos(angle / 2)
        soil.step(pose, 1 / 60)
        moving = soil.positions[soil.active != 0]
        assert np.isfinite(moving).all()
        assert moving[:, 2].max(initial=0) < 0.85
        assert moving[:, 2].min(initial=0) >= soil.cfg.floor - 0.02
        if step == 59:
            ids = np.flatnonzero(soil.active)
            lifted_volume = soil.volumes[ids[soil.positions[ids, 2] > 0.25]].sum()
            carried = lifted_volume > 0.25 * activated_volume
    assert carried
    assert soil.active.sum() < activated * 0.25
    assert soil.volume() == pytest.approx(soil.initial_volume, abs=1e-7)


def test_stationary_bucket_and_cut_edges_do_not_launch_particles():
    """Overlap recovery at a cut wall must not become an upward velocity impulse."""
    soil = Soil(SoilConfig(capacity=2000), device=DEVICE)
    pose = np.array([0.5, 0, 0.01, 0, 0, 0, 1], np.float32)
    late_upward_speed = 0.0
    for step in range(180):
        pose[2] = 0.01 + min(step / 45, 1) * 0.45
        soil.step(pose, 1 / 60)
        if step >= 120:
            late_upward_speed = max(late_upward_speed, soil.velocities[soil.active != 0, 2].max(initial=0))
    assert late_upward_speed < 0.75


def test_initial_overlap_recovery_does_not_add_kinetic_energy():
    """With a stationary tool, initial placement may relax but cannot power fast grains."""
    soil = Soil(SoilConfig(capacity=2000), device=DEVICE)
    soil.step([0.5, 0, 0.01, 0, 0, 0, 1], 1 / 60)
    speed = np.linalg.norm(soil.velocities[soil.active != 0], axis=1)
    # All parcels start at rest: free fall for this interval is the only source of speed.
    assert speed.max(initial=0) <= 9.81 / 60 * 1.01


@pytest.mark.parametrize(
    "start, velocity, axis, limit, side",
    [
        ((0, 0.05, -0.06), (0, 0, -2), 2, -0.086, 1),
        ((0.03, 0.05, -0.06), (2, 0, 0), 0, 0.05, -1),
    ],
)
def test_swept_bucket_contact_stops_floor_and_side_tunneling(start, velocity, axis, limit, side):
    """Cross a whole plate between substeps, ending outside the point-query band."""
    soil = Soil(SoilConfig(size=0.2, capacity=1, substeps=1, iterations=2), device=DEVICE)
    soil.positions[0] = np.asarray(start) + (0, 0, 0.3)
    soil.velocities[0] = velocity
    soil.active[0] = 1
    soil.radii[0] = 0.002
    soil.volumes[0] = (0.002 / 0.535) ** 3
    soil._upload_particles()
    soil.step([0, 0, 0.3, 0, 0, 0, 1], 1 / 30)
    local = soil.positions[0] - (0, 0, 0.3)
    clearance = soil.radii[0] + soil.cfg.bucket_margin
    assert side * (local[axis] - limit) >= clearance - 1e-5


@pytest.mark.parametrize('separation,velocities,shear', [
    (0.008, ((0, 0.1, 0), (0, -0.1, 0)), True),
    (0.008, ((0.1, 0, -0.2), (0.1, 0, -0.2)), False),
    (0.03, ((0, 0.1, 0), (0, -0.1, 0)), False),
])
def test_contact_friction_resists_shear_without_damping_bulk_or_free_flight(separation, velocities, shear):
    """Compressed grains resist relative sliding while a moving plug and separated grains keep their inertia."""
    soil = Soil(SoilConfig(cell=0.01, size=0.2, capacity=2), device=DEVICE)
    dt = 0.01
    velocities = np.asarray(velocities, np.float32)
    points = np.array(((0, 0, 0.3), (separation, 0, 0.3)), np.float32)
    soil.x.assign(points)
    soil.old.assign(points - dt * velocities)
    soil.active_wp.assign(np.ones(2, np.int32))
    soil.radius_wp.assign(np.full(2, 0.005, np.float32))
    soil.incoming_velocity.assign(velocities)
    soil.grid.build(soil.x, 0.022)
    wp.launch(finish, 2, [
        soil.x, soil.old, soil.v, soil.active_wp, dt, soil.raw_speed, soil.poses_wp, 0.0, 1.0,
        soil.contact_shift, soil.ground_normal, soil.bucket_normal, soil.bucket_point, soil.cfg.friction,
        soil.grid.id, soil.radius_wp, soil.incoming_velocity, 0.005,
    ], device=DEVICE)
    result = soil.v.numpy()
    np.testing.assert_allclose(result.sum(axis=0), 0.999 * velocities.sum(axis=0), atol=3e-6)
    if shear:
        assert np.sum(result**2) < 0.2 * np.sum(velocities**2)
    else:
        np.testing.assert_allclose(result, 0.999 * velocities, atol=3e-6)



def test_reusing_warp_launches_updates_the_timestep():
    cached = Soil(SoilConfig(size=0.2, capacity=2), device=DEVICE)
    rebuilt = Soil(cached.cfg, device=DEVICE)
    for soil in (cached, rebuilt):
        soil.active[0] = 1
        soil.positions[0] = (0, 0, 0.3)
        soil.radii[0] = 0.005
        soil._upload_particles()

    pose = (0, 0, 1, 0, 0, 0, 1)
    cached.step(pose, 1 / 120)
    rebuilt.step(pose, 1 / 120)
    plan = cached.plan
    for dt in (0.012, 0.016, 0.012):
        cached.step(pose, dt)
        rebuilt.plan_dt = None
        rebuilt.step(pose, dt)

    assert cached.plan is plan
    assert cached.positions[0, 2] < 0.3
    np.testing.assert_allclose(cached.positions, rebuilt.positions, atol=1e-7)
    np.testing.assert_allclose(cached.velocities, rebuilt.velocities, atol=1e-7)
