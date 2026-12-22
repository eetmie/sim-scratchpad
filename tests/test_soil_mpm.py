import numpy as np
import pytest
import warp as wp

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="the MPM soil needs CUDA")


def test_resting_pit_weighs_its_sand_and_keeps_its_volume(monkeypatch):
    import soil_mpm
    from scene_sand import create_soil
    from soil_mpm import _sum_bucket_impulse

    monkeypatch.setattr(soil_mpm, "REACH", 9.0)  # the whole pit awake, so that all of it presses on the floor
    soil = create_soil("cuda:0", backend="mpm")
    soil.enable_bucket_impulse(1500.0)
    parked = np.array((0.5, 0.0, 1.0, 0, 0, 0, 1))  # bucket well above the pit
    for _ in range(10):  # reset already settled the fill
        soil.step(parked, 1 / 60)
        soil.draw()
    assert soil.resting
    # Everything the sand pushes on, the way the bucket's share is summed for the load gate.
    impulses, points, colliders = soil.solver.collect_collider_impulses(soil.state)
    total = wp.zeros(2, dtype=wp.vec3, device=soil.device)
    for collider in np.unique(colliders.numpy()):
        wp.launch(_sum_bucket_impulse, len(colliders), inputs=[impulses, points, colliders, int(collider), total],
                  device=soil.device)
    substep = 1 / 60 / max(1, round(1 / 60 / soil_mpm.SUBSTEP))
    from scene_sand import DEPTH, PIT_SIZE

    assert soil.volume() == pytest.approx(PIT_SIZE.prod() * DEPTH, rel=0.04)  # to the rim: ten 7.5 mm layers in 73 mm
    weight = soil.volume() * 1500.0 * 9.81
    assert total.numpy()[0, 2] / substep == pytest.approx(-weight, rel=0.1)  # the sand presses down on its floor
    assert np.isclose(soil.volume(), soil.initial_volume)
    # The drawn bed stays at the level fill: the rim plane, within a particle layer, away from the walls.
    from scipy.ndimage import binary_erosion

    from scene_sand import rim_height

    rim = rim_height(np.dstack((soil.cx, soil.cy)))
    interior = binary_erosion(soil.block & (rim - soil.base > DEPTH / 2), iterations=5)
    assert interior.sum() > 1000
    sag = (rim - soil.height)[interior]
    assert np.abs(np.median(sag)) < soil.spacing and np.percentile(np.abs(sag), 95) < 2 * soil.voxel


def test_dig_moves_only_nearby_sand_on_the_small_grid(monkeypatch):
    import soil_mpm
    from scene_sand import PIT_CENTER, create_soil

    soil = create_soil("cuda:0", backend="mpm")
    before = soil.state.particle_q.numpy()
    level = soil.height.copy()

    def dig(depth, steps):
        x, y = PIT_CENTER
        top = float(np.median(before[:, 2].max()))
        for k in range(steps):
            down = min(1.0, 2 * k / steps) * depth
            soil.step(np.array((x, y - 0.06 * k / steps, top + 0.086 - down, 0, 0, 0, 1)), 1 / 60)
            soil.draw()

    dig(0.05, 40)
    after = soil.state.particle_q.numpy()
    moved = np.linalg.norm(after - before, axis=1)
    distance = np.linalg.norm(before[:, :2] - PIT_CENTER, axis=1)
    assert np.isfinite(after).all() and moved[distance < 0.04].max() > 0.01
    assert (moved[distance > 0.28] == 0).all()  # frozen sand does not creep
    far = np.linalg.norm(np.dstack((soil.cx, soil.cy)) - PIT_CENTER, axis=-1) > 0.3
    assert np.abs(soil.height - level)[far].max() < 1e-4
    assert soil.cells == min(soil_mpm.MAX_CELLS)
    # A substep without room on its grid holds the sand still instead of overrunning Newton's buffers.
    held = soil.state.particle_q.numpy()
    monkeypatch.setattr(soil_mpm, "FULL", 0.05)
    soil._graphs.clear()
    soil.step(soil.previous_pose + (0, -0.005, 0, 0, 0, 0, 0), 1 / 60)
    outside = soil.was_inside.numpy() == 0
    assert np.median(np.linalg.norm(soil.state.particle_q.numpy() - held, axis=1)[outside]) == 0
    with pytest.raises(RuntimeError, match="MAX_CELLS"):
        soil.draw()


def test_carried_grains_stay_a_radius_inside_the_steel():
    from matplotlib.path import Path

    from mpm_skin import inside_steel
    from soil import HALF_WIDTH, PROFILE

    @wp.kernel
    def clamp(x: wp.array[wp.vec3], profile: wp.array[wp.vec2], out: wp.array[wp.vec3]):
        i = wp.tid()
        out[i] = inside_steel(x[i], wp.transform_identity(), profile, float(HALF_WIDTH), 0.0023)

    along, inward = PROFILE[1] - PROFILE[0], PROFILE.mean(0) - PROFILE[0]
    wound = PROFILE if along[0] * inward[1] > along[1] * inward[0] else PROFILE[::-1]
    outline = Path(PROFILE)
    rng = np.random.default_rng(0)
    points = np.c_[rng.uniform(-HALF_WIDTH, HALF_WIDTH, 4000), rng.uniform(PROFILE.min(0), PROFILE.max(0), (4000, 2))]
    points = points[outline.contains_points(points[:, 1:])]
    out = wp.zeros(len(points), dtype=wp.vec3)
    wp.launch(clamp, len(points), inputs=[wp.array(points, dtype=wp.vec3), wp.array(wound, dtype=wp.vec2), out])
    drawn = out.numpy()
    start, edge = PROFILE[:-1], np.diff(PROFILE, axis=0)
    t = np.clip(((drawn[:, None, 1:] - start) * edge).sum(-1) / (edge**2).sum(-1), 0, 1)
    gap = np.linalg.norm(drawn[:, None, 1:] - (start + t[..., None] * edge), axis=-1).min(axis=1)
    assert gap.min() > 0.0022 and np.abs(drawn[:, 0]).max() < HALF_WIDTH - 0.0022
    assert np.median(np.linalg.norm(drawn - points, axis=1)) < 1e-6  # and the middle of the load is left alone


def test_bed_bridges_loose_sand_but_not_the_air_under_a_bucket():
    if not wp.is_cuda_available():
        pytest.skip("the MPM skin needs CUDA")
    from mpm_skin import LAYER, find_surface

    low, high, layers = 6, 14, 24
    density = np.zeros((1, 3, layers), dtype=np.float32)
    density[0, :, :low] = 1.0
    density[0, :, high:high + 4] = 1.0
    density[0, 0, low:high] = 0.15  # sand that fell in and lies loose; the other columns have air there
    ridge = np.array([[0, 0, 1]], dtype=np.int32)  # the last column is a container's rim
    surface = wp.empty((1, 3), dtype=float, device="cuda")
    wp.launch(find_surface, (1, 3), inputs=[wp.array(density, device="cuda"),
              wp.zeros((1, 3), dtype=float, device="cuda"), wp.array(ridge, device="cuda"), 0.0, surface],
              device="cuda")
    loose, air, rim = surface.numpy()[0] / LAYER
    assert loose == pytest.approx(high + 4, abs=1)
    assert air == pytest.approx(low, abs=1)
    assert rim == 0


def test_bed_keeps_its_height_beside_a_bucket_dug_into_it():
    if not wp.is_cuda_available():
        pytest.skip("the MPM skin needs CUDA")
    from mpm_skin import bucket_columns, correct_surface

    def array(value, dtype=float):
        return wp.array(np.broadcast_to(value, (9, 15)).copy(), dtype=dtype, device="cuda")

    x = np.arange(15)
    taken, inside = (x > 3) & (x < 11), (x > 4) & (x < 10)  # the outermost columns stand on the side plates
    raw = array(np.where(taken, -0.07, 0.02))  # the bed without the load, which is drawn on its own
    load = array(np.where(inside | (x == 4), -0.06, 1e3))  # a carried grain may lie over a plate
    bucket, out, plate = array(1e3), array(0.0), array(0, int)
    zero, floor, pose = array(0.0), array(-0.08), wp.transform(7.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    wp.launch(bucket_columns, (9, 15), inputs=[raw, load, pose, 2.6, 0.0, 1.0, bucket, plate], device="cuda")
    wp.launch(correct_surface, (9, 15), inputs=[raw, plate, bucket, floor, floor, raw, zero, 0.0, 0.003, out],
              device="cuda")
    drawn = out.numpy()[4]
    assert np.allclose(drawn[~inside], 0.02, atol=1e-4)
    assert drawn[inside].max() < 0.0  # and it does not come up through the load


def test_only_moving_loose_sand_is_drawn_as_grains():
    if not wp.is_cuda_available():
        pytest.skip("the MPM skin needs CUDA")
    from scene_sand import PIT_CENTER, create_soil
    from soil_mpm import PARKED

    soil = create_soil("cuda:0", backend="mpm-explicit")
    held = soil.was_inside
    q = soil.state.particle_q.numpy()
    q[0] = (*PIT_CENTER, 0.3)
    for fall, seen in ((0.0, False), (0.02, True), (0.0, False)):  # as when caught on a container's rim
        q[0, 2] -= fall
        for _ in range(1 if fall else 2):
            soil.skin.draw(wp.array(q, dtype=wp.vec3, device="cuda"), held, PARKED)
        assert (soil.drawn_grains[0][:, 2] > 0.2).any() == seen


def test_sand_enters_the_bucket_only_over_its_mouth():
    from matplotlib.path import Path

    from scene_sand import PIT_CENTER, create_soil
    from soil import HALF_WIDTH, PROFILE

    soil = create_soil("cuda:0", backend="mpm")
    outline = Path(PROFILE)
    top = float(soil.state.particle_q.numpy()[:, 2].max())
    # Pressed 4 cm into the bed floor first: the sand below must stay outside, not come up through the plate.
    for k in range(40):
        height = top + 0.086 - 0.04 * k / 39
        soil.step(np.array((*PIT_CENTER, height, 0, 0, 0, 1)), 1 / 60)
        soil.draw()
    local = soil.state.particle_q.numpy() - soil.previous_pose[:3]
    inside = (np.abs(local[:, 0]) < HALF_WIDTH) & outline.contains_points(local[:, 1:])
    # [m^3] a little rolls in over the lip; 80 ml used to come through the plate
    assert inside.sum() * soil.particle_volume < 20e-6


def test_scooped_load_keeps_its_volume_and_gets_a_surface():
    from scipy.spatial.transform import Rotation

    from scene_sand import PIT_CENTER, create_soil
    from soil import HALF_WIDTH, PROFILE

    soil = create_soil("cuda:0", backend="mpm")
    top = float(soil.state.particle_q.numpy()[:, 2].max())
    x, y = PIT_CENTER

    def move(start, end, steps):  # (y, depth of the bucket's floor, curl)
        for k in range(steps):
            at, depth, curl = np.add(start, np.subtract(end, start) * (k + 1) / steps)
            turn = Rotation.from_euler("x", curl)
            low = turn.apply(np.c_[np.zeros(len(PROFILE)), PROFILE])[:, 2].min()
            soil.step(np.array((x, at, top - depth - low, *turn.as_quat())), 1 / 60)
            soil.draw()

    def load():
        return int(soil.was_inside.numpy().sum()) * soil.particle_volume * 1e6

    move((y - 0.18, -0.02, -0.3), (y - 0.16, 0.06, -0.3), 30)
    move((y - 0.16, 0.06, -0.3), (y + 0.04, 0.06, 0.4), 60)
    move((y + 0.04, 0.06, 0.4), (y + 0.04, -0.15, 0.9), 40)
    lifted = load()
    move((y + 0.04, -0.15, 0.9), (y + 0.04, -0.15, 0.9), 60)
    assert 150 < load() < 850  # [ml] the bucket holds 500 struck, and heaps; packing used to reach 1100
    assert load() > 0.7 * lifted
    points, normals, faces, uv = soil.load_surface
    assert len(points) == len(normals) == len(uv) and faces.max() < len(points)
    turn = Rotation.from_quat(soil.previous_pose[3:])
    local = turn.inv().apply(points - soil.previous_pose[:3])
    assert np.abs(local[:, 0]).max() < HALF_WIDTH and local[:, 2].min() > PROFILE[:, 1].min()
