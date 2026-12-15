import numpy as np
import pytest
import warp as wp

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="the MPM soil needs CUDA")


def test_resting_pit_weighs_its_sand_and_keeps_its_volume():
    from scene_sand import create_soil
    from soil_mpm import _sum_bucket_impulse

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
    substep = 1 / 60 / max(1, round(1 / 60 / 0.0075))
    from scene_sand import DEPTH, PIT_SIZE

    assert soil.volume() == pytest.approx(PIT_SIZE.prod() * DEPTH, rel=0.04)  # to the rim: ten 7.5 mm layers in 73 mm
    weight = soil.volume() * 1500.0 * 9.81
    assert total.numpy()[0, 2] / substep == pytest.approx(-weight, rel=0.1)  # the sand presses down on its floor
    assert np.isclose(soil.volume(), soil.initial_volume)
    # The drawn bed stays at the level fill: the rim plane, within a particle layer, away from the walls.
    from scipy.ndimage import binary_erosion

    from scene_sand import rim_height

    interior = binary_erosion(soil._pit_mask, iterations=5)
    sag = rim_height(np.dstack((soil.cx, soil.cy)))[interior] - soil.height[interior]
    assert np.abs(np.median(sag)) < soil.spacing and np.percentile(np.abs(sag), 95) < 2 * soil.voxel
