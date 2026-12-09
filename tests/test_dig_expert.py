import math
from types import SimpleNamespace

import numpy as np

from dig_expert import SCOOP_LENGTH, dig_sites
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
