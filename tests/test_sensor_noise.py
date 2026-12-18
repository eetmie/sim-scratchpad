"""Sensor noise added at conversion: its size and shape, and the joint error's way into the poses."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sensor_noise import EpisodeNoise, load_config, turn_joints

MANIFEST = {"profile": {"sensors": {"cabin": {"depth_scale_m": 1e-4}, "arm": {"depth_scale_m": 1e-4}}},
            "setup": {"depth_divisor": 1}}


def noise(tmp_path, episode=0, raw="s/raw/env_0", **settings):
    path = tmp_path / "noise.json"
    path.write_text(json.dumps({"clean_fraction": 0, **settings}))
    return EpisodeNoise(load_config(path), 0, tmp_path / raw, episode, MANIFEST)


def machine(q):
    """Poses of a small arm with the robot's joint axes."""
    turn = [Rotation.from_rotvec((0, 0, q[0])), *(Rotation.from_rotvec((0, angle, 0)) for angle in q[1:])]
    links, pivots = [turn[0]], [np.array((0, 0, 0.1))]
    for i, reach in ((1, (0.02, 0, 0.08)), (2, (0.47, 0, 0)), (3, (0.24, 0, 0.01))):
        pivots.append(pivots[-1] + links[-1].apply(reach))
        links.append(links[-1] * turn[i])
    poses = {}
    for name, link in (("cabin", 0), ("arm", 2)):
        poses[name] = np.eye(4)
        poses[name][:3, :3] = (links[link] * Rotation.from_rotvec((1.0, 0.2, 0))).as_matrix()
        poses[name][:3, 3] = pivots[link] + links[link].apply((0.05, 0.01, 0.1))
    return {"fk_link_quat_wxyz": np.array([link.as_quat(scalar_first=True) for link in links]),
            "fk_joint_xyz_m": np.array(pivots), "fk_xyz_m": pivots[3] + links[3].apply((0, 0, -0.13)),
            "slew_yaw_rad": q[0]}, poses


def test_a_joint_error_gives_the_poses_of_the_wrong_angles():
    q, error = np.array((0.4, -0.7, 1.5, -0.8)), np.array((0.03, -0.02, 0.05, 0.1))
    state, poses = machine(q)
    for array in (*poses.values(), *(value for value in state.values() if isinstance(value, np.ndarray))):
        array.flags.writeable = False  # as read_records returns them
    state, poses = turn_joints(error, state, poses)
    expected, cameras = machine(q + error)
    for name in ("fk_joint_xyz_m", "fk_xyz_m", "slew_yaw_rad"):
        np.testing.assert_allclose(state[name], expected[name], atol=1e-12)
    angle = Rotation.from_quat(state["fk_link_quat_wxyz"], scalar_first=True).inv() * Rotation.from_quat(
        expected["fk_link_quat_wxyz"], scalar_first=True)
    np.testing.assert_allclose(angle.magnitude(), 0, atol=1e-7)
    for name in cameras:
        np.testing.assert_allclose(poses[name], cameras[name], atol=1e-12)


def test_joint_error_is_an_offset_with_small_slow_noise_and_slew_drift(tmp_path):
    errors = noise(tmp_path, slew_drift_deg_s=0.1)
    series = np.rad2deg([errors.joint_error(i * 33_333_333) for i in range(30_000)])
    assert np.rad2deg(errors.drift) == pytest.approx((series[-1, 0] - series[0, 0]) / 1000, abs=1e-4)
    rest = series[:, 1:] - errors.draw["joint_offset_deg"][1:]
    np.testing.assert_allclose(rest.std(0), 0.004, rtol=0.15)
    assert np.corrcoef(rest[1:, 0], rest[:-1, 0])[0, 1] == pytest.approx(np.exp(-1 / 30 / 0.25), abs=0.03)


def test_depth_noise_matches_the_real_cameras_size_and_pixel_correlation(tmp_path):
    errors = noise(tmp_path, image_scale=[1, 1], depth_dropout=[0, 0])
    clean = np.full((480, 640), 6500, np.uint16)
    clean[:5] = 0
    frames = np.array([errors.depth_image("cabin", clean) for _ in range(12)], dtype=float)
    assert not frames[:, :5].any()
    error = frames[:, 5:] - 6500
    assert error.std() / 10 == pytest.approx(1.0, abs=0.06)  # mm at 0.65 m
    # The blur is an approximation: it gives 0.04 at 16 px.
    for lag, measured in ((1, 0.90), (4, 0.72), (8, 0.45), (16, 0.11)):
        assert (error[..., lag:] * error[..., :-lag]).mean() / error.var() == pytest.approx(measured, abs=0.1)


def test_dropout_takes_its_share_of_the_depth_and_prefers_edges(tmp_path):
    errors = noise(tmp_path, depth_dropout=[0.05, 0.05])
    depth = np.full((240, 320), 4000, np.uint16)
    depth[:, 160:] = 7000
    lost = errors.depth_image("arm", depth) == 0
    assert lost.mean() == pytest.approx(0.05, abs=0.005)
    assert lost[:, 159:161].mean() > 5 * lost.mean()


def test_infrared_noise_grows_with_brightness(tmp_path):
    errors = noise(tmp_path, image_scale=[1, 1])
    for grey in (50, 200):
        image = errors.infrared_image(np.full((480, 640), grey, np.uint8)).astype(float)
        assert image.var() == pytest.approx(0.05 + 0.0047 * grey + 1 / 12, rel=0.1)  # plus rounding
        assert image.mean() == pytest.approx(grey, abs=0.02)


def test_draws_repeat_for_an_episode_and_differ_between_them(tmp_path):
    first = noise(tmp_path).draw
    assert noise(tmp_path).draw == first
    assert noise(tmp_path / ".", raw="s/raw/env_1").draw != first != noise(tmp_path, episode=1).draw
    clean = noise(tmp_path, clean_fraction=1)
    image = np.full((4, 4), 100, np.uint8)
    assert clean.draw == {"clean": True} and clean.infrared_image(image) is image and not clean.joint_error(5).any()


def test_settings_with_a_typing_error_are_refused(tmp_path):
    with pytest.raises(ValueError, match="depth_droput"):
        noise(tmp_path, depth_droput=[0, 0])
    with pytest.raises(ValueError, match="boom"):
        noise(tmp_path, joint_offset_deg={"boom": 1})
