"""Episode bags: what is written comes back, cut-short files, and the training frames of both machines."""

import json

import numpy as np
import pytest
from launch_3dgs import parse_arguments
from scipy.ndimage import gaussian_filter

import bag_log
import raw_log
from bag_log import BagLog, episode_results, read_manifest, read_records
from bag_to_lerobot import read_episodes
from ros2 import bag_io

PROFILE = {"mapping_backend": "robot", "front": {"cell_m": 0.0125}, "surround": {"cell_m": 0.01},
           "height_color_limit_m": 0.12, "sensors": {}}
INTRINSICS = {"width": 4, "height": 3, "fx": 2.0, "fy": 2.0, "cx": 1.5, "cy": 1.0, "coeffs": [0.0] * 5}
START, STEP = 1_000_000_000, 33_333_333
JOINTS = ("revolute_tool", "revolute_tilt", "revolute_lift", "revolute_carriage")  # any order


def expose(log, i, episode, images=None):
    images = images or dict.fromkeys(("cabin", "arm"), np.full((3, 4), i, np.uint8))
    pose = np.eye(4)
    pose[0, 3] = i
    state = {"transforms": [("world", "base", pose)], "joints": {n: i + 0.1 * k for k, n in enumerate(JOINTS)},
             "images": {name: (image, INTRINSICS) for name, image in images.items()}}
    log.publish_exposure({}, state, stamp_ns=START + i * STEP, episode=episode)


def record(directory, *, close=True):
    """Seven images, each followed by its command. Episode 1 starts at image 3, but its first map comes with image 4."""
    log = BagLog(directory, PROFILE, clock_mode="fixed", maps="online", ir="raw", setup={"ir_hz": 30})
    log.task = "dig"
    for i in range(7):
        if i == 3:
            log.event_info["end"] = {"success": True, "container_ml": 120.0}
        if i in (0, 3):
            log.event_info["start"] = {"soil": {"friction": i}}
        expose(log, i, int(i >= 3))
        if i in (0, 2, 4):
            grid = np.array([[12 * i, -32768]], np.int16)
            log.publish_maps({"front_mm": grid, "surround_mm": grid, "surround_age_frames": grid.astype("u2")},
                             START + i * STEP)
        log.segment = i // 2
        if i < 6 or close:
            log.publish_command((0.1 * i, 0.2, -0.3, 0.0))
    log.close() if close else log.writer.close()


def test_records_come_back_in_order_from_one_bag_per_episode(tmp_path):
    record(tmp_path)
    assert [path.name for path in bag_log.bag_paths(tmp_path)] == ["episode_000000", "episode_000001"]
    assert read_manifest(tmp_path)["profile"] == PROFILE
    records = list(read_records(tmp_path, transforms=True))
    pair = ["exposure", "command"]
    assert [kind for kind, *_ in records if kind != "layout"] == [
        "episode", "exposure", "maps", "command", *pair, "exposure", "maps", "command",
        "episode", *pair, "exposure", "maps", "command", *pair, *pair, "close"]
    exposures = [(meta, arrays) for kind, meta, arrays in records if kind == "exposure"]
    for i, (meta, arrays) in enumerate(exposures):
        assert meta["stamp_ns"] == START + i * STEP and arrays["transforms"][0, 0, 3] == i
        assert (arrays["ir_cabin"] == i).all() and (arrays["ir_arm"] == i).all()
    for i, meta in enumerate(meta for kind, meta, _ in records if kind == "command"):
        np.testing.assert_allclose(meta["valves"], (0.1 * i, 0.2, -0.3, 0.0), atol=1e-7)
        assert meta["segment"] == i // 2
    maps = [arrays for kind, _, arrays in records if kind == "maps"]
    np.testing.assert_array_equal([m["front_mm"][0] for m in maps], [[12 * i, -32768] for i in (0, 2, 4)])
    first, second = (meta for kind, meta, _ in records if kind == "episode")
    assert first["event_info"]["start"] == {"soil": {"friction": 0}} and second["task"] == "dig"
    assert second["event_info"]["end"] == episode_results(tmp_path)[0] == {"success": True, "container_ml": 120.0}
    assert records[-1][1]["event_info"]["end"] == {"success": False}  # nobody judged the last episode


def test_playing_a_bag_cannot_command_a_machine(tmp_path):
    record(tmp_path)
    topics = {topic for bag in bag_log.bag_paths(tmp_path) for topic, *_ in bag_io.read_messages(bag)}
    assert "/excavator/applied_command" in topics and "/excavator/command" not in topics


def test_a_recording_cut_short_is_readable_up_to_there(tmp_path, capsys):
    record(tmp_path, close=False)
    assert episode_results(tmp_path) == {0: {"success": True, "container_ml": 120.0}}
    assert [kind for kind, *_ in read_records(tmp_path)][-1] == "exposure"  # no result for the last episode
    file, = (tmp_path / "episode_000001").glob("*.mcap")
    data = file.read_bytes()
    file.write_bytes(data[:len(data) * 2 // 3])
    kinds = [kind for kind, *_ in read_records(tmp_path)]
    assert kinds.count("exposure") >= 3 and "was cut short" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        record(tmp_path)


def test_video_images_stay_in_step_and_at_full_range_and_depth_within_half_a_millimetre(tmp_path):
    rng = np.random.default_rng(0)
    scene = gaussian_filter(rng.normal(size=(168, 700)), 4)  # texture that moves past the camera
    scene = np.clip(127 + 80 * scene / scene.std(), 0, 255).astype(np.uint8)
    sent = {"cabin": [scene[:, 3 * i:3 * i + 224] for i in range(70)],  # past the second key frame
            "arm": [scene[::-1, 5 * i:5 * i + 224] for i in range(70)]}
    z16 = rng.integers(0, 9000, (120, 160), dtype=np.uint16)
    sensor = {"depth_scale_m": 9.99999975e-05, "rotation_deg": 0, "depth_intrinsics": {
        "width": 160, "height": 120, "fx": 90, "fy": 90, "ppx": 80, "ppy": 60, "coeffs": [0] * 5}}
    log = BagLog(tmp_path, {**PROFILE, "sensors": {"cabin": sensor, "arm": sensor}}, clock_mode="fixed")
    for i in range(70):
        expose(log, i, 0, {name: images[i] for name, images in sent.items()})
        if i % 6 == 0:
            log.writer.write("depth", {"stamp_ns": START + i * STEP, "state": {"fk_valid": True}},
                             {"base": np.eye(4), "state/fk_xyz_m": np.array([0.1, 0.2, i / 3]),
                              "pose/arm": np.eye(4), "z16/arm": z16 + i, "z16/cabin": z16})
        log.publish_command((0.0, 0.0, 0.0, 0.0))
    log.close()
    records = list(read_records(tmp_path))
    exposures = [arrays for kind, _, arrays in records if kind == "exposure"]
    for i, arrays in enumerate(exposures):
        for name, images in sent.items():  # a neighbouring image is several levels away
            assert np.abs(arrays[f"ir_{name}"].astype(int) - images[i]).mean() < 2.5
    assert len(exposures) == 70
    assert exposures[0]["ir_cabin"].min() < 4 and exposures[0]["ir_cabin"].max() > 251  # not squeezed into 16-235
    depth = [(meta, arrays) for kind, meta, arrays in records if kind == "depth"]
    for i, (meta, arrays) in zip(range(0, 70, 6), depth, strict=True):
        assert meta == {"stamp_ns": START + i * STEP, "episode": 0, "state": {"fk_valid": True}}
        assert arrays["z16/arm"].dtype == np.uint16
        np.testing.assert_allclose(arrays["z16/arm"].astype(int), z16 + i, atol=5)  # the camera's unit is 0.1 mm
        assert arrays["state/fk_xyz_m"][2] == i / 3  # not rounded: the mapper's input


def test_frames_have_their_own_command_and_episodes_map_in_the_robots_units(tmp_path):
    record(tmp_path, close=False)  # the last image never got its command
    episodes = [([(images["ir_arm"][0, 0], int(images["front_mm"][0, 0]), state, action)
                  for _, images, state, action in frames], info) for frames, info in read_episodes(tmp_path)]
    assert [[frame[0] for frame in frames] for frames, _ in episodes] == [[0, 1, 2], [4, 5]]
    assert [[frame[1] for frame in frames] for frames, _ in episodes] == [[128, 128, 150], [173, 173]]
    assert [info["result"]["success"] for _, info in episodes] == [True, False]
    for frames, _ in episodes:
        for i, _, state, action in frames:
            urdf = i + np.array((0.3, 0.2, 0.1, 0.0))
            np.testing.assert_allclose(state, np.degrees(urdf - (0, 0, -0.02813, 0.00355)), rtol=1e-6)
            np.testing.assert_allclose(action, (0.1 * i, 0.2, -0.3, 0.0), rtol=1e-6)  # as the valves were told


def test_a_live_recording_pairs_by_stamp_and_order_not_by_its_coarse_log_times(tmp_path):
    """ros2 bag record --use-sim-time: log times tick with /clock, and topics overtake each other."""
    bag = bag_io.BagWriter(tmp_path / "live")
    for i in range(5):
        stamp, logged = START + i * STEP, START + (i - i % 2) * STEP

        def joints():
            bag.write("/joint_states", "sensor_msgs/msg/JointState",
                      bag_io.joint_state_message(JOINTS, [i] * 4, stamp), logged)

        def command():
            bag.write("/excavator/applied_command", "std_msgs/msg/Float32MultiArray",
                      bag_io.float_array_message([i / 10] * 4), logged)

        early = [joints, command] if i == 2 else [joints]  # one command overtakes its images
        for send in early:
            send()
        for name in ("cabin", "arm"):
            bag.write(f"/excavator/cameras/{name}/image_raw", "sensor_msgs/msg/Image",
                      bag_io.image_message(np.full((3, 4), i, np.uint8), "mono8", stamp, f"{name}_ir_optical"), logged)
        if i != 2:
            command()
    bag.close()
    records = list(read_records(tmp_path / "live"))
    assert [arrays["joints"][0] for kind, _, arrays in records if kind == "exposure"] == [0, 1, 2, 3, 4]
    np.testing.assert_allclose([meta["valves"][0] for kind, meta, _ in records if kind == "command"],
                               [0, 0.1, 0.2, 0.3, 0.4], atol=1e-7)


def test_a_real_take_gives_what_the_robots_exporter_pairs_with_each_image(tmp_path):
    import zstandard

    from robot_to_bag import convert

    take, frames = tmp_path / "session/episode-7.ready", 12
    take.mkdir(parents=True)
    (take.parent / "session.json").write_text(json.dumps({"task": "dig", "fps": 30, "depth": ["cam1", "cam2"]}))
    (take / "episode.json").write_text(json.dumps({"frames": frames, "reason": "save"}))
    lens = {"width": 32, "height": 24, "fx": 20, "fy": 20, "ppx": 10, "ppy": 9, "coeffs": [0] * 5}
    images = np.arange(frames * 24 * 32).reshape(frames, 24, 32).astype(np.uint16)
    for number, camera in enumerate(("cam1", "cam2")):
        (take.parent / f"{camera}.depth.json").write_text(json.dumps(
            {"rotation_deg": 180 * (camera == "cam1"), "depth_scale_m": 1e-4, "disparity_shift": 3 * (camera == "cam1"),
             "depth_intrinsics": lens, "ir_intrinsics": lens}))
        np.repeat(np.arange(frames, dtype=np.uint8) * 10 + 100 * number, 24 * 32).tofile(take / f"{camera}.y8")
        with open(take / f"{camera}.depth.zst", "wb") as file:
            file.writelines(zstandard.compress(image.tobytes()) for image in images + number)
    np.savez(take / "heightmaps.npz", publish_host_ns=[START, START + 150_000_000],
             depth_host_ns=[START - 5, START + 5], front_mm=np.array([[[0]], [[120]]], np.int16),
             surround_mm=np.array([[[0]], [[60]]], np.int16))
    rng, pairs = np.random.default_rng(0), []
    with open(take / "samples.jsonl", "w") as file:
        for i in range(3 * frames + 2):  # 100 Hz; a new pair every third sample, up to 25 ms old when it is seen
            now = START + 10_000_000 * i
            row = {"sample_ns": now, "status": {
                "host_monotonic_ns": now - 1_000_000, "angles_rad": rng.random(4).tolist(),
                "applied_action": rng.uniform(-1, 1, 6).tolist()}}
            if i % 3 == 2:
                age = int(rng.integers(1_000_000, 25_000_000))
                seen = {"host_monotonic_ns": now - age, "width": 32, "height": 24}
                row |= {"frame_index": len(pairs), **dict.fromkeys(("cam1", "cam2", "cam1_depth", "cam2_depth"), seen)}
                pairs.append(row)
            file.write(json.dumps(row) + "\n")
    convert(take, 0, tmp_path / "bags")
    (seen, info), = ((list(frames), info) for frames, info in read_episodes(tmp_path / "bags"))
    assert info["result"]["success"] and info["task"] == "dig"
    assert [stamp for stamp, *_ in seen] == [row["cam1"]["host_monotonic_ns"] for row in pairs][-len(seen):]
    assert len(seen) >= frames - 1  # the first pair may be older than the first map
    for row, (stamp, views, state, action) in zip(pairs[-len(seen):], seen):
        np.testing.assert_allclose(state, np.degrees(row["status"]["angles_rad"]), rtol=1e-5)
        np.testing.assert_allclose(action, row["status"]["applied_action"][:4], rtol=1e-6)
        assert abs(int(views["ir_arm"].mean()) - 10 * row["frame_index"]) < 3
        assert abs(int(views["ir_cabin"].mean()) - 10 * row["frame_index"] - 100) < 3
        assert views["front_mm"][0, 0] == (240 if stamp >= START + 150_000_000 else 128)
    bag, = bag_log.bag_paths(tmp_path / "bags")
    messages = [(topic, message) for topic, _, _, message in bag_io.read_messages(bag)]
    mm = [bag_io.image_pixels(m) for topic, m in messages if topic == "/excavator/cameras/cabin/depth/image_raw"]
    np.testing.assert_allclose(mm, (images + 1) / 10, atol=0.51)
    info, = (m for topic, m in messages if topic == "/excavator/cameras/arm/depth/camera_info")
    assert (info.k[2], info.k[5]) == (24, 14)  # shifted by 3 columns, then turned by 180 degrees
    rows = [json.loads(m.data) for topic, m in messages if topic == "/excavator/native_sample"]
    assert len(rows) == 3 * frames + 2 and rows[2]["frame_index"] == 0


def test_recordings_from_before_the_bags_still_read(tmp_path):
    values = np.arange(6, dtype=np.uint8).reshape(2, 3)
    text = json.dumps({"kind": "exposure", "stamp_ns": 7, "arrays": [["ir_arm", "|u1", [2, 3]]]}).encode()
    (tmp_path / raw_log.NAME).write_bytes(raw_log.HEADER.pack(raw_log.MAGIC, len(text), 6) + text + values.tobytes())
    (kind, meta, arrays), = read_records(tmp_path)
    assert (kind, meta) == ("exposure", {"stamp_ns": 7})
    np.testing.assert_array_equal(arrays["ir_arm"], values)


def test_bag_collection_needs_the_expert_and_matches_the_ros_camera_settings(tmp_path):
    base = ["--mode", "gamepad", "--headless", "--expert", "3", "--sand-seed", "1"]
    bags = parse_arguments([*base, "--bags", str(tmp_path)])
    ros = parse_arguments([*base, "--ros", "--ros-cameras"])
    for name in ("depth_maps", "ros_cameras", "ros_time", "ir_width", "depth_divisor"):
        assert getattr(bags, name) == getattr(ros, name), name
    with pytest.raises(SystemExit):
        parse_arguments(["--mode", "gamepad", "--headless", "--bags", str(tmp_path)])
