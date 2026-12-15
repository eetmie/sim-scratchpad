"""ROS-free recording: round trip, interrupted files, and the bag built from it."""

import json

import numpy as np
import pytest
from launch_3dgs import parse_arguments
from scipy.ndimage import gaussian_filter

from raw_log import HEADER, MAGIC, RawLog, RecordWriter, read_records

PROFILE = {
    "mapping_backend": "robot",
    "robot_revision": "abc",
    "front": {"cell_m": 0.0125},
    "surround": {"cell_m": 0.01},
    "height_color_limit_m": 0.12,
    "sensors": {},
}
INTRINSICS = {"width": 4, "height": 3, "fx": 2.0, "fy": 2.0, "cx": 1.5, "cy": 1.0, "coeffs": [0.0] * 5}


def pixels(frame):
    return np.full((3, 4), frame, np.uint8)


def record(directory, *, close=True):
    """Four exposures over two episodes; the first of each also carries maps."""
    log = RawLog(directory, PROFILE, clock_mode="fixed", maps="online")
    log.task = "dig"
    for i in range(4):
        log.publish_command((0.1 * i, 0.2, -0.3, 0.0))
        if i == 2:
            log.event_info["end"] = {"success": True, "container_ml": 120.0}
        if i % 2 == 0:
            log.event_info["start"] = {"soil": {"friction": i}}
        pose = np.eye(4)
        pose[0, 3] = i
        arrays = {"capture_host_unix_ns": np.array(10 + i), "capture_host_monotonic_ns": np.array(20 + i)}
        state = {"transforms": [("world", "base", pose)], "joints": {"lift": 0.5 * i},
                 "images": {"cabin": (pixels(i), INTRINSICS)}}
        log.publish_exposure(arrays, state, stamp_ns=1_000_000_000 + i * 33_333_333, episode=i // 2, source_ns=None)
        if i % 2 == 0:
            grid = np.array([[i, -32768]], np.int16)
            log.publish_maps({"front_mm": grid, "surround_mm": grid, "surround_age_frames": grid.astype("u2")},
                             1_000_000_000 + i * 33_333_333)
    log.close() if close else log.writer.close()


def test_records_keep_recording_order_and_repeat_the_layout_only_when_it_changes(tmp_path):
    record(tmp_path)
    records = list(read_records(tmp_path / "frames.raw"))
    assert [kind for kind, *_ in records] == [
        "command", "episode", "layout", "exposure", "maps", "command", "exposure",
        "command", "episode", "exposure", "maps", "command", "exposure", "close"]
    exposures = [(meta, arrays) for kind, meta, arrays in records if kind == "exposure"]
    for i, (meta, arrays) in enumerate(exposures):
        np.testing.assert_array_equal(arrays["ir_cabin"], pixels(i))
        assert arrays["transforms"][0, 0, 3] == i and meta["host_unix_ns"] == 10 + i
    episodes = [meta["event_info"] for kind, meta, _ in records if kind == "episode"]
    assert episodes[1] == {"start": {"soil": {"friction": 2}}, "end": {"success": True, "container_ml": 120.0}}
    assert records[-1][1]["event_info"]["end"] == {"success": False}  # nobody judged the last episode


def test_an_interrupted_recording_is_readable_up_to_its_last_complete_record(tmp_path, capsys):
    record(tmp_path)
    path = tmp_path / "frames.raw"
    complete, data = len(list(read_records(path))), path.read_bytes()
    for cut in (1, 40):
        path.write_bytes(data[:-cut])
        assert len(list(read_records(path))) == complete - 1
        assert "incomplete record" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        record(tmp_path)


def test_raw_collection_needs_the_expert_and_matches_the_ros_camera_settings(tmp_path):
    base = ["--mode", "gamepad", "--headless", "--expert", "3", "--sand-seed", "1"]
    raw = parse_arguments([*base, "--raw-log", str(tmp_path)])
    ros = parse_arguments([*base, "--ros", "--ros-cameras"])
    for name in ("depth_maps", "ros_cameras", "ros_time", "ir_width", "depth_divisor"):
        assert getattr(raw, name) == getattr(ros, name), name
    with pytest.raises(SystemExit):
        parse_arguments(["--mode", "gamepad", "--headless", "--raw-log", str(tmp_path)])


@pytest.mark.parametrize("close", [True, False])
def test_bag_holds_every_frame_at_simulation_time(tmp_path, close):
    """Run in the converter's environment: ros2/ros_env.sh and uv run --with rosbags."""
    pytest.importorskip("rclpy")
    pytest.importorskip("rosbags")
    from raw_to_bag import convert
    from rclpy.serialization import deserialize_message
    from rosbags.rosbag2 import Reader
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    types = {"/excavator/cameras/cabin/image_raw": Image, "/excavator/episode": String}

    record(tmp_path / "raw", close=close)
    counts, _ = convert(tmp_path / "raw", tmp_path / "bag")
    assert counts["/excavator/cameras/cabin/image_raw"] == counts["/excavator/command"] == 4
    with Reader(tmp_path / "bag") as reader:
        messages = [(c.topic, stamp, deserialize_message(bytes(data), types[c.topic]))
                    for c, stamp, data in reader.messages() if c.topic in types]
    images = [(stamp, m) for topic, stamp, m in messages if topic == "/excavator/cameras/cabin/image_raw"]
    for i, (stamp, image) in enumerate(images):
        np.testing.assert_array_equal(np.reshape(image.data, (3, 4)), pixels(i))
        assert stamp == image.header.stamp.sec * 10**9 + image.header.stamp.nanosec == 1_000_000_000 + i * 33_333_333
    events = [json.loads(m.data) for topic, _, m in messages if topic == "/excavator/episode"]
    assert [(e["event"], e["episode"]) for e in events] == [("start", 0), ("end", 0), ("start", 1), ("end", 1)]
    assert events[1]["success"] and events[1]["container_ml"] == 120.0 and not events[3]["success"]


def test_av1_images_come_back_in_step_with_their_poses_and_at_full_range(tmp_path, capsys):
    rng = np.random.default_rng(0)
    scene = gaussian_filter(rng.normal(size=(168, 500)), 4)  # texture that moves past the camera
    scene = np.clip(127 + 80 * scene / scene.std(), 0, 255).astype(np.uint8)
    sent = {"cabin": [scene[:, 3 * i:3 * i + 224] for i in range(40)],
            "arm": [scene[::-1, 5 * i:5 * i + 224] for i in range(40)]}
    depth = rng.integers(0, 3000, (120, 160), dtype=np.uint16)
    writer = RecordWriter(tmp_path / "frames.raw", video=True)
    for i in range(40):
        writer.write("exposure", {"stamp_ns": i},
                     {"joints": np.array([i * 0.5]), **{f"ir_{name}": images[i] for name, images in sent.items()}})
        if i % 6 == 0:
            writer.write("depth", {"stamp_ns": i}, {"z16/arm": depth + i})
    writer.close()
    records = list(read_records(tmp_path / "frames.raw"))
    exposures = [(meta, arrays) for kind, meta, arrays in records if kind == "exposure"]
    assert len(exposures) == 40
    for i, (meta, arrays) in enumerate(exposures):
        assert meta["stamp_ns"] == i and arrays["joints"][0] == i * 0.5
        for name, images in sent.items():  # a neighbouring frame is several levels away
            assert np.abs(arrays[f"ir_{name}"].astype(int) - images[i]).mean() < 2.5
    first = exposures[0][1]["ir_cabin"]
    assert first.min() < 4 and first.max() > 251  # not squeezed into video range
    for kind, meta, arrays in records:
        if kind == "depth":
            np.testing.assert_array_equal(arrays["z16/arm"], depth + meta["stamp_ns"])  # depth stays lossless
    # A killed run: the video lacks the images its encoder still held.
    video = tmp_path / "ir_arm.mkv"
    video.write_bytes(video.read_bytes()[:video.stat().st_size // 2])
    assert 0 < len(list(read_records(tmp_path / "frames.raw"))) < len(records)
    assert "ends before its poses" in capsys.readouterr().out


def test_recordings_from_before_video_and_zstd_still_read(tmp_path):
    values = np.arange(6, dtype=np.uint8).reshape(2, 3)
    text = json.dumps({"kind": "exposure", "stamp_ns": 7, "arrays": [["ir_arm", "|u1", [2, 3]]]}).encode()
    (tmp_path / "frames.raw").write_bytes(HEADER.pack(MAGIC, len(text), 6) + text + values.tobytes())
    (kind, meta, arrays), = read_records(tmp_path / "frames.raw")
    assert (kind, meta) == ("exposure", {"stamp_ns": 7})
    np.testing.assert_array_equal(arrays["ir_arm"], values)


def test_a_bag_carries_the_recorded_video_without_encoding_it_again(tmp_path):
    pytest.importorskip("rclpy")
    pytest.importorskip("rosbags")
    from raw_to_bag import VIDEO_DEFINITION, VIDEO_TYPE, bag_images, convert
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore

    rng = np.random.default_rng(1)
    scene = gaussian_filter(rng.normal(size=(168, 900)), 4)
    scene = np.clip(127 + 80 * scene / scene.std(), 0, 255).astype(np.uint8)
    log = RawLog(tmp_path / "raw", PROFILE, clock_mode="fixed", maps="online", ir="av1")
    for i in range(200):  # past the second key frame
        arrays = {"capture_host_unix_ns": np.array(i), "capture_host_monotonic_ns": np.array(i)}
        state = {"transforms": [("world", "base", np.eye(4))], "joints": {"lift": 0.1 * i},
                 "images": {"cabin": (scene[:, 3 * i:3 * i + 224], INTRINSICS)}}
        log.publish_exposure(arrays, state, stamp_ns=1_000_000_000 + i * 33_333_333, episode=0, source_ns=None)
    log.close()
    stored = [arrays["ir_cabin"] for kind, _, arrays in read_records(tmp_path / "raw/frames.raw") if kind == "exposure"]
    for plain in (False, True):
        bag = tmp_path / f"bag{plain}"
        counts, _ = convert(tmp_path / "raw", bag, plain_images=plain)
        assert counts[f"/excavator/cameras/cabin/{'image_raw' if plain else 'video'}"] == 200
        with Reader(bag) as reader:
            assert len([c for c in reader.connections if c.topic.startswith("/excavator/cameras/cabin/")]) == 2
    types = get_typestore(Stores.ROS2_JAZZY)
    types.register(get_types_from_msg(VIDEO_DEFINITION, VIDEO_TYPE))
    with Reader(tmp_path / "bagFalse") as reader:  # this reader refuses messages with bytes left over
        messages = [(c.topic, types.deserialize_cdr(data, c.msgtype)) for c, _, data in reader.messages()]
    joints = [message.position[0] for topic, message in messages if topic == "/joint_states"]
    np.testing.assert_allclose(joints, 0.1 * np.arange(200))
    images = list(bag_images(tmp_path / "bagFalse", "/excavator/cameras/cabin/video"))
    assert [stamp for stamp, _ in images] == [1_000_000_000 + i * 33_333_333 for i in range(200)]
    for (_, image), expected in zip(images, stored, strict=True):
        np.testing.assert_array_equal(image, expected)


def test_lerobot_frames_pair_each_image_with_the_next_command_and_their_own_episodes_map(tmp_path):
    from raw_to_lerobot import read_episodes

    names = ("revolute_tool", "revolute_tilt", "revolute_lift", "revolute_carriage")  # any order
    log = RawLog(tmp_path, PROFILE, clock_mode="fixed", maps="online")
    for i in range(7):  # episode 1 starts at image 3, but its first map comes with image 4
        log.publish_command((0.1 * i, 0.1 * i, 0.0, 0.0))
        if i == 3:
            log.event_info["end"] = {"success": True}
        arrays = {"capture_host_unix_ns": np.array(i), "capture_host_monotonic_ns": np.array(i)}
        state = {"transforms": [("world", "base", np.eye(4))], "joints": {n: i + 0.1 * k for k, n in enumerate(names)},
                 "images": {name: (pixels(i), INTRINSICS) for name in ("cabin", "arm")}}
        log.publish_exposure(arrays, state, stamp_ns=1_000_000_000 + i * 33_333_333, episode=i // 3 if i < 6 else 1,
                             source_ns=None)
        if i in (0, 2, 4):
            grid = np.array([[12 * i]], np.int16)
            log.publish_maps({"front_mm": grid, "surround_mm": grid, "surround_age_frames": grid.astype("u2")},
                             1_000_000_000 + i * 33_333_333)
    log.writer.close()  # cut short: the last image never got its command
    episodes = [([(images["ir_arm"][0, 0], int(images["front_mm"][0, 0]), state, action)
                  for _, images, state, action in frames], info) for frames, info in read_episodes(tmp_path)]
    assert [[frame[0] for frame in frames] for frames, _ in episodes] == [[0, 1, 2], [4, 5]]
    assert [[frame[1] for frame in frames] for frames, _ in episodes] == [[128, 128, 150], [173, 173]]
    assert [info["result"]["success"] for _, info in episodes] == [True, False]
    for frames, _ in episodes:
        for i, _, state, action in frames:
            np.testing.assert_allclose(state, i + np.array((0.3, 0.2, 0.1, 0.0)), rtol=1e-6)
            np.testing.assert_allclose(action, 0.1 * (i + 1) * np.array((1, -1, 0, 0)), rtol=1e-6)


def test_a_recording_killed_before_its_video_reached_the_disk_reads_as_empty(tmp_path, capsys):
    log = RawLog(tmp_path, PROFILE, clock_mode="fixed", maps="online", ir="av1")
    state = {"transforms": [], "joints": {}, "images": {"cabin": (np.zeros((120, 160), np.uint8), INTRINSICS)}}
    arrays = {"capture_host_unix_ns": np.array(1), "capture_host_monotonic_ns": np.array(1)}
    log.publish_exposure(arrays, state, stamp_ns=1_000_000_000, episode=0, source_ns=None)
    log.close()
    (tmp_path / "ir_cabin.mkv").write_bytes(b"")
    for decode in (True, False):
        assert [kind for kind, *_ in read_records(tmp_path / "frames.raw", decode=decode)] == ["episode", "layout"]
        assert "ends before its poses" in capsys.readouterr().out
