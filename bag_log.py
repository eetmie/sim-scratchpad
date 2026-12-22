"""Record scripted collection straight to ROS 2 bags, one per episode, and read such bags back.

``BagLog`` stands in for ``ros2.viewer_bridge.ViewerRosBridge`` in ``launch_3dgs.py --bags DIR``: no nodes and no
network. With ``maps="offline"`` it stores the mapper's inputs (depth in mm and poses) in place of its results, so
FastDEM runs at conversion. DIR/episode_000000 and so on are ordinary bags; ros2/LATEST.md lists their topics.

``read_records`` gives any such recording back as records: a bag or a directory of them from here, from
robot_to_bag.py or from ``ros2 bag record`` on either machine. No ROS, Kit or USD imports.
"""

import collections
import copy
import json
import threading
from pathlib import Path

import numpy as np

import raw_log
from ros2 import bag_io
from ros2.map_contract import (
    FRONT_FRAME,
    SURROUND_FRAME,
    depth_millimetres,
    height_metres,
    height_millimetres,
    turned_intrinsics,
)
from ros2.sensors import (
    APPLIED_COMMAND_TOPIC,
    COMMAND_SIGN,
    DRIVER_TOPIC,
    EPISODE_TOPIC,
    MAP_INPUT_TOPIC,
    RECORDING_TOPIC,
    camera_frame,
    camera_topic,
    ir_frame,
)

FORMAT = 1
CAMERAS = ("cabin", "arm")
FRONT_TOPIC, SURROUND_TOPIC, AGE_TOPIC = "/excavator/heightmap", "/fastdem/mapping/height", "/fastdem/mapping/age"
MAX_SKEW_NS = 40_000_000  # between the two cameras' images of one frame, as the robot's recorder allows
EVENT_KEYS = ("event", "episode", "time_s", "task", "clock_mode")  # of every episode event; the rest is its own


class EpisodeBags:
    """Records in, one bag per episode out. The file of the episode being recorded is always readable."""

    def __init__(self, directory, manifest, *, ir="av1"):
        self.directory, self.manifest, self.ir = Path(directory), manifest, ir
        if self.directory.is_dir() and any(self.directory.glob("episode_*")):
            raise FileExistsError(f"{self.directory} holds a recording already")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.bag = self.start = self.layout = self.now = self.driver = None
        self.encoders, self.told = {}, {}
        self.lock = threading.Lock()

    def write(self, kind, meta, arrays=()):
        arrays = {name: np.asarray(value) for name, value in dict(arrays).items()}
        with self.lock:
            getattr(self, "_" + kind)(meta, arrays)

    def _event(self, event, info):
        self.bag.write_json(EPISODE_TOPIC, {"event": event, "episode": self.start["episode"], "time_s": self.now * 1e-9,
                                            "task": self.start["task"], **info}, self.now, latched=True)

    def _finish(self, end=None):
        """Close the episode's bag; without ``end`` it stays without an end event, as one cut short."""
        if self.bag is None:
            return
        for encoder in self.encoders.values():
            encoder.close()
        if end is not None:
            self._event("end", end)
        self.bag.close()
        self.bag = None

    def _episode(self, meta, _):
        self._finish(meta["event_info"]["end"])
        self.start, self.encoders, self.told, self.driver = meta, {}, {}, None

    def _close(self, meta, _):
        self._finish(meta["event_info"]["end"])

    def _layout(self, meta, _):
        self.layout = meta

    def _camera_info(self, topic, intrinsics, frame):
        if self.told.get(topic) != intrinsics:
            self.bag.write(topic, "sensor_msgs/msg/CameraInfo",
                           bag_io.camera_info_message(intrinsics, self.now, frame), self.now, latched=True)
            self.told[topic] = intrinsics

    def _exposure(self, meta, arrays):
        self.now = now = meta["stamp_ns"]
        if self.bag is None:
            self.bag = bag_io.BagWriter(self.directory / f"episode_{self.start['episode']:06d}")
            self.bag.write_json(RECORDING_TOPIC, self.manifest, now, latched=True)
            self._event("start", self.start["event_info"]["start"])
        layout = self.layout
        transforms = [(*pair, pose) for pair, pose in zip(layout["transforms"], arrays["transforms"], strict=True)]
        self.bag.write("/tf", "tf2_msgs/msg/TFMessage", bag_io.transforms_message(transforms, now), now)
        self.bag.write("/joint_states", "sensor_msgs/msg/JointState",
                       bag_io.joint_state_message(layout["joints"], arrays["joints"], now), now)
        for name, intrinsics in layout["intrinsics"].items():
            pixels, frame = arrays[f"ir_{name}"], ir_frame(name)
            self._camera_info(camera_topic(name, "camera_info"), intrinsics, frame)
            if self.ir == "raw":
                self.bag.write(camera_topic(name, "image_raw"), "sensor_msgs/msg/Image",
                               bag_io.image_message(pixels, "mono8", now, frame), now)
                continue
            if name not in self.encoders:
                self.encoders[name] = bag_io.VideoEncoder(*pixels.shape)
            self.bag.write(camera_topic(name, "video"), bag_io.VIDEO,
                           bag_io.video_message(self.encoders[name].encode(pixels), now, frame), now)

    def _command(self, meta, _):
        if self.bag is None:
            return  # before the first image there is nothing to pair it with
        driver = {key: value for key, value in meta.items() if key != "valves"}
        if driver != (self.driver or {}):
            self.bag.write_json(DRIVER_TOPIC, driver, self.now, latched=True)
            self.driver = driver
        valves = [v * sign for v, sign in zip(meta["valves"], COMMAND_SIGN, strict=True)]
        self.bag.write(APPLIED_COMMAND_TOPIC, "std_msgs/msg/Float32MultiArray", bag_io.float_array_message(valves),
                       self.now)

    def _depth(self, meta, arrays):
        now = meta["stamp_ns"]
        for name in CAMERAS:
            sensor, frame = self.manifest["profile"]["sensors"][name], camera_frame(name)
            self._camera_info(camera_topic(name, "depth/camera_info"),
                              turned_intrinsics(sensor["depth_intrinsics"], sensor["rotation_deg"]), frame)
            self.bag.write(camera_topic(name, "depth/image_raw"), "sensor_msgs/msg/Image", bag_io.image_message(
                depth_millimetres(arrays[f"z16/{name}"], sensor), "16UC1", now, frame), now)

        def group(prefix):
            return {key.split("/", 1)[1]: value.tolist() for key, value in arrays.items()
                    if key.startswith(prefix + "/")}

        self.bag.write_json(MAP_INPUT_TOPIC, {"stamp_ns": now, "state": {**meta["state"], **group("state")},
                                              "base": arrays["base"].tolist(), "poses": group("pose")}, now)

    def _maps(self, meta, arrays):
        now = meta["stamp_ns"]
        for topic, pixels, encoding, frame in (
                (AGE_TOPIC, np.asarray(arrays["age"], "<u2"), "16UC1", SURROUND_FRAME),
                (FRONT_TOPIC, height_metres(arrays["front_mm"]), "32FC1", FRONT_FRAME),
                (SURROUND_TOPIC, height_metres(arrays["surround_mm"]), "32FC1", SURROUND_FRAME)):
            self.bag.write(topic, "sensor_msgs/msg/Image", bag_io.image_message(pixels, encoding, now, frame), now)

    def close(self):
        with self.lock:
            self._finish()


class BagLog:
    """The parts of ViewerRosBridge that scripted collection uses, writing records instead of publishing."""

    def __init__(self, directory, profile, *, clock_mode, maps="offline", ir="av1", setup=None):
        if maps not in ("offline", "online"):
            raise ValueError("Maps are computed offline or online")
        if ir not in ("av1", "raw"):
            raise ValueError("Infrared images are stored as av1 or raw")
        self.writer = EpisodeBags(directory, {
            "format": FORMAT, "source": "sim", "clock_mode": clock_mode, "maps": maps,
            "ir": {"codec": ir, **(bag_io.AV1 if ir == "av1" else {})}, "setup": setup or {}, "profile": profile,
        }, ir=ir)
        self.maps_offline = maps == "offline"
        self.task = "calibrated_scene_replay"
        self.event_info = {"start": {}, "end": {"success": False}}
        self.episode_requests = collections.deque()
        self.map_reset_requested = threading.Event()  # never set: there is no reset service
        self.episode = self.last_stamp_ns = self.layout = None
        self.segment = None  # the expert's number for the part of the cycle the next command belongs to

    def next_episode_request(self):
        return self.episode_requests.popleft() if self.episode_requests else None

    def spin(self):
        pass

    def publish_command(self, valves):
        self.writer.write("command", {"valves": [float(v) for v in valves],
                                      **({} if self.segment is None else {"segment": self.segment})})

    def publish_exposure(self, arrays, state, *, stamp_ns, episode, source_ns=None):
        if self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns:
            raise ValueError("Observation timestamps must increase")
        if episode != self.episode:
            # ``end`` closes the previous episode, ``start`` opens this one, as the bridge's two events do.
            self.writer.write("episode", {"episode": episode, "task": self.task,
                                          "event_info": copy.deepcopy(self.event_info)})
            if self.episode is not None:
                self.event_info["end"] = {"success": False}
            self.episode = episode
        self.last_stamp_ns = stamp_ns
        # Names and intrinsics repeat on every frame; pass them on only when they change.
        layout = {
            "transforms": [[parent, child] for parent, child, _ in state["transforms"]],
            "joints": list(state["joints"]),
            "intrinsics": {name: intr for name, (_, intr) in state["images"].items()},
        }
        if layout != self.layout:
            self.writer.write("layout", layout)
            self.layout = layout
        self.writer.write(
            "exposure", {"stamp_ns": int(stamp_ns)},
            {"transforms": np.array([matrix for *_, matrix in state["transforms"]], dtype=np.float64),
             "joints": np.array(list(state["joints"].values()), dtype=np.float64),
             **{f"ir_{name}": pixels for name, (pixels, _) in state["images"].items()}},
        )

    def record_depth(self, frame, stamp_ns, episode):
        """What the robot mapper needs to rebuild this frame's maps; call after its exposure."""
        self.writer.write(
            "depth",
            {"stamp_ns": int(stamp_ns), "episode": episode,
             "state": {k: v for k, v in frame.state.items() if not isinstance(v, np.ndarray)}},
            {"base": frame.base,
             **{f"state/{k}": v for k, v in frame.state.items() if isinstance(v, np.ndarray)},
             **{f"pose/{name}": pose for name, pose in frame.poses.items()},
             **{f"z16/{name}": capture["z16"] for name, capture in frame.captures.items()}},
        )

    def publish_maps(self, arrays, stamp_ns):
        age = arrays.get("surround_age_updates", arrays["surround_age_frames"])
        self.writer.write("maps", {"stamp_ns": int(stamp_ns)},
                          {"front_mm": arrays["front_mm"], "surround_mm": arrays["surround_mm"], "age": age})

    def close(self):
        self.writer.write("close", {"event_info": self.event_info})
        self.writer.close()


class Tee:
    """Publish over ROS and record the same frames (--ros --bags)."""

    def __init__(self, ros, log):
        self.__dict__.update(ros=ros, log=log)

    def __getattr__(self, name):
        return getattr(self.ros, name)

    def __setattr__(self, name, value):
        setattr(self.log if name == "segment" else self.ros, name, value)

    def publish_command(self, valves):
        self.log.publish_command(valves)
        self.ros.publish_command(valves)

    def publish_exposure(self, arrays, state, **frame):
        self.log.task, self.log.event_info = self.ros.task, copy.deepcopy(self.ros.event_info)
        self.log.publish_exposure(arrays, state, **frame)
        self.ros.publish_exposure(arrays, state, **frame)

    def publish_maps(self, arrays, stamp_ns):
        self.log.publish_maps(arrays, stamp_ns)
        self.ros.publish_maps(arrays, stamp_ns)

    def close(self):
        self.log.event_info = copy.deepcopy(self.ros.event_info)
        self.log.close()
        self.ros.close()


# -------------------------------------------------------------------------------------------------- reading


def bag_paths(path):
    """The bags of a recording, in order: ``path`` itself or the ones in it."""
    path = Path(path)
    return [path] if bag_io.is_bag(path) else sorted(child for child in path.iterdir() if bag_io.is_bag(child))


def rooms(run):
    """Every room's recording in a collection or test run: bags/env_0 and so on, or raw/env_0 from before the bags."""
    folder = next((run / name for name in ("bags", "raw") if (run / name).is_dir()), None)
    return sorted(path for path in folder.glob("env_*") if path.is_dir()) if folder else []


def read_manifest(path):
    """How a recording was made; its first message, so also there if it was cut short. {} for a live one."""
    if (Path(path) / "manifest.json").is_file():
        return json.loads((Path(path) / "manifest.json").read_text())
    for bag in bag_paths(path):
        for *_, message in bag_io.read_messages(bag, {RECORDING_TOPIC}):
            manifest = json.loads(message.data)
            if manifest["format"] != FORMAT:
                raise ValueError(f"{bag}: recording format {manifest['format']} is not supported (expected {FORMAT})")
            return manifest
    return {}


def episode_results(path):
    """{episode: its end event's own fields}, for the episodes that have one."""
    if (Path(path) / raw_log.NAME).is_file():
        results, episode = {}, None
        for kind, meta, _ in raw_log.read_records(Path(path) / raw_log.NAME, decode=False):
            if kind in ("episode", "close"):
                if episode is not None:
                    results[episode] = meta["event_info"]["end"]
                episode = meta.get("episode")
        return results
    events = (json.loads(message.data) for bag in bag_paths(path)
              for *_, message in bag_io.read_messages(bag, {EPISODE_TOPIC}))
    return {event["episode"]: _own(event) for event in events if event["event"] == "end"}


def read_records(path, *, decode=True, transforms=False):
    """Yield (kind, meta, arrays) in recording order: "episode" and "layout", then for every pair of images an
    "exposure", the "depth" or "maps" that came with it, and the "command" that followed it; "close" at the end unless
    the recording was cut short. An "episode" record also has the previous one's result.

    An exposure has the joint angles with its images' own stamp or else the first that were recorded after them, and its
    command is the first one after them: chosen from this image in the sim, and what the robot's exporter pairs with it
    for a real recording. A command that a live recorder got just before its image, or a pause, leaves the one in force.
    ``decode=False`` leaves the images of a video as they are stored. ``transforms`` adds the exposure's poses. Also
    reads raw_log.py's files.
    """
    path = Path(path)
    if (path / raw_log.NAME).is_file():
        yield from raw_log.read_records(path / raw_log.NAME, decode=decode)
        return
    ended = episode = None
    for bag in bag_paths(path):
        for kind, meta, arrays in _bag_records(bag, decode, transforms):
            if kind == "start":
                episode = meta["episode"]
                yield "episode", {"episode": meta["episode"], "task": meta.get("task", ""), "event_info": {
                    "start": _own(meta), "end": ended or {"success": False}}}, {}
                ended = None
            elif kind == "end":
                ended = _own(meta)
            else:
                yield kind, {**meta, "episode": episode} if kind == "depth" else meta, arrays
    if ended is not None:
        yield "close", {"event_info": {"start": {}, "end": ended}}, {}


def _own(event):
    return {key: value for key, value in event.items() if key not in EVENT_KEYS}


class _Ahead:
    """A generator of (time, ...) read as far as asked."""

    def __init__(self, items):
        self.items, self.head = items, next(items, None)

    def upto(self, time):
        while self.head is not None and self.head[0] <= time:
            item, self.head = self.head, next(self.items, None)
            yield item


def _images(bag, topic, decode):
    decoder = bag_io.VideoDecoder() if decode and topic.endswith("/video") else None
    for *_, message in bag_io.read_messages(bag, {topic}):
        if decoder is not None:
            yield decoder.decode(message.data)
        else:
            yield message.data.tobytes() if topic.endswith("/video") else bag_io.image_pixels(message)


def _depth(bag):
    """(stamp, meta, arrays) of every depth pair that has the mapper's other inputs, in the camera's own unit again."""
    sensors, images = read_manifest(bag).get("profile", {}).get("sensors", {}), {}
    for topic, _, _, message in bag_io.read_messages(
            bag, {MAP_INPUT_TOPIC, *(camera_topic(name, "depth/image_raw") for name in CAMERAS)}):
        if topic != MAP_INPUT_TOPIC:
            images[topic.split("/")[3]] = bag_io.image_pixels(message)
            continue
        images = {name: np.rint(mm * (0.001 / sensors[name]["depth_scale_m"])).astype(np.uint16)
                  for name, mm in images.items()}
        given = json.loads(message.data)
        lists = {key: np.array(value) for key, value in given["state"].items() if isinstance(value, list)}
        yield given["stamp_ns"], {"stamp_ns": given["stamp_ns"], "state": {
            key: value for key, value in given["state"].items() if key not in lists}}, {
                "base": np.array(given["base"]), **{f"state/{key}": value for key, value in lists.items()},
                **{f"pose/{name}": np.array(pose) for name, pose in given["poses"].items()},
                **{f"z16/{name}": image for name, image in images.items()}}
        images = {}


def _maps(bag):
    """(time they were available, meta, arrays) of every pair of finished height maps."""
    pair = {}
    for topic, _, received, message in bag_io.read_messages(bag, {FRONT_TOPIC, SURROUND_TOPIC}):
        stamp = bag_io.nanoseconds(message.header.stamp)
        if pair.get("stamp") != stamp:
            pair = {"stamp": stamp}
        pair["front_mm" if topic == FRONT_TOPIC else "surround_mm"] = height_millimetres(bag_io.image_pixels(message))
        if len(pair) == 3:
            yield received, {"stamp_ns": pair.pop("stamp")}, pair
            pair = {}


def _frames(stamps):
    """(stamp, {camera: number of its image}) of every set of images taken within MAX_SKEW_NS of each other."""
    times = {name: np.array(values, np.int64) for name, values in stamps.items() if values}
    if not times:
        return
    lead = min(times, key=lambda name: len(times[name]))
    last = dict.fromkeys(times, -1)
    for number, time in enumerate(times[lead]):
        picked = {lead: number}
        for name, others in times.items():
            if name != lead:
                after = int(np.searchsorted(others, time))
                near = min((i for i in (after - 1, after) if 0 <= i < len(others)), key=lambda i: abs(others[i] - time))
                if abs(others[near] - time) <= MAX_SKEW_NS and near > last[name]:
                    picked[name] = near
        if len(picked) == len(times):
            last = picked
            yield int(max(times[name][i] for name, i in picked.items())), picked


def _bag_records(bag, decode, with_transforms):
    image_topics = {camera_topic(name, leaf): name for name in CAMERAS for leaf in ("video", "image_raw")}
    # Places in the file, not log times: those of a live recording are as coarse as /clock.
    stamps, places, sources = {name: [] for name in CAMERAS}, {name: [] for name in CAMERAS}, {}
    joints, own, names, commands, driver, events = [], {}, None, [], {}, []
    for place, (topic, _, _, message) in enumerate(bag_io.read_messages(
            bag, {"/joint_states", APPLIED_COMMAND_TOPIC, DRIVER_TOPIC, EPISODE_TOPIC, *image_topics})):
        if topic in image_topics:
            name = image_topics[topic]
            if sources.setdefault(name, topic) == topic:
                stamp = message.timestamp if topic.endswith("/video") else message.header.stamp
                stamps[name].append(bag_io.nanoseconds(stamp))
                places[name].append(place)
        elif topic == "/joint_states":
            if names is not None and names != message.name:
                raise ValueError(f"{bag}: the joints of /joint_states change")
            names = message.name
            own[bag_io.nanoseconds(message.header.stamp)] = len(joints)
            joints.append((place, message.position))
        elif topic == DRIVER_TOPIC:
            driver = json.loads(message.data)
        elif topic == APPLIED_COMMAND_TOPIC:
            valves = [float(v) * sign for v, sign in zip(message.data, COMMAND_SIGN, strict=True)]
            commands.append((place, {"valves": valves, **driver}))
        else:
            events.append((place, json.loads(message.data)))

    images = {name: enumerate(_images(bag, topic, decode)) for name, topic in sources.items()}
    depth, maps = _Ahead(_depth(bag)), _Ahead(_maps(bag))
    poses = _Ahead((bag_io.nanoseconds(message.transforms[0].header.stamp), message) for *_, message
                   in bag_io.read_messages(bag, {"/tf"}) if message.transforms) if with_transforms else None
    joint_places, command_places = (np.array([place for place, _ in items], int) for items in (joints, commands))
    frames, layout = list(_frames(stamps)), None
    arrived = [max(places[name][i] for name, i in picked.items()) for _, picked in frames]
    for number, (stamp, picked) in enumerate(frames):
        while events and events[0][0] < arrived[number]:
            event = events.pop(0)[1]
            yield event["event"], event, {}
        pictures = {f"ir_{name}": next(image for i, image in images[name] if i == wanted)
                    for name, wanted in picked.items()}
        at = own.get(stamp, int(np.searchsorted(joint_places, arrived[number])))
        if at == len(joints):
            break  # cut short between this image and its joint angles
        arrays = {"joints": joints[at][1], **pictures}
        new = {"joints": names}
        if poses is not None:
            pairs, matrices = [], []
            for _, message in poses.upto(stamp):
                pairs, matrices = bag_io.transform_matrices(message)
            new["transforms"], arrays["transforms"] = pairs, np.asarray(matrices)
        if new != layout:
            yield "layout", new, {}
            layout = new
        yield "exposure", {"stamp_ns": stamp}, arrays
        for kind, stream in (("depth", depth), ("maps", maps)):
            for _, meta, values in stream.upto(stamp):
                yield kind, meta, values
        at = int(np.searchsorted(command_places, arrived[number]))
        if at < len(commands):
            late = number + 1 < len(frames) and command_places[at] > arrived[number + 1]
            yield "command", commands[max(at - late, 0)][1], {}
    for _, event in events:
        yield event["event"], event, {}
