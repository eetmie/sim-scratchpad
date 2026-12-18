"""The sim side of dig_test.py: collect_batched.py with a policy, or the expert, digging for a fixed time per scene.

Scenes depend only on the seed, the room and the episode, never on what the digger did, so every digger gets the
same ones. Runs in Isaac Lab's Python; settings come in DIG_TEST (JSON) so that the spawned rooms see them too.
"""

import json
import os
import sys
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_batched  # noqa: E402
from mess import Mess  # noqa: E402

SETTINGS = json.loads(os.environ["DIG_TEST"])
FPS = 30
# --empty-bucket: once per scene, the first load after AFTER_S whose bucket is CLEAR_M above the sand vanishes (and what
# slides in during the next SWEEP_S too); the WATCH_S after that tell whether the digger fills the bucket again first
# (RELOAD_ML) or swings AWAY_DEG towards the container with it empty.
EMPTY = {"after_s": 2.0, "load_ml": 150.0, "clear_m": 0.03, "sweep_s": 0.5, "watch_s": 20.0, "reload_ml": 100.0,
         "away_deg": 45.0}
JOINTS = ("revolute_carriage", "revolute_lift", "revolute_tilt", "revolute_tool")


class Latest:
    """What the last camera frame showed. Filled by the hooks below, in each room's process."""

    views = mapping = joints = maps = mess = None


def hook_observations():
    """Keep the newest images, maps and joint angles: the values the raw log records."""
    import depth_mapping
    import ir_views
    from ros2 import viewer_scene
    from ros2.map_contract import height_image

    read, sample = ir_views.IRViews.read, viewer_scene.ViewerScene.sample
    map_robot, clear = depth_mapping.DepthMapping.map_robot, depth_mapping.DepthMapping.clear
    create = depth_mapping.DepthMapping.__init__

    def new_create(self, *args, **options):  # one of the options is called "mapping"
        create(self, *args, **options)
        Latest.mapping = self

    def new_read(views):
        Latest.views = views
        return read(views)

    def new_sample(scene, *args, **options):
        state = sample(scene, *args, **options)
        Latest.joints = np.array([state["joints"][name] for name in JOINTS], dtype=np.float32)
        if Latest.mess:
            Latest.joints = Latest.mess.joints(Latest.joints)
        return state

    def new_map_robot(mapping, frame):
        for capture in frame.captures.values():
            capture["z16"] = np.asarray(capture["z16"])  # wait for the renderer
        map_robot(mapping, Latest.mess.mapper_frame(frame) if Latest.mess else frame)
        mapping.latest_ir = {name: np.asarray(image) for name, image in frame.ir_images.items()}
        limit = mapping.profile["height_color_limit_m"]
        Latest.maps = {name: height_image(mapping.latest[key], limit)
                       for name, key in (("heightmap", "front_mm"), ("surround", "surround_mm"))}

    def new_clear(mapping):
        clear(mapping)
        Latest.maps = None

    ir_views.IRViews.read, viewer_scene.ViewerScene.sample = new_read, new_sample
    depth_mapping.DepthMapping.__init__ = new_create
    depth_mapping.DepthMapping.map_robot, depth_mapping.DepthMapping.clear = new_map_robot, new_clear


def diggers(room):
    from dig_expert import LIGHTS, DigExpert
    from ros2.sensors import COMMAND_SIGN

    class TimedDigger(DigExpert):
        """The expert, for a fixed time per episode instead of a number of cycles."""

        def __init__(self, *args, seed, **options):
            self.seed, self.episode = seed, 0
            super().__init__(*args, seed=seed, **options)

        def randomize(self):
            self.rng = np.random.default_rng((self.seed, self.episode))
            self.worker.rng = np.random.default_rng((self.seed, self.episode, 1))
            super().randomize()
            if SETTINGS["messy"]:
                if Latest.mess is None:
                    Latest.mess = Mess(self.stage, Latest.mapping.profile, room, SETTINGS["seed"], SETTINGS["messy"])
                Latest.mess.new_episode(self.episode, [self.stage.GetPrimAtPath(path) for path in LIGHTS])

        def counters(self):
            motion = self.worker.motion
            return np.array((motion.basin_contact_steps, motion.limit_hits))

        def begin(self):
            self.frame, self.poured, self.start_ml = 0, [], self.container_ml()
            self.counted, self.plan, self.steps, self.cycle = self.counters(), None, None, 0
            self.still = self.longest_still = 0
            self.emptied = None

        def __call__(self):
            if self.waiting:  # the first frame of an episode only resets the scene
                self.waiting, self.frame = False, None
                return np.zeros(4), False
            if self.frame is None:
                self.begin()
            moving = np.abs(self.worker.motion.velocity).max() > np.radians(0.5)
            self.still = 0 if moving else self.still + 1
            self.longest_still = max(self.longest_still, self.still)
            if self.frame % FPS == 0:
                self.poured.append(round(self.container_ml() - self.start_ml, 1))
            if self.frame >= SETTINGS["seconds"] * FPS:
                return self.finish()
            if SETTINGS.get("empty_bucket"):
                self.watch_bucket()
            self.frame += 1
            return np.clip(self.act(), -1, 1), False

        def bucket_grains(self):
            """Indices of the moving grains inside the bucket, and whether the whole bucket is clear of the sand."""
            from scene_sand import _CAVITY, HALF_WIDTH

            soil = self.sand.soil
            bucket = np.asarray(self.sand.previous_transform)  # row vectors, as in scene_sand
            shell = (np.c_[soil.shell_points, np.ones(len(soil.shell_points))] @ bucket)[:, :3]
            cell = ((shell[:, :2] - soil.origin) / soil.cfg.cell).astype(int).clip(0, soil.n - 1)
            clear = bool(np.all(shell[:, 2] > soil.height[cell[:, 1], cell[:, 0]] + EMPTY["clear_m"]))
            active = np.flatnonzero(soil.active)
            local = (np.c_[soil.positions[active], np.ones(len(active))] @ np.linalg.inv(bucket))[:, :3]
            inside = (np.abs(local[:, 0]) <= HALF_WIDTH) & (local[:, 1:] @ _CAVITY[:, :2].T + _CAVITY[:, 2] <= 0).all(1)
            return active[inside], clear

        def remove(self, ids):
            soil = self.sand.soil
            soil.active[ids] = 0  # as when grains settle into the bed, but nowhere
            soil._upload_particles()
            soil.version += 1

        def watch_bucket(self):
            seconds, slew = self.frame / FPS, float(np.degrees(self.worker.motion.position[0]))
            soil = self.sand.soil
            ids, clear = self.bucket_grains()
            load = float(soil.volumes[ids].sum()) * 1e6
            if self.emptied is None:
                if seconds >= EMPTY["after_s"] and clear and load >= EMPTY["load_ml"]:
                    self.remove(ids)
                    self.emptied = {"at_s": round(seconds, 2), "removed_ml": round(load, 1), "slew_deg": slew,
                                    "outcome": None, "after_s": None, "track": []}
                return
            e = self.emptied
            since = seconds - e["at_s"]
            if since <= EMPTY["sweep_s"]:
                if len(ids):
                    e["removed_ml"] = round(e["removed_ml"] + load, 1)
                    self.remove(ids)
                return
            if e["outcome"] is not None or since > EMPTY["watch_s"]:
                return
            if self.frame % (FPS // 2) == 0:
                e["track"].append((round(since, 1), round(slew - e["slew_deg"], 1), round(load, 1)))
            if load >= EMPTY["reload_ml"]:
                e["outcome"], e["after_s"] = "dug again", round(since, 2)
            elif abs(slew - e["slew_deg"]) >= EMPTY["away_deg"]:
                e["outcome"], e["after_s"] = "carried empty", round(since, 2)

        def act(self):
            position, steps = self.worker.motion.position, self.worker.motion.steps
            ticks, self.steps = (0 if self.steps is None else steps - self.steps), steps
            if self.plan is None:
                self.plan = self._plan()
            command = self.plan.command(position, ticks)
            if self.plan.done:
                self.plan, self.cycle = None, self.cycle + 1
            return command

        def finish(self):
            contact, limit = (self.counters() - self.counted).tolist()
            self.result = {"container_ml": self.poured[-1]}
            line = {"room": room, "episode": self.episode, "container_ml": self.poured[-1], "poured_ml": self.poured,
                    "contact_s": contact / 100, "joint_limit_s": limit / 100, "longest_still_s": self.longest_still / FPS,
                    "soil": {k: round(float(v), 3) for k, v in self.sand.parameters.items()}, **self.sampled,
                    "mess": Latest.mess.draw if Latest.mess else None,
                    "empty_bucket": self.emptied}
            with open(Path(SETTINGS["out"]) / f"room_{room}.jsonl", "a") as file:
                file.write(json.dumps(line) + "\n")
            self.requests.append("keep")
            self.waiting, self.episode = True, self.episode + 1
            self.randomize()
            return np.zeros(4), False

    class PolicyDigger(TimedDigger):
        def __init__(self, *args, **options):
            self.server = Client(SETTINGS["socket"], "AF_UNIX")
            self.images = self.server.recv()
            super().__init__(*args, **options)

        def begin(self):
            super().begin()
            self.chunk = ()

        def act(self):
            """The next action of the chunk; a new chunk from the last frame every ``execute`` frames."""
            if len(self.chunk) == 0:
                if Latest.mapping.wait_for_map:
                    Latest.mapping.wait_for_map()
                if not {"heightmap", "surround"}.isdisjoint(self.images) and Latest.maps is None:
                    return np.zeros(4)  # no map of this episode yet
                seen = {**(Latest.maps or {}), **Latest.views.images}
                seen = {name: np.asarray(seen[name]) for name in self.images}
                if Latest.mess:
                    seen = {name: Latest.mess.image(name, image) for name, image in seen.items()}
                self.server.send((seen, Latest.joints))
                self.chunk = self.server.recv()[:SETTINGS["execute"]]
            action, self.chunk = self.chunk[0], self.chunk[1:]
            return action.astype(float) * COMMAND_SIGN

    return PolicyDigger if SETTINGS["socket"] else TimedDigger


def worker(index, pipe, slots, log, argv):
    plain = collect_batched.stand_in

    def stand_in(link):
        launcher = plain(link)
        import dig_expert

        hook_observations()
        dig_expert.DigExpert = diggers(index)
        return launcher

    collect_batched.stand_in = stand_in
    ROOM_WORKER(index, pipe, slots, log, argv)


ROOM_WORKER = collect_batched.worker

if __name__ == "__main__":
    collect_batched.worker = worker
    collect_batched.main()
