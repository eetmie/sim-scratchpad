"""The sim side of dig_test.py: collect_batched.py with a policy, or the expert, digging for a fixed time per scene.

Scenes depend only on the seed, the room and the episode, never on what the digger did, so every digger gets the
same ones. Runs in Isaac Lab's Python; settings come in DIG_TEST (JSON) so that the spawned rooms see them too.
"""

import json
import os
import sys
from collections import Counter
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
# --takeover (HG-DAgger with the scripted expert): the policy digs; the expert takes over when
#   floor: the teeth stay within FLOOR_M of the pit floor while every joint keeps inside STILL_DEG for FLOOR_S;
#   stall: every joint keeps inside STILL_DEG for STALL_S while the policy commands beyond DEADZONE most of that time;
#   empty: the bucket leaves the sand holding under EMPTY_ML and then swings AWAY_DEG with it.
# The expert drives its plan from where the bucket is and hands back after the phase FLOOR_AFTER, STALL_AFTER or
# EMPTY_AFTER names: "raise" = only boom up out of the sand; "curl" = a new scoop, handed back as the load lifts
# (if the plan has no such phase, after the whole plan). A bucket stuck in the sand with "loaded_ml" or more in it
# finishes that scoop instead: boom up a little, curl shut, handed back as the load lifts. Command records carry who drove ("control"), so only
# the expert's frames go into training (bag_to_lerobot.py --expert-segments). No new takeover for COOLDOWN_S after a
# hand-back, at most MAX_PER_SCENE per scene, and a takeover ends after MAX_S whatever happens.
TAKEOVER = {"floor_m": 0.015, "floor_s": 1.5, "still_deg": 8.0, "stall_s": 4.0, "deadzone": 0.3, "empty_ml": 100.0,
            "away_deg": 30.0, "cooldown_s": 2.0, "max_per_scene": 12, "max_s": 25.0,
            "loaded_ml": 150.0, "floor_after": "curl", "stall_after": "raise", "empty_after": "curl"}
PHASES = ("raise", "swing back", "reach", "approach", "penetrate", "scoop", "curl", "lift", "swing", "dump", "carry")
TAKEOVER_ON = SETTINGS.get("takeover") is not None
ARM_JOINTS, NEAR_LIMIT_DEG = ("lift", "tilt", "scoop"), 3.0  # time near end stops, per joint and side
if isinstance(SETTINGS.get("takeover"), dict):
    unknown = set(SETTINGS["takeover"]) - set(TAKEOVER)
    if unknown:
        raise ValueError(f"Unknown takeover settings: {sorted(unknown)}")
    TAKEOVER.update(SETTINGS["takeover"])
    for key in ("floor_after", "stall_after", "empty_after"):
        if TAKEOVER[key] not in PHASES:
            raise ValueError(f"takeover {key} {TAKEOVER[key]!r}: one of {', '.join(PHASES)}")


class Latest:
    """What the last camera frame showed. Filled by the hooks below, in each room's process."""

    views = mapping = joints = maps = mess = None
    control, trigger = "expert", None  # who drives the command being recorded (--takeover)


def hook_observations():
    """Keep the newest images, maps and joint angles: the values the bags record."""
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

    import bag_log

    def new_publish_command(log, valves):  # the command record also says who drove
        log.writer.write("command", {"valves": [float(v) for v in valves], "control": Latest.control,
                                     "trigger": Latest.trigger})

    bag_log.BagLog.publish_command = new_publish_command
    ir_views.IRViews.read, viewer_scene.ViewerScene.sample = new_read, new_sample
    depth_mapping.DepthMapping.__init__ = new_create
    depth_mapping.DepthMapping.map_robot, depth_mapping.DepthMapping.clear = new_map_robot, new_clear


def diggers(room):
    from dig_expert import LIGHTS, DigExpert, FinishScoop
    from robot_dataset import native_degrees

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
            self.near_limit, self.near_phase, self.phase_timeouts = Counter(), Counter(), []
            self.redigs_before = self.redigs

        def count_near_limits(self):
            """Frames with lift, tilt or scoop within NEAR_LIMIT_DEG of an end stop: per joint and side, and per phase
            of the expert's plan when one is driving (the expert, or a takeover)."""
            q = np.degrees(self.worker.motion.position[1:])
            limits = np.degrees(self.rig.limits[1:])
            near = [f"{name} low" for name, v, lo in zip(ARM_JOINTS, q, limits[:, 0]) if v < lo + NEAR_LIMIT_DEG]
            near += [f"{name} high" for name, v, hi in zip(ARM_JOINTS, q, limits[:, 1]) if v > hi - NEAR_LIMIT_DEG]
            self.near_limit.update(near)
            if near and self.plan is not None and not self.plan.done:
                self.near_phase[self.plan.phases[self.plan.phase][0]] += 1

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
            self.count_near_limits()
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
            before = self.plan
            command = self.drive(position, ticks)
            if before is not None and self.plan is not before:  # it came up empty and digs again
                self.phase_timeouts += before.timeouts
            if self.plan.done:
                self.phase_timeouts += self.plan.timeouts
                self.plan, self.cycle = None, self.cycle + 1
            return command

        def finish(self):
            contact, limit = (self.counters() - self.counted).tolist()
            self.result = {"container_ml": self.poured[-1]}
            line = {"room": room, "episode": self.episode, "container_ml": self.poured[-1], "poured_ml": self.poured,
                    "contact_s": contact / 100, "joint_limit_s": limit / 100, "longest_still_s": self.longest_still / FPS,
                    "soil": {k: round(float(v), 3) for k, v in self.sand.parameters.items()}, **self.sampled,
                    "mess": Latest.mess.draw if Latest.mess else None,
                    "empty_bucket": self.emptied, "takeovers": getattr(self, "takeovers", None),
                    "redigs": self.redigs - self.redigs_before, "near_limit_s": {k: round(v / FPS, 2) for k, v in sorted(self.near_limit.items())},
                    "near_limit_phase_s": {k: round(v / FPS, 2) for k, v in sorted(self.near_phase.items())},
                    "phase_timeouts": self.phase_timeouts + (list(self.plan.timeouts) if self.plan is not None
                                                             and not TAKEOVER_ON else [])}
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
            Latest.control, Latest.trigger = "policy", None
            if TAKEOVER_ON:
                from collections import deque

                from scene_sand import DEPTH, PIT_CENTER, rim_height

                self.floor = float(rim_height(PIT_CENTER)) - DEPTH
                span = int(max(TAKEOVER["stall_s"], TAKEOVER["floor_s"]) * FPS)
                self.history, self.pressing = deque(maxlen=span), deque(maxlen=span)
                self.takeovers, self.taken, self.cooldown, self.near_floor = [], None, 0, 0
                self.in_sand, self.left, self.load = False, None, 0.0

        def finish(self):
            if TAKEOVER_ON and self.taken is not None:
                self.hand_back("scene ended")
            return super().finish()

        def act(self):
            if not TAKEOVER_ON:
                return self.policy_command()
            self.watch()
            self.cooldown -= 1
            if self.taken is None and self.cooldown <= 0 and len(self.takeovers) < TAKEOVER["max_per_scene"]:
                trigger = self.trouble()
                if trigger:
                    self.taken = {"trigger": trigger, "start_s": round(self.frame / FPS, 2), "start_frame": self.frame,
                                  "load_ml": round(self.load, 1), "above_floor_m": round(self.teeth_z() - self.floor, 3)}
                    self.plan = self.steps = None
                    Latest.control, Latest.trigger = "expert", trigger
            if self.taken is not None and (command := self.expert_command()) is not None:
                return command
            command = self.policy_command()
            self.pressing.append(bool(np.any(np.abs(command[1:]) > TAKEOVER["deadzone"])))
            return command

        def teeth_z(self):
            from scene_sand import BUCKET_PATH, CUT_EDGE

            matrix = self.rig.world_transforms(self.worker.motion.position)[BUCKET_PATH]
            return float((matrix[:3, :3] @ CUT_EDGE + matrix[:3, 3])[2])

        def watch(self):
            """Joint history, time near the pit floor, and whether the bucket last left the sand (nearly) empty."""
            q = np.degrees(self.worker.motion.position)
            self.history.append(q)
            self.near_floor = self.near_floor + 1 if self.teeth_z() < self.floor + TAKEOVER["floor_m"] else 0
            if self.frame % 3 == 0:  # the grain count is the costly part
                ids, clear = self.bucket_grains()
                self.load = float(self.sand.soil.volumes[ids].sum()) * 1e6
                if not clear:
                    self.in_sand, self.left = True, None
                elif self.in_sand:
                    self.in_sand, self.left = False, (q[0] if self.load < TAKEOVER["empty_ml"] else None)

        def trouble(self):
            history = np.array(self.history)

            def still(seconds):
                frames = int(seconds * FPS)
                return len(history) >= frames and np.ptp(history[-frames:], axis=0).max() < TAKEOVER["still_deg"]

            if self.near_floor >= TAKEOVER["floor_s"] * FPS and still(TAKEOVER["floor_s"]):
                return "floor"
            frames = int(TAKEOVER["stall_s"] * FPS)
            if still(TAKEOVER["stall_s"]) and len(self.pressing) >= frames and np.mean(self.pressing) > 0.5:
                return "stall"
            if self.left is not None and self.load < TAKEOVER["empty_ml"] and \
                    abs(history[-1][0] - self.left) >= TAKEOVER["away_deg"]:
                return "empty"
            return None

        def expert_command(self):
            """The expert's next command, or None once it hands back (the policy drives that frame)."""
            taken = self.taken
            if self.plan is None:
                taken["finish"] = bool(taken["trigger"] != "empty" and self.in_sand
                                       and self.load >= TAKEOVER["loaded_ml"])
                try:
                    self.plan = (FinishScoop(self.rig, self.worker.motion.position) if taken["finish"]
                                 else self._plan())
                except RuntimeError:  # no reachable dig site
                    return self.hand_back("no plan")
            names = [name for name, _ in self.plan.phases]
            after = "curl" if taken["finish"] else TAKEOVER[taken["trigger"] + "_after"]
            end = names.index(after) + 1 if after in names else len(names)
            if self.plan.done or self.plan.phase >= end:
                return self.hand_back("done")
            if self.frame - taken["start_frame"] > TAKEOVER["max_s"] * FPS:
                return self.hand_back("timeout")
            return TimedDigger.act(self)

        def hand_back(self, outcome):
            taken = self.taken
            taken.update(end_s=round(self.frame / FPS, 2), outcome=outcome, end_load_ml=round(self.load, 1))
            self.takeovers.append(taken)
            self.taken = self.plan = self.steps = None
            self.chunk, self.cooldown, self.near_floor, self.left = (), int(TAKEOVER["cooldown_s"] * FPS), 0, None
            self.history.clear()
            self.pressing.clear()
            Latest.control, Latest.trigger = "policy", None
            return None

        def policy_command(self):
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
                self.server.send((seen, native_degrees(Latest.joints)))
                self.chunk = self.server.recv()[:SETTINGS["execute"]]
            action, self.chunk = self.chunk[0], self.chunk[1:]
            return action.astype(float)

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
