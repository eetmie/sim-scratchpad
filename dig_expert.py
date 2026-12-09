"""Scripted operator for automated collection: dig where the sand lies highest, carry it to the container, pour.

``AutoDig`` plans one cycle from the sand surface and drives the four valves the way an operator does.
``DigExpert`` runs a few cycles per episode, so the recorded height map changes as the pit empties, and
draws a new scene between episodes: sand, machine and container placement, lights, command delay and noise.
"""

import math

import numpy as np
from scipy.optimize import least_squares

DEAD_VALVE = 0.30  # the learned arm valves barely move below this opening

# One real teleoperated scoop, replayed through this scene's kinematics: teeth travel towards the machine [m],
# depth as a share of the deepest point, and bucket floor angle below horizontal [deg]. The teeth are
# deepest just after entry and rise while the bucket curls; this is an arc, not a flat-bottomed drag.
REAL_SCOOP = ((0.035, 0.92, 36), (0.06, 0.76, 26), (0.10, 0.73, 15), (0.14, 0.67, 3), (0.17, 0.59, -5),
              (0.21, 0.57, -6), (0.255, 0.38, -15), (0.27, 0.13, -25))
SCOOP_LENGTH = REAL_SCOOP[-1][0]
BUCKET_HALF_WIDTH = 0.04
POUR_ABOVE = 0.10  # teeth above the container's top while the full bucket is carried over it [m]
# The teeth stop this far beyond the container's centre [m]: sand leaves the bucket while it is still opening,
# nearer the machine, so aiming the teeth at the centre dropped it at the near wall.
POUR_BEYOND = 0.08
# When the sand holds the bucket, ease the boom up as an operator does: after this long without progress
# [10 ms ticks] open the raise valve from its dead zone, wider each tick, until the bucket moves again;
# at most this much raise per cycle [rad].
RELIEF_AFTER, RELIEF_RAMP, RELIEF_VALVE, RELIEF_MAX = 50, 0.004, 0.6, math.radians(6)
SIDE_MARGIN = math.radians(2)  # a plan must also clear the pit and objects slewed this far to either side

# Per-episode ranges: (low, high) drawn uniformly.
RANGES = {
    "machine_shift_m": (-0.02, 0.02),  # each of x and y
    "machine_yaw_deg": (-4.0, 4.0),
    "container_shift_m": (-0.04, 0.04),
    "container_yaw_deg": (-15.0, 15.0),
    "light_intensity": (0.6, 1.4),  # times the authored intensity
    "light_temperature_k": (4500.0, 6500.0),  # below about 4000 K the renderer washed the sand out to white
    "light_shift_m": (-0.25, 0.25),  # each axis, moves the shadows
    "command_delay_ticks": (0, 4),  # 10 ms control ticks
    "command_noise": (0.0, 0.03),  # standard deviation on open valves
    "pace": (0.75, 1.0),  # largest valve opening
}
MACHINE, CONTAINER = "/World/excavator_bucket", "/World/container"
LIGHTS = ("/Environment/kattovalo_simple", "/Environment/kattovalo_key")


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class AutoDig:
    """Follow a real scoop's teeth path below the local sand surface, then curl, lift, swing, pour and return."""

    def __init__(self, rig, surface=None, *, azimuth=None, far=None, reach=0.09, depth=0.06, floor_clearance=0.012,
                 swing_deg=28.0, dump=None, pace=1.0):
        """``surface(xy)`` gives the sand height; ``depth`` is the deepest cut below it [m].

        The scoop starts ``far`` from the slew axis along ``azimuth`` (default: the pit centre plus ``reach``).
        ``dump`` is the container's (centre xy, top height); without it the bucket swings ``swing_deg`` and
        opens in the air.
        """
        from scene_sand import BUCKET_PATH, CUT_EDGE, DEPTH, PIT_CENTER, rim_height

        self.rig, self.bucket, self.edge, self.pace = rig, BUCKET_PATH, CUT_EDGE, pace
        base = rig.base[:3, 3]
        offset = PIT_CENTER - base[:2]
        self.azimuth = math.atan2(offset[1], offset[0]) if azimuth is None else azimuth
        far = float(np.hypot(*offset)) + reach if far is None else far
        rim = float(rim_height(PIT_CENTER))
        self.rim, self.bottom = rim, rim - DEPTH + floor_clearance

        def cut(travel, below):  # height of a point cut ``below`` the sand there, never into the pit floor
            # Measure from the highest sand within 3 cm along the path, so a ridge between two
            # path points is not cut deeper than asked.
            heading = np.array((math.cos(self.azimuth), math.sin(self.azimuth)))
            sand = rim if surface is None else max(
                float(surface(base[:2] + (far - travel + step) * heading)) for step in np.linspace(-0.03, 0.03, 7))
            return max(sand - below, self.bottom)

        self.entry = cut(0, 0)
        # (radius, height, bucket floor angle below horizontal [deg], swing [deg]); the teeth lead when it is steep.
        task = [
            ("approach", [(far, self.entry + 0.08, 55, 0)]),
            ("penetrate", [(far, self.entry + 0.02, 55, 0), (far - 0.02, cut(0.02, depth), 45, 0)]),
            ("scoop", [(far - travel, cut(travel, share * depth), angle, 0) for travel, share, angle in REAL_SCOOP]),
        ]
        guess = rig.initial.copy()
        self.phases, self.ik_error = [], 0.0
        for name, points in task:
            targets = []
            for point in points:
                guess, error = self._solve(point, guess)
                self.ik_error = max(self.ik_error, error)
                targets.append(guess.copy())
            self.phases.append((name, targets))
        # The rest is one joint at a time, as an operator does it: curl the bucket shut and leave it,
        # raise the boom, swing, open the bucket, and go back to the start.
        limits = rig.limits
        curl = guess.copy()
        curl[3] = min(curl[3] + math.radians(self.teeth(curl)[1] + 75), limits[3, 1])
        lift = curl.copy()
        carry = rim + 0.20 if dump is None else dump[1] + POUR_ABOVE + 0.06
        lift[1] = least_squares(lambda boom: self.teeth(np.array((lift[0], boom[0], *lift[2:])))[0][2] - carry,
                                lift[1], bounds=(limits[1, 0], limits[1, 1])).x[0]
        swing = lift.copy()
        if dump is None:
            swing[0] += math.radians(swing_deg)
            pour = swing.copy()
            pour[3] = max(pour[3] - math.radians(60 - self.teeth(pour)[1]), limits[3, 0])
            self.phases += [("curl", [curl]), ("lift", [lift]), ("swing", [swing]), ("dump", [pour]),
                            ("return", [self.phases[0][1][0]])]
        else:
            # Over the container the boom and arm reach out with the bucket still curled, then the bucket opens.
            centre, top = dump
            towards = centre - base[:2]
            turn = math.degrees(_wrap(math.atan2(towards[1], towards[0]) - self.azimuth))
            swing[0] = self._slew0 + math.radians(turn)
            # Solve the pour (teeth over the middle, floor tipped 60 degrees down), then carry the bucket out there
            # still curled; reaching out curled would ask for an angle the arm cannot hold that far out.
            pour, error = self._solve((float(np.hypot(*towards)) + POUR_BEYOND, top + POUR_ABOVE, 60, turn), swing)
            self.ik_error = max(self.ik_error, error)
            over = pour.copy()
            over[3] = curl[3]
            # Leave the bucket open: the next scoop starts open anyway, and curling it back costs a stroke.
            clear = pour.copy()
            clear[1] = least_squares(lambda boom: self.teeth(np.array((clear[0], boom[0], *clear[2:])))[0][2] - carry,
                                     clear[1], bounds=(limits[1, 0], limits[1, 1])).x[0]
            back = clear.copy()
            back[0] = self._slew0
            self.phases += [("curl", [curl]), ("lift", [lift]), ("swing", [swing]), ("carry", [over]),
                            ("dump", [pour]), ("clear", [clear]), ("return", [back])]
        q = self.phases[-1][1][-1]
        self._raise = 1.0 if self.teeth(q + (0, 0.01, 0, 0))[0][2] > self.teeth(q)[0][2] else -1.0
        self.reset()

    def teeth(self, position):
        """World position of the cutting edge and its floor angle below horizontal [deg]."""
        matrix = self.rig.world_transforms(position)[self.bucket]
        floor = matrix[:3, 1]
        return matrix[:3, :3] @ self.edge + matrix[:3, 3], math.degrees(math.atan2(-floor[2], np.hypot(*floor[:2])))

    def _solve(self, point, guess):
        radius, height, angle, swing = point
        heading = self.azimuth + math.radians(swing)
        base = self.rig.base[:3, 3]
        goal = np.array((base[0] + radius * math.cos(heading), base[1] + radius * math.sin(heading), height))

        def residual(arm):
            position, floor = self.teeth(np.array((slew, *arm)))
            return (*(position - goal), 0.002 * (floor - angle))

        limits = self.rig.limits[1:]
        if not hasattr(self, "_slew0"):  # find the slew angle that points the teeth along the dig heading
            def aim(q):
                position, floor = self.teeth(q)
                return (*(position - goal), 0.002 * (floor - angle))
            lower, upper = np.array((-math.pi, *limits[:, 0])), np.array((math.pi, *limits[:, 1]))
            start = np.clip(np.array((self.azimuth, *guess[1:])), lower + 1e-3, upper - 1e-3)
            solution = least_squares(aim, start, bounds=(lower, upper))
            self._slew0 = solution.x[0]
            result = solution.x
        else:
            slew = self._slew0 + math.radians(swing)
            solution = least_squares(residual, np.clip(guess[1:], limits[:, 0] + 1e-3, limits[:, 1] - 1e-3),
                                     bounds=(limits[:, 0], limits[:, 1]))
            result = np.array((slew, *solution.x))
        return result, float(np.linalg.norm(self.teeth(result)[0] - goal))

    def reset(self):
        self.phase = self.index = self.ticks = 0
        self._moving = np.ones(4, dtype=bool)
        self.timeouts, self.phase_ticks, self.stalls = [], {}, 0
        self.lift_offset, self.reliefs = 0.0, 0
        self._best, self._since = np.inf, 0

    @property
    def done(self):
        return self.phase >= len(self.phases)

    def command(self, position, ticks=1):
        """Valve demands slew/lift/tilt/tool in [-1, 1] for the current joint angles, ``ticks`` 10 ms steps since
        the last call."""
        if self.done:
            return np.zeros(4)
        name, targets = self.phases[self.phase]
        digging = name in ("penetrate", "scoop", "curl")
        target = targets[self.index].copy()
        if digging:
            target[1] += self.lift_offset  # the rest of the cut follows a boom the sand made us raise
        error = target - position
        last = self.index == len(targets) - 1
        self.ticks += ticks
        # A phase that the sand stalls is abandoned after its time budget, so a trial reports the struggle and still ends.
        reached = np.abs(error).max() < 0.03
        # Progress while digging is the bucket and arm closing in; a relief raise of the boom is not progress.
        worst = np.abs(np.delete(error, 1) if digging else error).max()
        # In the sand a point just past the pit floor cannot be reached; carry on, as an operator would,
        # once the arm has stopped closing in on it for 3 s despite the boom relief.
        self._best, self._since = (worst, 0) if worst < self._best - 0.005 else (self._best, self._since + ticks)
        if name in ("penetrate", "scoop") and self._since > 300:
            reached = True
            self.stalls += 1
        if reached or self.ticks > (600 + 150 * len(targets)) / self.pace:
            self._best, self._since = np.inf, 0
            if not last and reached:
                self.index += 1
            else:
                if not reached:
                    self.timeouts.append(name)
                self.phase_ticks[name] = self.ticks
                self.phase, self.index, self.ticks = self.phase + 1, 0, 0
            return self.command(position, 0)
        # A joint coasts up to a degree after its valve closes. Open the valve just past its dead zone
        # near the target, and once a joint has arrived leave it alone until it is clearly off again;
        # a stiff gain with a tight band made the loaded bucket bounce around every target.
        self._moving = np.abs(error) > np.where(self._moving, 0.01, 0.02)
        valves = np.where(self._moving, np.sign(error) * np.clip(DEAD_VALVE + 2.0 * np.abs(error), 0, self.pace), 0.0)
        valves[0] = np.clip(2.0 * error[0], -self.pace, self.pace)  # the slew has no dead zone
        if digging and self._since > RELIEF_AFTER and self._raise * self.lift_offset < RELIEF_MAX:
            if self._since - ticks <= RELIEF_AFTER:
                self.reliefs += 1
            self.lift_offset = self._raise * max(self._raise * (position[1] - targets[self.index][1]),
                                                 self._raise * self.lift_offset)
            opening = min(DEAD_VALVE + RELIEF_RAMP * (self._since - RELIEF_AFTER), RELIEF_VALVE)
            valves[1] = self._raise * opening * self.pace
        return valves


def container_top(stage):
    """Centre xy and top height of the container's world bounding box."""
    from pxr import Usd, UsdGeom

    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
        stage.GetPrimAtPath(CONTAINER)).ComputeAlignedRange()
    low, high = np.array(box.GetMin()), np.array(box.GetMax())
    return (low[:2] + high[:2]) / 2, float(high[2]), low[:2], high[:2]


def dig_sites(rig, height_at, *, margin=0.03):
    """Candidate scoops (azimuth, start radius, sand above the floor along the swath [m]), fullest first."""
    from scene_sand import DEPTH, PIT_SIZE, local_xy, rim_height

    base = rig.base[:3, 3]
    sites = []
    for azimuth in np.radians(np.arange(-25.0, 35.1, 2.5)):
        heading = np.array((math.cos(azimuth), math.sin(azimuth)))
        side = np.array((-heading[1], heading[0]))
        for far in np.arange(0.56, 0.741, 0.02):
            along = far - np.linspace(0, SCOOP_LENGTH, 10)
            points = (base[:2] + along[:, None, None] * heading + np.linspace(-1, 1, 3)[None, :, None]
                      * BUCKET_HALF_WIDTH * side).reshape(-1, 2)
            if np.any(np.abs(local_xy(points)) > PIT_SIZE / 2 - margin):
                continue
            sand = np.mean(height_at(points) - (rim_height(points) - DEPTH))
            sites.append((float(azimuth), float(far), float(sand)))
    return sorted(sites, key=lambda site: -site[2])


class DigExpert:
    """Command source for launch_3dgs: ``cycles`` dig, carry and pour cycles per episode, then a new scene.

    It asks for each next episode through ``requests`` ("keep", or "discard" when a phase timed out or nothing
    reached the container), as an operator's teleop pad does.
    """

    def __init__(self, stage, rig, worker, sand, requests, *, cycles=3, seed=None):
        from pxr import UsdGeom

        self.stage, self.rig, self.worker, self.sand, self.requests = stage, rig, worker, sand, requests
        self.cycles, self.rng = cycles, np.random.default_rng(seed)
        worker.rng = np.random.default_rng(self.rng.integers(1 << 31))  # repeatable valve noise
        self.authored = {}
        for path in (MACHINE, CONTAINER, *LIGHTS):
            ops = {op.GetOpName(): op for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()}
            self.authored[path] = ops, {name: op.Get() for name, op in ops.items()}
        self.intensity = {path: stage.GetPrimAtPath(path).GetAttribute("inputs:intensity").Get() for path in LIGHTS}
        self.plan, self.cycle, self.steps, self.waiting = None, 0, None, True
        self.timeouts, self.stalls, self.reliefs, self.unclear_plans, self.result = [], 0, 0, 0, {}
        self.randomize()

    def _place(self, path, shift, yaw_deg):
        from pxr import Gf

        ops, authored = self.authored[path]
        moved = authored["xformOp:translate"]
        ops["xformOp:translate"].Set(moved + type(moved)(*map(float, shift)))
        if "xformOp:orient" in ops:
            turn = Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw_deg).GetQuat()
            orient = authored["xformOp:orient"]
            ops["xformOp:orient"].Set(type(orient)(turn) * orient)

    def randomize(self):
        """Draw this episode's scene; the sand is drawn by SandController's own seed on its reset."""
        from pxr import Sdf

        draw = {name: self.rng.uniform(low, high) for name, (low, high) in RANGES.items()}
        draw["command_delay_ticks"] = int(self.rng.integers(RANGES["command_delay_ticks"][0],
                                                            RANGES["command_delay_ticks"][1] + 1))
        machine = (*self.rng.uniform(*RANGES["machine_shift_m"], 2), 0.0)
        container = (*self.rng.uniform(*RANGES["container_shift_m"], 2), 0.0)
        self._place(MACHINE, machine, draw["machine_yaw_deg"])
        self._place(CONTAINER, container, draw["container_yaw_deg"])
        lights = {}
        for path in LIGHTS:
            shift = self.rng.uniform(*RANGES["light_shift_m"], 3)
            scale, kelvin = self.rng.uniform(*RANGES["light_intensity"]), self.rng.uniform(*RANGES["light_temperature_k"])
            self._place(path, shift, 0.0)
            prim = self.stage.GetPrimAtPath(path)
            prim.GetAttribute("inputs:intensity").Set(self.intensity[path] * scale)
            prim.CreateAttribute("inputs:enableColorTemperature", Sdf.ValueTypeNames.Bool).Set(True)
            prim.CreateAttribute("inputs:colorTemperature", Sdf.ValueTypeNames.Float).Set(kelvin)
            lights[path.rsplit("/", 1)[1]] = {"shift_m": shift.round(3).tolist(), "intensity": round(scale, 3),
                                              "temperature_k": round(kelvin)}
        self.rig.refresh_base()
        contact = self.worker.motion.contact
        if contact is not None:
            from world_contact import WorldColliders

            contact.obstacles = WorldColliders(self.stage)
        self.worker.delay, self.worker.noise = draw["command_delay_ticks"], draw["command_noise"]
        self.pace = draw["pace"]
        self.sampled = {"scene": {
            "machine_shift_m": np.round(machine[:2], 3).tolist(), "machine_yaw_deg": round(draw["machine_yaw_deg"], 2),
            "container_shift_m": np.round(container[:2], 3).tolist(),
            "container_yaw_deg": round(draw["container_yaw_deg"], 2), "lights": lights,
            "command_delay_ms": draw["command_delay_ticks"] * 10, "command_noise": round(draw["command_noise"], 4),
            "pace": round(self.pace, 3), "cycles": self.cycles}}

    def container_ml(self):
        """Sand resting in the container plus grains above its floor footprint [ml]."""
        _, top, low, high = container_top(self.stage)
        soil = self.sand.soil
        inside = ((soil.cx > low[0] + 0.01) & (soil.cx < high[0] - 0.01)
                  & (soil.cy > low[1] + 0.01) & (soil.cy < high[1] - 0.01))
        bed = np.sum((soil.height - soil.base)[inside], dtype=np.float64) * soil.cfg.cell**2
        active = soil.active != 0
        grains = soil.positions[active]
        held = ((grains[:, 0] > low[0]) & (grains[:, 0] < high[0]) & (grains[:, 1] > low[1]) & (grains[:, 1] < high[1])
                & (grains[:, 2] < top + 0.05))
        return float((bed + soil.volumes[active][held].sum(dtype=np.float64)) * 1e6)

    def _plan(self):
        soil = self.sand.soil
        height = soil.height.copy()

        def height_at(xy):
            index = np.clip(((np.asarray(xy) - soil.origin) / soil.cfg.cell).astype(int), 0, soil.n - 1)
            return height[index[..., 1], index[..., 0]]

        centre, top, *_ = container_top(self.stage)
        sites = dig_sites(self.rig, height_at)
        # Some variety: one of the fullest few swaths, not always the fullest; then the rest, fullest first.
        order = [*self.rng.permutation(min(4, len(sites))), *range(4, len(sites))]
        fallback = None
        for index in order:
            azimuth, far, _ = sites[index]
            plan = AutoDig(self.rig, height_at, azimuth=azimuth, far=far, dump=(centre, top), pace=self.pace)
            if plan.ik_error >= 0.01:
                continue
            if self._collision_free(plan):
                return plan
            fallback = fallback or plan
        if fallback is None:
            raise RuntimeError("No reachable dig site in the pit")
        self.unclear_plans += 1
        return fallback

    def _collision_free(self, plan):
        """Whether every planned move, also slewed SIDE_MARGIN either way, clears the pit's rim and floor and the
        world's collision meshes (truck, container, ...): the same hard stops the machine meets."""
        contact = self.worker.motion.contact
        if contact is None:
            return True
        poses = [self.worker.motion.position.copy(), *(q for _, targets in plan.phases for q in targets)]
        path = []
        for a, b in zip(poses, poses[1:]):  # in steps of about a tick's travel: limit pads a step by its length
            steps = max(1, math.ceil(np.abs(b - a).sum() / 0.02))
            path += [a + (b - a) * k / steps for k in range(steps)]
        path.append(poses[-1])
        for side in (0.0, -SIDE_MARGIN, SIDE_MARGIN):
            shifted = [q + (side, 0, 0, 0) for q in path]
            if any(not np.allclose(contact.limit(a, b), b) for a, b in zip(shifted, shifted[1:])):
                return False
        return True

    def __call__(self):
        """(valve command, reset) for this frame, like Gamepad.read; resets go through ``requests``."""
        position, steps = self.worker.motion.position, self.worker.motion.steps
        ticks, self.steps = (0 if self.steps is None else steps - self.steps), steps
        if self.waiting:  # the first frame of an episode only resets the scene; plan on the new sand
            self.waiting = False
            self.start_ml = None
            return np.zeros(4), False
        if self.plan is None:
            if self.start_ml is None:
                self.start_ml = self.container_ml()
            self.plan = self._plan()
        command = self.plan.command(position, ticks)
        if not self.plan.done:
            return command, False
        self.timeouts += self.plan.timeouts
        self.stalls += self.plan.stalls
        self.reliefs += self.plan.reliefs
        self.plan, self.cycle = None, self.cycle + 1
        if self.cycle < self.cycles:
            return np.zeros(4), False
        poured = self.container_ml() - self.start_ml
        self.result = {"container_ml": round(poured, 1), "timeouts": self.timeouts, "stalls": self.stalls,
                       "boom_reliefs": self.reliefs, "unclear_plans": self.unclear_plans}
        self.requests.append("keep" if poured > 50.0 * self.cycles and not self.timeouts else "discard")
        self.cycle, self.timeouts, self.stalls, self.reliefs, self.unclear_plans = 0, [], 0, 0, 0
        self.waiting = True
        self.randomize()
        return np.zeros(4), False

