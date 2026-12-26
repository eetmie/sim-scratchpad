"""Scripted operator for automated collection: dig where the sand lies highest, carry it to the container, pour.

``AutoDig`` plans one cycle from the sand surface and drives the four valves the way an operator does.
``DigExpert`` runs a few cycles per episode, so the recorded height map changes as the pit empties, and
draws a new scene between episodes: sand, machine and container placement, lights, command delay and noise.
"""

import itertools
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
POUR_ABOVE = 0.14  # teeth above the container's top while the full bucket is carried over it [m]; at 0.10 the
# sagging real path met the far rim of a shifted, turned container (loop it001)
# The teeth stop this far beyond the container's centre [m]: sand leaves the bucket while it is still opening,
# nearer the machine, so aiming the teeth at the centre dropped it at the near wall.
POUR_BEYOND = 0.08
# When the sand holds the bucket, ease the boom up as an operator does: after this long without progress
# [10 ms ticks] open the raise valve from its dead zone, wider each tick, until the bucket moves again;
# at most this much raise per cycle [rad].
RELIEF_AFTER, RELIEF_RAMP, RELIEF_VALVE, RELIEF_MAX = 50, 0.004, 0.6, math.radians(6)
# Once the bucket moves again the boom goes back down to the planned cut, this fast [rad per 10 ms tick]: left up, the
# rest of the cut only skimmed the sand and 125 ml came up instead of 575 (2026-12-18).
RELIEF_RETURN = math.radians(2) / 100
# Pour no further than this from the slew axis [m]: at 0.76 the tilt joint keeps 13 degrees, at 0.78 none.
MAX_POUR_REACH = 0.76
SIDE_MARGIN = math.radians(2)  # a plan must also clear the pit and objects slewed this far to either side
# Below this height over the rim, the arm keeps this far from the pit walls and the rim [m]; the floor may be touched.
WALL_CLEARANCE = 0.03
# Planned moves keep this far from the container, truck and other world colliders [m]: joints reach their targets at
# different times, so the real path sags below the planned one, and 2 cm over the truck was seen touching it.
OBJECT_CLEARANCE = 0.05
CARRY_ABOVE = (0.06, 0.10, 0.14, 0.18)  # teeth over the pour height while carrying [m], lowest that stays clear
# Between cycles the arm travels over the sand: teeth this far above the highest sand in the pit [m], and no
# link point closer to the sand than SAND_CLEARANCE on the way.
TRANSIT_ABOVE, SAND_CLEARANCE = 0.07, 0.01
# A swing that starts before the lift ends keeps the loaded bucket this far above the sand [m]: the heap stands above
# the bucket, and swings started 7-10 cm over the rim lost 400-540 ml of 1000 against the sand (it008 probe).
LOADED_CLEARANCE = 0.06
# The boom always rises at least this much first [m]: after a pour the open bucket hangs just over the container.
RAISE_AT_LEAST = 0.06
# Transit poses keep this far from the joint stops [rad]: over a tall heap the hover over the dig start comes down
# instead, to no less than TRANSIT_LOW over the sand along the cut [m], and the boom-only raise stops short. Brushing
# the heap beats driving the links to their stops; reaching a far dig start may still need the arm fully out.
JOINT_MARGIN, TRANSIT_LOW = math.radians(6), 0.02
# The curl stops this short of the bucket's end stop [rad]: the human operator holds a load a few degrees off it.
CURL_SHORT = math.radians(4)
TRANSIT = ("raise", "swing back", "reach")
# One working speed for every episode, so a policy learns one tempo: the largest valve opening, except full stick
# for boom up and arm in, the digging strokes.
PACE = 0.7
# Valves like a careful operator's: proportional opening (gain per rad of error) up to that cap, opened
# at most VALVE_RISE and closed at most VALVE_FALL per 10 ms tick, so the stick never jumps end to end.
VALVE_GAIN, SLEW_GAIN, VALVE_RISE, VALVE_FALL = 1.2, 1.5, 0.02, 0.06
# Through the sand the arm pulls in at this opening the whole way, as the person does (median 0.84, at 0.9 or more
# half the time); the boom and bucket follow the planned curve at the arm's progress, aiming this share of the cut
# ahead of it. Point to point at 0.30 + gain x error the arm pulled about 0.4, and the real arm stands still in the
# sand below about 0.35.
ARM_PULL, SCOOP_LEAD = 0.9, 0.1
# ...but eased near the pit floor: full pull down to FLOOR_EASE [m] above the cut's lowest point (floor_clearance
# over the floor), the least share FLOOR_LEAST at FLOOR_SPAN [m] below that. At full pull the arm drove the bucket
# down onto the floor (6 % of the time in expert_clean) and the boom, at full raise, could not lift it against the arm
# and the sand. Easing whenever the teeth were under the planned cut halved the pull and the sand; with the cut's
# lowest point 1.2 cm over the floor most scoops ran eased along it.
FLOOR_EASE, FLOOR_SPAN, FLOOR_LEAST = 0.0, 0.015, 0.35
# ...and eased when the teeth dive under the planned cut: full pull down to DIVE_FREE [m] under it, the least share
# DIVE_LEAST at DIVE_SPAN [m] further. At full pull the cut went 11 cm deep at the median (18 at the 90th percentile)
# whatever depth was planned; the person's strokes reach 8.1 (10.1). Raising the boom harder (full stick) against the
# dive did not hold the bucket up: the arm still had to ease as far. Eased from 3 cm over 2 cm, the arm swung 1.7-2.0
# times a second in the scoop (the person's long pulls 0.73); from 2 cm over 4 cm 0.74-0.79, at the same depth. A
# low-pass on the share instead (0.3 s) let the bucket dive first: 10.6 cm median and 18 of 58 cuts on the floor.
DIVE_FREE, DIVE_SPAN, DIVE_LEAST = 0.02, 0.04, 0.35
# With the arm that quick the boom and bucket open this much per rad behind the curve, and only ever raise and curl:
# at the usual gain the buried bucket's boom fell behind, the teeth dragged along the pit floor and the bucket
# overfilled.
SCOOP_GAIN = 3.0
# A bucket this full [ml] ends the scoop and is curled out, as an operator stops pulling once the bucket is full;
# None = sweep the whole cut. The policy sees the heap and the dug hole.
FULL_ML = 1100.0
# The way down to the cut ends once the teeth are no more than this above the entry point [m]; it never raises the
# boom: going back up to a height before cutting taught the model to bob over the real sand (2026-12-21).
APPROACH_ABOVE = 0.015

# Out of the sand every move is one stroke per joint, as the person drives (demo001): ramp the valve up to the person's
# level for that valve and direction, hold it, and ramp it shut early enough that the joint coasts onto its target. All
# joints of a move run at once, and the next move starts while this one's valves close. Chasing each target with a
# proportional valve opened in 0.17 s to 0.68, never full, with 0.7 stops per cycle; v3 learned 0.4 taps from it (on the
# real machine: 0.10 s rise, 4-5 stops per cycle). The person: 57 % of the moving time two or more valves open.
# Per joint (slew, boom, arm, bucket) and command sign (+, -): stroke level, near the person's median peaks (their
# native valve signs are the sim's): slew full, boom lower (+) 0.47 and never full, boom raise (-) 0.77, arm in and
# out 0.78, bucket full (81 % of curls, 72 % of pours).
STROKE_LEVEL = ((1.0, 1.0), (0.5, 0.8), (0.85, 0.8), (1.0, 1.0))
# Cosine ramp up [s], the same way: shut to 90 % of the level takes about 0.6 of it. The person's medians: slew 0.5,
# boom lower 0.33 and raise 0.67, arm in 0.47 and out 0.27, bucket curl 0.20 and pour 0.38 (0.37 over all valves).
STROKE_RISE = ((0.85, 0.85), (0.55, 0.9), (0.8, 0.45), (0.35, 0.65))
STROKE_FALL = (0.35, 0.3, 0.3, 0.5)  # and down; the person lets the bucket go over a second
STROKE_SETTLE = 0.15  # a joint counts as arrived this long after its valve shut [s]
# A joint that ends a move further off than its tolerance gets up to STROKE_FIXES strokes more, opened just past its
# dead zone (FIX_LEVEL per joint); the slew to 1 degree where the pour or the cut depends on it, the curled bucket on its
# way to the container to 6 (fixes at 0.5 hunted 4 degrees either side of it) and the empty one on its way back to 5,
# everything else 2 degrees. The bucket runs 5 deg/s at 0.33 and 25 at 0.4.
STROKE_FIXES, FIX_LEVEL, STROKE_TOLERANCE = 2, (0.4, 0.4, 0.42, 0.36), math.radians(2)
PRECISE_SLEW = ("approach", "carry", "dump", "penetrate")
CARRIED, RETURNING = ("lift", "swing", "carry"), ("dump", "clear", "raise", "swing back", "reach")
# The move over the container waits for every joint to arrive before the bucket opens; every other move hands over
# as soon as all its valves are closing.
SETTLE_FIRST = ("carry",)
# The next move starts once every stroke of this one would begin closing within EARLY_S [s], if the corner it cuts
# clears the scene as the plan's own path does (DigExpert gives each plan the check): the slew is on its own pump and
# blends with the arm, as the person's swings do. The boom, arm and bucket share their flow: lowering the boom all but
# stops the arm and bucket, and pulling the arm in or curling stops the boom raise (valve_bench.py).
EARLY_S = 1.0
# The swing waits for the lift's strokes to start closing: swung while the boom still raised it, a full bucket lost
# half its load more on the way (219 ml a cycle against 147, probe seed 900000), even 6 cm clear of the sand.
LATE_START = ("swing",)
# The way down starts with the reach, as the person lowers the boom while the arm goes out: from the reach on, the
# approach starts as soon as the straight path from here to the cut's entry clears the sand. Out of the sand a lowering
# boom opens only GENTLE_LOWER while the arm or bucket still moves: at 0.36 the arm keeps 14.6 of its 23 deg/s and the
# boom lowers 6.7 (at 0.5: 6.9 and 12). Arm first and then boom, the bucket arced up to 0.53 m on far digs ("arm goes
# really high, almost looks like it snaps up", the person on it008's video); boom first dips it into the sand.
EARLY_ANY, GENTLE_LOWER = ("reach",), 0.36
# A move never starts early when its first strokes would take the flow of strokes still running: an approach lowering
# the boom while the reach still pulled the arm out finished the reach in the sand, 3 cm under the planned cut.
# The released valve models (model_booms, model_slew) out of the sand (loop/tools/valve_bench.py steps): joint speed
# [deg/s] at these openings, per joint and command sign, and the delay from valve to joint [s]. The slew also coasts 3
# to 4 degrees after its valve shuts: braked for 0.2 s it ended 2 degrees off the pour, and everything waited while it
# corrected; at 0.28 s it ends within 0.9.
OPENINGS = (0.0, 0.1, 0.2, 0.25, 0.3, 0.33, 0.36, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0)
SPEEDS = (((0, 11.7, 15.4, 16.5, 17.6, 18.3, 18.9, 19.8, 21.9, 24, 26.1, 29.1, 31.9),
           (0, 5.8, 14.3, 15.6, 16.6, 17.3, 17.9, 18.8, 21, 23.2, 25.4, 28.7, 31.9)),
          ((0, 0, 0.1, 1.3, 2.8, 6.7, 9.2, 11.6, 15.2, 16.1, 16.3, 16.4, 16.4),
           (0, 0.2, 3.6, 6.9, 8.6, 9.2, 9.5, 9.8, 10.1, 10.1, 10.2, 10.2, 10.3)),
          ((0, 0, 0.4, 0.6, 1.1, 3.1, 5.9, 9.3, 19.2, 22, 22.9, 22.9, 22.9),
           (0, 0.1, 3.1, 5.9, 8.9, 10.6, 12.3, 14.5, 19.1, 22.2, 23.8, 24.5, 24.5)),
          ((0, 0, 0, 0.4, 1.5, 3.1, 13.8, 31.4, 40.5, 42.2, 45.1, 45.1, 45.1),
           (0, 0, 1, 2.8, 7.1, 11.2, 15.3, 19.9, 27, 30.9, 33.4, 35.3, 36.1)))
LAG = (0.28, 0.1, 0.1, 0.1)
# The bucket curls out of the sand with the boom raising this much [m of teeth height], in the same move.
CURL_RISE = 0.04

# A scoop that comes up with less than this [ml] (a usual load is 370 to 1000) is carried like any other, but its dig
# is left out of the training data. There is no empty-bucket check: on real images the model read full buckets as
# empty and poured them back into the pit (2026-12-21).
EMPTY_BELOW_ML = 150.0
# A loaded bucket stuck on the pit floor: the teeth rise at least FINISH_RAISE [m] before it curls shut, and keep
# FINISH_CLEAR [m] from the floor while it does.
FINISH_RAISE, FINISH_CLEAR = 0.015, 0.015
# Parts of a cycle, for the training data: a failed scoop is left out from the moment the bucket enters the sand.
STAGES = {"raise": "transit", "swing back": "transit", "reach": "transit", "approach": "transit",
          "penetrate": "dig", "scoop": "dig", "ease": "dig", "curl": "dig", "lift": "dig"}  # the rest: "carry"
# Drawn starts: bucket and arm this high over the rim where they are over the pit [m], above any heap.
START_OVER_RIM = 0.22
START_OPEN = math.radians(60)  # and the bucket at least this far from curled shut

# Per-episode ranges: (low, high) drawn uniformly.
RANGES = {
    # Away from (-) or towards (+) the pit, and sideways; the tracks stay on the robot platform and off the rim.
    "machine_shift_x_m": (-0.10, 0.025),
    "machine_shift_y_m": (-0.07, 0.07),
    "machine_yaw_deg": (-6.0, 6.0),
    # Up from where the stage has it: the real machine's tracks lift it about 10 mm higher over the pit's edge than the
    # model, which has none (LEDGER.md, 2026-12-23). Varied so that a cut is as deep as the sand asks, not one habit.
    "machine_shift_z_m": (0.002, 0.018),
    "container_shift_m": (-0.04, 0.04),
    "container_yaw_deg": (-15.0, 15.0),
    # Times the authored intensity. Around 2, as sand reflects more infrared than visible light: in the real cabin
    # pictures it is about as bright as the scan behind it (0.95), at 1 only 0.66 of that.
    "light_intensity": (1.3, 2.7),
    "light_temperature_k": (4500.0, 6500.0),  # below about 4000 K the renderer washed the sand out to white
    "light_shift_m": (-0.25, 0.25),  # each axis, moves the shadows; both lights go up and down together
    "command_delay_ticks": (0, 4),  # 10 ms control ticks
    "command_noise": (0.0, 0.03),  # standard deviation on open valves
}
MACHINE, CONTAINER = "/World/excavator_bucket", "/World/container"
# ``vary(wide=True)``: the container anywhere on the free floor beside the machine, turned any way. In the scan that
# floor ends at the glass box's frame (inner faces, stage [m]), the truck, the stones by it and the platform's slope.
ROOM_LOW, ROOM_HIGH = np.array((-0.285, -0.30)), np.array((0.85, 0.825))
STONES = np.array(((0.16, 0.42), (0.30, 0.42), (0.30, 0.53), (0.16, 0.53)))
OBSTACLES, CONTAINER_GAP = ("/Environment/collisions/truck", "/Environment/collisions/slide"), 0.008
WIDE_MACHINE_YAW_DEG, WIDE_CONTAINER_YAW_DEG, ANY_WAY_ROUND = (-10.0, 10.0), (-40.0, 40.0), 0.3
# The machine stays on the level part of the platform (stage [m]).
PLATFORM_LOW, PLATFORM_HIGH = np.array((-0.31, -0.30)), np.array((0.20, 0.31))
# ``vary(clean=True)``: the expert digs one spot until its best swath holds less than CLEANED [m] of sand, then goes to
# any with at least NEXT_SPOT of the fullest one's sand; with less than EXHAUSTED within reach the take ends.
CLEANED, NEXT_SPOT, EXHAUSTED, SPOT_WIDTH = 0.03, 0.85, 0.022, math.radians(2.6)
LIGHTS = ("/Environment/kattovalo_simple", "/Environment/kattovalo_key")


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def joint_speed(joint, sign, opening):
    """Joint speed [rad/s] out of the sand for a valve opening (SPEEDS); ``opening`` may be an array."""
    return np.radians(np.interp(np.abs(opening), OPENINGS, SPEEDS[joint][0 if sign > 0 else 1]))


class Stroke:
    """One valve's opening as an operator moves a stick: a cosine rise to a level, a hold, a cosine fall to shut."""

    def __init__(self, rise, fall):
        """``rise``: ramp-up times [s] for a + and a - stroke; ``fall``: ramp-down time [s]."""
        self.rises, self.rise, self.fall_s = rise, rise[0], fall
        self.state, self.value, self.sign, self.level, self.fixes = "done", 0.0, 0.0, 0.0, 0
        self._t, self._from, self._pending, self.free, self.held = 0.0, 0.0, None, False, 0.0

    @property
    def active(self):
        return self.state in ("rise", "hold", "fall")

    def adopt(self, value):
        """Take over a valve another controller left open, and close it from there."""
        self._pending, self.free = None, False
        if value:
            self.state, self.sign, self.level, self.value = "hold", float(np.sign(value)), abs(value), value
            self.fall()
        else:
            self.state, self.value = "done", 0.0

    def start(self, sign, level, fix=False):
        """Rise to ``level`` in direction ``sign``, from the present opening when it already points that way."""
        if self.active and self.sign != sign and self.value:
            self._pending = (sign, level, fix)  # reverse only once shut
            self.fall()
            return
        self.fixes = self.fixes + 1 if fix else self.fixes
        self.rise = self.rises[0 if sign > 0 else 1]
        self._from = abs(self.value) if self.sign == sign and self.active else 0.0
        self.sign, self.level, self.state, self._t, self.held = sign, level, "rise", 0.0, 0.0
        self._pending, self.free = None, False

    def fall(self):
        if self.state in ("rise", "hold"):
            self.state, self._t, self._from = "fall", 0.0, abs(self.value)

    def finish(self):
        """No move for this valve: let any opening fall shut."""
        self._pending = None
        self.fall()

    def to_shut(self, dt=0.01):
        """The openings from now until shut if the valve started closing now (or the rest of its fall)."""
        if self.state in ("rise", "hold"):
            t, start = np.arange(1, int(self.fall_s / dt) + 1) * dt, abs(self.value)
        elif self.state == "fall":
            t, start = np.arange(self._t + dt, self.fall_s + dt / 2, dt), self._from
        else:
            return np.zeros(0)
        return start * (1 + np.cos(np.pi * np.minimum(t / self.fall_s, 1))) / 2

    def step(self, dt):
        self._t += dt
        if self.state == "rise":
            share = min(self._t / self.rise, 1.0)
            self.value = self.sign * (self._from + (self.level - self._from) * (1 - math.cos(math.pi * share)) / 2)
            if share >= 1.0:
                self.state = "hold"
        elif self.state == "hold":
            self.value, self.held = self.sign * self.level, self.held + dt
        elif self.state == "fall":
            share = min(self._t / self.fall_s, 1.0)
            self.value = self.sign * self._from * (1 + math.cos(math.pi * share)) / 2
            if share >= 1.0:
                self.state, self._t, self.value = "settle", 0.0, 0.0
                if self._pending:
                    pending, self.state = self._pending, "done"
                    self.start(*pending)
        elif self.state == "settle" and self._t >= STROKE_SETTLE:
            self.state = "done"


_numbers = itertools.count()  # tells plans apart


class AutoDig:
    """Follow a real scoop's teeth path below the local sand surface, then curl, lift, swing, pour and return."""

    corner_clear = None  # (from, to, next phase name) -> whether that straight joint path clears the scene
    _arm_in = _curl = 1.0  # command signs that pull the arm in and curl the bucket; __init__ reads them off the cut

    def __init__(self, rig, surface=None, *, azimuth=None, far=None, reach=0.09, depth=0.07, floor_clearance=0.008,
                 swing_deg=28.0, dump=None, carry_above=0.06, start=None, transit=None):
        """``surface(xy)`` gives the sand height; ``depth`` is the deepest cut below it [m].

        The scoop starts ``far`` from the slew axis along ``azimuth`` (default: the pit centre plus ``reach``).
        ``dump`` is the container's (centre xy, top height, how far beyond the centre the teeth stop); without it the
        bucket swings ``swing_deg`` and opens in the air. From joint angles ``start`` the arm first raises its boom,
        swings and reaches out above ``transit`` (the highest sand [m]) to the dig start, so it never drags the bucket
        through the sand.
        """
        from scene_sand import BUCKET_PATH, CUT_EDGE, DEPTH, PIT_CENTER, rim_height

        self.rig, self.bucket, self.edge = rig, BUCKET_PATH, CUT_EDGE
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
        peak = max(cut(travel, 0) for travel in np.linspace(0, SCOOP_LENGTH, 10))
        # One smooth cut: from the full depth the teeth rise straight to the sand at the exit while the bucket curls as
        # in the real scoop, measured from the line between the sand at the entry and at the exit, not from the sand
        # at every point; an operator does not trace the bumps. The real scoop's long deep stretch, pulled at
        # ARM_PULL, filled the bucket a third of the way in and dragged it full for the rest.
        exit_sand = cut(SCOOP_LENGTH, 0)

        def line(travel, below):
            return max(self.entry + (exit_sand - self.entry) * travel / SCOOP_LENGTH - below, self.bottom)

        # (radius, height, bucket floor angle below horizontal [deg], swing [deg]); the teeth lead when it is steep.
        # The transit reaches out above the highest sand, so the way down goes straight onto the entry point.
        task = [
            ("approach", [(far, self.entry + 0.02, 55, 0)]),
            ("penetrate", [(far - 0.02, line(0.02, depth), 45, 0)]),
            ("scoop", [(far - travel, line(travel, (1 - travel / SCOOP_LENGTH) * depth), angle, 0)
                       for travel, _, angle in REAL_SCOOP]),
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
        if start is not None:  # the slew joint is unbounded: dig on the turn nearest where the arm is
            turns = round((start[0] - self._slew0) / (2 * math.pi)) * 2 * math.pi
            self._slew0 += turns
            for _, targets in self.phases:
                for target in targets:
                    target[0] += turns
        # The rest is one joint at a time, as an operator does it: curl the bucket shut and leave it,
        # raise the boom, swing, open the bucket, and go back to the start.
        limits = rig.limits
        curl = guess.copy()
        curl[3] = max(curl[3], min(curl[3] + math.radians(self.teeth(curl)[1] + 75), limits[3, 1] - CURL_SHORT))
        risen = self.teeth(curl)[0][2] + CURL_RISE
        curl[1] = least_squares(lambda boom: self.teeth(np.array((curl[0], boom[0], *curl[2:])))[0][2] - risen,
                                curl[1], bounds=(limits[1, 0], limits[1, 1])).x[0]
        lift = curl.copy()
        carry = rim + 0.20 if dump is None else dump[1] + POUR_ABOVE + carry_above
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
            centre, top, beyond = dump
            towards = centre - base[:2]
            turn = math.degrees(_wrap(math.atan2(towards[1], towards[0]) - self.azimuth))
            swing[0] = self._slew0 + math.radians(turn)
            # Solve the pour (teeth over the middle, floor tipped 60 degrees down), then carry the bucket out there
            # still curled; reaching out curled would ask for an angle the arm cannot hold that far out.
            pour, error = self._solve((float(np.hypot(*towards)) + beyond, top + POUR_ABOVE, 60, turn), swing)
            self.ik_error = max(self.ik_error, error)
            over = pour.copy()
            over[3] = curl[3]
            # Leave the bucket open: the next scoop starts open anyway, and curling it back costs a stroke.
            clear = pour.copy()
            clear[1] = least_squares(lambda boom: self.teeth(np.array((clear[0], boom[0], *clear[2:])))[0][2] - carry,
                                     clear[1], bounds=(limits[1, 0], limits[1, 1])).x[0]
            # No return stroke: the next cycle starts from here with its own transit over the sand.
            self.phases += [("curl", [curl]), ("lift", [lift]), ("swing", [swing]), ("carry", [over]),
                            ("dump", [pour]), ("clear", [clear])]
        if start is not None:
            # One joint at a time again: boom up clear of the sand, swing to the dig heading, then reach out over
            # the dig start; the approach then comes straight down onto the cut.
            high = max(rim if transit is None else transit, peak) + TRANSIT_ABOVE
            q = np.asarray(start, dtype=float).copy()
            probe, _ = self._solve((far, high, 55, 0), q)
            if not self._clear_of_stops(probe):  # come in lower, as far as the sand along the cut allows
                for height in np.linspace(high, peak + TRANSIT_LOW, 6)[1:]:
                    lower, lower_error = self._solve((far, height, 55, 0), q)
                    if lower_error < 0.01 and self._clear_of_stops(lower):
                        high = height
                        break
            lead = []
            rise = max(high, self.teeth(q)[0][2] + RAISE_AT_LEAST)
            low, top = limits[1, 0] + JOINT_MARGIN, limits[1, 1] - JOINT_MARGIN
            boom = least_squares(lambda boom: self.teeth(np.array((q[0], boom[0], *q[2:])))[0][2] - rise,
                                 np.clip(q[1], low, top), bounds=(low, top)).x[0]
            if self.teeth(np.array((q[0], boom, *q[2:])))[0][2] > self.teeth(q)[0][2]:  # never lower in a raise
                q[1] = boom
            lead.append(("raise", [q.copy()]))
            # Reach out with the boom up, and start down as soon as the straight path to the cut's entry clears the
            # sand (EARLY_ANY), the boom lowering gently while the arm and bucket still move (GENTLE_LOWER), as the
            # person does: boom first dipped the half-extended bucket into the sand, arm first arced it up to 0.53 m
            # on far digs. The arm and bucket go straight to their angles for the cut's entry, and the bucket opens on
            # the swing back, as the person's pour runs on into the swing back.
            out = self.phases[0][1][0].copy()
            out[1] = q[1]
            if abs(q[0] - self._slew0) > math.radians(3):
                q[0], q[3] = self._slew0, out[3]
                lead.append(("swing back", [q.copy()]))
            self.phases = [*lead, ("reach", [out]), *self.phases]
        q = self.phases[-1][1][-1]
        self._raise = 1.0 if self.teeth(q + (0, 0.01, 0, 0))[0][2] > self.teeth(q)[0][2] else -1.0
        phases = dict(self.phases)
        # The cut as joint angles from the end of the penetration on, and how far along it each point lies by the arm.
        self._cut = np.array([phases["penetrate"][-1], *phases["scoop"]])
        self._arm_in = np.sign(self._cut[-1, 2] - self._cut[0, 2]) or 1.0
        self._curl = np.sign(self._cut[-1, 3] - self._cut[0, 3]) or 1.0
        along = np.maximum.accumulate((self._cut[:, 2] - self._cut[0, 2]) / (self._cut[-1, 2] - self._cut[0, 2]))
        self._along = along + np.arange(len(along)) * 1e-6  # strictly rising, for np.interp
        self.dumps, self.number = dump is not None, next(_numbers)
        self._high, self._low = np.full(4, PACE), np.full(4, -PACE)
        (self._high if self._raise > 0 else self._low)[1] = self._raise
        (self._high if self._arm_in > 0 else self._low)[2] = self._arm_in
        self.reset()

    def _clear_of_stops(self, pose, margin=JOINT_MARGIN):
        """Whether boom, arm and bucket all keep ``margin`` [rad] from their end stops."""
        limits = self.rig.limits[1:]
        return bool(np.all(pose[1:] > limits[:, 0] + margin) and np.all(pose[1:] < limits[:, 1] - margin))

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
        self.lift_offset, self.reliefs, self.load = 0.0, 0, None
        self._valves = np.zeros(4)
        self._best, self._since = np.inf, 0
        self._strokes = [Stroke(rise, fall) for rise, fall in zip(STROKE_RISE, STROKE_FALL)]
        self._stroke_phase, self._last, self._speed = None, None, np.zeros(4)
        self._relief, self._corner_at, self._aims = False, -1, None

    @property
    def done(self):
        return self.phase >= len(self.phases)

    def command(self, position, ticks=1):
        """Valve demands slew/lift/tilt/tool in [-1, 1] for the current joint angles, ``ticks`` 10 ms steps since
        the last call."""
        if self.done:  # the valves close as they would; the next plan takes them over (DigExpert)
            for stroke in self._strokes:
                stroke.finish()
                stroke.step(0.01 * ticks)
            self._valves = np.array([stroke.value for stroke in self._strokes])
            return self._valves.copy()
        name, targets = self.phases[self.phase]
        digging = name in ("penetrate", "scoop", "curl")
        if ticks and self._last is not None:  # joint speed [rad/s], lightly smoothed
            self._speed = 0.5 * self._speed + 0.5 * (position - self._last) / (0.01 * ticks)
        if ticks:
            self._last = position.copy()
        if name == "scoop":
            # One sweep: the arm pulls in, and the boom and bucket aim at the cut a little ahead of where it has got to.
            share = float(np.clip((position[2] - self._cut[0, 2]) / (self._cut[-1, 2] - self._cut[0, 2]), 0, 1))
            ahead = min(share + SCOOP_LEAD, 1.0)
            planned = np.array([np.interp(ahead, self._along, self._cut[:, joint]) for joint in range(4)])
            last = True
        else:
            planned = targets[self.index]
            last = self.index == len(targets) - 1
        target = planned.copy()
        if digging:
            target[1] += self.lift_offset  # the rest of the cut follows a boom the sand made us raise
        error = target - position
        self.target = target
        self.ticks += ticks
        # A phase that the sand stalls is abandoned after its time budget, so a trial reports the struggle and ends.
        reached = np.abs(error).max() < 0.03
        # Progress while digging is the bucket and arm closing in; a relief raise of the boom is not progress.
        worst = np.abs(np.delete(error, 1) if digging else error).max()
        if name == "scoop":
            full = FULL_ML is not None and (self.load or 0.0) >= FULL_ML
            reached, worst = share > 0.97 or full, 1.0 - share
            if full and share <= 0.97 and self.phases[self.phase + 1][0] == "curl":
                self.phases[self.phase + 1][1][0][2] = position[2]  # curl out where the arm is, not through the rest
        else:
            if self._stroke_phase != self.phase:
                for stroke, value in zip(self._strokes, self._valves):  # from the scoop's valves, without a jump
                    if abs(stroke.value - value) > 1e-9:
                        stroke.adopt(value)
                self._relief = False
                self._plan_strokes(name, target, position)
            moving = self._run_strokes(name, target, position, ticks)
            reached = not moving or (last and self._early(name, target, position))
        if name == "approach":  # down to just over the entry point, whatever the boom angle is by then
            reached = reached or (self.teeth(position)[0][2] <= self.teeth(target)[0][2] + APPROACH_ABOVE
                                  and np.abs(np.delete(error, 1)).max() < 0.05)
        # In the sand a point just past the pit floor cannot be reached; carry on, as an operator would,
        # once the arm has stopped closing in on it for 3 s despite the boom relief.
        self._best, self._since = (worst, 0) if worst < self._best - 0.005 else (self._best, self._since + ticks)
        if name != "scoop" and self._valves[1] * self._raise < -DEAD_VALVE:
            self._since = 0  # a lowering boom takes the arm's and bucket's flow: they are not stuck
        if name in ("penetrate", "scoop", "curl", "ease") and self._since > 300:
            reached = True
            self.stalls += 1
        if reached or self.ticks > (600 + 150 * len(targets)) / PACE:
            self._best, self._since = np.inf, 0
            if name != "scoop" and not reached:  # a timed-out move lets its valves go
                for stroke in self._strokes:
                    stroke.finish()
            if not last and reached:
                self.index += 1
            else:
                if not reached:
                    self.timeouts.append(name)
                self.phase_ticks[name] = self.ticks
                self.phase, self.index, self.ticks = self.phase + 1, 0, 0
            return self.command(position, 0)
        if name != "scoop":
            boom = self._strokes[1]
            room = self._raise * self.lift_offset < RELIEF_MAX
            if digging and self._since > RELIEF_AFTER and room and not self._relief:  # stuck: ease the boom up
                self._relief, self.reliefs = True, self.reliefs + 1
                boom.start(self._raise, max(RELIEF_VALVE, boom.level if boom.sign == self._raise else 0.0))
                boom.free = True
            if self._relief:  # the rest of the move follows the raised boom
                self.lift_offset = self._raise * max(self._raise * (position[1] - planned[1]),
                                                     self._raise * self.lift_offset)
                if self._since <= RELIEF_AFTER or not room:  # moving again, or raised as far as it may
                    self._relief = False
                    if boom.free:
                        boom.fall()
            valves = np.array([stroke.value for stroke in self._strokes])
            if name == "approach" and valves[1] * self._raise > 0:
                valves[1] = 0.0  # never back up on the way down
            self._valves = valves
            return valves.copy()
        # A joint coasts up to a degree after its valve closes. Open the valve just past its dead zone
        # near the target, and once a joint has arrived leave it alone until it is clearly off again;
        # a stiff gain with a tight band made the loaded bucket bounce around every target.
        self._moving = np.abs(error) > np.where(self._moving, 0.01, 0.02)
        valves = np.where(self._moving,
                          np.sign(error) * np.clip(DEAD_VALVE + VALVE_GAIN * np.abs(error), 0, 1), 0.0)
        valves[0] = SLEW_GAIN * error[0]  # the slew has no dead zone
        if name == "scoop":
            follow = np.sign(error) * np.clip(DEAD_VALVE + SCOOP_GAIN * np.abs(error), 0, 1)
            valves[1] = follow[1] if follow[1] * self._raise > 0 else 0.0
            teeth_z = self.teeth(position)[0][2]
            room = teeth_z - self.bottom - FLOOR_EASE + FLOOR_SPAN
            pull = np.clip(room / FLOOR_SPAN, FLOOR_LEAST, 1)
            here = np.array([np.interp(share, self._along, self._cut[:, joint]) for joint in range(4)])
            dive = self.teeth(here)[0][2] - teeth_z  # how far the teeth are under the planned cut
            pull = min(pull, np.clip(1 - (dive - DIVE_FREE) / DIVE_SPAN, DIVE_LEAST, 1))
            valves[2] = self._arm_in * ARM_PULL * pull
        if name == "scoop":
            # The bucket curls as fast as the cut asks for at the arm's present pull, plus a correction: following the
            # curve alone, it shut each time it caught up with the point ahead and opened again 3-4 times a scoop.
            span = self._cut[-1, 2] - self._cut[0, 2]
            pace = max(self._speed[2] / span, 0.0)  # share of the cut per second
            near = [np.interp(min(max(share + step, 0), 1), self._along, self._cut[:, 3]) for step in (-0.03, 0.03)]
            rate = max(self._curl * (near[1] - near[0]) / 0.06, 0.0) * pace  # rad/s
            sign = 0 if self._curl > 0 else 1
            feed = float(np.interp(math.degrees(rate), SPEEDS[3][sign], OPENINGS)) if rate > 1e-4 else 0.0
            valves[3] = self._curl * float(np.clip(feed + SCOOP_GAIN * self._curl * error[3], 0, 1))
        valves = np.clip(valves, self._low, self._high)
        if digging and self._since > RELIEF_AFTER and self._raise * self.lift_offset < RELIEF_MAX:
            if self._since - ticks <= RELIEF_AFTER:
                self.reliefs += 1
            self.lift_offset = self._raise * max(self._raise * (position[1] - planned[1]),
                                                 self._raise * self.lift_offset)
            opening = min(DEAD_VALVE + RELIEF_RAMP * (self._since - RELIEF_AFTER), RELIEF_VALVE)
            valves[1] = self._raise * opening
        elif digging and self._since <= RELIEF_AFTER and self.lift_offset:
            self.lift_offset = self._raise * max(abs(self.lift_offset) - RELIEF_RETURN * ticks, 0.0)
        return self._smooth(valves, ticks)

    def _travel(self, joint, stroke, digging):
        """How far [rad] the joint still goes if its valve starts closing now: the valve's delay at the present
        opening, the rest of the fall, and in the sand scaled by how fast the joint is really moving."""
        if not stroke.active:
            return 0.0
        speeds = joint_speed(joint, stroke.sign, stroke.to_shut())
        travel = float(LAG[joint] * joint_speed(joint, stroke.sign, stroke.value) + speeds.sum() * 0.01)
        table = float(joint_speed(joint, stroke.sign, stroke.value))
        if table > 1e-3 and (digging or stroke.held > 0.1):  # sand or another valve's flow may hold it back
            travel *= float(np.clip(abs(self._speed[joint]) / table, 0.2, 1.5))
        return travel

    def _plan_strokes(self, name, target, position):
        """Start a move: per joint a stroke towards the target where it would not end there anyway."""
        self._stroke_phase, self._corner_at = self.phase, -1
        digging = name in ("penetrate", "scoop", "curl", "ease")
        tolerance = self._tolerance(name)
        aims, self._aims = self._aims, target.copy()
        for joint, stroke in enumerate(self._strokes):
            if aims is None or abs(target[joint] - aims[joint]) > tolerance[joint]:
                stroke.fixes = 0  # a new aim for this joint; the same one keeps its fixes used
            end = position[joint] + stroke.sign * self._travel(joint, stroke, digging)
            off = target[joint] - end
            sign = float(np.sign(off))
            if abs(off) <= tolerance[joint] or (name == "approach" and joint == 1 and sign * self._raise > 0):
                stroke.finish()  # arrives anyway, or would back up on the way down
                continue
            stroke.start(sign, STROKE_LEVEL[joint][0 if sign > 0 else 1])

    def _early(self, name, target, position):
        """Whether the next move may start now: every stroke of this one is closing or would start to within
        EARLY_S, and the corner cut from here to the next target clears the scene (checked every 0.1 s)."""
        if name in SETTLE_FIRST or self.phase + 1 >= len(self.phases) or self.phases[self.phase + 1][0] in (
                "scoop", *LATE_START):
            return False
        digging = name in ("penetrate", "curl", "ease")
        following, goals = self.phases[self.phase + 1]
        tolerance = self._tolerance(following)
        coming = [float(np.sign(goals[0][joint] - position[joint])) if abs(goals[0][joint] - position[joint])
                  > tolerance[joint] else 0.0 for joint in range(4)]
        for joint, stroke in enumerate(self._strokes if name not in EARLY_ANY else ()):
            if stroke.state in ("rise", "hold") and not stroke.free:
                ahead = stroke.sign * (target[joint] - position[joint]) - self._travel(joint, stroke, digging)
                if ahead > abs(self._speed[joint]) * EARLY_S or self._starves(coming, joint, stroke.sign):
                    return False
        if self.corner_clear is None:
            return True
        if self.ticks - self._corner_at < 10 and self._corner_at >= 0:
            return False
        self._corner_at = self.ticks
        return bool(self.corner_clear(position.copy(), goals[0], following))

    def _starves(self, signs, joint, sign):
        """Whether valves opened in directions ``signs`` take the flow of ``joint`` moving in direction ``sign``:
        a lowering boom that of the arm and bucket, the arm pulling in or the bucket curling that of a raising boom."""
        if joint in (2, 3):
            return signs[1] * self._raise < 0
        if joint == 1 and sign == self._raise:
            return signs[2] == self._arm_in or signs[3] == self._curl
        return False

    def _tolerance(self, name):
        tolerance = np.full(4, STROKE_TOLERANCE)
        if name in PRECISE_SLEW:
            tolerance[0] = math.radians(1)
        if name in CARRIED:
            tolerance[3] = math.radians(6)
        elif name == "raise":
            tolerance[3] = math.radians(30)  # leaves the bucket as the pour left it; the swing back opens it
        elif name in RETURNING:
            tolerance[3] = math.radians(5)
        return tolerance

    def _run_strokes(self, name, target, position, ticks):
        """Advance every joint's stroke; whether the move is still under way."""
        remaining = target - position
        tolerance = self._tolerance(name)
        digging = name in ("penetrate", "scoop", "curl", "ease")
        busy = False
        boom = self._strokes[1]
        if not digging and boom.state in ("rise", "hold") and not boom.free and boom.sign * self._raise < 0:
            moving = any(self._strokes[joint].state in ("rise", "hold") for joint in (2, 3))
            wanted = GENTLE_LOWER if moving else STROKE_LEVEL[1][0 if boom.sign > 0 else 1]
            if abs(boom.level - wanted) > 0.01:
                boom.start(boom.sign, wanted)  # from where it is, to the new level
        for joint, stroke in enumerate(self._strokes):
            if stroke.state in ("rise", "hold") and not stroke.free:
                left = stroke.sign * remaining[joint]
                shared = any(abs(other.value) > 0.3 for k, other in enumerate(self._strokes) if k not in (0, joint))
                blocked = (not shared and stroke.held > 0.5
                           and abs(self._speed[joint]) < 0.1 * joint_speed(joint, stroke.sign, stroke.value))
                if left <= self._travel(joint, stroke, digging) or blocked:
                    stroke.fall()
            stroke.step(0.01 * ticks)
            if stroke.state == "done" and abs(remaining[joint]) > tolerance[joint] and stroke.fixes < STROKE_FIXES \
                    and not (name == "approach" and joint == 1 and remaining[joint] * self._raise > 0):
                sign = float(np.sign(remaining[joint]))
                stroke.start(sign, min(STROKE_LEVEL[joint][0 if sign > 0 else 1], FIX_LEVEL[joint]), fix=True)
            if stroke.state in ("rise", "hold") or (name in SETTLE_FIRST and (
                    stroke.state == "fall" or abs(remaining[joint]) > tolerance[joint] and stroke.fixes < STROKE_FIXES)):
                busy = True
        return busy

    def _smooth(self, valves, ticks):
        """Ramp each valve towards its demand; an arm valve opening from shut starts at its dead zone, below which
        the joint does not move anyway."""
        last = self._valves
        opening = (valves * last >= 0) & (np.abs(valves) > np.abs(last))
        step = np.where(opening, VALVE_RISE, VALVE_FALL) * max(ticks, 1)
        start = opening & (np.abs(last) < DEAD_VALVE) & (np.arange(4) > 0)
        last = np.where(start, np.sign(valves) * np.minimum(DEAD_VALVE, np.abs(valves)), last)
        self._valves = last + np.clip(valves - last, -step, step)
        return self._valves.copy()


class FinishScoop(AutoDig):
    """From a bucket that is stuck in the sand with a load in it: ease the boom up while curling shut, then lift.

    For the takeovers: a new plan (AutoDig) would open the bucket over another spot and lose the load."""

    def __init__(self, rig, position):
        """``position``: the joint angles [rad] it is stuck at."""
        from scene_sand import BUCKET_PATH, CUT_EDGE, DEPTH, PIT_CENTER, rim_height

        self.rig, self.bucket, self.edge = rig, BUCKET_PATH, CUT_EDGE
        rim, limits = float(rim_height(PIT_CENTER)), rig.limits
        self.rim, self.bottom = rim, rim - DEPTH + FINISH_CLEAR
        stuck = np.asarray(position, dtype=float)
        shut = stuck[3] + math.radians(self.teeth(stuck)[1] + 75)
        shut = max(stuck[3], min(shut, limits[3, 1] - CURL_SHORT))

        def height(boom, tool):
            return self.teeth(np.array((stuck[0], boom, stuck[2], tool)))[0][2]

        def boom_for(wanted, tool):
            return least_squares(lambda boom: height(boom[0], tool) - wanted, stuck[1],
                                 bounds=(limits[1, 0], limits[1, 1])).x[0]

        self._raise = 1.0 if height(stuck[1] + 0.01, stuck[3]) > height(stuck[1], stuck[3]) else -1.0
        # The teeth swing down and then up as the bucket curls: raise the boom by what keeps all of that off the floor,
        # and by FINISH_RAISE at least.
        booms = [stuck[1], boom_for(height(stuck[1], stuck[3]) + FINISH_RAISE, stuck[3]),
                 *(boom_for(self.bottom, tool) for tool in np.linspace(stuck[3], shut, 12)
                   if height(stuck[1], tool) < self.bottom)]
        curl = stuck.copy()
        curl[1], curl[3] = self._raise * max(self._raise * boom for boom in booms), shut
        eased = stuck.copy()
        eased[1] = curl[1]
        lift = curl.copy()
        lift[1] = boom_for(rim + 0.20, shut)
        self.phases, self.ik_error = [("ease", [eased]), ("curl", [curl]), ("lift", [lift])], 0.0
        self._curl = 1.0 if shut >= stuck[3] else -1.0
        self.dumps, self.number = False, next(_numbers)
        self._high, self._low = np.full(4, PACE), np.full(4, -PACE)
        (self._high if self._raise > 0 else self._low)[1] = self._raise
        self.reset()


def container_top(stage):
    """Centre xy and top height of the container's world bounding box."""
    from pxr import Usd, UsdGeom

    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
        stage.GetPrimAtPath(CONTAINER)).ComputeAlignedRange()
    low, high = np.array(box.GetMin()), np.array(box.GetMax())
    return (low[:2] + high[:2]) / 2, float(high[2]), low[:2], high[:2]


def apart(a, b, gap):
    """Whether two convex outlines (corners in order) are at least ``gap`` from each other along some edge's normal."""
    for corners in (a, b):
        edges = np.roll(corners, -1, axis=0) - corners
        normals = np.stack((edges[:, 1], -edges[:, 0]), axis=1) / np.linalg.norm(edges, axis=1)[:, None]
        along_a, along_b = a @ normals.T, b @ normals.T
        if np.any(np.maximum(along_b.min(0) - along_a.max(0), along_a.min(0) - along_b.max(0)) >= gap):
            return True
    return False


def outline(stage, path):
    """Convex outline from above of everything drawn under ``path``, in the stage's frame [m]."""
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull

    cache, points = UsdGeom.XformCache(), []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh) and (own := UsdGeom.Mesh(prim).GetPointsAttr().Get()):
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            points.append(np.asarray(own) @ matrix[:3, :2] + matrix[3, :2])
    points = np.concatenate(points)
    return points[ConvexHull(points).vertices]


def turned(corners, pivot, yaw_deg, shift):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return (corners - pivot) @ np.array(((c, s), (-s, c))) + pivot + shift


def dig_sites(rig, height_at, *, margin=0.07):
    # margin: WALL_CLEARANCE, plus the bucket's 1 cm beyond BUCKET_HALF_WIDTH and SIDE_MARGIN's 2.5 cm at full reach,
    # so the plan check does not have to reject the swaths along the walls one by one.
    """Candidate scoops (azimuth, start radius, sand above the floor along the swath [m]), fullest first."""
    from scene_sand import DEPTH, PIT_SIZE, local_xy, rim_height

    base = rig.base[:3, 3]
    sites = []
    for azimuth in np.radians(np.arange(-40.0, 45.1, 2.5)):
        heading = np.array((math.cos(azimuth), math.sin(azimuth)))
        side = np.array((-heading[1], heading[0]))
        for far in np.arange(0.40, 0.901, 0.02):  # wide enough for every machine placement; IK drops the rest
            along = far - np.linspace(0, SCOOP_LENGTH, 10)
            points = (base[:2] + along[:, None, None] * heading + np.linspace(-1, 1, 3)[None, :, None]
                      * BUCKET_HALF_WIDTH * side).reshape(-1, 2)
            if np.any(np.abs(local_xy(points)) > PIT_SIZE / 2 - margin):
                continue
            sand = np.mean(height_at(points) - (rim_height(points) - DEPTH))
            sites.append((float(azimuth), float(far), float(sand)))
    return sorted(sites, key=lambda site: -site[2])


def near_walls(points, clearance=WALL_CLEARANCE):
    """Whether any link point (pit-local x, y, height over the rim) [m] low enough to meet the basin is within
    ``clearance`` of its walls or rim; points deep inside, on the floor or well outside are fine."""
    from basin_contact import _INNER, _OUTER

    side = np.abs(points[:, :2])
    inside = np.all(side < _INNER - clearance, axis=1)
    outside = np.any(side > _OUTER + clearance, axis=1)
    return bool(np.any((points[:, 2] < clearance) & ~inside & ~outside))


def bucket_grains(sand):
    """Indices of the moving grains inside the bucket."""
    from scene_sand import _CAVITY, HALF_WIDTH

    soil = sand.soil
    active = np.flatnonzero(soil.active)
    local = (np.c_[soil.positions[active], np.ones(len(active))]
             @ np.linalg.inv(np.asarray(sand.previous_transform)))[:, :3]
    inside = (np.abs(local[:, 0]) <= HALF_WIDTH) & (local[:, 1:] @ _CAVITY[:, :2].T + _CAVITY[:, 2] <= 0).all(axis=1)
    return active[inside]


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
        # Extras for collection, off unless vary() is called; their own generator, so the scenes stay the same.
        self.extra, self.starts, self.empties, self.collecting = np.random.default_rng((seed or 0, 99)), 0.0, 0.0, False
        self.home = worker.motion.initial.copy()
        self.redigs = self.tries = self.vanished = 0
        self.vanish, self.segments, self.segment, self._of = None, [], None, None
        self.wide, self.clean, self.takes_per_pit, self.take, self.spot = False, False, 1, 1, None
        self.digs = []  # this episode's: [azimuth deg, start radius cm, sand along the swath cm, load ml]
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

    def _draw_lights(self):
        from pxr import Sdf

        lights, height = {}, None
        for path in LIGHTS:
            shift = self.rng.uniform(*RANGES["light_shift_m"], 3)
            # The wide light is an opaque panel, stored at the same height as the small one: keep that one below it, or
            # it lights nothing and the sand goes dark.
            height = shift[2] = shift[2] if height is None else height - 0.01
            scale = self.rng.uniform(*RANGES["light_intensity"])
            kelvin = self.rng.uniform(*RANGES["light_temperature_k"])
            self._place(path, shift, 0.0)
            prim = self.stage.GetPrimAtPath(path)
            prim.GetAttribute("inputs:intensity").Set(self.intensity[path] * scale)
            prim.CreateAttribute("inputs:enableColorTemperature", Sdf.ValueTypeNames.Bool).Set(True)
            prim.CreateAttribute("inputs:colorTemperature", Sdf.ValueTypeNames.Float).Set(kelvin)
            lights[path.rsplit("/", 1)[1]] = {"shift_m": shift.round(3).tolist(), "intensity": round(scale, 3),
                                              "temperature_k": round(kelvin)}
        return lights

    def randomize(self):
        """Draw this episode's scene; the sand is drawn by SandController's own seed on its reset."""
        draw = {name: self.rng.uniform(low, high) for name, (low, high) in RANGES.items()}
        draw["command_delay_ticks"] = int(self.rng.integers(RANGES["command_delay_ticks"][0],
                                                            RANGES["command_delay_ticks"][1] + 1))
        # Each range alone is reachable, but a machine moved back and away with the container pushed out is not:
        # draw the two placements again until the pour is within the arm's comfortable reach.
        for _ in range(100):
            if self.wide:
                self._draw_wide(draw)
            machine = (draw["machine_shift_x_m"], draw["machine_shift_y_m"], draw["machine_shift_z_m"])
            shift = draw["container_shift"] if self.wide else self.rng.uniform(*RANGES["container_shift_m"], 2)
            container = (*shift, 0.0)
            self._place(MACHINE, machine, draw["machine_yaw_deg"])
            self._place(CONTAINER, container, draw["container_yaw_deg"])
            self.rig.refresh_base()
            if (np.hypot(*(container_top(self.stage)[0] - self.rig.base[:2, 3])) + self._beyond() <= MAX_POUR_REACH
                    and (not self.wide or self._pour_is_clear())):
                break
            for name in ("machine_shift_x_m", "machine_shift_y_m", "machine_yaw_deg", "container_yaw_deg"):
                draw[name] = self.rng.uniform(*RANGES[name])
        else:
            raise RuntimeError("No machine and container placement puts the container within reach")
        lights = self._draw_lights()
        self.rig.refresh_base()
        self._see_colliders()
        self.worker.delay, self.worker.noise = draw["command_delay_ticks"], draw["command_noise"]
        self.sampled = {"scene": {
            "machine_shift_m": np.round(machine, 4).tolist(), "machine_yaw_deg": round(draw["machine_yaw_deg"], 2),
            "container_shift_m": np.round(container[:2], 3).tolist(),
            "container_yaw_deg": round(draw["container_yaw_deg"], 2), "lights": lights,
            "command_delay_ms": draw["command_delay_ticks"] * 10, "command_noise": round(draw["command_noise"], 4),
            "pace": PACE, "cycles": self.cycles, **({"take": self.take} if self.takes_per_pit > 1 else {})}}
        self._draw_start()

    def vary(self, starts=0.0, empties=0.0, wide=False, clean=False, takes_per_pit=1):
        """For collection: the share of episodes that start in a drawn pose, always with the bucket open. Episodes are
        then kept by segment (see _mark). Loads that vanished on the way (``empties``) showed the empty-bucket check,
        which is off. ``wide``: container and machine anywhere they fit. ``clean``: dig a spot empty, then move on.
        ``takes_per_pit``: so many episodes in a row go on with the sand the last one left, the container emptied."""
        if empties:
            raise ValueError("vanishing loads belong to the empty-bucket check, which is off since 2026-12-21")
        self.starts, self.collecting = float(starts), True
        self.wide, self.clean, self.takes_per_pit = bool(wide), bool(clean), int(takes_per_pit)
        if self.wide:
            from pxr import UsdGeom

            self.outlines = {path: outline(self.stage, path) for path in OBSTACLES}
            for path, prim in ((MACHINE, MACHINE + "/lower_carriage"), (CONTAINER, CONTAINER)):
                self._place(path, (0.0, 0.0, 0.0), 0.0)
                pivot = UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))
                self.outlines[path] = outline(self.stage, prim), np.array(pivot.ExtractTranslation())[:2]
            self.randomize()
        else:
            self._draw_start()

    def _draw_wide(self, draw):
        """Machine and container placements for ``wide``, drawn until both stand clear on their floors."""
        machine, machine_pivot = self.outlines[MACHINE]
        container, pivot = self.outlines[CONTAINER]
        others = [*(self.outlines[path] for path in OBSTACLES), STONES]
        while True:
            for name in ("machine_shift_x_m", "machine_shift_y_m"):
                draw[name] = self.rng.uniform(*RANGES[name])
            draw["machine_yaw_deg"] = self.rng.uniform(*WIDE_MACHINE_YAW_DEG)
            stands = turned(machine, machine_pivot, draw["machine_yaw_deg"],
                            (draw["machine_shift_x_m"], draw["machine_shift_y_m"]))
            if np.all(stands > PLATFORM_LOW) and np.all(stands < PLATFORM_HIGH):
                break
        while True:
            any_way = self.rng.random() < ANY_WAY_ROUND
            yaw = self.rng.uniform(-180.0, 180.0) if any_way else self.rng.uniform(*WIDE_CONTAINER_YAW_DEG)
            centre = self.rng.uniform((-0.29, 0.50), (0.20, 0.83))
            stands = turned(container, pivot, yaw, 0.0)
            shift = centre - (stands.min(0) + stands.max(0)) / 2
            stands = stands + shift
            if (np.all(stands > ROOM_LOW) and np.all(stands < ROOM_HIGH)
                    and all(apart(stands, other, CONTAINER_GAP) for other in others)):
                draw["container_yaw_deg"], draw["container_shift"], self.container_yaw = yaw, shift, yaw
                return

    def _see_colliders(self):
        """Take the container's new place into the arm's hard stops and the plan checks."""
        contact = self.worker.motion.contact
        if contact is not None:
            from world_contact import WorldColliders

            contact.obstacles = WorldColliders(self.stage)

    def _pour_is_clear(self):
        """Whether the arm can bring a bucket from a level pit over the container and back without touching anything:
        beside the truck there is not always room."""
        if self.worker.motion.contact is None:
            return True
        self._see_colliders()
        centre, top, *_ = container_top(self.stage)
        for carry_above in CARRY_ABOVE:
            plan = AutoDig(self.rig, dump=(centre, top, self._beyond()), carry_above=carry_above)
            poses = [(name, q) for name, targets in plan.phases for q in targets]
            while poses[0][0] != "lift":
                poses.pop(0)
            if plan.ik_error < 0.01 and self._path_clear([*poses, poses[0]]):
                return True
        return False

    def _beyond(self):
        """How far beyond the container's centre the teeth stop: less where it is turned and shorter from here."""
        if not self.wide:
            return POUR_BEYOND
        half = np.ptp(self.outlines[CONTAINER][0], axis=0) / 2
        towards = container_top(self.stage)[0] - self.rig.base[:2, 3]
        along = math.atan2(towards[1], towards[0]) - math.radians(self.container_yaw)
        reach = min(half[0] / max(abs(math.cos(along)), 1e-6), half[1] / max(abs(math.sin(along)), 1e-6))
        return POUR_BEYOND * min(1.0, reach / half[1])

    def _draw_start(self):
        """The joint angles the next episode starts from: the saved pose, or a drawn one clear of everything."""
        from scene_sand import BUCKET_PATH, CUT_EDGE, PIT_CENTER, PIT_SIZE, rim_height

        motion = self.worker.motion
        motion.initial = self.home.copy()
        self.sampled["scene"]["start"] = "home"
        if not self.starts or self.extra.random() >= self.starts or motion.contact is None:
            return
        low, high = self.rig.limits[1:, 0] + JOINT_MARGIN, self.rig.limits[1:, 1] - JOINT_MARGIN
        # Never curled: a curled empty bucket on its way showed "turn back and open it", and on the real machine v4 did
        # that with full buckets in 18 of 49 swings (2026-12-23).
        high[2] = self.rig.limits[3, 1] - START_OPEN
        base = self.rig.base[:3, 3]
        towards = container_top(self.stage)[0] - base[:2]
        bin_at = math.degrees(math.atan2(towards[1], towards[0]))
        headings = sorted((-40.0, 40.0, bin_at + math.copysign(10, bin_at)))
        for _ in range(400):
            q = np.array((self.home[0] + self.extra.uniform(-math.pi, math.pi), *self.extra.uniform(low, high)))
            matrix = self.rig.world_transforms(q)[BUCKET_PATH]
            teeth = matrix[:3, :3] @ CUT_EDGE + matrix[:3, 3] - base
            if not headings[0] <= math.degrees(math.atan2(teeth[1], teeth[0])) <= headings[-1]:
                continue
            points = list(motion.contact._points(q).values())
            over = [basin[np.all(np.abs(basin[:, :2]) < PIT_SIZE / 2 + 0.03, axis=1), 2] for _, basin in points]
            if any(len(z) and z.min() < START_OVER_RIM for z in over):
                continue
            if self.wide and any(np.any(world[:, :2] < (-np.inf, ROOM_LOW[1])) or np.any(world[:, :2] > ROOM_HIGH)
                                 for world, _ in points):
                continue  # through a glass panel
            if self.wide:  # and with a clear way to the pit, past the container and the truck
                way = AutoDig(self.rig, start=q, transit=float(rim_height(PIT_CENTER))).phases
                way = [(name, target) for name, targets in way[:3] for target in targets if name in TRANSIT]
                if not self._path_clear([("start", q), *way]):
                    continue
            if any(near_walls(basin) or motion.contact.obstacles.hits(world, world, OBJECT_CLEARANCE)
                   for world, basin in points):
                continue
            motion.initial = q
            self.sampled["scene"]["start"] = {"joints_deg": np.degrees(q).round(1).tolist()}
            return

    def load_ml(self):
        """Sand in the bucket [ml]."""
        return float(self.sand.soil.volumes[bucket_grains(self.sand)].sum()) * 1e6

    def _new_segment(self, stage, *, join=True, keep=True):
        self.segments.append({"id": len(self.segments), "stage": stage, "join": join, "keep": keep})
        self.segment = self.segments[-1]["id"]

    def _spoil(self, plan, stages, why):
        """Leave these stages of a plan out of the training data."""
        for segment in self.segments:
            if segment.get("plan") == plan.number and segment["stage"] in stages:
                segment.update(keep=False, why=why)

    def _mark(self, timeouts):
        """Number the part of the cycle this command belongs to. Training keeps the parts with ``keep``; one that does
        not ``join`` the part before it, or follows one left out, starts a training episode of its own."""
        plan = self.plan
        stage = "carry" if plan.done else STAGES.get(plan.phases[plan.phase][0], "carry")
        if len(plan.timeouts) > timeouts and self.segments:
            self.segments[-1].update(keep=False, why="timeout")
        if self._of != (plan.number, stage):
            self._of = plan.number, stage
            self._new_segment(stage, keep=not getattr(plan, "unclear", False))
            self.segments[-1]["plan"] = plan.number

    def drive(self, position, ticks):
        """The current plan's next command, planning when there is none. A scoop that came up nearly empty is carried
        like any other; only its dig is left out of the training data."""
        if self.plan is None:
            self.plan, self._weighed = self._plan(), False
            if getattr(self, "_finished", None) is not None:  # take over the valves the last cycle left closing
                self.plan._valves = self._finished._valves.copy()
                self._finished = None
        plan = self.plan
        if plan.phases[plan.phase][0] == "swing" and not self._weighed:
            self._weighed = True
            load = self.load_ml()
            self.digs[-1].append(round(load))
            if load < EMPTY_BELOW_ML:
                self._spoil(plan, ("dig",), "came up empty")
        timeouts = len(plan.timeouts)
        if FULL_ML is not None and plan.phases[plan.phase][0] == "scoop":
            plan.load = self.load_ml()
        command = plan.command(position, ticks)
        self._mark(timeouts)
        return command

    def container_ml(self):
        """Sand resting in the container plus grains above its floor footprint [ml]."""
        _, top, low, high = container_top(self.stage)
        soil = self.sand.soil
        if self.wide:  # a box turned any way: count in its own frame, not what lies beside its corners
            from pxr import UsdGeom

            corners, pivot = self.outlines[CONTAINER]
            shift = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(
                self.stage.GetPrimAtPath(CONTAINER)).ExtractTranslation())[:2] - pivot
            points = soil.state.particle_q.numpy()
            points = points[points[:, 2] < top + 0.05, :2]
            local = turned(points - shift, pivot, -self.container_yaw, 0.0)
            inside = np.all((local > corners.min(0)) & (local < corners.max(0)), axis=1)
            return 1e6 * float(inside.sum()) * soil.particle_volume
        if self.sand.backend != "pbd":
            return 1e6 * soil.volume_inside((*low[:2], -np.inf), (*high[:2], top + 0.05))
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
        height, height_at = soil.height, self._height_at()
        from scene_sand import PIT_SIZE, local_xy

        pit = np.all(np.abs(local_xy(np.stack((soil.cx, soil.cy), axis=-1))) < PIT_SIZE / 2, axis=-1)
        transit = float(height[pit].max())
        start = self.worker.motion.position.copy()
        centre, top, *_ = container_top(self.stage)
        sites = dig_sites(self.rig, height_at)
        # Some variety: one of the fullest few swaths, not always the fullest; then the rest, fullest first.
        order = [*self.rng.permutation(min(4, len(sites))), *range(4, len(sites))]
        if self.clean:
            order = self._next_spot(sites)
        fallback = None
        for index in order:
            azimuth, far, sand = sites[index]
            for carry_above in CARRY_ABOVE:
                plan = AutoDig(self.rig, height_at, azimuth=azimuth, far=far, dump=(centre, top, self._beyond()),
                               carry_above=carry_above, start=start, transit=transit)
                if plan.ik_error >= 0.01:
                    break
                if self._collision_free(plan, height_at):
                    plan.corner_clear = lambda a, b, name, height_at=height_at: self._path_clear(
                        [("start", a), (name, b)], height_at, loaded=name in ("swing", "carry"))
                    if self.spot is None or abs(azimuth - self.spot) > SPOT_WIDTH:
                        self.spot = azimuth
                    self.digs.append([round(math.degrees(azimuth), 1), round(100 * far), round(100 * sand, 1)])
                    return plan
                fallback = fallback or plan
        if fallback is None:
            raise RuntimeError("No reachable dig site in the pit")
        self.unclear_plans += 1
        fallback.unclear = True
        self.digs.append([None, None, None])
        return fallback

    def _next_spot(self, sites):
        """The order to try ``sites`` in (fullest first) when digging one spot empty: this spot while it holds enough,
        else any of about the fullest ones, and the rest only if none of those can be reached."""
        sand = np.array([site[2] for site in sites])
        first = []
        if self.spot is not None:
            first = [i for i, site in enumerate(sites) if abs(site[0] - self.spot) < SPOT_WIDTH and sand[i] >= CLEANED]
        if not first:
            self.spot = None
            first = self.rng.permutation(np.flatnonzero(sand >= NEXT_SPOT * sand[0])).tolist()
        return [*first, *(i for i in range(len(sites)) if i not in set(first))]

    def _height_at(self):
        """The sand's height now, as a function of stage xy."""
        soil, height = self.sand.soil, self.sand.soil.height.copy()

        def height_at(xy):
            index = np.clip(((np.asarray(xy) - soil.origin) / soil.cfg.cell).astype(int), 0, soil.n - 1)
            return height[index[..., 1], index[..., 0]]

        return height_at

    def _exhausted(self):
        """Whether the pit has nothing left worth a scoop: the last one already found too little, although the fullest
        swaths are tried first (sand by the walls and the front edge can be out of reach), or there is none anywhere."""
        last = self.digs[-1][2] if self.digs else None
        return (last is not None and last < 100 * EXHAUSTED
                or dig_sites(self.rig, self._height_at())[0][2] < EXHAUSTED)

    def _collision_free(self, plan, height_at=None):
        """Whether every planned move, also slewed SIDE_MARGIN either way, clears the pit's rim and floor and the
        world's collision meshes (truck, container, ...), the same hard stops the machine meets, and keeps
        WALL_CLEARANCE from the pit walls and OBJECT_CLEARANCE from the world's colliders."""
        return self._path_clear([("start", self.worker.motion.position.copy()),
                                 *((name, q) for name, targets in plan.phases for q in targets)], height_at)

    def _path_clear(self, poses, height_at=None, loaded=False):
        """_collision_free for the straight joint paths between ``poses`` [(phase name, joint angles)]; ``loaded``: the
        whole path carries a full bucket, LOADED_CLEARANCE above the sand."""
        contact = self.worker.motion.contact
        if contact is None:
            return True
        path, travel, leaving = [], [], []
        # In steps of about a tick's travel: limit pads a step by its length.
        for (_, a), (name, b) in zip(poses, poses[1:]):
            steps = max(1, math.ceil(np.abs(b - a).sum() / 0.02))
            path += [a + (b - a) * k / steps for k in range(steps)]
            # Travel over the sand must stay above it; the raise lifts out of wherever the arm stood.
            travel += [(loaded or name in ("swing back", "reach", "approach")) and k > 0 for k in range(steps)]
            leaving += [name == "raise"] * steps  # rising from where the last cycle poured
        path.append(poses[-1][1])
        travel.append(False)
        leaving.append(False)
        if height_at is not None:
            for q, over in zip(path, travel):
                if over and any(np.any(world[:, 2] < height_at(world[:, :2]) + (LOADED_CLEARANCE if loaded else
                                                                                 SAND_CLEARANCE))
                                for world, _ in contact._points(q).values()):
                    return False
        for side in (0.0, -SIDE_MARGIN, SIDE_MARGIN):
            shifted = [q + (side, 0, 0, 0) for q in path]
            if any(not np.allclose(contact.limit(a, b), b) for a, b in zip(shifted, shifted[1:])):
                return False
            for q, rising in zip(shifted, leaving):
                if rising:
                    continue
                points = contact._points(q).values()
                if any(near_walls(basin) or contact.obstacles.hits(world, world, OBJECT_CLEARANCE)
                       for world, basin in points):
                    return False
        return True

    def __call__(self):
        """(valve command, reset) for this frame, like Gamepad.read; resets go through ``requests``."""
        position, steps = self.worker.motion.position, self.worker.motion.steps
        ticks, self.steps = (0 if self.steps is None else steps - self.steps), steps
        if self.waiting:  # the first frame of an episode only resets the scene; plan on the new sand
            self.waiting, self._finished = False, None
            self.start_ml = None
            self.segments, self._of = [], None
            self._new_segment("start")
            return np.zeros(4), False
        if self.start_ml is None:
            self.start_ml = self.container_ml()
        command = self.drive(position, ticks)
        if not self.plan.done:
            return command, False
        self.timeouts += self.plan.timeouts
        self.stalls += self.plan.stalls
        self.reliefs += self.plan.reliefs
        self._finished, self.plan, self.cycle = self.plan, None, self.cycle + 1
        empty = self.clean and self._exhausted()
        if self.cycle < self.cycles and not empty:
            return command, False
        poured = self.container_ml() - self.start_ml
        self.result = {"container_ml": round(poured, 1), "timeouts": self.timeouts, "stalls": self.stalls,
                       "boom_reliefs": self.reliefs, "unclear_plans": self.unclear_plans, "redigs": self.redigs,
                       "vanished": self.vanished, "digs": self.digs}
        self.digs = []
        if self.collecting:
            self.result["segments"] = [{k: v for k, v in s.items() if k != "plan"} for s in self.segments]
        # A cycle with no clear plan may have scraped a wall, so its episode is not kept either.
        clean = not self.timeouts and not self.unclear_plans
        kept = any(s["keep"] and s["stage"] != "start" for s in self.segments) if self.collecting else clean
        self.requests.append("keep" if poured > 50.0 * self.cycle and kept else "discard")
        # The next take goes on in the same pit, as after emptying the container; the sand's reset takes it over.
        self.sand.keep_pit = self.take < self.takes_per_pit and not empty
        self.take, self.spot = self.take + 1 if self.sand.keep_pit else 1, None
        self.redigs = self.vanished = 0
        self.cycle, self.timeouts, self.stalls, self.reliefs, self.unclear_plans = 0, [], 0, 0, 0
        self.waiting = True
        self.randomize()
        return np.zeros(4), False

