"""Play the real drive's dig strokes in the sim's sand and compare how much the sand slows each joint.

    /home/joel/IsaacLab/.venv/bin/python loop/tools/real_strokes.py record --out FILE.npz
    /home/joel/IsaacLab/.venv/bin/python loop/tools/real_strokes.py fit FILE.npz

``record`` lays the real height map from before each stroke into the pit and moves the bucket along the real path, so
the sand sees the real depth and speed. The valve model gets the real commands and says how fast the arm would move
without sand. The cutting load and the rest of the sand's load are stored apart, for cut_resistance 1 and gains 1.
``fit`` then applies the sim's load gate with any settings. ``replay --arm G`` instead lets the sim arm drive itself
through each stroke with the real commands, in sand with load_arm G, and prints how far each joint got. Slew angles are only used within a stroke, where their
drift does not matter; the stroke is turned into the middle of the pit.
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "loop/tools")]
REAL = Path("/data/datasets/human-driving-demo001")
MAPS = Path("/data/datasets/human-driving-demo001-maps/cabin-arm-fused/heightmaps")
OFFSET = np.array([0, 0, -0.02813, 0.00355])  # real joint angles to the sim's [rad]
JOINTS = ("slew", "lift", "tilt", "scoop")
ENTER, LEAVE, SHORTEST = 0.01, -0.01, 0.5  # a stroke: teeth this deep [m], until this far out, at least this long [s]


def real_episodes():
    for number, path in enumerate(sorted(REAL.glob("episode-*.ready"))):
        rows = [json.loads(line) for line in open(path / "samples.jsonl")]
        rows = [r for r in rows if "frame_index" in r]
        surface = np.concatenate([np.load(f)["surround_mm"] for f in sorted(glob.glob(f"{MAPS}/episode-{number:03d}/*.npz"))])
        n = min(len(rows), len(surface))
        rows = rows[:n]
        yield {"t": np.array([r["sample_ns"] for r in rows]) / 1e9,
               "q": np.unwrap([r["status"]["angles_rad"] for r in rows], axis=0) + OFFSET,
               "command": np.array([r["requested_action"][:4] for r in rows]),
               "teeth": np.array([r["status"]["fk_xyz_m"] for r in rows]), "surface": surface[:n]}


def depth_of(episode):
    surface, teeth = episode["surface"], episode["teeth"]
    i, j = (np.clip(((0.8 - teeth[:, k]) / 0.01).astype(int), 0, 159) for k in (0, 1))
    height = surface[np.arange(len(teeth)), i, j].astype(float)
    height[height == -32768] = np.nan
    return height / 1000 - teeth[:, 2]


def strokes_of(depth, t):
    found, k = [], 0
    while k < len(depth):
        if depth[k] > ENTER:
            a = k
            while a > 0 and not depth[a] < LEAVE:
                a -= 1
            while k < len(depth) - 1 and not depth[k] < LEAVE:
                k += 1
            if np.sum(depth[a:k] > ENTER) / 30 >= SHORTEST:
                found.append((a, k))
        k += 1
    return found


def record(args):
    from pxr import Gf, Usd
    from scene_sand import BUCKET_PATH, CUT_EDGE, DEPTH, PIT_CENTER
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from weak_digs import Session

    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    for path in ("/World/excavator_bucket", "/World/container"):
        stage.Load(path)
    stage.SetEditTarget(stage.GetSessionLayer())
    session = Session(stage, 1, backend=args.soil_backend)
    sand, rig, motion = session.sand, session.rig, session.motion
    soil, feedback, DT = sand.soil, sand.feedback, session.DT
    replay = args.what == "replay"
    if replay:
        sand.set_soil(**{**sand.config["soil"], "load_arm": args.arm, "min_soil_speed": args.least})
        motion.contact = None
    else:
        sand.set_soil(**{**sand.config["soil"], "cut_resistance": 1.0, "load_slew": 1.0, "load_boom": 1.0,
                         "load_arm": 1.0, "load_bucket": 1.0})
        motion.contact = motion.soil_gate = None  # the free motion; the gate is applied in ``fit``
    base = rig.base[:3, 3]

    def teeth(q):
        matrix = rig.world_transforms(q)[BUCKET_PATH]
        return matrix[:3, :3] @ CUT_EDGE + matrix[:3, 3] - base

    parts, cutting = {"cut": np.zeros((2, 3)), "rest": np.zeros((2, 3))}, sand._cutting_wrench

    def cutting_wrench(*values):
        parts["new"] = cutting(*values)
        return parts["new"]

    def update(wrench, sampled_at):
        for name, value in (("cut", parts["new"]), ("rest", wrench - parts["new"])):
            parts[name] = parts[name] + 0.3 * (value - parts[name])  # as SoilLoad.update smooths it

    def quiet():
        parts.update(cut=np.zeros((2, 3)), rest=np.zeros((2, 3)))

    if not replay:
        sand._cutting_wrench, feedback.update, feedback.reset = cutting_wrench, update, quiet
    travels = []
    out = {k: [] for k in ("stroke", "t", "q", "command", "free", "cut", "rest", "depth")}
    number, heading_of = 0, lambda p: np.arctan2(p[..., 1], p[..., 0])
    for episode in real_episodes():
        depth, t = depth_of(episode), episode["t"]
        for a, b in strokes_of(np.nan_to_num(depth, nan=-1.0), t):
            q = episode["q"][a:b + 1].copy()
            zero = np.array([0.0, *q[0, 1:]])
            sense = np.sign(heading_of(teeth(zero + [0.1, 0, 0, 0])) - heading_of(teeth(zero)))
            real_heading = np.unwrap(heading_of(episode["teeth"][a:b + 1]))
            turn = heading_of(PIT_CENTER - base[:2]) - np.median(real_heading)
            q[:, 0] = [sense * (h + turn - heading_of(teeth(np.array([0.0, *p[1:]])))) for h, p in zip(real_heading, q)]
            sim_teeth = np.array([teeth(p) for p in q])
            real_teeth = episode["teeth"][a:b + 1]
            lift = np.median(sim_teeth[:, 2] - real_teeth[:, 2])
            radius = np.median(np.hypot(*sim_teeth[:, :2].T) - np.hypot(*real_teeth[:, :2].T))
            # The real surface, turned with the stroke and set at the same depth over the sim's teeth.
            surface = episode["surface"][a].astype(float) / 1000
            unknown = episode["surface"][a] == -32768
            surface = gaussian_filter(surface[tuple(distance_transform_edt(unknown, return_indices=True)[1])], 1)
            x, y = soil.cx - base[0], soil.cy - base[1]
            x, y = np.cos(turn) * x + np.sin(turn) * y, -np.sin(turn) * x + np.cos(turn) * y
            i, j = (np.clip(((0.8 - v) / 0.01).astype(int), 0, 159) for v in (x, y))
            top = surface[i, j] + lift + base[2]
            floor = np.median(soil.base[soil.block]) if hasattr(soil, "block") else -DEPTH
            rig_pose = lambda p: Gf.Matrix4d(*rig.world_transforms(p)[BUCKET_PATH].T.astype(float).ravel())
            if not replay:
                soil.reset(top=top)
            sand._carry, sand.previous_transform = 0.0, rig_pose(q[0])
            quiet()
            motion.initial = q[0].copy()
            motion.reset()
            times = t[a:b + 1] - t[a]
            ticks = int(times[-1] / DT)
            frame = 0
            if replay:
                # Drift between sim and real poses grows with time, so a stroke is replayed for at most 2 s.
                inside = int(np.argmax(depth[a:b + 1] > ENTER))  # start in the air just before the teeth go in
                first = max(inside - 15, 0)
                soil.reset(top=top)
                sand._carry, sand.previous_transform = 0.0, rig_pose(q[first])
                feedback.reset()
                motion.initial = q[first].copy()
                motion.reset()
                offset, duration, previous = times[first], min(times[-1] - times[first], 2.5), 0
                for k in range(int(duration / DT)):
                    now = offset + (k + 1) * DT
                    command = episode["command"][a + int(np.searchsorted(times, now - DT, side="right")) - 1]
                    pose = motion.step(np.clip(command, -1, 1).astype(np.float32))
                    tick = int((k + 1) * DT * 30 + 1e-6)
                    if tick > previous:
                        sand.update((tick - previous) / 30, rig_pose(pose), publish=False)
                        previous = tick
                    if k == 49:
                        begun = pose.copy()
                real_at = lambda now: np.array([np.interp(now, times, q[:, c]) for c in range(4)])
                travels.append((np.degrees(pose - begun), np.degrees(real_at(offset + duration) - real_at(offset + 0.5))))
                number += 1
                continue
            for k in range(ticks):
                now = (k + 1) * DT
                pose = np.array([np.interp(now, times, q[:, c]) for c in range(4)])
                command = episode["command"][a + int(np.searchsorted(times, now - DT, side="right")) - 1]
                motion.step(np.clip(command, -1, 1).astype(np.float32))
                free = motion.velocity.copy()
                motion.position = pose
                if int(now * 30 + 1e-6) > frame:
                    sand.update((int(now * 30 + 1e-6) - frame) / 30, rig_pose(pose), publish=False)
                    frame = int(now * 30 + 1e-6)
                loads = []
                for name in ("cut", "rest"):
                    feedback._sample = feedback.clock(), parts[name]
                    loads.append(type(feedback).torques(feedback, pose))
                for name, value in zip(out, (number, now, pose, command, free, *loads,
                                             np.interp(now, times, np.nan_to_num(depth[a:b + 1], nan=-1.0)))):
                    out[name].append(value)
            lowest = sim_teeth[:, 2].min() + base[2]
            print(f"stroke {number}: {times[-1]:.1f} s, deepest {100 * np.nanmax(depth[a:b + 1]):.1f} cm, height offset "
                  f"{1000 * lift:.0f} mm, radius offset {1000 * radius:.0f} mm, teeth to pit floor "
                  f"{1000 * (lowest - floor):.0f} mm", flush=True)
            number += 1
            np.savez_compressed(args.out, **{k: np.array(v) for k, v in out.items()})


    if replay:
        sim, real = (np.array(x) for x in zip(*travels))
        for j in (1, 2, 3):
            m = np.abs(real[:, j]) > 5
            print(f"{args.soil_backend} load_arm {args.arm:g} {JOINTS[j]:6s} {m.sum():3d} strokes: sim travel / real travel "
                  f"{np.abs(sim[m, j]).sum() / np.abs(real[m, j]).sum():.2f}, median error "
                  f"{np.median(np.abs(sim[m, j] - real[m, j])):.1f} deg, correlation "
                  f"{np.corrcoef(sim[m, j], real[m, j])[0, 1]:.2f}", flush=True)


class Stored:
    """The load feedback of a recorded stroke."""

    min_speed = 0.0
    torque = np.zeros(4)

    def torques(self, position):
        return self.torque


def predict(data, gate, gains, cut, least):
    """Joint speeds in the sim's sand for every tick, at the real pose."""
    stored, speed = Stored(), np.empty_like(data["free"])
    gate.feedback, stored.min_speed = stored, least
    torque = np.asarray(gains) * (data["rest"] + cut * data["cut"])
    previous = None
    for k in range(len(speed)):
        if data["stroke"][k] != previous:
            gate.reset()
            previous = data["stroke"][k]
        stored.torque = torque[k]
        speed[k] = gate.apply(data["q"][k], data["free"][k])
    return speed


def windows(data, length=50, step=25):
    for number in np.unique(data["stroke"]):
        where = np.flatnonzero(data["stroke"] == number)
        for a in range(where[0] + 30, where[-1] - length, step):
            yield a, a + length


def air(step=15, length=30):
    """Real and free-model travel [deg] per half-covered second with the teeth over 2 cm clear of the sand."""
    from hydraulic_motion import DT, HydraulicMotion

    limits = np.radians([[-1e4, 1e4], [-52.37, 31.11], [25.32, 146.16], [-120.03, 22.35]])
    motion, rows = HydraulicMotion(np.zeros(4), limits), []
    for e in real_episodes():
        depth, t = np.nan_to_num(depth_of(e), nan=0.0), e["t"] - e["t"][0]
        motion.initial = e["q"][0].copy()
        motion.reset()
        free = []
        for k in range(int(t[-1] / DT)):
            now = (k + 1) * DT
            motion.step(np.clip(e["command"][np.searchsorted(t, now - DT, side="right") - 1], -1, 1).astype(np.float32))
            free.append(motion.velocity.copy())
            motion.position = np.array([np.interp(now, t, e["q"][:, c]) for c in range(4)])
        free = np.cumsum(free, axis=0) * DT
        for a in range(0, len(t) - length - 1, step):
            b = a + length
            if depth[a:b].max() < -0.02:
                i, j = (min(int(t[x] / DT), len(free) - 1) for x in (a, b))
                rows.append((np.degrees(e["q"][b] - e["q"][a]), np.degrees(free[j] - free[i]),
                             np.abs(e["command"][a:b]).mean(0)))
    return [np.array(x) for x in zip(*rows)]


def fit(args):
    import torch
    from hydraulic_motion import DT, HydraulicSoilGate, STALL_NM

    torch.set_num_threads(1)
    data = dict(np.load(args.file))
    gate = HydraulicSoilGate(Stored(), STALL_NM)
    spans = list(windows(data))
    travel = lambda v: np.array([np.degrees(v[a:b].sum(0) * DT) for a, b in spans])
    real = np.array([np.degrees(data["q"][b - 1] - data["q"][a]) for a, b in spans])
    free, act = travel(data["free"]), np.array([np.abs(data["command"][a:b]).mean(0) for a, b in spans])
    depth = np.array([data["depth"][a:b].mean() for a, b in spans])
    share = lambda x, y: np.abs(x).sum() / max(np.abs(y).sum(), 1e-9)
    in_air = air()
    print(f"{len(np.unique(data['stroke']))} strokes, {len(spans)} half-second windows. Travel as a share of the free valve model's:")
    still = {}
    for j in (1, 2, 3):
        m = in_air[2][:, j] > 0.35
        still[j] = share(in_air[0][m, j], in_air[1][m, j])
    bins = ((0.0, 0.02), (0.02, 0.04), (0.04, 0.06), (0.06, 0.12))
    settings = {"sim now (mid)": ((1, 1, 1, 1), 2.0, 0.5), "sim light end": ((0.4,) * 4, 1.0, 0.7),
                "sim heavy end": ((2.0,) * 4, 3.0, 0.4)}
    for arm in (2, 3, 4):
        for least in (0.3, 0.5):
            settings[f"arm x{arm}, floor {least}"] = ((1, 1, arm, 1), 2.0, least)
    results = {name: travel(predict(data, gate, *setting)) for name, setting in settings.items()}
    for j in (1, 2, 3):
        print(f"\n{JOINTS[j]}: in the air the real arm makes {still[j]:.2f} of the model's travel; rows below are relative to that")
        masks = [(act[:, j] > 0.35) & (depth >= lo) & (depth < hi) for lo, hi in bins]
        print(f"  {'depth [cm]':24s}" + "".join(f"{100 * lo:.0f}-{100 * hi:.0f}".rjust(8) for lo, hi in bins) + "     all")
        masks.append((act[:, j] > 0.35) & (depth >= 0))
        print(f"  {'windows':24s}" + "".join(f"{m.sum():8d}" for m in masks))
        print(f"  {'REAL':24s}" + "".join(f"{share(real[m, j], free[m, j]) / still[j]:8.2f}" for m in masks))
        for name, moved in results.items():
            print(f"  {name:24s}" + "".join(f"{share(moved[m, j], free[m, j]):8.2f}" for m in masks))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("record", "fit", "replay"))
    parser.add_argument("file", nargs="?")
    parser.add_argument("--out")
    parser.add_argument("--arm", type=float, default=1.0, help="load_arm for replay")
    parser.add_argument("--soil-backend", choices=("pbd", "mpm", "mpm-explicit"), default="pbd")
    parser.add_argument("--least", type=float, default=0.5, help="min_soil_speed for replay")
    args = parser.parse_args()
    if args.what != "fit":
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        record(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
