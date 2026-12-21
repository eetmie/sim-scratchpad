"""The learned valve models out of the sand, without the sim: step responses per joint, and a dry run of the expert.

    python loop/tools/valve_bench.py steps            # speed, lag and coast per joint and opening
    python loop/tools/valve_bench.py cycle [--seed N] # one AutoDig cycle in the air; valve and phase timing

No sand and no load: the boom raising a full bucket and the arm in the sand are slower than this.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NAMES = ("slew", "boom", "arm", "bucket")


def rig_and_motion():
    from pxr import Usd

    from hydraulic_motion import HydraulicMotion, SceneJoints

    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    for path in ("/World/excavator_bucket", "/World/container"):
        stage.Load(path)
    rig = SceneJoints(stage)
    return stage, rig, HydraulicMotion(rig.initial, rig.limits)


def cos_fall(level, seconds, dt=0.01):
    steps = max(int(round(seconds / dt)), 1)
    return level * (1 + np.cos(np.pi * np.arange(1, steps + 1) / steps)) / 2


def steps(motion, poses, levels=(0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0)):
    """Hold one valve at a level for 1.2 s from rest, then close it in a 0.3 s cosine; report per opening."""
    print("joint  dir  open  speed[deg/s]  t50[s]  t90[s]  coast_after_shut[deg]  travel_in_fall[deg]")
    for joint in range(4):
        for sign in (1, -1):
            for level in levels:
                rows = []
                for pose in poses:
                    motion.reset()
                    motion.position = pose.copy()
                    command = np.zeros(4)
                    trace = []
                    for tick in range(120):
                        command[joint] = sign * level
                        trace.append(motion.step(command)[joint])
                    fall_start = motion.position[joint]
                    for value in cos_fall(sign * level, 0.3):
                        command[joint] = value
                        motion.step(command)
                    shut = motion.position[joint]
                    command[joint] = 0.0
                    for _ in range(100):
                        motion.step(command)
                    trace = np.degrees(np.array(trace))
                    speed = np.gradient(trace, 0.01) * sign
                    steady = float(np.median(speed[80:]))
                    t50 = float(np.argmax(speed >= 0.5 * steady) * 0.01) if steady > 0.5 else np.nan
                    t90 = float(np.argmax(speed >= 0.9 * steady) * 0.01) if steady > 0.5 else np.nan
                    rows.append((steady, t50, t90, math.degrees(sign * (motion.position[joint] - shut)),
                                 math.degrees(sign * (shut - fall_start))))
                steady, t50, t90, coast, fall = np.nanmedian(np.array(rows), axis=0)
                print(f"{NAMES[joint]:6s} {'+' if sign > 0 else '-'}   {level:4.2f}  {steady:8.1f}     "
                      f"{t50:5.2f}   {t90:5.2f}   {coast:8.2f}              {fall:6.2f}")


def poses(rig):
    """A few arm poses away from the stops: low over the pit, mid, and high."""
    mid = (rig.limits[:, 0] + rig.limits[:, 1]) / 2
    out = []
    for share in (0.35, 0.5, 0.65):
        pose = rig.limits[:, 0] + share * (rig.limits[:, 1] - rig.limits[:, 0])
        pose[0] = 0.0
        out.append(pose)
    return out or [mid]


def cycle(stage, rig, motion, seed, start=None):
    """Plan one cycle from the authored pose, run it with the valve models only; print phase times and valve use."""
    import dig_expert
    from dig_expert import AutoDig, container_top

    motion.reset()
    rng = np.random.default_rng(seed)
    q = rig.initial.copy() if start is None else np.asarray(start, dtype=float)
    motion.position = q.copy()
    plan = AutoDig(rig, None, start=q, transit=None, dump=container_top(stage)[:2],
                   reach=float(rng.uniform(0.05, 0.12)))
    frames = []
    while not plan.done and motion.steps < 9000:
        command = plan.command(motion.position)
        frames.append((plan.phases[plan.phase][0] if not plan.done else "end", command.copy(), motion.position.copy()))
        motion.step(np.clip(command, -1, 1))
    phase = np.array([f[0] for f in frames])
    command = np.array([f[1] for f in frames])
    position = np.array([f[2] for f in frames])
    print(f"done {plan.done} in {len(frames) * 0.01:.1f} s, timeouts {plan.timeouts}")
    for name in dict.fromkeys(phase):
        rows = phase == name
        print(f"  {name:10s} {rows.sum() * 0.01:5.2f} s  peak |valve| " +
              " ".join(f"{np.abs(command[rows, j]).max():.2f}" for j in range(4)))
    return phase, command, position, plan, dig_expert


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("steps", "cycle"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path, help="cycle: frames to this .npz")
    parser.add_argument("--levels", type=float, nargs="*", default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0])
    args = parser.parse_args()
    stage, rig, motion = rig_and_motion()
    if args.what == "steps":
        steps(motion, poses(rig), args.levels)
    else:
        phase, command, position, _, _ = cycle(stage, rig, motion, args.seed)
        if args.save:
            np.savez(args.save, phase=phase, command=command, position=position)


if __name__ == "__main__":
    main()
