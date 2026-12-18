"""How long the expert holds each joint near an end stop, by phase, from a headless expert session (no rendering).

    /home/joel/IsaacLab/.venv/bin/python loop/tools/joint_extremes.py --minutes 10 --seed 1 [--out FILE.json]

Runs tools/auto_dig.py's expert session (random scenes, the same sequence as its --video for the same seed) and counts
the frames where lift, tilt or scoop sits within NEAR_DEG of a limit. Reaching far out needs the arm at full
extension, so read "reach", "approach" and the cut apart from the transit and pour phases.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
NEAR_DEG = 3.0
ARM = ("lift", "tilt", "scoop")
FPS = 30


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, default=10.0, help="Model time [min]")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cycles", type=int, default=2, help="Dig cycles per episode (the dataset used 2)")
    parser.add_argument("--out", type=Path, help="Also write the counts and episode reports as JSON")
    args = parser.parse_args()

    from pxr import Usd

    from auto_dig import expert_session

    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    for path in ("/World/excavator_bucket", "/World/container"):
        stage.Load(path)
    stage.SetEditTarget(stage.GetSessionLayer())
    frames, limits = [], []

    def on_frame(rig, motion, sand, label):
        if not limits:
            limits.append(np.degrees(rig.limits))
        words = label.split()
        frames.append((int(words[1]), label.split("  ")[-1], np.degrees(motion.position)))

    reports = expert_session(stage, seed=args.seed, minutes=args.minutes, cycles=args.cycles, on_frame=on_frame)
    low, high = limits[0][:, 0], limits[0][:, 1]
    by_phase = collections.defaultdict(lambda: np.zeros((2, 3)))  # [low, high] x arm joint, in frames
    total = collections.Counter()
    by_episode = collections.defaultdict(collections.Counter)
    for episode, phase, q in frames:
        near_low, near_high = q[1:] < low[1:] + NEAR_DEG, q[1:] > high[1:] - NEAR_DEG
        by_phase[phase] += np.stack((near_low, near_high))
        total[phase] += 1
        for joint, side in [(j, "low") for j in np.flatnonzero(near_low)] + [(j, "high") for j in np.flatnonzero(near_high)]:
            by_episode[episode][f"{phase}: {ARM[joint]} {side}"] += 1
    print(f"limits [deg] lift {low[1]:.1f}..{high[1]:.1f}, tilt {low[2]:.1f}..{high[2]:.1f}, "
          f"scoop {low[3]:.1f}..{high[3]:.1f}; near = within {NEAR_DEG} deg")
    print(f"{'phase':12s} {'s':>6s}  " + "  ".join(f"{j + ' ' + s:>10s}" for j in ARM for s in ("low", "high")))
    for phase in sorted(total, key=lambda p: -by_phase[p].sum()):
        share = by_phase[phase] / total[phase]
        print(f"{phase:12s} {total[phase] / FPS:6.1f}  " + "  ".join(
            f"{100 * share[s, j]:9.0f}%" for j in range(3) for s in range(2)))
    print("\nper episode, seconds near a limit (over 1 s):")
    for report in reports:
        counts = by_episode[report["episode"]]
        listed = ", ".join(f"{k} {v / FPS:.1f}" for k, v in counts.most_common() if v >= FPS)
        print(f"  episode {report['episode']} ({report['outcome']}, {report['container_ml']} ml, timeouts "
              f"{report['timeouts']}): {listed or '-'}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "seed": args.seed, "minutes": args.minutes, "cycles": args.cycles, "near_deg": NEAR_DEG,
            "phase_seconds": {p: total[p] / FPS for p in total},
            "near_share": {p: {f"{ARM[j]} {s}": float(by_phase[p][i, j] / total[p]) for i, s in enumerate(("low", "high"))
                               for j in range(3)} for p in total},
            "episodes": [{k: r[k] for k in ("episode", "outcome", "container_ml", "timeouts", "stalls")}
                         | {"near_s": {k: v / FPS for k, v in by_episode[r["episode"]].items()}} for r in reports],
        }, indent=1) + "\n")


if __name__ == "__main__":
    main()
