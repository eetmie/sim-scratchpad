"""How the expert digs, headless: sand, phase times and how busy and smooth its valves are, per cycle.

    /home/joel/IsaacLab/.venv/bin/python loop/tools/expert_style.py --seed 900000 --minutes 8 --out FILE.json

Runs tools/auto_dig.py's expert session (no renderer; the scenes of --seed are the same for every expert version) and
records each frame's command, joints and phase. Reports per dig cycle: seconds per phase, the arm-in opening while
the bucket is in the sand, valve reversals (beyond +-0.1 to the other side) of boom, arm and bucket while digging and
on the way down, and the approaches whose boom went down, then up, then into the sand.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

DOWN = ("reach", "descend", "approach")  # on the way down to the cut, whichever the expert version calls it
SAND = ("penetrate", "scoop")


def reversals(values):
    state, count = 0, 0
    for v in values:
        new = 1 if v > 0.1 else -1 if v < -0.1 else state
        count += state != 0 and new != state
        state = new
    return count


def boom_down_up(values, lowering):
    """Boom commands that lower, then raise (beyond 0.25 either way): an approach that went back up."""
    state, count = 0, 0
    for v in values * lowering:
        if v > 0.25:
            state = 1
        elif v < -0.25:
            count += state == 1
            state = -1
    return count


def summarize(frames, reports, minutes):
    phase = np.array([f["phase"] for f in frames])
    cycle = np.array([f["cycle"] for f in frames])
    command = np.array([f["command"] for f in frames])
    load = np.array([f["load_ml"] for f in frames])
    lowering = frames[0]["lowering"] if frames else 1.0
    cycles = []
    for key in sorted(set(cycle.tolist())):
        at = cycle == key
        names = phase[at]
        if not np.isin(names, SAND).any():
            continue
        c = command[at]
        seconds = {name: float(np.sum(names == name) * 0.03) for name in dict.fromkeys(names)}
        sand, down = np.isin(names, SAND), np.isin(names, DOWN)
        pull = c[sand, 2] * frames[0]["arm_in"]
        cycles.append({
            "seconds": seconds,
            "in_sand_s": float(sand.sum() * 0.03),
            "arm_in": float(np.median(pull)) if sand.any() else 0.0,
            "reversals_sand": int(sum(reversals(c[sand, j]) for j in (1, 2, 3))),
            "reversals_down": int(sum(reversals(c[down, j]) for j in (1, 2, 3))),
            "down_up": int(boom_down_up(c[down | ((names == "penetrate") & (load[at] < 5)), 1], lowering)),
            "travel_per_s": float(np.abs(np.diff(c[:, 1:], axis=0)).sum() / max(at.sum() * 0.03, 1e-6)),
        })
    poured = sum(r.get("container_ml", 0.0) for r in reports)
    out = {
        "minutes": minutes, "episodes": len(reports), "container_ml": round(poured, 1),
        "ml_per_min": round(poured / minutes, 1), "cycles": len(cycles),
        "timeouts": sum(len(r.get("timeouts", [])) for r in reports), "stalls": sum(r.get("stalls", 0) for r in reports),
        "boom_reliefs": sum(r.get("boom_reliefs", 0) for r in reports),
    }
    if cycles:
        names = sorted({n for c in cycles for n in c["seconds"]})
        out["median_seconds"] = {n: round(float(np.median([c["seconds"].get(n, 0.0) for c in cycles])), 2) for n in names}
        for key in ("in_sand_s", "arm_in", "reversals_sand", "reversals_down", "travel_per_s"):
            out[key] = round(float(np.median([c[key] for c in cycles])), 2)
        out["cycle_s"] = round(float(np.median([sum(c["seconds"].values()) for c in cycles])), 1)
        out["approaches_down_up"] = f"{sum(c['down_up'] > 0 for c in cycles)} of {len(cycles)}"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=900000)
    parser.add_argument("--minutes", type=float, default=8.0, help="Model time")
    parser.add_argument("--cycles", type=int, default=4, help="Dig cycles per episode")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    from pxr import Usd

    import dig_expert
    from auto_dig import expert_session

    frames, state = [], {"cycle": 0, "plan": None}
    original = dig_expert.DigExpert.__call__

    def recording(self):
        command, reset = original(self)
        plan = self.plan
        if plan is not None and plan is not state["plan"]:
            state["plan"], state["cycle"] = plan, state["cycle"] + 1
        if plan is not None and not plan.done:
            frames.append({"cycle": state["cycle"], "phase": plan.phases[plan.phase][0],
                           "command": [float(v) for v in command], "lowering": -plan._raise,
                           "position": [float(v) for v in self.worker.motion.position],
                           "teeth_z": float(plan.teeth(self.worker.motion.position)[0][2]), "load_ml": self.load_ml(),
                           "target_z": float(plan.teeth(plan.target)[0][2]) if getattr(plan, "target", None) is not None
                           else np.nan, "bottom_z": float(plan.bottom),
                           "floor_angle": float(plan.teeth(self.worker.motion.position)[1]),
                           "arm_in": 1.0 if plan._high[2] >= abs(plan._low[2]) else -1.0})  # its cap is the wider
        return command, reset

    dig_expert.DigExpert.__call__ = recording
    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    for path in ("/World/excavator_bucket", "/World/container"):
        stage.Load(path)
    stage.SetEditTarget(stage.GetSessionLayer())
    reports = expert_session(stage, seed=args.seed, minutes=args.minutes, cycles=args.cycles)
    summary = summarize(frames, reports, args.minutes)
    print(json.dumps(summary, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "episodes": reports}, default=str) + "\n")
        np.savez_compressed(args.out.with_suffix(".frames.npz"),
                            **{key: np.array([f[key] for f in frames]) for key in frames[0] if key != "lowering"})


if __name__ == "__main__":
    main()
