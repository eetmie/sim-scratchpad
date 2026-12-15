"""Compare the same timed valve stroke with free and soil-loaded hydraulics, without Kit."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Usd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydraulic_motion import ARM_JOINTS, DT, actuator_checkout
from launch_3dgs import create_motion, parse_arguments
from scene_sand import BUCKET_PATH, SandController, rim_height

# Duration in 100 Hz ticks, valve order slew/lift/tilt/tool.
STROKE = (
    ("idle", 300, (0, 0, 0, 0)),
    ("enter", 200, (0, 1, 0, 0)),
    ("curl", 160, (0, 0.15, 0.3, 1)),
    ("lift", 190, (0, -1, 0, 0)),
    ("swing", 100, (0.50, 0, 0, 0)),
    ("tip", 190, (0, 0, 0, -1)),
    ("settle", 60, (0, 0, 0, 0)),
)


def run(repo, device, gated, stall_nm=None):
    argv = ["--mode", "gamepad", "--headless", "--frames", "1", "--actuator-repo", str(repo)]
    if not gated:
        argv.append("--no-soil-load")
    elif stall_nm is not None:
        argv.extend(["--soil-stall-nm", *map(str, stall_nm)])
    stage = Usd.Stage.Open(str(ROOT / "demo_env.usd"), load=Usd.Stage.LoadNone)
    stage.Load("/World/excavator_bucket")
    stage.SetEditTarget(stage.GetSessionLayer())
    sand = SandController(stage, device=device, gamepad=True)
    soil = sand.soil
    try:
        # Use the demo's models, geometric basin stops and sand-to-actuator connection.
        rig, worker, _ = create_motion(parse_arguments(argv), stage, None, None, sand)
        motion = worker.motion
        gate = motion.soil_gate
        if gate is not None:
            gate.feedback.clock = lambda: motion.steps * DT
        sand.reset()
        bed = soil.height.copy()
        trace = []
        phases = {}
        first_active = None
        max_drift = 0.0
        for phase, ticks, valve in STROKE:
            for start in range(0, ticks, 3):
                batch = min(3, ticks - start)
                for _ in range(batch):
                    trace.append(motion.step(valve))
                matrix = rig.world_transforms(motion.position)[BUCKET_PATH]
                sand.update(batch * DT, matrix.T, publish=False)
                max_drift = max(max_drift, abs(soil.volume() - soil.initial_volume) * 1e6)
                if first_active is None and soil.active.any():
                    first_active = motion.steps
            active = soil.active != 0
            particles = soil.positions[active]
            raised = particles[:, 2] > rim_height(particles[:, :2]) + 0.02
            cut = np.maximum(bed - soil.height, 0)[soil.block]
            phases[phase] = {
                "time_s": motion.steps * DT,
                "arm_deg": np.rad2deg(motion.position[1:4]).tolist(),
                "cut_ml": float(cut.sum(dtype=np.float64) * soil.cfg.cell**2 * 1e6),
                "active_ml_above_rim_plus_20mm": float(soil.volumes[active][raised].sum() * 1e6),
            }
            print(f"{'loaded' if gated else 'free'} {phase} at {motion.steps * DT:.2f} s", flush=True)
        return np.array(trace), {
            "first_active_tick": first_active,
            "max_volume_drift_ml": max_drift,
            "basin_contact_ticks": motion.basin_contact_steps,
            "gate": gate.report() if gate is not None else None,
            "phases": phases,
        }
    finally:
        sand.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actuator-repo", type=Path)
    parser.add_argument("--device", default="cpu", help="Warp soil device, e.g. cpu or cuda:0")
    parser.add_argument("--soil-stall-nm", type=float, nargs=4, metavar=("SLEW", "BOOM", "ARM", "BUCKET"),
                        help="Set the loaded run's four stall torques in N m. Defaults to the live demo settings.")
    parser.add_argument("--out", type=Path, default=ROOT / "logs/soil-integration/paired.json")
    args = parser.parse_args()
    if args.soil_stall_nm is not None and (not np.isfinite(args.soil_stall_nm).all() or min(args.soil_stall_nm) <= 0):
        parser.error("--soil-stall-nm requires four positive finite torques")
    repo = actuator_checkout(args.actuator_repo)
    report = {"soil_device": args.device, "model_dt_s": DT, "arm_joints": ARM_JOINTS, "stroke": STROKE}
    free, report["free"] = run(repo, args.device, gated=False)
    loaded, report["loaded"] = run(repo, args.device, gated=True, stall_nm=args.soil_stall_nm)
    first = report["loaded"]["first_active_tick"]
    if not first or first != report["free"]["first_active_tick"]:
        raise RuntimeError("The pair did not reach initial soil contact at the same tick")
    np.testing.assert_array_equal(free[:first], loaded[:first])
    report["max_abs_arm_difference_deg"] = np.rad2deg(np.abs(loaded - free)[:, 1:4].max(axis=0)).tolist()
    if args.soil_stall_nm is None and not report["loaded"]["gate"]["slowed_ticks"]:
        raise RuntimeError("The stroke did not exercise hydraulic load feedback")
    for mode in ("free", "loaded"):
        if report[mode]["max_volume_drift_ml"] > 0.1:
            raise RuntimeError(f"{mode} stroke exceeded 0.1 mL of soil volume drift")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
