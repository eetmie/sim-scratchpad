"""Summary of one dig_test run for the loop: the scorecard, time with the bucket on the pit floor, and takeovers.

    training/.venv/bin/python loop/report.py RUN [--against OTHER_RUN]

Writes RUN/report.json and RUN/report.md. With --against (the same suite, so the same scenes), it adds the paired
difference per scene with its standard error: the noise floor every keep-or-revert decision is judged against.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

LOOP = Path(__file__).resolve().parent
ROOT = LOOP.parent
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]
from raw_log import read_records  # noqa: E402
from scorecard import STUCK_S, from_recordings  # noqa: E402
from dig_test import load as results  # noqa: E402

REACHING = ("reach", "approach", "penetrate", "scoop")  # phases that may need the arm at full extension
FLOOR_Z = -0.055  # teeth height [m, robot frame] counted as "on the pit floor"; the floor reads -0.061 (2026-12-18)
DEPTH_HZ = 5


def floor_time(run):
    """{(room, episode): (share of time on the floor, longest spell [s])} from the depth records' teeth height."""
    out = {}
    for raw in sorted(p for p in (run / "raw").glob("env_*") if p.is_dir()):
        room, z = int(raw.name.split("_")[1]), {}
        for kind, meta, arrays in read_records(raw / "frames.raw", decode=False):
            if kind == "depth":
                z.setdefault(meta["episode"], []).append(float(arrays["state/fk_xyz_m"][2]))
        for number, (episode, values) in enumerate(sorted(z.items())):
            low = np.array(values) < FLOOR_Z
            spells = np.diff(np.flatnonzero(np.diff(np.r_[0, low.astype(int), 0])))[::2] if low.any() else [0]
            out[(room, number)] = (float(low.mean()), float(max(spells)) / DEPTH_HZ)
    return out


def summarize(run):
    test, extra, floor = results(run), from_recordings(run), floor_time(run)
    keys = sorted(test.keys() & extra.keys())
    ml = np.array([test[k]["container_ml"] for k in keys])
    cycles = sum(extra[k]["cycles"] for k in keys)
    minutes = sum(extra[k]["minutes"] for k in keys)
    takeovers = [t for k in keys for t in (test[k].get("takeovers") or [])]
    by = lambda field: {v: sum(t[field] == v for t in takeovers) for v in sorted({t[field] for t in takeovers})}  # noqa: E731
    settings = json.loads((run / "settings.json").read_text())
    limits = None
    if all("near_limit_s" in test[k] for k in keys):  # runs from before 2026-12-18 lack these
        joints, phases, timeouts = {}, {}, {}
        for k in keys:
            for name, v in test[k]["near_limit_s"].items():
                joints[name] = joints.get(name, 0) + v
            for name, v in test[k]["near_limit_phase_s"].items():
                phases[name] = phases.get(name, 0) + v
            for name in test[k]["phase_timeouts"]:
                timeouts[name] = timeouts.get(name, 0) + 1
        limits = {"joint_s_per_min": {n: round(v / minutes, 2) for n, v in sorted(joints.items())},
                  "phase_s_per_min": {n: round(v / minutes, 2) for n, v in sorted(phases.items(), key=lambda x: -x[1])},
                  "outside_reaching_s_per_min": sum(v for n, v in phases.items() if n not in REACHING) / minutes,
                  "phase_timeouts": timeouts}
    return {
        "run": str(run), "digger": settings.get("digger"), "scenes": len(keys),
        "ml": float(ml.mean()), "p10": float(np.sort(ml)[: max(1, len(ml) // 10)].mean()),
        "stalls_over_6s": int(sum(extra[k]["still_s"] > STUCK_S for k in keys)),
        "contact_s": float(np.mean([test[k]["contact_s"] for k in keys])),
        "limit_s": float(np.mean([test[k]["joint_limit_s"] for k in keys])),
        "floor_share": float(np.mean([floor.get(k, (0, 0))[0] for k in keys])),
        "floor_longest_s": float(max((floor.get(k, (0, 0))[1] for k in keys), default=0)),
        "reversals_per_min": float(np.mean([extra[k]["reversals_per_min"] for k in keys])),
        "small_share": float(np.mean([extra[k]["small"] for k in keys])),
        "cycles_per_min": cycles / minutes, "ml_per_cycle": float(ml.sum() / max(cycles, 1)),
        "travel_per_s": float(np.mean([extra[k]["travel_per_s"] for k in keys])),
        "fast_share": float(np.mean([extra[k]["fast"] for k in keys])),
        "chunk": float(np.mean([extra[k]["chunk"] for k in keys])),
        "takeovers": {"count": len(takeovers), "per_hour": len(takeovers) / (minutes / 60) if minutes else 0.0,
                      "by_trigger": by("trigger"), "by_outcome": by("outcome") if takeovers else {},
                      "expert_s": float(sum(t["end_s"] - t["start_s"] for t in takeovers))} if takeovers or
                     settings.get("takeover") is not None else None,
        "end_stops": limits,
        "per_scene": {json.dumps(list(k)): {"ml": test[k]["container_ml"], "still_s": extra[k]["still_s"],
                                            "floor_share": floor.get(k, (0, 0))[0],
                                            **({"near_limit_s": sum(test[k]["near_limit_s"].values()),
                                                "timeouts": len(test[k]["phase_timeouts"])} if limits else {})}
                      for k in keys},
    }


def paired(a, b):
    """b minus a per scene, for the shared scenes: mean and standard error."""
    keys = sorted(a["per_scene"].keys() & b["per_scene"].keys())
    out = {}
    fields = [f for f in ("ml", "still_s", "floor_share", "near_limit_s", "timeouts")
              if all(f in x["per_scene"][k] for x in (a, b) for k in keys)]
    for field in fields:
        d = np.array([b["per_scene"][k][field] - a["per_scene"][k][field] for k in keys])
        out[field] = {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
                      "scenes": len(keys)}
    return out


def markdown(s, against=None):
    lines = [f"# {Path(s['run']).parent.name} / {Path(s['run']).name} ({s['digger']})", "",
             f"- scenes {s['scenes']}, sand {s['ml']:.0f} ml (worst tenth {s['p10']:.0f}), stalls over 6 s "
             f"{s['stalls_over_6s']}, contact {s['contact_s']:.1f} s, end stop {s['limit_s']:.1f} s",
             f"- bucket on the pit floor {100 * s['floor_share']:.1f} % of the time, longest {s['floor_longest_s']:.0f} s",
             f"- cycles/min {s['cycles_per_min']:.2f}, ml/cycle {s['ml_per_cycle']:.0f}, reversals/min "
             f"{s['reversals_per_min']:.1f}, small commands {100 * s['small_share']:.0f} %, valve travel "
             f"{s['travel_per_s']:.2f}/s, >3 Hz {100 * s['fast_share']:.1f} %, chunk step {s['chunk']:.2f}"]
    if s["end_stops"]:
        e = s["end_stops"]
        lines.append(f"- near an end stop (within 3 deg), joint-seconds per minute: {e['joint_s_per_min']}; by phase "
                     f"{e['phase_s_per_min']}; outside reaching {e['outside_reaching_s_per_min']:.2f} s/min; "
                     f"phase timeouts {e['phase_timeouts'] or 'none'}")
    if s["takeovers"]:
        t = s["takeovers"]
        lines.append(f"- takeovers {t['count']} ({t['per_hour']:.0f}/h), by trigger {t['by_trigger']}, "
                     f"outcome {t['by_outcome']}, expert driving {t['expert_s']:.0f} s")
    if against:
        lines.append("- paired vs " + against["vs"] + ": " + ", ".join(
            f"{k} {v['mean']:+.3g} ± {v['se']:.2g}" if v["se"] is not None else f"{k} {v['mean']:+.3g}"
            for k, v in against["diff"].items()) + f" ({against['diff']['ml']['scenes']} scenes)")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--against", type=Path, help="The same suite's run to compare with, scene by scene")
    args = parser.parse_args()
    s = summarize(args.run.resolve())
    against = None
    if args.against:
        other = summarize(args.against.resolve())
        against = {"vs": str(args.against), "diff": paired(other, s)}
        s["paired"] = against
    (args.run / "report.json").write_text(json.dumps(s, indent=1) + "\n")
    text = markdown(s, against)
    (args.run / "report.md").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
