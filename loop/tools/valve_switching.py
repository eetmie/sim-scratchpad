"""How often the valves switch: the person's real drive against the expert in sim, valve by valve.

    training/.venv/bin/python loop/tools/valve_switching.py [FRAMES.npz ...]   (loop/tools/expert_style.py output)

Commands at 30 per second (the expert's frames are 30 ms apart), in the sim's sign convention. Per valve:
    openings  a valve opens: |command| reaches 0.3, past the hydraulic dead zone, after being under 0.1 (closed)
    reversal  from a real command (>= 0.3) one way to a real command the other way (scorecard.py's measure)
    open s    median time a valve stays open per opening (from reaching 0.3 to falling under 0.1)
    steps     sudden level changes while open: the command moves more than 0.15 within 0.1 s
    pauses    every valve closed for 0.3-3 s while driving: the machine stops between motions
    together  share of the moving time with two or more valves open at once
    rise s    median time an opening takes from 0.1 to 90 % of its peak, and the median peak
Totals are per minute and per dig cycle (slew trips out and back for the person, the expert's own cycle count). The
expert's openings are also split by the phase they start in.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "training/real_audit")]
AXES = ("slew", "lift", "tilt", "scoop")
OPEN, CLOSED, STEP, STEP_FRAMES, FPS = 0.3, 0.1, 0.15, 3, 30
# The robot's native valve is the sim's command: the dataset stores sim commands in /excavator/command signs
# (x (1, -1, -1, 1), ros2/sensors.COMMAND_SIGN) and the deploy bundle's "sign" multiplies them back. training/real_audit's
# CANON maps native valves to /excavator/command, not to the sim: boom and arm come out reversed (until 2026-12-21
# this tool used it; totals do not depend on the sign).


def openings(valve):
    """Frame indices where the valve opens, and how many frames each opening stays open."""
    starts, lengths, is_open, start = [], [], False, 0
    for i, c in enumerate(np.abs(valve)):
        if not is_open and c >= OPEN:
            is_open, start = True, i
            starts.append(i)
        elif is_open and c < CLOSED:
            is_open = False
            lengths.append(i - start)
    if is_open:
        lengths.append(len(valve) - start)
    return np.array(starts, int), np.array(lengths, int)


def reversals(valve):
    signs = np.sign(valve[np.abs(valve) >= OPEN])
    return int(np.sum(signs[1:] != signs[:-1]))


def steps(valve):
    """Sudden level changes while open, counted once per run of changing frames."""
    change = np.abs(valve[STEP_FRAMES:] - valve[:-STEP_FRAMES]) > STEP
    held = np.minimum(np.abs(valve[STEP_FRAMES:]), np.abs(valve[:-STEP_FRAMES])) >= OPEN
    hits = change & held
    return int(np.sum(hits[1:] & ~hits[:-1]) + (hits[0] if len(hits) else 0))


def table(name, commands, cycles, phases=None):
    """commands: list of (frames, 4) arrays; phases: matching lists of per-frame phase names or None."""
    minutes = sum(len(c) for c in commands) / FPS / 60
    print(f"{name}: {minutes:.1f} min, {cycles} cycles")
    print(f"  {'valve':6s} {'openings/min':>12s} {'per cycle':>9s} {'open s':>7s} {'reversals/min':>13s} {'steps/min':>9s}")
    total, by_phase = Counter(), Counter()
    for j, axis in enumerate(AXES):
        opened, lengths, rev, step = 0, [], 0, 0
        for k, c in enumerate(commands):
            starts, length = openings(c[:, j])
            opened, lengths, rev, step = opened + len(starts), lengths + list(length), rev + reversals(c[:, j]), \
                step + steps(c[:, j])
            if phases is not None:
                by_phase.update(phases[k][s] for s in starts)
        total.update(openings=opened, reversals=rev, steps=step)
        held = np.median(lengths) / FPS if lengths else 0.0
        print(f"  {axis:6s} {opened / minutes:12.1f} {opened / max(cycles, 1):9.1f} {held:7.2f} {rev / minutes:13.1f}"
              f" {step / minutes:9.1f}")
    print(f"  {'all':6s} {total['openings'] / minutes:12.1f} {total['openings'] / max(cycles, 1):9.1f} {'':7s}"
          f" {total['reversals'] / minutes:13.1f} {total['steps'] / minutes:9.1f}")
    travel = sum(np.abs(np.diff(c, axis=0)).sum() for c in commands) / (minutes * 60)
    pauses, moving, together, rises, peaks = 0, 0, 0, [], []
    for c in commands:
        shut = (np.abs(c) < CLOSED).all(1)
        edges = np.flatnonzero(np.diff(np.r_[0, shut.astype(int), 0]))
        pauses += sum(int(0.3 * FPS <= b - a <= 3 * FPS) for a, b in zip(edges[::2], edges[1::2]) if a > 0 and b < len(c))
        opened = (np.abs(c) >= OPEN).sum(1)
        moving, together = moving + int((opened >= 1).sum()), together + int((opened >= 2).sum())
        for j in range(4):
            a = np.abs(c[:, j])
            starts, length = openings(c[:, j])
            for st, n in zip(starts, length):
                lo = st
                while lo > 0 and a[lo - 1] >= CLOSED:
                    lo -= 1
                peak = a[st:st + n].max()
                rises.append((np.argmax(a[lo:st + n] >= 0.9 * peak)) / FPS)
                peaks.append(peak)
    print(f"  valve travel {travel:.2f}/s, pauses {pauses / max(cycles, 1):.1f} per cycle, two or more valves open "
          f"{100 * together / max(moving, 1):.0f} % of the moving time, rise {np.median(rises):.2f} s to a median "
          f"peak {np.median(peaks):.2f} (full stick in {100 * np.mean(np.array(peaks) >= 0.95):.0f} % of openings)")
    if phases is not None:
        print("  openings per cycle by phase: " + ", ".join(f"{p} {n / max(cycles, 1):.1f}" for p, n in
                                                            by_phase.most_common()))
    return total, minutes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frames", nargs="*", type=Path, help="expert_style.py frames (.frames.npz)")
    parser.add_argument("--real-model", nargs="*", type=Path, default=[],
                        help="live drives (logs/loop/real_live/*_samples.npz): the model's own stretches")
    args = parser.parse_args()
    import load
    import scorecard

    human = [e["req"] for e in load.real_episodes()]
    trips = sum(scorecard.cycles(np.degrees(np.unwrap(e["q"][:, 0]))) for e in load.real_episodes())
    table("person, real (human-driving-demo001)", human, trips)
    for path in args.real_model:
        d = np.load(path)
        rows = d["frame"] >= 0
        mode, req = d["model"][rows], d["req"][rows, :4]
        edges = np.flatnonzero(np.diff(np.r_[0, (mode == 1).astype(int), 0]))
        runs = [req[a:b] for a, b in zip(edges[::2], edges[1::2]) if b - a > 5 * FPS]
        q = np.degrees(np.unwrap(d["ang"][rows][:, 0]))
        print()
        table(f"model on the real machine {path.name}", runs, scorecard.cycles(np.where(mode == 1, q, np.nan)[mode == 1]))
    for path in args.frames:
        f = np.load(path)
        print()
        table(f"expert {path.name}", [f["command"]], int(f["cycle"].max()), [f["phase"]])


if __name__ == "__main__":
    main()
