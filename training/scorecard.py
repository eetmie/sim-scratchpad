"""Judge diggers on more than the sand moved: getting stuck, hard contact, end stops, command style, dig cycles.

    .venv/bin/python scorecard.py ../logs/dig_test ../logs/dig_messy ../logs/dig_long

Per scene, from the dig_test results and the recorded joints and valve commands (30 per second):
    ml         sand in the container at the end
    p10        the worst tenth of the scenes: their mean sand
    takeover   scenes where every joint stayed within an 8 degree window for over 6 s: a person would step in
    contact    seconds the bucket pushes on the pit's hard walls or floor (wear, damage on the real machine)
    limit      seconds the sim clips a joint at its end stop, also when it only rests there on a dead-zone command.
               Not wear by itself: pressing with a real command (> 0.3) was 0.1-0.3 s/min for the models and the
               expert, 0.7 for a human drive, nearly all the scoop at its dump end (2026-12-17)
    reversals  per minute: a valve flips from a real command (|c| >= 0.3) one way to a real command the other way
    small      share of the time an arm valve gets a command 0.05..0.3, inside the valve dead zone (real and the learned
               sim hydraulics alike): hesitation, not a fault by itself; a human drive had 29 % (2026-12-17)
    cycles     per minute: swings out to the container and back
    ml/cycle   sand per cycle, how full the bucket comes
    travel     valve travel per second, summed over the four valves (the actuator repo's real-machine measure)
    fast       share of the command signal above 3 Hz: the learned hydraulics pass under 5 % of it, so it only
               wears the valves (scratch bandwidth test 2026-12-17: half response at 2 Hz, almost none from 3 Hz)
    chunk      command change at the frame a new action chunk starts, over the mean change per frame: 1 is even,
               15 is all change at chunk starts; the expert has no chunks and shows the level of chance
The per-scene values from the recordings are kept in FOLDER/NAME/scorecard.json, so a second run is quick.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from dig_test import load as results  # noqa: E402

FPS = 30
STUCK_WINDOW_DEG, STUCK_S = 8.0, 6.0
REAL, SMALL = 0.3, 0.05
SWING_DEG = 30.0  # a slew excursion smaller than this is not a trip to the container
FAST_HZ, CHUNK = 3.0, 15
KEYS = ("still_s", "reversals_per_min", "small", "cycles", "minutes", "travel_per_s", "fast", "chunk")


def episodes(raw):
    """Joint angles [deg] and valve commands of each episode of one room's recording, in the order they ran."""
    from raw_log import read_records
    from raw_to_lerobot import JOINTS
    order = None
    out, joints, commands, command = [], [], [], np.zeros(4)
    for kind, meta, arrays in read_records(raw / "frames.raw"):
        if kind == "layout" and order is None:
            order = [meta["joints"].index(name) for name in JOINTS]
        elif kind == "command":
            command = np.asarray(meta["valves"], float)
        elif kind == "exposure":
            joints.append(np.degrees(arrays["joints"][order]))
            commands.append(command)
        elif kind in ("episode", "close"):
            if len(joints) > FPS:
                out.append((np.array(joints), np.array(commands)))
            joints, commands = [], []
    return out


def longest_still(q):
    """Longest stretch [s] in which every joint stays within the stuck window."""
    best = start = 0
    for end in range(len(q)):
        while np.ptp(q[start:end + 1], axis=0).max() > STUCK_WINDOW_DEG:
            start += 1
        best = max(best, end - start)
    return best / FPS


def reversals(c):
    count = 0
    for valve in c.T:
        signs = np.sign(valve[np.abs(valve) >= REAL])
        count += int(np.sum(signs[1:] != signs[:-1]))
    return count


def cycles(slew):
    """Trips out to the container and back: slew goes past 2/3 of its widest excursion and back below 1/3."""
    away = np.abs(slew - np.median(slew[: FPS * 2]))
    reach = np.percentile(away, 98)
    if reach < SWING_DEG:
        return 0
    out, high = 0, False
    for value in away:
        if not high and value > 2 / 3 * reach:
            high, out = True, out + 1
        elif high and value < 1 / 3 * reach:
            high = False
    return out


def fast_share(c):
    spectrum = np.abs(np.fft.rfft(c - c.mean(0), axis=0)) ** 2
    hz = np.fft.rfftfreq(len(c), 1 / FPS)
    return float(spectrum[hz > FAST_HZ].sum() / max(spectrum.sum(), 1e-12))


def chunk_jump(c):
    """Change at the strongest of the CHUNK frame phases over the mean: 1 even, CHUNK all at one frame.
    The phase a chunk starts at is not logged, so the strongest one stands in for it."""
    change = np.abs(np.diff(c, axis=0)).sum(1)
    by_phase = [change[phase::CHUNK].mean() for phase in range(CHUNK)]
    return float(max(by_phase) / max(np.mean(by_phase), 1e-9))


def scene(q, c):
    minutes = len(q) / FPS / 60
    arm = np.abs(c[:, 1:])
    return {"still_s": longest_still(q), "reversals_per_min": reversals(c) / minutes,
            "small": float(np.mean(((arm > SMALL) & (arm < REAL)).any(1))),
            "cycles": cycles(q[:, 0]), "minutes": minutes,
            "travel_per_s": float(np.abs(np.diff(c, axis=0)).sum() / (len(c) / FPS)),
            "fast": fast_share(c), "chunk": chunk_jump(c)}


def from_recordings(folder):
    cache = folder / "scorecard.json"
    if cache.exists():
        cached = {tuple(json.loads(key)): value for key, value in json.loads(cache.read_text()).items()}
        if all(set(KEYS) <= value.keys() for value in cached.values()):
            return cached
    out = {}
    for raw in sorted(path for path in (folder / "raw").glob("env_*") if path.is_dir()):
        room = int(raw.name.split("_")[1])
        for number, (q, c) in enumerate(episodes(raw)):
            out[(room, number)] = scene(q, c)
    cache.write_text(json.dumps({json.dumps(list(key)): value for key, value in out.items()}))
    return out




def table(folder, recorded):
    rows = []
    for name, extra in recorded.items():
        test = results(folder / name)
        keys = sorted(test.keys() & extra.keys())
        if not keys:
            continue
        ml = np.array([test[k]["container_ml"] for k in keys])
        cyc = np.array([extra[k]["cycles"] for k in keys])
        minutes = np.array([extra[k]["minutes"] for k in keys])
        rows.append((name, len(keys), ml.mean(), np.sort(ml)[: max(1, len(ml) // 10)].mean(),
                     sum(extra[k]["still_s"] > STUCK_S for k in keys),
                     np.mean([test[k]["contact_s"] for k in keys]), np.mean([test[k]["joint_limit_s"] for k in keys]),
                     np.mean([extra[k]["reversals_per_min"] for k in keys]), 100 * np.mean([extra[k]["small"] for k in keys]),
                     cyc.sum() / minutes.sum(), ml.sum() / max(cyc.sum(), 1),
                     *(np.mean([extra[k][key] for k in keys]) for key in ("travel_per_s", "fast", "chunk"))))
    rows.sort(key=lambda row: (row[0] != "expert", row[0]))
    print(f"\n{folder.name}")
    print(f"{'digger':26s} scenes    ml   p10  takeover  contact s  limit s  reversals/min  small %  cycles/min  ml/cycle  travel/s  fast %  chunk")
    for r in rows:
        print(f"{r[0]:26s} {r[1]:6d} {r[2]:5.0f} {r[3]:5.0f} {r[4]:9d} {r[5]:10.1f} {r[6]:8.1f} {r[7]:14.1f} {r[8]:8.0f} "
              f"{r[9]:11.2f} {r[10]:9.0f} {r[11]:9.1f} {100 * r[12]:7.1f} {r[13]:6.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+", help="dig_test result folders, such as ../logs/dig_test")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    runs = [run for folder in args.folders for run in sorted(folder.glob("*/settings.json"))]
    finished = [run for run in runs if "minutes" in json.loads(run.read_text())]  # written when a test ends
    runs = [run.parent for run in finished if (run.parent / "raw").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        done = dict(zip(runs, pool.map(from_recordings, runs)))
    for folder in args.folders:
        table(folder, {run.name: extra for run, extra in done.items() if run.parent == folder})


if __name__ == "__main__":
    main()
