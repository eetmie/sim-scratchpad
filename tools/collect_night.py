"""Unattended collection: run collect_batched.py in sessions until there are enough hours of successful episodes.

    systemd-inhibit --what=sleep:idle uv run --no-sync python tools/collect_night.py /data/datasets/NAME --hours 10

Each session is a fresh Isaac Sim with new seeds, so a crash or a leak costs at most one session; whatever a broken
session finished is kept. A session that stops writing for --stale-min is ended and the next one starts. Running the
same command again continues the dataset. Further arguments go to collect_batched.py, e.g. ``--no-splat`` or
``--expert-variety '{"starts": 0.5}'`` (no "empties" since it005: the empty-bucket check is gone). ``--cycles 2,10``
alternates sessions of short and long episodes; --episodes counts the short ones, and long sessions get fewer so that
every session lasts about as long. A file named "pause" in the dataset's folder holds the next session back until it is
gone, to lend the GPU to something else.

Afterwards: uv run --script bag_to_lerobot.py /data/datasets/NAME/session_*/bags/env_* --root DIR --repo-id local/NAME
"""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from bag_log import read_records, rooms  # noqa: E402

FPS = 30
MIN_FREE = 20 << 30  # bytes left on the disk to start another session


def successful(session):
    """(successful episodes, all episodes, seconds of data to train on) in one session's rooms. With expert segments
    only the frames of the parts to keep count."""
    good = total = frames = 0
    for recording in rooms(session):
        counts, started = Counter(), False
        for kind, meta, _ in read_records(recording, decode=False):
            if kind == "command":
                counts[meta.get("segment")] += 1
            elif kind in ("episode", "close"):
                if started:
                    total, end = total + 1, meta["event_info"]["end"]
                    if end.get("success"):
                        left_out = sum(counts[s["id"]] for s in end.get("segments", ()) if not s["keep"])
                        good, frames = good + 1, frames + counts.total() - left_out
                started, counts = True, Counter()
    return good, total, frames / FPS


def run(session, args, cycles, seed, extra):
    """Run one session; False if it failed or froze."""
    episodes = max(1, round(args.episodes * args.cycles[0] / cycles))
    command = [sys.executable, str(HERE / "collect_batched.py"), "--envs", str(args.envs),
               "--bags", str(session / "bags"), "--depth-out", str(session / "depth"), "--ir-width", "640",
               "--sand-seed", str(seed), "--expert", str(cycles), "--episodes", str(episodes), *extra]
    with open(session / "collect.log", "w") as log:
        process = subprocess.Popen(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    changed = time.time()
    try:
        while process.poll() is None:
            time.sleep(10)
            changed = max(changed, *(path.stat().st_mtime for path in session.glob("bags/env_*/*/*.mcap")), 0)
            if time.time() - changed > 60 * args.stale_min:
                print(f"{session.name}: nothing recorded for {args.stale_min:g} min, ending it", flush=True)
                break
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(90)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(process.pid, signal.SIGKILL)  # workers a crashed renderer left behind
        except ProcessLookupError:
            pass
        process.wait()
        (HERE / "ucode.elf").unlink(missing_ok=True)  # the renderer drops this file in its working directory
    return process.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hours", type=float, required=True, help="Successful data to collect, in recorded hours")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--cycles", type=lambda text: [int(n) for n in text.split(",")], default=[2],
                        help="Dig cycles per episode; a list such as 2,10 takes turns by session")
    parser.add_argument("--episodes", type=int, default=20,
                        help="Episodes per room and session, at the first number of --cycles")
    parser.add_argument("--seed", type=int, default=1000, help="Seed of the first room; every later room adds one")
    parser.add_argument("--stale-min", type=float, default=10.0)
    args, extra = parser.parse_known_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))  # through run()'s cleanup
    begun, seconds, good, empty = time.monotonic(), 0.0, 0, 0
    done = sorted(args.out.glob("session_*"))
    for session in done:
        kept, _, length = successful(session)
        good, seconds = good + kept, seconds + length
    number = int(done[-1].name.split("_")[1]) + 1 if done else 0
    if done:
        print(f"Continuing: {good} successful episodes, {seconds / 3600:.2f} h", flush=True)
    while seconds < 3600 * args.hours:
        if shutil.disk_usage(args.out).free < MIN_FREE:
            sys.exit("The disk is nearly full")
        if (args.out / "pause").exists():
            print(f"{time.strftime('%H:%M')} paused", flush=True)
            while (args.out / "pause").exists():
                time.sleep(10)
        session = args.out / f"session_{number:03d}"
        session.mkdir()
        started = time.monotonic()
        clean = run(session, args, args.cycles[number % len(args.cycles)], args.seed + number * args.envs, extra)
        kept, total, length = successful(session)
        good, seconds, number, empty = good + kept, seconds + length, number + 1, 0 if kept else empty + 1
        took = time.monotonic() - started
        print(f"{time.strftime('%H:%M')} {session.name}: {'ok' if clean else 'FAILED, see its collect.log'}, "
              f"{kept} of {total} episodes successful, {length / 60:.0f} min of data in {took / 60:.0f} min "
              f"({length / took:.2f}x) | so far {good} episodes, {seconds / 3600:.2f} of {args.hours:g} h", flush=True)
        if empty == 3:
            sys.exit("Three sessions in a row recorded nothing; stopping")
    print(f"Done: {good} successful episodes, {seconds / 3600:.2f} h in {(time.monotonic() - begun) / 3600:.1f} h")


if __name__ == "__main__":
    main()
