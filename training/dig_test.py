"""Let a trained policy, or the scripted expert, dig the same simulated scenes and measure the sand it moves.

    uv run python dig_test.py ../logs/act/cabin/checkpoints/last/pretrained_model_ema --out ../logs/dig_test/cabin
    uv run python dig_test.py expert --out ../logs/dig_test/expert
    uv run python dig_test.py CHECKPOINT --out ../logs/dig_messy/cabin --messy     # wrong angles, moved cameras, ...
    uv run python dig_test.py --table ../logs/dig_test

Every digger gets the same --episodes scenes in each of --envs rooms, for --seconds of model time each. The recordings
(bags/env_*) have the usual format, so tools/review_video.py makes videos of them.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
from mess import PARTS as MESS  # noqa: E402

TEST_SEED = 900_000  # the training set used 1000 to 1015


def load(folder):
    """{(room, episode): line} of a finished test."""
    lines = [json.loads(line) for path in sorted(Path(folder).glob("room_*.jsonl")) for line in open(path)]
    for line in lines:  # sand in a bucket passing over the container also counts for a moment: take what stays
        line["container_ml"] = min(line["poured_ml"][-3:])
    return {(line["room"], line["episode"]): line for line in lines}


def table(folder):
    tests = {path.parent.name: load(path.parent) for path in sorted(Path(folder).glob("*/settings.json"))}
    expert = tests.get("expert", {})
    print(f"{'digger':28s} scenes  mean ml  median  of expert  success  still s  contact s")
    order = sorted(tests, key=lambda n: -np.mean([line["container_ml"] for line in tests[n].values()] or [0]))
    for name in order:
        test = tests[name]
        common = sorted(test.keys() & expert.keys()) or sorted(test)
        if not common:
            continue
        ml = np.array([test[key]["container_ml"] for key in common])
        best = np.array([expert[key]["container_ml"] for key in common]) if expert else np.full(len(ml), np.nan)
        print(f"{name:28s} {len(ml):6d} {ml.mean():8.0f} {np.median(ml):7.0f} {100 * ml.sum() / best.sum():9.0f}% "
              f"{100 * np.mean(ml >= best / 2):7.0f}% {np.mean([test[k]['longest_still_s'] for k in common]):8.1f} "
              f"{np.mean([test[k]['contact_s'] for k in common]):10.1f}")
    print("success: at least half of the sand the expert moved in the same scene")


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True)  # never into an existing folder
    expert = args.digger == "expert"
    socket = None if expert else tempfile.mktemp(prefix="act-", suffix=".sock")
    settings = {"digger": args.digger, "out": str(out), "socket": socket, "seconds": args.seconds,
                "execute": args.execute, "seed": args.seed, "envs": args.envs, "episodes": args.episodes,
                "messy": args.messy, "empty_bucket": args.empty_bucket, "soil_backend": args.soil_backend,
                "zero_band": args.zero_band, "varied": args.varied,
                "takeover": None if args.takeover is None else json.loads(Path(args.takeover).read_text()) if args.takeover else {}}
    server = None
    maps = False
    environment = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"} | {"DIG_TEST": json.dumps(settings)}
    try:
        if not expert:
            checkpoint = Path(args.digger).resolve()
            maps = any(name in (checkpoint / "config.json").read_text()
                       for name in ("images.heightmap", "images.surround", "observation.environment_state"))
            server = subprocess.Popen([sys.executable, str(HERE / args.server), str(checkpoint),
                                       "--socket", socket, "--zero-band", str(args.zero_band)],
                                      stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT)
            while "ready" not in (out / "server.log").read_text():
                if server.poll() is not None:
                    raise RuntimeError(f"The policy server stopped; see {out}/server.log")
                time.sleep(0.5)
        command = [str(args.isaac_python), str(HERE / "dig_test_rooms.py"), "--envs", str(args.envs),
                   "--bags", str(out / "bags"), "--depth-out", str(out / "depth"), "--ir-width", "640",
                   "--sand-seed", str(args.seed), "--expert", "99", "--episodes", str(args.episodes),
                   "--bag-maps", "online" if maps else "offline"]
        if args.soil_backend:
            command += ["--soil-backend", args.soil_backend]
        if args.varied:
            command += ["--expert-variety", '{"wide": true, "clean": true}',
                        "--sand-config", str(ROOT / "config/sand_varied.json")]
        started = time.monotonic()
        with open(out / "rooms.log", "w") as log:
            rooms = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        try:
            code = rooms.wait(900 + 4 * args.envs * args.episodes * args.seconds)
        finally:
            try:
                os.killpg(rooms.pid, signal.SIGKILL)  # whatever a crash left behind
            except ProcessLookupError:
                pass
            (ROOT / "ucode.elf").unlink(missing_ok=True)  # the renderer drops this file in its working directory
    finally:
        if server is not None:
            server.terminate()
            server.wait()
            Path(socket).unlink(missing_ok=True)
    results = load(out)
    (out / "settings.json").write_text(json.dumps({**settings, "minutes": (time.monotonic() - started) / 60}, indent=1))
    print(f"{len(results)} of {args.envs * args.episodes} scenes in {(time.monotonic() - started) / 60:.0f} min, "
          f"mean {np.mean([r['container_ml'] for r in results.values()] or [0]):.0f} ml")
    if code or len(results) != args.envs * args.episodes:
        sys.exit(f"The rooms ended with code {code}; see {out}/rooms.log and bags/env_*.log")
    if all(r["longest_still_s"] >= args.seconds for r in results.values()):
        sys.exit("The machine never moved in any scene: the policy was not asked, or answered only zeros")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("digger", nargs="?", help='A pretrained_model folder, or "expert"')
    parser.add_argument("--out", type=Path, help="New folder for the results")
    parser.add_argument("--table", type=Path, metavar="FOLDER", help="Compare the finished tests in FOLDER")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=10, help="Scenes per room")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--execute", type=int, default=15, help="Frames of each predicted chunk to carry out")
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--messy", nargs="*", choices=MESS, default=[], metavar="PART",
                        help=f"Sensor errors and changed views, see mess.py; all parts, or some of {', '.join(MESS)}")
    parser.add_argument("--empty-bucket", action="store_true",
                        help="Once per scene the first load vanishes; were the bucket filled again, or carried empty?")
    parser.add_argument("--takeover", nargs="?", const="", metavar="JSON",
                        help="The expert takes over when the policy is stuck or carries an empty bucket (HG-DAgger data); "
                             "TAKEOVER in dig_test_rooms.py, changed by the values in JSON if given")
    parser.add_argument("--zero-band", type=float, default=0.0, help="The policy's commands under this become 0, as in "
                        "the robot's bundles (export_act_bundle.py)")
    parser.add_argument("--varied", action="store_true", help="Container and machine anywhere they fit, less sand and "
                        "holes down to the floor: scenes as in the recording of 2026-12-26 (DigExpert.vary)")
    parser.add_argument("--server", default="policy_server.py", help="The program that answers for the digger")
    parser.add_argument("--soil-backend", help="The rooms' sand, see launch_3dgs.py; default: the simulator's own")
    parser.add_argument("--isaac-python", type=Path, default=ROOT.parents[1] / ".venv/bin/python")
    args = parser.parse_args()
    if not args.messy and "--messy" in sys.argv:
        args.messy = list(MESS)
    if args.table:
        table(args.table)
    elif args.digger and args.out:
        run(args)
    else:
        parser.error("Give a digger and --out, or --table")


if __name__ == "__main__":
    main()
