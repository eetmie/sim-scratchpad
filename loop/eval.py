"""Run one test suite of the loop and write its report.

    python3 loop/eval.py SUITE NAME [--digger CHECKPOINT] [--repeat] [--wait HOURS] [--final]
    python3 loop/eval.py collect_takeover NAME --digger CHECKPOINT --episodes N --seed S

The test runner, report, suites and seeds come from loop/task.json. Results go to logs/loop/results/NAME/SUITE, with
--repeat (the same suite on its other scenes, to confirm a small effect) to NAME/SUITE_repeat. Refuses to run when a
locked part changed (check_locked.py), when the results exist, or when the code differs from that of NAME's other
suites; runs the held-out suites only with --final, and never collects on a test seed. One suite runs at a time, once
the computer is ready (preflight.py). SUITE.version.json beside the results says which code ran, SUITE.diff what of it
was not committed.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

LOOP = Path(__file__).resolve().parent
ROOT = LOOP.parent
sys.path[:0] = [str(LOOP), str(ROOT)]
import check_locked  # noqa: E402
import preflight  # noqa: E402

TASK = json.loads((LOOP / "task.json").read_text())
PYTHON = ROOT / TASK["test"]["python"]
RESULTS = ROOT / "logs/loop/results"
JUDGED_WITH = ("loop/report.py", "loop/suites.json")  # of the loop's own files, those that change a result
POLL_S = 60


def test_seed(seed):
    """True for a seed whose scenes belong to a test (each test seed covers a block of scene seeds)."""
    return any(start <= seed < start + TASK["seed_block"] for start in TASK["test_seeds"])


def code():
    """{file or part: hash} of everything that decides a result: the locked parts and the loop's editable files."""
    parts = {entry: value for entry, value in check_locked.digests().items()
             if not entry.startswith("loop/") or entry in JUDGED_WITH}
    parts.pop("training/run_queue.sh", None)
    for path in TASK["editable"]:
        if not path.endswith("/"):
            parts[path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    return parts


def differing(now, folder):
    """{other suite in the folder: the parts in which its code differs from ``now``}."""
    out = {}
    for path in sorted(folder.glob("*.version.json")):
        then = json.loads(path.read_text())["code"]
        parts = sorted(part for part in now.keys() | then.keys() if now.get(part) != then.get(part))
        if parts:
            out[path.name.removesuffix(".version.json")] = parts
    return out


def git(*words, cwd=ROOT):
    return subprocess.run(["git", *words], cwd=cwd, capture_output=True, text=True).stdout


def record(folder, run, now, command):
    diff = git("diff", "HEAD")
    if diff:
        (folder / f"{run}.diff").write_text(diff)
    valves = check_locked.actuator_checkout()
    (folder / f"{run}.version.json").write_text(json.dumps({
        "started": time.strftime("%F %T"), "commit": git("rev-parse", "HEAD").strip(), "uncommitted": bool(diff),
        "actuator_repo": str(valves), "actuator_commit": git("rev-parse", "HEAD", cwd=valves).strip(),
        "command": command, "code": now}, indent=1) + "\n")


@contextlib.contextmanager
def turn(hours):
    """Hold the one place for a running suite, once the computer is ready; False when it is not within ``hours``."""
    lock = ROOT / "logs/loop/eval.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    until, said = time.monotonic() + 3600 * hours, None
    with open(lock, "w") as file:
        while True:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stuck, busy = [], ["another suite is running"]
            else:
                stuck, busy = preflight.check()
                if not stuck + busy:
                    yield True
                    return
                fcntl.flock(file, fcntl.LOCK_UN)
            if stuck or time.monotonic() >= until:
                print("NOT READY " + "; ".join(stuck + busy), file=sys.stderr)
                yield False
                return
            if busy != said:
                print(time.strftime("%F %T ") + "waiting: " + "; ".join(busy), flush=True)
                said = busy
            time.sleep(min(POLL_S, max(until - time.monotonic(), 0) + 0.1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite")
    parser.add_argument("name", help="The iteration, e.g. it003; results in logs/loop/results/NAME/SUITE")
    parser.add_argument("--digger", help="A pretrained_model folder (policy suites)")
    parser.add_argument("--episodes", type=int, help="Scenes per room (collect suites)")
    parser.add_argument("--seed", type=int, help="Scene seed (collect suites)")
    parser.add_argument("--repeat", action="store_true", help="The suite's other scenes (repeat_seed in suites.json)")
    parser.add_argument("--wait", type=float, default=0.0, metavar="HOURS",
                        help="Wait this long for the GPU, memory or another suite; default: stop if they are taken")
    parser.add_argument("--final", action="store_true", help="Allow the held-out suites (end of the loop only)")
    args = parser.parse_args()
    if subprocess.run([sys.executable, str(LOOP / "check_locked.py")]).returncode:
        return 1
    suites = json.loads((ROOT / TASK["suites"]).read_text())
    if args.suite not in suites or args.suite.startswith("_"):
        parser.error(f"unknown suite {args.suite}; one of {', '.join(k for k in suites if not k.startswith('_'))}")
    suite = suites[args.suite]
    if suite.get("final_only") and not args.final:
        parser.error(f"{args.suite} is held out: only with --final, at the end of the loop")
    digger = suite["digger"]
    if digger in ("CHECKPOINT", "ANY"):
        if not args.digger:
            parser.error(f"{args.suite} needs --digger")
        digger = str(Path(args.digger).resolve()) if args.digger != "expert" else "expert"
    elif args.digger:
        parser.error(f"{args.suite} always runs the {digger}")
    values = {"EPISODES": args.episodes, "SEED": args.seed}
    for word, value in values.items():
        if value is not None and word not in suite["args"]:
            parser.error(f"{args.suite} has fixed scenes, no --{word.lower()}; --repeat runs its other scenes")
    if args.repeat and "repeat_seed" not in suite:
        parser.error(f"{args.suite} has no repeat_seed")
    command = []
    for word in suite["args"]:
        if word in values:
            if values[word] is None:
                parser.error(f"{args.suite} needs --{word.lower()}")
            word = str(values[word])
        command.append(str(ROOT / word) if word.startswith("loop/") else word)
    if args.repeat:
        command[command.index("--seed") + 1] = str(suite["repeat_seed"])
    if args.suite.startswith("collect") and (args.seed < TASK["collect_seed_min"] or test_seed(args.seed)):
        parser.error(f"collection seeds start at {TASK['collect_seed_min']} and never touch a test seed")
    folder, run = RESULTS / args.name, args.suite + "_repeat" * args.repeat
    out = folder / run
    if out.exists() or out.is_symlink():
        print(f"{out} exists; results are never overwritten", file=sys.stderr)
        return 1
    command = [str(PYTHON), TASK["test"]["script"], digger, TASK["test"]["out_flag"], str(out), *command]
    with turn(args.wait) as ready:
        if not ready:
            return 1
        # After the wait: what runs now is what counts.
        if subprocess.run([sys.executable, str(LOOP / "check_locked.py")]).returncode:
            return 1
        now = code()
        for other, parts in differing(now, folder).items():
            print(f"{args.name}/{other} ran with other code ({', '.join(parts)}); use a new NAME", file=sys.stderr)
            return 1
        folder.mkdir(parents=True, exist_ok=True)
        record(folder, run, now, command)
        with open(folder / f"{run}.log", "w") as log:
            status = subprocess.run(command, cwd=ROOT / TASK["test"]["cwd"], stdout=log,
                                    stderr=subprocess.STDOUT).returncode
    if status:
        print(f"dig_test failed ({status}); see {folder / (run + '.log')}", file=sys.stderr)
        return status
    return subprocess.run([str(PYTHON), str(ROOT / TASK["report"]), str(out)]).returncode


if __name__ == "__main__":
    sys.exit(main())
