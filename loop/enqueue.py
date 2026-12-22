"""The only way the loop adds work: test suites through eval.py, and the next iteration. Nothing else gets queued.

    python3 loop/enqueue.py eval SUITE NAME [--digger CHECKPOINT] [--repeat] [--episodes N --seed S]
    python3 loop/enqueue.py iterate
    python3 loop/enqueue.py show
    python3 loop/enqueue.py next-id         # the first iteration id that no run, proposal or ledger entry has used

A suite is queued only once the change is committed, and apart from the ledger: git revert would take the entry with it.
Lines go to logs/loop/queue.txt, which training/run_queue.sh works through (started by the person running the loop).
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

LOOP = Path(__file__).resolve().parent
ROOT = LOOP.parent
QUEUE = ROOT / "logs/loop/queue.txt"
WAIT_H = 12  # a queued suite waits this long for the GPU and memory


def add(name, command):
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    text = QUEUE.read_text() if QUEUE.exists() else ""
    if text and not text.endswith("\n"):
        text += "\n"
    QUEUE.write_text(text + f"{name}\t{command}\n")
    print(f"queued {name}: {command}")


def next_id():
    names = [path.name for folder in ("logs/loop/results", "logs/loop/iterations", "loop/proposals")
             for path in (ROOT / folder).glob("it[0-9][0-9][0-9]*")]
    names += re.findall(r"^## (it\d{3})", (LOOP / "LEDGER.md").read_text(), re.MULTILINE)
    return f"it{max((int(name[2:5]) for name in names), default=-1) + 1:03d}"


def uncommitted():
    """Why the loop's change cannot be judged and reverted yet, or None."""
    def git(*words):
        return subprocess.run(["git", *words], cwd=ROOT, capture_output=True, text=True, check=True).stdout

    editable = json.loads((LOOP / "task.json").read_text())["editable"]
    if changed := git("status", "--porcelain", "--", *editable):
        return f"commit the change first:\n{changed.rstrip()}"
    last = git("log", "-1", "--format=%h", "--", *editable).strip()
    if last and "loop/LEDGER.md" in git("show", "--name-only", "--format=", last).split():
        return f"commit {last} holds both the change and the ledger; commit loop/LEDGER.md on its own"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    e = sub.add_parser("eval")
    e.add_argument("suite")
    e.add_argument("name")
    e.add_argument("--digger")
    e.add_argument("--repeat", action="store_true")
    e.add_argument("--episodes", type=int)
    e.add_argument("--seed", type=int)
    sub.add_parser("iterate")
    sub.add_parser("show")
    sub.add_parser("next-id")
    args = parser.parse_args()
    if args.what == "show":
        print(QUEUE.read_text() if QUEUE.exists() else "(empty)")
        return 0
    if args.what == "next-id":
        print(next_id())
        return 0
    if args.what == "iterate":
        add("iterate", f"cd {shlex.quote(str(ROOT))} && loop/iterate.sh")
        return 0
    suites = json.loads((ROOT / json.loads((LOOP / "task.json").read_text())["suites"]).read_text())
    if args.suite not in suites or args.suite.startswith("_") or suites[args.suite].get("final_only"):
        parser.error(f"{args.suite} is not a suite the loop may queue")
    if not re.fullmatch(r"it\d{3}[a-z0-9_]*", args.name):
        parser.error("NAME is the iteration id, e.g. it004")
    if args.digger and not (args.digger == "expert" or (Path(args.digger) / "config.json").exists()):
        parser.error(f"{args.digger} is not a pretrained_model folder")
    suite = suites[args.suite]
    if args.repeat and "repeat_seed" not in suite:
        parser.error(f"{args.suite} has no repeat_seed")
    for flag in ("episodes", "seed"):
        if getattr(args, flag) is not None and flag.upper() not in suite["args"]:
            parser.error(f"{args.suite} has fixed scenes, --{flag} does not apply; --repeat runs its other scenes")
    if reason := uncommitted():
        parser.error(reason)
    words = ["python3", str(LOOP / "eval.py"), args.suite, args.name, "--wait", str(WAIT_H)]
    if args.repeat:
        words.append("--repeat")
    if args.digger and args.digger != "expert":
        args.digger = str(Path(args.digger).resolve())  # the queue runs from training/
    for flag in ("digger", "episodes", "seed"):
        if getattr(args, flag) is not None:
            words += [f"--{flag}", str(getattr(args, flag))]
    add(f"{args.name}_{args.suite}" + "_repeat" * args.repeat, " ".join(shlex.quote(w) for w in words))
    return 0


if __name__ == "__main__":
    sys.exit(main())
