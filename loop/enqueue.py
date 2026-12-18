"""The only way the loop adds work: test suites through eval.py, and the next iteration. Nothing else gets queued.

    python3 loop/enqueue.py eval SUITE NAME [--digger CHECKPOINT] [--episodes N --seed S]
    python3 loop/enqueue.py iterate
    python3 loop/enqueue.py show

Lines go to logs/loop/queue.txt, which training/run_queue.sh works through (started by the person running the loop).
"""

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

LOOP = Path(__file__).resolve().parent
ROOT = LOOP.parent
QUEUE = ROOT / "logs/loop/queue.txt"


def add(name, command):
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    text = QUEUE.read_text() if QUEUE.exists() else ""
    if text and not text.endswith("\n"):
        text += "\n"
    QUEUE.write_text(text + f"{name}\t{command}\n")
    print(f"queued {name}: {command}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    e = sub.add_parser("eval")
    e.add_argument("suite")
    e.add_argument("name")
    e.add_argument("--digger")
    e.add_argument("--episodes", type=int)
    e.add_argument("--seed", type=int)
    sub.add_parser("iterate")
    sub.add_parser("show")
    args = parser.parse_args()
    if args.what == "show":
        print(QUEUE.read_text() if QUEUE.exists() else "(empty)")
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
    words = ["python3", str(LOOP / "eval.py"), args.suite, args.name]
    if args.digger and args.digger != "expert":
        args.digger = str(Path(args.digger).resolve())  # the queue runs from training/
    for flag in ("digger", "episodes", "seed"):
        if getattr(args, flag) is not None:
            words += [f"--{flag}", str(getattr(args, flag))]
    add(f"{args.name}_{args.suite}", " ".join(shlex.quote(w) for w in words))
    return 0


if __name__ == "__main__":
    sys.exit(main())
