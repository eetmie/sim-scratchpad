"""Run one test suite of the loop and write its report.

    python3 loop/eval.py SUITE NAME [--digger CHECKPOINT] [--episodes N --seed S] [--final]

Results go to logs/loop/results/NAME/SUITE, never into an existing folder. Refuses to run when a locked part changed
(check_locked.py), runs the held-out suites only with --final, and never collects on a test seed.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

LOOP = Path(__file__).resolve().parent
ROOT = LOOP.parent
TRAINING = ROOT / "training"
PYTHON = TRAINING / ".venv/bin/python"
TEST_SEEDS = {900000, 910000, 930000, 940000}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite")
    parser.add_argument("name", help="The iteration, e.g. it003; results in logs/loop/results/NAME/SUITE")
    parser.add_argument("--digger", help="A pretrained_model folder (policy suites)")
    parser.add_argument("--episodes", type=int, help="Scenes per room (collect suites)")
    parser.add_argument("--seed", type=int, help="Scene seed (collect suites)")
    parser.add_argument("--final", action="store_true", help="Allow the held-out suites (end of the loop only)")
    args = parser.parse_args()
    if subprocess.run([sys.executable, str(LOOP / "check_locked.py")]).returncode:
        return 1
    suites = json.loads((LOOP / "suites.json").read_text())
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
    command = []
    for word in suite["args"]:
        if word in values:
            if values[word] is None:
                parser.error(f"{args.suite} needs --{word.lower()}")
            word = str(values[word])
        command.append(str(ROOT / word) if word.startswith("loop/") else word)
    if args.suite.startswith("collect") and args.seed in TEST_SEEDS | {s + k for s in TEST_SEEDS for k in range(1, 100)}:
        parser.error("collection must not use a test seed")
    out = ROOT / "logs/loop/results" / args.name / args.suite
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.parent / f"{args.suite}.log", "w") as log:
        code = subprocess.run([str(PYTHON), "dig_test.py", digger, "--out", str(out), *command], cwd=TRAINING,
                              stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        print(f"dig_test failed ({code}); see {out.parent / (args.suite + '.log')}", file=sys.stderr)
        return code
    return subprocess.run([str(PYTHON), str(LOOP / "report.py"), str(out)]).returncode


if __name__ == "__main__":
    sys.exit(main())
