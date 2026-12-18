"""Refuse to run when a locked part of the loop has changed: the judging, the scenes, the sim, the loop's own rules.

    python3 loop/check_locked.py            # exit 1 and name what changed
    python3 loop/check_locked.py --record   # the person running the loop, after an intended change: new hashes

Entries in locked.txt are whole files (path) or single functions and classes (path::Name or path::Class.method), so
the expert's planning in dig_expert.py stays open to the loop while its scene randomization does not.
"""

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

LOOP = Path(__file__).resolve().parent
ROOT = LOOP.parent
LIST, HASHES = LOOP / "locked.txt", LOOP / "locked.sha256.json"


def source(entry):
    path, _, name = entry.partition("::")
    text = (ROOT / path).read_text()
    if not name:
        return text
    node = ast.parse(text)
    for part in name.split("."):
        node = next(n for n in ast.iter_child_nodes(node)
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.name == part)
    return ast.get_source_segment(text, node)


def entries():
    return [line.split("#")[0].strip() for line in LIST.read_text().splitlines() if line.split("#")[0].strip()]


def digests():
    return {entry: hashlib.sha256(source(entry).encode()).hexdigest() for entry in entries()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    now = digests()
    if args.record:
        HASHES.write_text(json.dumps(now, indent=1) + "\n")
        print(f"recorded {len(now)} locked entries")
        return 0
    recorded = json.loads(HASHES.read_text())
    changed = [entry for entry in sorted(set(now) | set(recorded)) if now.get(entry) != recorded.get(entry)]
    if changed:
        print("LOCKED PARTS CHANGED, not running:\n  " + "\n  ".join(changed), file=sys.stderr)
        return 1
    print(f"locked parts unchanged ({len(now)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
