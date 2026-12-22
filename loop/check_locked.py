"""Refuse to run when a locked part of the loop has changed: the judging, the scenes, the sim, the loop's own rules.

    python3 loop/check_locked.py            # exit 1 and name what changed
    python3 loop/check_locked.py --record   # the person running the loop, after an intended change: new hashes

Entries in locked.txt are whole files (path), single functions, classes and module constants (path::Name or
path::Class.method), so the expert's planning in dig_expert.py stays open to the loop while its scene randomization
does not, or files of the external valve models (actuator:path, in the checkout actuator_repo.py finds).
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
sys.path.insert(0, str(ROOT))
from actuator_repo import actuator_checkout  # noqa: E402

ACTUATOR = "actuator:"


def defines(node, name):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
        return node.name == name
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(
        node, (ast.AnnAssign, ast.AugAssign)) else []
    return any(isinstance(n, ast.Name) and n.id == name for target in targets for n in ast.walk(target))


def source(entry):
    """The bytes an entry stands for; a name defined more than once gives every definition."""
    if entry.startswith(ACTUATOR):
        return (actuator_checkout() / entry.removeprefix(ACTUATOR)).read_bytes()
    path, _, name = entry.partition("::")
    if not name:
        return (ROOT / path).read_bytes()
    text = (ROOT / path).read_text()
    nodes = [ast.parse(text)]
    for part in name.split("."):
        nodes = [n for node in nodes for n in ast.iter_child_nodes(node) if defines(n, part)]
    if not nodes:
        raise LookupError(f"{name} is not defined in {path}")
    return "\n".join(ast.get_source_segment(text, node) for node in nodes).encode()


def entries():
    return [line.split("#")[0].strip() for line in LIST.read_text().splitlines() if line.split("#")[0].strip()]


def digest(entry):
    """The entry's hash, or None when it is missing."""
    try:
        return hashlib.sha256(source(entry)).hexdigest()
    except (OSError, LookupError):
        return None


def digests():
    return {entry: digest(entry) for entry in entries()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    now = digests()
    if args.record:
        missing = [entry for entry, value in now.items() if value is None]
        if missing:
            print("MISSING, nothing recorded:\n  " + "\n  ".join(missing), file=sys.stderr)
            return 1
        HASHES.write_text(json.dumps(now, indent=1) + "\n")
        print(f"recorded {len(now)} locked entries")
        return 0
    recorded = json.loads(HASHES.read_text())
    changed = [entry for entry in sorted(set(now) | set(recorded))
               if now.get(entry) is None or now[entry] != recorded.get(entry)]
    if changed:
        print("LOCKED PARTS CHANGED, not running:\n  " + "\n  ".join(changed), file=sys.stderr)
        return 1
    print(f"locked parts unchanged ({len(now)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
