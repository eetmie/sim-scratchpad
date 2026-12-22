"""Where the external valve models live: one lookup for the sim, the lock and the tools. Standard library only."""

import os
from pathlib import Path

PARENT = Path(__file__).resolve().parent.parent
# The pinned checkout of a release first: the plain checkout is also used to train new models and changes branch.
NAMES = ("Isaac-hydraulic-actuator-release", "Isaac-hydraulic-actuator")


def actuator_checkout(path=None):
    """``path``, else HYDRAULIC_ACTUATOR_REPO, else the first of NAMES beside this repository."""
    chosen = path or os.environ.get("HYDRAULIC_ACTUATOR_REPO")
    folders = [Path(chosen)] if chosen else [PARENT / name for name in NAMES]
    for folder in folders:
        if (folder / "actuators/hydraulic_actuator.py").is_file():
            return folder.resolve()
    raise FileNotFoundError(f"Hydraulic actuator checkout not found: {folders[0]}; use --actuator-repo PATH")
