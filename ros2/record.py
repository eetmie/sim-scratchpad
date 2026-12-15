#!/usr/bin/env python3
"""Record a session bag: every topic the profile names, with plain `ros2 bag record` (MCAP).

    source /opt/ros/<distro>/setup.bash
    ros2/record.py ros2/kaivuri_ir.json logs/bags/session-001 [--sim] [extra ros2 bag record arguments]

--sim stamps the bag with /clock (simulation time); without it, the wall clock. One bag holds a whole session;
the episode topic marks the takes, where the LeRobot converter cuts it. Record more than the dataset needs
("also_record", or extra arguments such as `--all-topics`): the converter only reads the features.
"""

import argparse
import json
import os


def command(profile, out, sim=False, extra=()):
    topics = [profile["episode_topic"], *(f["topic"] for f in profile["features"].values()), *profile["also_record"]]
    topics = list(dict.fromkeys(topics))
    clock = ["--use-sim-time"] if sim else []
    return ["ros2", "bag", "record", "-s", "mcap", "-o", out, *clock, "--topics", *topics, *extra]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile")
    parser.add_argument("out")
    parser.add_argument("--sim", action="store_true")
    args, extra = parser.parse_known_args()
    with open(args.profile) as stream:
        argv = command(json.load(stream), args.out, args.sim, extra)
    print(" ".join(argv), flush=True)
    os.execvp(argv[0], argv)
