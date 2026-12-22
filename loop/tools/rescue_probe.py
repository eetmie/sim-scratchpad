"""Did a model learn the way out of the pit floor, or only the rescues it was trained on? No simulator needed.

    training/.venv/bin/python loop/tools/rescue_probe.py seen DATASET FRAMES REPEATS CHECKPOINT...
    training/.venv/bin/python loop/tools/rescue_probe.py stuck RUN ROOM EPISODE FROM_S TO_S CHECKPOINT...

seen:  the commands on the first frames of the loaded rescues in the training data (episodes shown more than once in
       REPEATS, takeover_repeats.py), beside the expert's.
stuck: the commands on the frames of a stall in a test run (stall_poses.py lists them). Diagnosis only, never training.
Commands are the mean of the 15 executed steps, in the controller's signs. "Curls shut": scoop > 0.3 and no longer
pulling the arm in (tilt < 0.2), which is what the expert's rescue does.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

LOOP = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(LOOP / "training"), str(LOOP)]
from policy_server import Policy  # noqa: E402

STEPS, FIRST_FRAMES = 15, (0, 3, 6, 9, 12)


def line(name, commands):
    commands = np.array(commands)
    curls = np.mean((commands[:, 3] > 0.3) & (commands[:, 2] < 0.2))
    values = "  ".join(f"{joint} {value:+.2f}" for joint, value in zip(("slew", "lift", "tilt", "scoop"), commands.mean(0)))
    print(f"{name:20s} {len(commands):4d} frames  {values}  curls shut in {curls:.0%}", flush=True)


def seen(dataset, frames, repeats, *checkpoints):
    from frames_dataset import FrameDataset
    from inputs import PREFIX
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata("local/probe", root=dataset)
    data = FrameDataset(meta, frames, ("cabin", "arm"), range(meta.total_episodes), STEPS)
    first = np.asarray(meta.episodes["dataset_from_index"])
    items = [data[int(first[int(e)]) + i] for e, times in json.loads(Path(repeats).read_text()).items() if times > 1
             for i in FIRST_FRAMES]
    line("expert", [item["action"].numpy().mean(0) for item in items])
    for checkpoint in checkpoints:
        policy, commands = Policy(checkpoint), []
        for item in items:
            batch = policy.before({key: value[None].float() / 255 if key.startswith(PREFIX) else value[None]
                                   for key, value in item.items() if key.startswith("observation.")})
            with torch.no_grad():
                commands.append(policy.after(policy.policy.predict_action_chunk(batch))[0, :STEPS].float().cpu().numpy().mean(0))
        line(Path(checkpoint).parents[2].name, commands)


def stuck(run, room, episode, start, end, *checkpoints):
    from attention import raw_frames
    from bag_log import rooms

    policies = {Path(checkpoint).parents[2].name: Policy(checkpoint) for checkpoint in checkpoints}
    commands = {name: [] for name in policies}
    for second, (images, joints) in enumerate(raw_frames(rooms(Path(run))[0].with_name(f"env_{room}"), int(episode), 30)):
        if float(start) + 1 <= second < float(end) - 1:
            for name, policy in policies.items():
                commands[name].append(policy(images, joints)[:STEPS].mean(0))
    for name, values in commands.items():
        line(name, values)


if __name__ == "__main__":
    {"seen": seen, "stuck": stuck}[sys.argv[1]](*sys.argv[2:])
