"""Answer observations from the sim rooms with action chunks, over a local socket. Started by dig_test.py.

    uv run python policy_server.py CHECKPOINT/pretrained_model_ema --socket PATH
"""

import argparse
import os
import sys
from multiprocessing.connection import Listener, wait
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from inputs import NAMES, PREFIX, STRIP, policy_image, policy_state, strip  # noqa: E402

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from robot_dataset import urdf_radians  # noqa: E402
from ros2.sensors import COMMAND_SIGN  # noqa: E402


def quiet(actions, band):
    """Commands under ``band`` as an exact zero, unchanged from twice that on and a straight line in between. A trained
    policy hardly ever answers exactly 0, and the robot drives a valve or the slew motor to the edge of its dead band
    for anything else, which keeps a turning slew turning. No jump, so rounding on the robot cannot flip a command."""
    if not band:
        return actions
    size = actions.abs()
    return torch.where(size < 2 * band, actions.sign() * (2 * (size - band)).clamp(min=0), actions)


class Policy:
    """A trained ACT checkpoint: grey images by name and slew/lift/tilt/scoop angles in, (chunk, 4) valve demands out,
    in the units of the datasets (robot_dataset.py): native degrees and the controller's signs.

    Checkpoints from before 2026-12-23 saw URDF radians and answered in the signs of /excavator/command. Their image
    names (cabin, arm, ...) tell them apart, and they are converted here, so both kinds are used alike.
    ``zero_band`` is ``quiet``'s."""

    def __init__(self, checkpoint, device="cuda", zero_band=0.0):
        import configuration_act_extras  # noqa: F401, so that LeRobot knows this type
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.zero_band = zero_band
        kind = PreTrainedConfig.from_pretrained(checkpoint).type
        self.policy = get_policy_class(kind).from_pretrained(checkpoint).to(device).eval()
        names = [key.removeprefix(PREFIX) for key in self.policy.config.image_features]
        self.native = set(names) <= set(NAMES)
        self.images = [NAMES[name] for name in names] if self.native else names
        self.keys = dict(zip(self.images, self.policy.config.image_features))
        self.strip = bool(self.policy.config.env_state_feature)
        if self.strip:
            self.images.append("heightmap")  # the rooms send it; the policy gets the strip
        self.before, self.after = make_pre_post_processors(self.policy.config, pretrained_path=str(checkpoint))

    def batch(self, images, joints):
        batch = {self.keys[name]: torch.from_numpy(policy_image(name, images[name])).float()[None] / 255
                 for name in self.keys}
        if self.strip:
            batch[STRIP] = torch.from_numpy(strip(images["heightmap"], joints))[None]
        joints = joints if self.native else urdf_radians(joints)
        batch["observation.state"] = torch.from_numpy(policy_state(joints).copy())[None]
        return self.before(batch)

    @torch.no_grad()
    def __call__(self, images, joints):
        chunk = self.after(self.policy.predict_action_chunk(self.batch(images, joints))[0]).float()
        chunk = quiet(chunk, self.zero_band).cpu().numpy()
        return chunk if self.native else chunk * np.array(COMMAND_SIGN, np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--zero-band", type=float, default=0.0, help="Commands under this become 0, see quiet()")
    args = parser.parse_args()
    policy = Policy(args.checkpoint, zero_band=args.zero_band)
    with Listener(args.socket, "AF_UNIX") as listener:
        print("ready", flush=True)
        rooms = []
        while True:
            for ready in wait([listener._listener._socket, *rooms]):
                if ready not in rooms:
                    rooms.append(listener.accept())
                    rooms[-1].send(policy.images)
                    continue
                try:
                    ready.send(policy(*ready.recv()))
                except (EOFError, OSError):
                    rooms.remove(ready)


if __name__ == "__main__":
    main()
