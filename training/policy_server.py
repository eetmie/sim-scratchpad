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
import torch  # noqa: E402
from inputs import PREFIX, policy_image, policy_state  # noqa: E402


class Policy:
    """A trained ACT checkpoint: grey images by name and slew/lift/tilt/scoop angles in, (chunk, 4) actions out."""

    def __init__(self, checkpoint, device="cuda"):
        import configuration_act_extras  # noqa: F401, so that LeRobot knows this type
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        kind = PreTrainedConfig.from_pretrained(checkpoint).type
        self.policy = get_policy_class(kind).from_pretrained(checkpoint).to(device).eval()
        self.images = [key.removeprefix(PREFIX) for key in self.policy.config.image_features]
        self.before, self.after = make_pre_post_processors(self.policy.config, pretrained_path=str(checkpoint))

    def batch(self, images, joints):
        batch = {PREFIX + name: torch.from_numpy(policy_image(name, images[name])).float()[None] / 255
                 for name in self.images}
        batch["observation.state"] = torch.from_numpy(policy_state(joints).copy())[None]
        return self.before(batch)

    @torch.no_grad()
    def __call__(self, images, joints):
        return self.after(self.policy.predict_action_chunk(self.batch(images, joints))[0]).float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    policy = Policy(args.checkpoint)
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
