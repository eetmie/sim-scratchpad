"""Train one ACT variant with LeRobot's own training loop, on unpacked frames.

    uv run python train.py cabin_arm --dataset DIR --frames DIR --out ../logs/act/cabin_arm [--steps 100000] [any lerobot-train option]

The last 10 % of the episodes are held out: "eval_loss" is the mean absolute error of the predicted actions on them, in
standard deviations. Checkpoints are ordinary LeRobot ones; ``pretrained_model_ema`` has the averaged weights.
``--repeat`` shows some training episodes more often, such as short takeovers among hours of demonstrations, or not at
all. Nothing is uploaded. ``--policy.type=act_extras`` adds the options of configuration_act_extras.py.
``--resume=true --config_path=OUT/checkpoints/last/pretrained_model/train_config.json`` goes on from there.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import VARIANTS  # noqa: E402

HELD_OUT, HELD_OUT_STRIDE = 0.1, 15


def repeating_sampler(sampler, times):
    """``sampler`` (EpisodeAwareSampler) with episode e of the dataset ``times[e]`` times in an epoch."""
    import numpy as np

    class Repeating(sampler):
        def __init__(self, first, last, *args, **options):
            super().__init__(first, last, *args, **options)
            if options.get("drop_n_first_frames"):
                raise ValueError("Episodes are told apart by their first frame, so none may be dropped")
            episode = {int(frame): e for e, frame in enumerate(first)}
            counts = [times.get(episode[int(frame)], 1) for frame in self._starts]
            lengths = np.repeat(np.diff(np.r_[0, self._cum_lengths]), counts)
            self._starts, self._cum_lengths = np.repeat(self._starts, counts), np.cumsum(lengths)
            self._num_frames = int(self._cum_lengths[-1])
            print(f"Repeated episodes: {self._num_frames} frames an epoch", flush=True)

    return Repeating


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="From bag_to_lerobot.py")
    parser.add_argument("--frames", type=Path, required=True, help="Its frames, from unpack_frames.py or noisy_frames.py")
    parser.add_argument("--change-images", action="store_true", help="Random image changes, see image_changes.py")
    parser.add_argument("--repeat", type=Path, metavar="JSON",
                        help="{episode: times it is shown per epoch}, 0 leaves it out; the others once")
    parser.add_argument("--held-out", type=int, metavar="EPISODES", help="Hold out this many instead of 10 %%")
    parser.add_argument("--steps", type=int, default=100_000)
    args, extra = parser.parse_known_args()

    import configuration_act_extras  # noqa: F401, adds --policy.type=act_extras
    import torch
    from frames_dataset import FrameDataset, variant_metadata
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.scripts import lerobot_train
    from lerobot.utils.constants import IMAGENET_STATS

    images = VARIANTS[args.variant]

    def datasets(cfg):
        meta = variant_metadata(LeRobotDatasetMetadata(cfg.dataset.repo_id, root=args.dataset), images)
        for key in meta.camera_keys:
            for name, values in IMAGENET_STATS.items():
                meta.stats[key][name] = torch.tensor(values, dtype=torch.float32)
        train = meta.total_episodes - (args.held_out or math.ceil(meta.total_episodes * HELD_OUT))
        chunk = cfg.policy.chunk_size
        return (FrameDataset(meta, args.frames, images, range(train), chunk, change=args.change_images),
                FrameDataset(meta, args.frames, images, range(train, meta.total_episodes), chunk, HELD_OUT_STRIDE))

    lerobot_train.make_train_eval_datasets = datasets
    if args.repeat:
        lerobot_train.EpisodeAwareSampler = repeating_sampler(
            lerobot_train.EpisodeAwareSampler, {int(e): n for e, n in json.loads(args.repeat.read_text()).items()})
    options = {
        "dataset.repo_id": f"local/{args.dataset.resolve().parent.name}", "dataset.root": args.dataset, "dataset.eval_split": HELD_OUT,
        "policy.type": "act", "policy.push_to_hub": "false", "policy.device": "cuda",
        "policy.chunk_size": 50, "policy.n_action_steps": 15,
        "policy.optimizer_lr": 3e-5, "policy.optimizer_lr_backbone": 3e-5,
        "batch_size": 32, "steps": args.steps, "num_workers": 4, "accelerator.mixed_precision": "bf16",
        "ema.type": "warmup", "eval_steps": 5000, "save_freq": 20_000, "log_freq": 500, "env_eval_freq": 0,
        "trackio.enable": "false", "output_dir": args.out.resolve(), "job_name": args.variant,
    }
    if "--resume=true" in extra:  # the checkpoint's own settings, see above
        options = {}
    given = {option.split("=")[0].lstrip("-") for option in extra}
    sys.argv = ["lerobot-train", *(f"--{k}={v}" for k, v in options.items() if k not in given), *extra]
    lerobot_train.main()


if __name__ == "__main__":
    main()
