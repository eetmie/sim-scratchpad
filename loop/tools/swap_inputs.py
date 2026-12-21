"""How much a trained model uses each input, on held-out sim frames: swap one input for another moment's.

    training/.venv/bin/python loop/tools/swap_inputs.py NAME... [--samples 3000]      (NAME: a folder in logs/act)

Swap change: how far the commands move when one input comes from another held-out moment, divided by how far they move
when the whole moment does (1.0 = that input carries everything, 0 = ignored). Error: L1 against the expert's next
0.5 s with the true inputs, and how much it grows when that input is swapped. Commands are the mean of the first 15
rows of the chunk, the rows the robot runs before it plans again.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training")]
from frames_dataset import FrameDataset, variant_metadata  # noqa: E402
from inputs import PREFIX  # noqa: E402
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata  # noqa: E402
from policy_server import Policy  # noqa: E402

STEPS = 15


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--dataset", type=Path, default=Path("/data/datasets/sand_splat_02b/lerobot"))
    parser.add_argument("--repo-id", default="local/sand_splat_02b")
    parser.add_argument("--frames", type=Path, default=ROOT / "logs/frames/sand_splat_02b_noisy")
    parser.add_argument("--held-out", type=int, default=64, help="The last this many episodes (train.py --held-out)")
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for name in args.names:
        policy = Policy(str(ROOT / "logs/act" / name / "checkpoints/last/pretrained_model_ema"))
        meta = variant_metadata(LeRobotDatasetMetadata(args.repo_id, root=args.dataset), policy.images)
        episodes = range(meta.total_episodes - args.held_out, meta.total_episodes)
        data = FrameDataset(meta, args.frames, policy.images, episodes, 50, stride=1)
        rng = np.random.default_rng(args.seed)
        pick = rng.choice(len(data), min(args.samples, len(data)), replace=False)
        items = [data[int(i)] for i in pick]
        other = rng.permutation(len(items))
        stack = {k: torch.stack([it[k] for it in items]) for k in items[0]}
        expert = stack["action"][:, :STEPS].numpy().mean(1)

        def run(swapped=()):
            out = []
            for a in range(0, len(items), 64):
                rows = np.arange(a, min(a + 64, len(items)))
                b = {}
                for k in (*policy.images, "state"):
                    key = "observation.state" if k == "state" else PREFIX + k
                    src = other[rows] if k in swapped else rows
                    b[key] = stack[key][src].float() / (1 if k == "state" else 255)
                with torch.no_grad():
                    out.append(policy.after(policy.policy.predict_action_chunk(policy.before(b)))[:, :STEPS]
                               .float().cpu().numpy().mean(1))
            return np.concatenate(out)

        base = run()
        full = np.abs(base[other] - base).mean()
        err = np.abs(base - expert).mean()
        parts = []
        for k in (*policy.images, "state"):
            moved = run((k,))
            parts.append(f"{k} {np.abs(moved - base).mean() / full:.2f} (error +{np.abs(moved - expert).mean() - err:.3f})")
        print(f"{name}: {len(items)} held-out frames, error {err:.3f}; swap change  " + "  ".join(parts), flush=True)


if __name__ == "__main__":
    main()
