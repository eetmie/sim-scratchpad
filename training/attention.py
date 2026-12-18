"""Show where an ACT checkpoint looks, and which image areas really change its actions.

    uv run python attention.py CHECKPOINT/pretrained_model_ema --episode 290 --out DIR     # dataset episode -> MP4
    uv run python attention.py CHECKPOINT/pretrained_model_ema --raw RAW/env_0 --number 2 --out DIR
    uv run python attention.py CHECKPOINT/pretrained_model_ema --summary 400 --out DIR     # averages -> PNG

Blue, attention: the decoder's cross-attention from the next --steps actions to each 32-pixel image cell, mean of the
heads. Earlier encoder layers mix the cells, so a hot cell is a hint, not proof.
Orange, effect: how much those actions change (mean absolute change, in standard deviations of the action) when that
area is blurred away. A cell that is blue but never orange is a fake hotspot: the model parks attention there.
One colour scale for the whole clip, so a frame without strong colours has no strong cells.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from inputs import PREFIX, policy_image  # noqa: E402
from policy_server import Policy  # noqa: E402

CELL = 32  # ResNet-18's stride
BLUE, ORANGE = (214, 120, 42), (52, 104, 235)  # BGR
SHOWN = {"cabin": "cabin camera", "arm": "arm camera", "surround": "remembered map", "heightmap": "current map"}


class Looker(Policy):
    def __init__(self, checkpoint, steps):
        super().__init__(checkpoint)
        self.steps, self.weights = steps, None
        self.policy.model.decoder.layers[-1].multihead_attn.register_forward_hook(self._keep)

    def _keep(self, module, inputs, output):
        self.weights = output[1]

    @torch.no_grad()
    def look(self, images, joints):
        """({image: attention per cell}, {image: effect per cell}, shares of attention on the latent and joints, and
        on registers)."""
        batch = self.batch(images, joints)
        plain = self.policy.predict_action_chunk(batch)[0, :self.steps]
        weights = self.weights[0, :self.steps].mean(0).float().cpu().numpy()
        attention, effect, start = {}, {}, 2  # latent and state come first
        for name in self.images:
            height, width = batch[PREFIX + name].shape[-2:]
            rows, columns = height // CELL + (height % CELL > 0), width // CELL
            attention[name] = weights[start:start + rows * columns].reshape(rows, columns)
            start += rows * columns
        others = float(weights[:2].sum()), float(weights[start:].sum())  # registers come last
        for name in self.images:
            picture = policy_image(name, images[name])[0]
            smooth = cv2.GaussianBlur(picture, (0, 0), 24)
            rows, columns = attention[name].shape
            covered = np.repeat(picture[None], rows * columns, axis=0)
            for cell in range(rows * columns):  # two cells wide, so that the neighbours do not give the object away
                y, x = divmod(cell, columns)
                area = np.s_[max(0, y * CELL - CELL // 2):(y + 1) * CELL + CELL // 2,
                             max(0, x * CELL - CELL // 2):(x + 1) * CELL + CELL // 2]
                covered[cell][area] = smooth[area]
            tiles = self.before({PREFIX + name: torch.from_numpy(covered).float()[:, None].expand(-1, 3, -1, -1) / 255,
                                 "observation.state": torch.zeros(len(covered), 3)})[PREFIX + name]
            many = {key: value.expand(len(covered), *value.shape[1:]) for key, value in batch.items()
                    if key.startswith("observation.")}
            many[PREFIX + name] = tiles
            changed = self.policy.predict_action_chunk(many)[:, :self.steps]
            effect[name] = (changed - plain).abs().mean((1, 2)).float().cpu().numpy().reshape(rows, columns)
        return attention, effect, others


def dataset_frames(frames, dataset, episodes, every):
    import pyarrow.parquet as pq

    table = pq.ParquetDataset(sorted((dataset / "data").glob("*/*.parquet"))).read(
        columns=["observation.state", "episode_index"])
    episode, state = table["episode_index"].to_numpy(), np.stack(table["observation.state"].to_numpy())
    described = json.loads((frames / "frames.json").read_text())["images"]
    arrays = {name: np.memmap(frames / d["file"], np.uint8, "r", shape=tuple(d["shape"])) for name, d in described.items()}
    for number in episodes:
        for frame in np.flatnonzero(episode == number)[::every]:
            yield {name: np.asarray(array[frame]) for name, array in arrays.items()}, state[frame]


def raw_frames(raw, number, every):
    from raw_to_lerobot import read_episodes

    for frames, info in read_episodes(raw):
        for count, (_, images, state, _) in enumerate(frames):
            if info["episode"] == number and count % every == 0:
                yield {"cabin": images["ir_cabin"], "arm": images["ir_arm"], "heightmap": images["front_mm"],
                       "surround": images["surround_mm"]}, state
        if info["episode"] == number:
            return


def overlay(name, grey, cells, scale, colour, size=(480, 640)):
    """The image with one colour laid over it, opaque where ``cells`` reaches ``scale``."""
    picture = policy_image(name, grey)[0]
    height = size[0]
    width = round(picture.shape[1] * height / picture.shape[0])
    picture = cv2.resize(picture, (width, height), interpolation=cv2.INTER_LINEAR)
    if name in ("cabin", "arm"):  # the infrared images are dark
        picture = np.clip(picture.astype(float) * 1.8, 0, 255)
    alpha = cv2.resize(np.clip(cells / scale, 0, 1).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    alpha = 0.85 * np.clip(alpha, 0, 1)[..., None]
    return (picture[..., None] * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)


def write(canvas, words, x, y, size=0.6):
    for colour, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(canvas, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, thick, cv2.LINE_AA)


def sheet(looker, images, attention, effect, scales, words):
    rows = []
    for cells, scale, colour, label in ((attention, scales[0], BLUE, "attention"),
                                        (effect, scales[1], ORANGE, "effect when covered")):
        row = []
        for name in looker.images:
            part = overlay(name, images[name], cells[name], scale, colour)
            write(part, f"{SHOWN[name]}: {label}", 10, 24)
            row.append(part)
        rows.append(np.hstack(row))
    write(rows[1], words, 10, rows[1].shape[0] - 14, 0.55)
    return np.vstack(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", help="Name in the file names; default: the run's folder")
    parser.add_argument("--episode", type=int, help="Dataset episode; 281 to 312 were not trained on")
    parser.add_argument("--raw", type=Path, help="One room's recording")
    parser.add_argument("--number", type=int, default=0, help="Episode in --raw")
    parser.add_argument("--summary", type=int, metavar="FRAMES", help="Average over this many held-out dataset frames")
    parser.add_argument("--every", type=int, default=5, help="Use every n-th frame of a clip")
    parser.add_argument("--steps", type=int, default=15, help="Actions of the chunk to explain")
    parser.add_argument("--dataset", type=Path, default=Path("/data/datasets/sand_splat_01/lerobot"))
    parser.add_argument("--frames", type=Path, default=HERE.parent / "logs/frames/sand_splat_01")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    name = args.name or checkpoint.parents[2].name
    args.out.mkdir(parents=True, exist_ok=True)
    looker = Looker(checkpoint, args.steps)
    if args.summary:
        held_out = range(281, 313)
        source = dataset_frames(args.frames, args.dataset, held_out, max(1, 45253 // args.summary))
        label = f"summary_{name}"
    elif args.raw:
        source, label = raw_frames(args.raw, args.number, args.every), f"{name}_{args.raw.name}_episode_{args.number}"
    else:
        source, label = dataset_frames(args.frames, args.dataset, [args.episode], args.every), f"{name}_{args.episode}"
    seen = [(images, *looker.look(images, joints)) for images, joints in source]
    scales = [np.percentile(np.concatenate([np.concatenate([c.ravel() for c in s[k].values()]) for s in seen]), 99)
              for k in (1, 2)]
    if not args.summary:
        import av

        path = args.out / f"{label}.mp4"
        with av.open(str(path), "w", options={"movflags": "faststart"}) as video:
            stream = None
            for count, (images, attention, effect, other) in enumerate(seen):
                picture = sheet(looker, images, attention, effect, scales, f"{count * args.every / 30:5.1f} s")
                if stream is None:
                    stream = video.add_stream("libx264", rate=max(1, 30 // args.every), options={"crf": "22"})
                    stream.height, stream.width, stream.pix_fmt = *picture.shape[:2], "yuv420p"
                for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format="bgr24")):
                    video.mux(packet)
            for packet in stream.encode():
                video.mux(packet)
        print(path)
        return
    mean = [{n: np.mean([s[k][n] for s in seen], axis=0) for n in looker.images} for k in (1, 2)]
    typical = {n: np.mean([policy_image(n, s[0][n])[0] for s in seen], axis=0).astype(np.uint8) for n in looker.images}
    scales = [max(m.max() for m in cells.values()) for cells in mean]
    cv2.imwrite(str(args.out / f"{label}.png"),
                sheet(looker, typical, *mean, scales, f"mean of {len(seen)} held-out frames, over the mean image"))
    report = {"frames": len(seen), "attention_share": dict(zip(
        ("latent and joints", "registers"), np.mean([s[3] for s in seen], axis=0).round(3).tolist()))}
    for n in looker.images:
        stack, moved = np.array([s[1][n].ravel() for s in seen]), np.array([s[2][n].ravel() for s in seen])
        report["attention_share"][n] = round(float(stack.sum(1).mean()), 3)
        hot = np.argsort(stack.mean(0))[::-1][:5]
        report[n] = {
            # 1: the same cells light up whatever the image shows
            "fixed_pattern": round(float(np.mean([np.corrcoef(row, stack.mean(0))[0, 1] for row in stack])), 3),
            "attention_vs_effect": round(float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(stack, moved)])), 3),
            "hottest_cells": [{"row": int(c // mean[0][n].shape[1]), "column": int(c % mean[0][n].shape[1]),
                               "attention": round(float(stack[:, c].mean()), 4),
                               "effect_rank": int((moved.mean(0) > moved[:, c].mean()).sum()) + 1} for c in hot],
            "mean_effect": round(float(moved.mean()), 4)}
    (args.out / f"{label}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
