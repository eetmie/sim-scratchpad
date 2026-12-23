"""Export an ACT checkpoint for the robot: one ONNX graph, its boundary and reference chunks from real frames.

    .venv/bin/python export_act_bundle.py CHECKPOINT/pretrained_model_ema --recording SESSION --out BUNDLE
        [--maps DIR]   (a policy with the front height map, for takes without their own heightmaps.npz)

The bundle follows jetson-orin-nano-vla: the robot builds a TensorRT engine from ``act.onnx`` and refuses to run
unless the engine reproduces ``fixture.npz``, made here by the stock PyTorch policy from raw camera frames and the
robot's own joint angles. kp-ros' tools/vla_live.py runs it (vla_act.py).

Inside the graph: grey to three channels, normalisation, the policy, un-normalisation, and commands under --zero-band
as an exact zero. Outside, in ``bundle.json``:
which camera is which, the image size, the joint angle offsets and the command signs (ros2/sensors.py). The front height
map goes in as the robot's signed millimetres; bundle.json says how they become grey (ros2/map_contract.py).
Needs onnx, and onnxruntime to check the graph.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import av
import numpy as np
import torch
from inputs import KEYS, SIZES, STATE, policy_image
from policy_server import Policy, quiet

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from heightmap_config import load_profile  # noqa: E402
from ros2.map_contract import UNKNOWN_MM, height_image  # noqa: E402
from ros2.sensors import AXES, COMMAND_SIGN, URDF_OFFSET  # noqa: E402

CAMERAS = {name: KEYS[name] for name in ("cabin", "arm")}  # the recorder's names
MAPS = {"heightmap": "front_mm"}  # the policy's name, the robot's array


class Graph(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.model, self.names, self.zero_band = policy.policy.model, policy.images, policy.zero_band
        self.unit = 180 / np.pi if policy.native else 1.0  # the robot gives radians
        stats = {}
        for step in (*policy.before.steps, *policy.after.steps):
            stats.update(getattr(step, "_tensor_stats", None) or {})
        for name, key in (*policy.keys.items(), ("state", "observation.state"), ("action", "action")):
            for kind in ("mean", "std"):
                value = stats[key][kind].detach().float().cpu()
                self.register_buffer(f"{name}_{kind}", value.reshape(3, 1, 1) if name in policy.keys else value)

    def forward(self, state, *images):
        batch = {"observation.state": (state * self.unit - self.state_mean) / (self.state_std + 1e-8)}
        batch["observation.images"] = [
            (image.expand(-1, 3, -1, -1) - getattr(self, f"{n}_mean")) / (getattr(self, f"{n}_std") + 1e-8)
            for n, image in zip(self.names, images)]
        return quiet(self.model(batch)[0] * (self.action_std + 1e-8) + self.action_mean, self.zero_band)


def take_maps(take, number, rows, wanted, maps):
    """Front maps [mm] at the wanted frames: the take's own heightmaps.npz, the latest map published by the time both
    frames were there, as the robot reads it live; otherwise ``maps``, one per frame (episode-NNN/frame-*.npz)."""
    own = take / "heightmaps.npz"
    if own.is_file():
        data = np.load(own)
        seen = [max(rows[i]["cam1"]["host_monotonic_ns"], rows[i]["cam2"]["host_monotonic_ns"]) for i in wanted]
        at = np.searchsorted(data["publish_host_ns"], seen, side="right") - 1
        if (at < 0).any():
            raise SystemExit(f"{take.name}: a sample before the first map")
        return data["front_mm"][at]
    if maps is None:
        raise SystemExit(f"{take.name} has no heightmaps.npz: give --maps")
    files = sorted((maps / f"episode-{number:03d}").glob("frame-*.npz"))
    return np.concatenate([np.load(f)["front_mm"] for f in files])[wanted]


def real_samples(session, count, names, maps=None):
    """``count`` moments spread over a recording: {camera: (n, 480, 640) raw grey frames, map: (n, 64, 64) int16 mm},
    native angles [rad]."""
    takes = sorted(session.glob("episode-*.ready"))
    raw, angles = {name: [] for name in names}, []
    for number, (take, share) in enumerate(zip(takes, np.array_split(np.arange(count), len(takes)))):
        rows = [r for r in map(json.loads, open(take / "samples.jsonl")) if "frame_index" in r]
        wanted = np.linspace(60, len(rows) - 60, len(share)).astype(int).tolist()
        angles += [rows[i]["status"]["angles_rad"] for i in wanted]
        for name in names:
            if name in MAPS:
                raw[name] += list(take_maps(take, number, rows, wanted, maps))
                continue
            with av.open(str(take / f"{CAMERAS[name]}.ir.av1.mkv")) as video:
                raw[name] += [f.to_ndarray(format="gray") for i, f in enumerate(video.decode(video=0)) if i in wanted]
    return {name: np.stack(items) for name, items in raw.items()}, np.array(angles)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--recording", type=Path, required=True, help="A real session with cam1/cam2 .ir.av1.mkv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--maps", type=Path, help="front maps one per frame, for takes without heightmaps.npz")
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--zero-band", type=float, default=0.02, help="Commands under this become 0, see quiet() in "
                        "policy_server.py (default: 0.02; 0 leaves them)")
    args = parser.parse_args()
    policy = Policy(args.checkpoint, zero_band=args.zero_band)
    config = policy.policy.config
    if getattr(config, "direct_maps", False) or not set(policy.images) <= set(CAMERAS) | set(MAPS):
        parser.error(f"only camera and front map policies are supported, this one has {policy.images}")
    args.out.mkdir(parents=True)

    raw, angles = real_samples(args.recording, args.samples, policy.images, args.maps)
    limit = load_profile()["height_color_limit_m"]  # as the sim rooms and bag_to_lerobot.py colour the maps

    def grey(name, image):
        return height_image(image, limit) if name in MAPS else image

    # What the robot adds to its angles and multiplies the answer with; nothing for a policy in its own units.
    offset, sign = (np.zeros(4), np.ones(4, int)) if policy.native else (np.array(URDF_OFFSET), np.array(COMMAND_SIGN))
    small = {n: np.stack([policy_image(n, grey(n, f))[0] for f in raw[n]]) for n in policy.images}
    reference = np.stack([policy({n: grey(n, raw[n][i]) for n in policy.images}, np.rad2deg(angles[i]))
                          for i in range(len(angles))])  # valve demands in the controller's signs

    torch.backends.mha.set_fastpath_enabled(False)
    graph = Graph(policy).eval()
    state = torch.from_numpy((angles + offset)[:, 1:].astype(np.float32))
    images = [torch.from_numpy(small[n][:, None].astype(np.float32) / 255) for n in policy.images]

    def run(device):
        graph.to(device)
        with torch.no_grad():
            return np.concatenate([graph(*(x[i:i + 1].to(device) for x in (state, *images))).cpu().numpy()
                                   for i in range(len(state))])

    # Each step against its like: the GPU's and the CPU's convolutions already differ by about 0.002 of full stick.
    errors = {"graph": float(np.abs(run("cuda") * sign - reference).max())}
    on_cpu = run("cpu")
    path = args.out / "act.onnx"
    torch.onnx.export(graph, (state[:1], *(x[:1] for x in images)), str(path), dynamo=False, opset_version=17,
                      input_names=["state", *policy.images], output_names=["actions"])
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    onnx = np.concatenate([session.run(None, {"state": state[i:i + 1].numpy(), **{
        n: x[i:i + 1].numpy() for n, x in zip(policy.images, images)}})[0] for i in range(len(state))])
    errors["onnx"] = float(np.abs(onnx - on_cpu).max())
    if max(errors.values()) > 1e-4:
        raise SystemExit(f"the export differs from the policy: {errors}")

    np.savez_compressed(args.out / "fixture.npz", angles_rad=angles, valves=np.clip(reference, -1, 1),
                        **{f"raw_{n}": raw[n] for n in policy.images}, **{f"small_{n}": small[n] for n in policy.images})
    weights = args.checkpoint / "model.safetensors"
    (args.out / "bundle.json").write_text(json.dumps({
        "policy": "act_excavator", "name": args.out.name, "graph": "act.onnx",
        "graph_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source": {"checkpoint": str(args.checkpoint.resolve()), "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()},
        "fps": 30, "chunk": config.chunk_size, "replan_rows": config.n_action_steps,
        "task": "dig sand and pour it into the container",
        "images": {n: {"height": SIZES[n][0], "width": SIZES[n][1], "scale": 1 / 255,
                       **({"resize": "nearest_exact", "source": MAPS[n], "unit": "mm", "unknown_mm": UNKNOWN_MM,
                           "grey": {"limit_m": limit, "zero": 128, "span": 112, "unknown": 0}}
                          if n in MAPS else {"resize": "area"})} for n in policy.images},
        "state": {"joints": list(STATE), "unit": "rad", "offset": [float(offset[AXES.index(n)]) for n in STATE]},
        "action": {"joints": list(AXES), "sign": [int(s) for s in sign], "clip": 1.0,
                   "zero_band": args.zero_band},
        "fixture": {"file": "fixture.npz", "samples": len(angles), "recording": args.recording.name,
                    "source": "PyTorch FP32 on the GPU", "max_abs": 0.005,
                    "export_max_abs": errors},
    }, indent=1) + "\n")
    print(f"{args.out}: {len(angles)} reference chunks, largest difference {errors}")


if __name__ == "__main__":
    main()
