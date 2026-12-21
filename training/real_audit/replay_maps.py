"""Map models on the recorded real drive, no machine involved: their commands beside the human's, with the real front
height map (robot pipeline, cabin and arm fused), a map from another moment, and the real map raised to the sim's level.

    ../.venv/bin/python replay_maps.py NAME... [--out FILE]      (NAME: a folder in logs/act)

Swap change: how far the commands move when one input comes from another moment, divided by how far they move when the
whole moment (images, map and joints) does. 1.0 = the input carries everything, 0 = it is ignored.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch

T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T), str(T.parent), str(T / "real_audit")]
import load  # noqa: E402
from inputs import PREFIX, policy_image  # noqa: E402
from policy_server import Policy  # noqa: E402
from ros2.map_contract import height_image  # noqa: E402
import av  # noqa: E402
import cv2  # noqa: E402

MAPS = Path("/data/datasets/human-driving-demo001-maps/cabin-arm-fused/heightmaps")
ACT = T.parent / "logs/act"
SIGN = np.array([1, -1, -1, 1])
OFF = np.array([0, 0, -0.02813, 0.00355])
EVERY, STEPS, RAISE_MM = 5, 15, 17


def video(episode, camera):
    name = "cabin" if camera == "cam2" else "arm"
    with av.open(str(load.REAL / episode / f"{camera}.ir.av1.mkv")) as v:
        return np.stack([policy_image(name, f.to_ndarray(format="gray"))[0] for f in v.decode(video=0)])


def front_maps(episode, raise_mm=0, fill=False):
    """fill: small holes (unknown cells inside the seen area, up to 2 cells from known ones) filled from their neighbours."""
    mm = np.concatenate([np.load(f)["front_mm"] for f in sorted(glob.glob(str(MAPS / f"episode-{episode:03d}/frame-*.npz")))])
    known = mm != -32768
    mm = np.where(known, mm.astype(np.int32) + raise_mm, mm)
    grey = [height_image(m) for m in mm]
    if fill:
        kernel = np.ones((5, 5), np.uint8)
        grey = [cv2.inpaint(g, ((g == 0) & (cv2.morphologyEx((g > 0).astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0))
                            .astype(np.uint8), 2, cv2.INPAINT_TELEA) for g in grey]
    return np.stack([policy_image("heightmap", g)[0] for g in grey])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--out", type=Path, default=T.parent / "logs/loop/real_replay/maps.npz")
    args = parser.parse_args()
    models = {n: Policy(str(ACT / n / "checkpoints/last/pretrained_model_ema")) for n in args.names}
    rng = np.random.default_rng(0)
    store = {}
    for number, e in enumerate(load.real_episodes()):
        cab, arm = video(e["name"], "cam2"), video(e["name"], "cam1")
        maps, raised, filled = front_maps(number), front_maps(number, RAISE_MM), front_maps(number, fill=True)
        q = np.unwrap(e["q"], axis=0) + OFF
        n = min(len(q), len(cab), len(arm), len(maps))
        at = np.arange(0, n - STEPS, EVERY)
        other = rng.permutation(at)
        store[e["name"] + "/human"] = np.array([(e["req"] * SIGN)[i:i + STEPS].mean(0) for i in at])
        print(e["name"], "rows", len(q), "video", len(cab), len(arm), "maps", len(maps), flush=True)
        for name, p in models.items():
            images = p.images

            def run(pick, **replace):
                out = []
                for a in range(0, len(at), 32):
                    i = at[a:a + 32]
                    j = {k: v[a:a + 32] for k, v in pick.items()}
                    src = {"cabin": cab, "arm": arm, "heightmap": replace.get("heightmap_src", maps)}
                    b = {PREFIX + k: torch.from_numpy(src[k][j.get(k, i)]).float().div(255)[:, None].expand(-1, 3, -1, -1)
                         for k in images}
                    b["observation.state"] = torch.from_numpy(q[j.get("state", i)][:, 1:].astype(np.float32))
                    b = p.before(b)
                    with torch.no_grad():
                        out.append(p.after(p.policy.predict_action_chunk(b))[:, :STEPS].float().cpu().numpy().mean(1))
                return np.concatenate(out)

            store[f"{e['name']}/{name}"] = run({})
            store[f"{e['name']}/{name}/all_other"] = run({k: other for k in (*images, "state")})
            for k in (*images, "state"):
                store[f"{e['name']}/{name}/{k}_other"] = run({k: other})
            if "heightmap" in images:
                store[f"{e['name']}/{name}/raised"] = run({}, heightmap_src=raised)
                store[f"{e['name']}/{name}/filled"] = run({}, heightmap_src=filled)
    np.savez(args.out, **store)
    eps = [k[:-6] for k in store if k.endswith("/human")]
    H = np.concatenate([store[e + "/human"] for e in eps])
    on = np.abs(H) > 0.3
    for name, p in models.items():
        def agree(tag):
            A = np.concatenate([store[f"{e}/{name}{tag}"] for e in eps])
            same = [np.mean(A[on[:, j], j] * np.sign(H[on[:, j], j]) > 0.15) for j in range(4)]
            r = [np.corrcoef(A[:, j], H[:, j])[0, 1] for j in range(4)]
            return A, "same " + " ".join(f"{s:4.0%}" for s in same) + " | r " + " ".join(f"{x:+.2f}" for x in r)
        A, line = agree("")
        print(f"\n{name}  (slew lift tilt scoop)\n  real map      {line}")
        if "heightmap" in p.images:
            print(f"  map elsewhere {agree('/heightmap_other')[1]}\n  map +{RAISE_MM} mm    {agree('/raised')[1]}\n  holes filled  {agree('/filled')[1]}")
        full = np.abs(agree("/all_other")[0] - A).mean()
        swaps = {k: np.abs(agree(f"/{k}_other")[0] - A).mean() / full for k in (*p.images, "state")}
        print("  swap change   " + "  ".join(f"{k} {v:.2f}" for k, v in swaps.items()))


if __name__ == "__main__":
    main()
