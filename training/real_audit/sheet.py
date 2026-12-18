"""Real IR frames beside the sim frame with the nearest joint angles; and image statistics."""
import json, numpy as np, av, load
from pathlib import Path
from PIL import Image, ImageDraw
import pyarrow.parquet as pq
F = Path("/home/joel/IsaacLab/scripts/sim-scratchpad-act/logs/frames/sand_splat_01")
desc = json.loads((F / "frames.json").read_text())["images"]
sim_img = {n: np.memmap(F / desc[n]["file"], np.uint8, "r", shape=tuple(desc[n]["shape"])) for n in ("cabin", "arm")}
tb = pq.ParquetDataset(sorted(Path("/data/datasets/sand_splat_01/lerobot/data").glob("*/*.parquet"))).read(columns=["observation.state"])
sim_q = np.degrees(np.stack(tb["observation.state"].to_numpy()))
R = load.real_episodes()

def frames(ep, cam, wanted):
    out = {}
    with av.open(str(load.REAL / ep / f"{cam}.ir.av1.mkv")) as v:
        for i, f in enumerate(v.decode(video=0)):
            if i in wanted: out[i] = f.to_ndarray(format="gray")
            if i > max(wanted): break
    return out

W = np.array([0.3, 1, 1, 1])  # slew counts less: the room differs anyway
rows = []
for e, picks in ((R[1], np.linspace(200, len(R[1]["t"]) - 200, 6).astype(int)), (R[4], np.array([1500, 1900]))):
    cab, arm = frames(e["name"], "cam2", set(picks)), frames(e["name"], "cam1", set(picks))
    for p in picks:
        q = np.degrees(e["q"][p]); k = int(np.argmin((np.abs(sim_q - q) * W).sum(1)))
        rows.append((e["name"][8:14], p, q, sim_q[k], cab[p], arm[p], sim_img["cabin"][k], sim_img["arm"][k]))

w, h = 320, 240
sheet = Image.new("L", (4 * w + 30, len(rows) * (h + 22) + 26), 255); d = ImageDraw.Draw(sheet)
for c, t in enumerate(("real cabin", "sim cabin (nearest pose)", "real arm", "sim arm (nearest pose)")): d.text((c * (w + 10) + 4, 6), t, fill=0)
for r, (ep, p, q, qs, rc, ra, sc, sa) in enumerate(rows):
    y = 26 + r * (h + 22)
    for c, im in enumerate((rc, sc, ra, sa)):
        sheet.paste(Image.fromarray(np.asarray(im)).resize((w, h)), (c * (w + 10), y))
    d.text((4, y + h + 4), f"real ep {ep} frame {p}: slew/lift/tilt/scoop {q.round(0).astype(int).tolist()} deg   sim nearest {qs.round(0).astype(int).tolist()}", fill=0)
sheet.save("pose_matched.png")

def stats(imgs): a = np.stack([np.asarray(i, float) for i in imgs]); return f"mean {a.mean():5.1f}  std {a.std():5.1f}  p1 {np.percentile(a,1):3.0f}  p99 {np.percentile(a,99):3.0f}  dark<10 {100*(a<10).mean():4.1f}%  bright>245 {100*(a>245).mean():4.1f}%"
for cam, key in (("cam2", "cabin"), ("cam1", "arm")):
    real = []
    for e in R:
        n = len(e["t"]); real += list(frames(e["name"], cam, set(range(0, n, 150))).values())
    real = [np.asarray(Image.fromarray(x).resize((320, 240))) for x in real]
    idx = np.random.default_rng(0).choice(len(sim_img[key]), 200, replace=False)
    print(f"{key:5s} real ({len(real)} frames): {stats(real)}")
    print(f"{key:5s} sim  (200 frames): {stats([sim_img[key][i] for i in sorted(idx)])}")
