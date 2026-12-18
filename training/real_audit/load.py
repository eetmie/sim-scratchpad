"""Real human drive (30 Hz frame rows) and the sim dataset, in the robot's native angle and command convention."""
import json, sys
from pathlib import Path
import numpy as np
W = Path("/home/joel/IsaacLab/scripts/sim-scratchpad-act"); sys.path.insert(0, str(W))
from ros2.sensors import NATIVE_ANGLE_SIGN, URDF_OFFSET
REAL = Path("/data/datasets/human-driving-demo001")
AXES = ("slew", "lift", "tilt", "scoop")

def real_episodes():
    out = []
    for ep in sorted(REAL.glob("episode-*.ready")):
        t, q, req, app, fi = [], [], [], [], []
        for line in open(ep / "samples.jsonl"):
            r = json.loads(line)
            if "frame_index" not in r: continue
            s = r["status"]
            t.append(r["sample_ns"] / 1e9); q.append(s["angles_rad"]); req.append(r["requested_action"][:4]); app.append(s["applied_action"][:4]); fi.append(r["frame_index"])
        out.append(dict(name=ep.name, t=np.array(t), q=np.array(q), req=np.array(req), app=np.array(app), frame=np.array(fi)))
    return out

def sim_episodes(limit=None):
    import pyarrow.parquet as pq
    D = Path("/data/datasets/sand_splat_01/lerobot")
    tb = pq.ParquetDataset(sorted((D / "data").glob("*/*.parquet"))).read(columns=["observation.state", "action", "episode_index", "timestamp"])
    ep = tb["episode_index"].to_numpy(); st = np.stack(tb["observation.state"].to_numpy()); ac = np.stack(tb["action"].to_numpy()); ts = tb["timestamp"].to_numpy()
    native = st  # the robot's angles_rad turned out to be in the sim's joint convention already
    out = []
    for e in np.unique(ep)[:limit]:
        m = ep == e
        out.append(dict(name=f"sim{e}", t=ts[m], q=native[m], req=ac[m], app=ac[m]))
    return out
