"""Real slew commands through the sim's slew network, against what the real slew did.

    python loop/tools/slew_replay.py [--model DIR] SAMPLES.jsonl ...
Each window: 0.6 s fed the real velocity (the network's history), then 2 s rolled out on its own velocity with the
real commands. Reports the turn after 2 s, the slide after the command closes, and the speed for held commands."""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from actuator_repo import actuator_checkout  # noqa: E402

REPO = actuator_checkout()


def load(path):
    t, c, a = [], [], []
    for line in open(path):
        r = json.loads(line); s = r["status"]
        t.append(r["sample_ns"] / 1e9); c.append(s["applied_action"][0]); a.append(s["angles_rad"][0])
    t, c, a = np.array(t), np.array(c), np.unwrap(np.array(a))
    g = np.arange(t[0], t[-1], 0.01)                       # the network's 100 Hz
    return np.interp(g, t, c), np.interp(g, t, a)


def rollout(net, c, a, i0, warm=60, n=200):
    v = np.gradient(a, 0.01)
    net.reset()
    for i in range(i0 - warm, i0):
        net.predict_velocity(a[i:i + 1], v[i:i + 1], c[i:i + 1])
    q, qd, out = a[i0], v[i0], []
    for i in range(i0, i0 + n):
        qd = float(net.predict_velocity(np.array([q]), np.array([qd]), c[i:i + 1])[0])
        q += qd * 0.01
        out.append(q)
    return np.array(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("samples", nargs="+")
    p.add_argument("--model", default=str(REPO / "models/slew"))
    args = p.parse_args()
    import torch
    torch.set_num_threads(1)
    from hydraulic_motion import load_source
    Net = load_source(REPO / "actuators/hydraulic_actuator.py", "slew_net").HydraulicActuatorNet
    net = Net(Path(args.model), device="cpu", sim_dt=0.01)
    for path in args.samples:
        c, a = load(path)
        err, slides, holds = [], [], []
        for i0 in range(100, len(c) - 250, 50):            # 2 s windows every 0.5 s
            seg = c[i0:i0 + 200]
            if np.abs(seg).max() < 0.03 and np.ptp(a[i0:i0 + 200]) < np.radians(1):
                continue                                     # nothing happens
            sim = rollout(net, c, a, i0)
            real = a[i0:i0 + 200]
            err.append(abs(np.degrees(sim[-1] - real[-1])))
            # a close inside the window: command from >=0.2 to under 0.03 and staying there 1 s
            for k in range(1, 100):
                if abs(seg[k - 1]) >= 0.2 and np.abs(seg[k:k + 100]).max() < 0.03:
                    s = np.sign(seg[k - 1])
                    slides.append((s * np.degrees(real[k + 99] - real[k]), s * np.degrees(sim[k + 99] - sim[k])))
                    break
            # a held small command: 0.05-0.3 for the first second
            if 0.05 <= abs(seg[:100]).min() and abs(seg[:100]).max() <= 0.3 and np.ptp(seg[:100]) < 0.05:
                s = np.sign(seg[0])
                holds.append((abs(seg[:100]).mean(), s * np.degrees(real[99] - real[0]), s * np.degrees(sim[99] - sim[0])))
        e = np.array(err)
        print(f"{Path(path).parent.parent.name}/{Path(path).parent.name[:22]}: {len(e)} windows of 2 s; turn error after 2 s median "
              f"{np.median(e):.1f} deg, p90 {np.percentile(e, 90):.1f} deg")
        if slides:
            s = np.array(slides)
            print(f"   slide in 1 s after closing (n={len(s)}): real median {np.median(s[:, 0]):.1f} deg, sim {np.median(s[:, 1]):.1f} deg")
        if holds:
            h = np.array(holds)
            for lo, hi in ((0.05, 0.12), (0.12, 0.2), (0.2, 0.3)):
                q = (h[:, 0] >= lo) & (h[:, 0] < hi)
                if q.any():
                    print(f"   held {lo:.2f}-{hi:.2f} for 1 s from the window start (n={q.sum()}): real {np.median(h[q, 1]):.1f} deg, sim {np.median(h[q, 2]):.1f} deg")
