"""Real arm against the sim's hydraulics on the same 100 Hz commands, bucket in the air: reaction time to a new command,
coasting after release, and drift over longer stretches. The slew angle (gyro, drifts) is left out."""
import json, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path[:0] = ["/home/joel/IsaacLab/scripts/sim-scratchpad-loop"]
REAL = Path("/data/datasets/human-driving-demo001"); OFF = np.array([0, 0, -0.02813, 0.00355])
LIM = np.radians([[-1e4, 1e4], [-52.37, 31.11], [25.32, 146.16], [-120.03, 22.35]]); N = ("lift", "tilt", "scoop")
def rows(ep):
    t, q, u, z = [], [], [], []
    for l in open(ep / "samples.jsonl"):
        r = json.loads(l); s = r["status"]; t.append(r["sample_ns"] / 1e9); q.append(s["angles_rad"]); u.append(s["applied_action"][:4]); z.append(s["fk_xyz_m"][2])
    t = np.array(t); g = np.arange(t[0], t[-1], 0.01); k = np.searchsorted(t, g, "right") - 1
    q = np.unwrap(np.array(q), axis=0); q = np.stack([np.interp(g, t, q[:, j]) for j in range(4)], 1)
    return q + OFF, np.array(u)[k], np.array(z)[k]
def one(ep):
    from hydraulic_motion import HydraulicMotion
    q, u, z = rows(ep); m = HydraulicMotion(np.zeros(4), LIM); out = dict(on=[], off=[], drift=[])
    def replay(a, n, warm=50):
        m.initial = q[a - warm].copy(); m.reset(); p = []
        for i in range(a - warm, a + n):
            if i == a: m.position[1:] = q[a, 1:]
            p.append(m.position.copy()); m.step(np.clip(u[i], -1, 1).astype(np.float32))
        return np.degrees(np.array(p[warm:]))[:, 1:]
    Q = np.degrees(q[:, 1:]); air = z > 0.12
    for j in range(3):
        c = u[:, j + 1]
        for a in range(60, len(c) - 130):
            if np.abs(c[a - 30:a]).max() < .25 and abs(c[a]) >= .25 and (np.abs(c[a + 10:a + 60]) > .5).all() and air[a - 5:a + 60].all():
                s = replay(a, 80)[:, j]; r = Q[a:a + 80, j]; f = lambda x: next((i * 10 for i in range(80) if abs(x[i] - x[0]) > 1), np.nan)
                out["on"].append((j, f(r), f(s), r[60] - r[0], s[60] - s[0]))
            if np.abs(c[a - 30:a]).min() > .5 and abs(c[a]) < .5 and np.abs(c[a + 8:a + 50]).max() < .25 and air[a - 5:a + 50].all():
                s = replay(a, 60)[:, j]; r = Q[a:a + 60, j]; out["off"].append((j, r[50] - r[0], s[50] - s[0]))
    for a in range(60, len(q) - 405, 50):
        n = next((h for h in (400, 200, 100, 50) if air[a:a + h].all()), 0)
        if n:
            s = replay(a, n + 1)
            for h in (50, 100, 200, 400):
                if h <= n: out["drift"].append((h / 100, *(s[h] - s[0]), *(Q[a + h] - Q[a])))
    return out
if __name__ == "__main__":
    R = [None]
    with ProcessPoolExecutor(4) as p: R = list(p.map(one, sorted(REAL.glob("episode-*.ready"))))
    on, off, d = (np.array([x for r in R for x in r[k]], float) for k in ("on", "off", "drift"))
    for j, n in enumerate(N):
        a = on[on[:, 0] == j]; b = off[off[:, 0] == j]
        print(f"{n:5s} starts n {len(a):3d}: ms to the first degree, real {np.nanmedian(a[:,1]):.0f} ({np.nanpercentile(a[:,1],10):.0f}-{np.nanpercentile(a[:,1],90):.0f}) sim {np.nanmedian(a[:,2]):.0f} ({np.nanpercentile(a[:,2],10):.0f}-{np.nanpercentile(a[:,2],90):.0f}); never: {np.isnan(a[:,1]).sum()}/{np.isnan(a[:,2]).sum()}; travel in 0.6 s real {np.median(np.abs(a[:,3])):.1f} sim {np.median(np.abs(a[:,4])):.1f} deg | stops n {len(b)}: coast real {np.median(np.abs(b[:,1])):.1f} sim {np.median(np.abs(b[:,2])):.1f} deg")
    for h in (.5, 1, 2, 4):
        x = d[d[:, 0] == h]; e = np.abs(x[:, 1:4] - x[:, 4:7]); t = np.abs(x[:, 4:7])
        print(f"drift {h:3} s n {len(x):4d}: median error {np.median(e,0).round(1)} 90% {np.percentile(e,90,0).round(1)} deg; sim/real travel {(np.abs(x[:,1:4]).sum(0)/t.sum(0)).round(2)} corr {[round(np.corrcoef(x[:,1+j],x[:,4+j])[0,1],2) for j in range(3)]}")
