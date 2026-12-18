import numpy as np, load, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
CANON = np.array([1, -1, -1, 1]); LAG = 3
R = load.real_episodes()
def speeds(e):
    q = np.degrees(np.unwrap(e["q"], axis=0)); v = np.gradient(uniform_filter1d(q, 5, axis=0), e["t"], axis=0)
    c = e["req"] * CANON
    return q, c[:-LAG], v[LAG:]
# normal speed per axis and command bin, from episodes 1-4 (ordinary digging)
edges = np.linspace(-1.0001, 1.0001, 21)
C = np.concatenate([speeds(e)[1] for e in R[:4]]); V = np.concatenate([speeds(e)[2] for e in R[:4]])
sgn = np.sign([np.corrcoef(C[:, i], V[:, i])[0, 1] for i in range(4)])
normal = np.array([[np.median(sgn[i] * V[(C[:, i] >= a) & (C[:, i] < b), i]) if ((C[:, i] >= a) & (C[:, i] < b)).sum() > 20 else np.nan for a, b in zip(edges[:-1], edges[1:])] for i in range(4)])
for k, e in enumerate(R, 1):
    q, c, v = speeds(e); t = e["t"][:-LAG] - e["t"][0]
    b = np.clip(np.digitize(c, edges) - 1, 0, 19)
    expect = np.stack([normal[i][b[:, i]] for i in range(4)], 1)
    ratio = (sgn * v) / expect
    slow = (np.abs(c[:, 1:]) >= 0.6) & (np.abs(expect[:, 1:]) > 5) & (ratio[:, 1:] < 0.33)
    flag = uniform_filter1d(slow.any(1).astype(float), 15) > 0.6
    runs, s = [], None
    for i, f in enumerate(np.r_[flag, False]):
        if f and s is None: s = i
        if not f and s is not None:
            if t[i - 1] - t[s] >= 1.0: runs.append((s, i - 1))
            s = None
    print(f"episode {k}: held back >=1 s:", [(round(t[a], 1), round(t[z] - t[a], 1), [ax for j, ax in enumerate(load.AXES[1:]) if slow[a:z + 1, j].mean() > 0.3]) for a, z in runs])
    if k == 5:
        for a, z in runs:
            after = slice(z, min(z + 90, len(t)))
            pulses = [int(np.sum(np.diff((np.abs(c[after, i]) > 0.5).astype(int)) == 1)) for i in range(4)]
            print(f"   at {t[a]:.1f}-{t[z]:.1f} s: commands during {np.round(c[a:z+1].mean(0), 2).tolist()}; next 3 s: mean {np.round(c[after].mean(0), 2).tolist()}, command bursts per axis {pulses}")
        fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
        for i, (a_, col) in enumerate(zip(load.AXES, ("#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"))):
            ax[0].plot(t, q[:-LAG, i] - q[0, i], color=col, lw=1.4, label=a_); ax[1].plot(t, c[:, i], color=col, lw=1.2, label=a_)
        for a, z in runs:
            for x in ax: x.axvspan(t[a], t[z], color="#d62728", alpha=0.13, lw=0)
        ax[0].set_ylabel("joint angle change [deg]"); ax[1].set_ylabel("command (sim sign)"); ax[1].set_xlabel("time [s]")
        ax[0].legend(ncol=4, frameon=False, loc="upper left")
        ax[0].set_title("Real episode 5 (bucket stuck on purpose). Red: an arm joint at under 1/3 of its normal speed for the command")
        for x in ax: x.grid(alpha=0.25)
        fig.tight_layout(); fig.savefig("episode5_stuck.png", dpi=110)
