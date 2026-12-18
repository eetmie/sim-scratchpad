import numpy as np, load, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
CANON = np.array([1, -1, -1, 1])
e = load.real_episodes()[4]; t = e["t"] - e["t"][0]; q = np.degrees(np.unwrap(e["q"], axis=0)); c = e["req"] * CANON
v = np.gradient(uniform_filter1d(q, 5, axis=0), t, axis=0)
push = (np.abs(c[:, 1:]) > 0.4).any(1) & (np.abs(v[:, 1:]).max(1) < 2)   # a real arm command, no arm motion
runs, start = [], None
for i, p in enumerate(np.r_[push, False]):
    if p and start is None: start = i
    if not p and start is not None:
        if i - start > 15: runs.append((t[start], t[i - 1]))
        start = None
print("pushing without moving (>0.5 s):", [(round(a, 1), round(b, 1)) for a, b in runs])
fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
for i, (a, col) in enumerate(zip(load.AXES, ("#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"))):
    ax[0].plot(t, q[:, i] - q[0, i], color=col, lw=1.4, label=a); ax[1].plot(t, c[:, i], color=col, lw=1.2, label=a)
for a, b in runs:
    for x in ax: x.axvspan(a, b, color="#d62728", alpha=0.12, lw=0)
ax[0].set_ylabel("joint angle change [deg]"); ax[1].set_ylabel("command (sim sign)"); ax[1].set_xlabel("time [s]")
ax[0].legend(ncol=4, frameon=False, loc="upper left"); ax[0].set_title("Real episode 5: getting the bucket stuck and out (red: arm commanded, arm not moving)")
for x in ax: x.grid(alpha=0.25)
fig.tight_layout(); fig.savefig("episode5_stuck.png", dpi=110)
np.save("ep5.npy", dict(t=t, q=q, c=c, runs=runs), allow_pickle=True)
