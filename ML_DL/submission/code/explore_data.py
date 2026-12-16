"""Data exploration tables and charts for the slides (runs on your laptop, no TensorFlow needed).

Run from the code folder:  python explore_data.py
Reads public_dataset.csv, public_windows.npz and private_windows.npz (same folder, ./data or ../data).
Saves dataset_summary_*.csv and four charts (names start with data_) into "training results/figures"
if that folder exists next to the code folder, otherwise into ./figures.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(PARENT, "training results")
OUT = os.path.join(RES, "figures") if os.path.isdir(RES) else os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
ACTS = ["walking", "running", "standing", "upstairs", "downstairs"]
BLUE, ORANGE = "#2b6cb0", "#dd6b20"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def find(name):
    """Locate a data file next to this script, in ./data or in ../data."""
    for d in (HERE, os.path.join(HERE, "data"), os.path.join(PARENT, "data")):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise SystemExit(f"Could not find {name}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)
    print("saved", name)


pub = pd.read_csv(find("public_dataset.csv"))
Xp = np.load(find("public_windows.npz"), allow_pickle=True)["X"]
pv = np.load(find("private_windows.npz"), allow_pickle=True)
Xv, act_v, mem_v, rec_v = pv["X"], pv["activity"], pv["member"], pv["recording_number"]
members = sorted(set(mem_v))
mid = np.array([f"M{members.index(m) + 1}" for m in mem_v])      # anonymous labels

# ---- 1. Summary tables ----
t_pub = pd.crosstab(pub["activity"], pub["split"]).reindex(ACTS)[["train", "val", "test"]]
t_pub["total"] = t_pub.sum(axis=1)
t_priv = pd.crosstab(act_v, mid).reindex(ACTS)
t_priv["total"] = t_priv.sum(axis=1)
t_pub.to_csv(os.path.join(OUT, "dataset_summary_public.csv"))
t_priv.to_csv(os.path.join(OUT, "dataset_summary_private.csv"))
print("\nPUBLIC windows per activity and split:\n", t_pub)
print("\nPRIVATE windows per activity and member:\n", t_priv)
recs = pd.DataFrame({"member": mid, "activity": act_v, "rec": rec_v}).drop_duplicates().groupby("member").size()
print("\nPRIVATE recordings per member:", recs.to_dict(), "| total", int(recs.sum()))

# ---- 2. Window counts chart ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
bottom = np.zeros(len(ACTS))
for sp, col in zip(["train", "val", "test"], ["#2b6cb0", "#63b3ed", "#bee3f8"]):
    axes[0].bar(ACTS, t_pub[sp], bottom=bottom, label=sp, color=col)
    bottom += t_pub[sp].values
axes[0].set_title("Public data: windows per activity"); axes[0].legend(frameon=False)
bottom = np.zeros(len(ACTS))
for m, col in zip(sorted(set(mid)), ["#dd6b20", "#ed8936", "#f6ad55", "#fbd38d", "#feebc8"]):
    axes[1].bar(ACTS, t_priv[m], bottom=bottom, label=m, color=col)
    bottom += t_priv[m].values
axes[1].set_title("Private data: windows per activity"); axes[1].legend(frameon=False, ncol=5, fontsize=8)
for ax in axes:
    plt.setp(ax.get_xticklabels(), rotation=20)
    ax.set_ylabel("Windows (2 s)")
save(fig, "data_counts.png")

# ---- 3. Example signals: public vs private ----
mag = lambda X: np.linalg.norm(X[:, :, 0:3], axis=2)              # accelerometer magnitude per sample
rng = np.random.RandomState(0)
t = np.arange(Xp.shape[1]) / 50
fig, axes = plt.subplots(2, len(ACTS), figsize=(14, 4.8), sharex=True)
for j, act in enumerate(ACTS):
    for i, (X, a, col, lab) in enumerate([(Xp, pub["activity"].values, BLUE, "Public"),
                                          (Xv, act_v, ORANGE, "Private")]):
        idx = np.where(a == act)[0]
        for k in rng.choice(idx, 3, replace=False):
            axes[i, j].plot(t[:X.shape[1]], mag(X[k:k + 1])[0], color=col, alpha=0.7, lw=1)
        axes[i, j].set_ylim(0, 25)
        if j == 0:
            axes[i, j].set_ylabel(f"{lab}\nacc. magnitude")
    axes[0, j].set_title(act)
    axes[1, j].set_xlabel("seconds")
fig.suptitle("Example 2-second windows (3 per cell)")
save(fig, "data_signal_examples.png")

# ---- 4. Signal strength distributions (shows domain shift) ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
for ax, sl, title in [(axes[0], slice(0, 3), "Accelerometer magnitude (window mean)"),
                      (axes[1], slice(3, 6), "Gyroscope magnitude (window mean)")]:
    for off, X, a, col, lab in [(-0.18, Xp, pub["activity"].values, BLUE, "Public"),
                                (0.18, Xv, act_v, ORANGE, "Private")]:
        data = [np.linalg.norm(X[a == act][:, :, sl], axis=2).mean(1) for act in ACTS]
        bp = ax.boxplot(data, positions=np.arange(len(ACTS)) + off, widths=0.3, patch_artist=True,
                        showfliers=False)
        for box in bp["boxes"]:
            box.set(facecolor=col, alpha=0.7)
        ax.plot([], [], color=col, lw=8, label=lab)
    ax.set_xticks(range(len(ACTS))); ax.set_xticklabels(ACTS, rotation=20)
    ax.set_title(title); ax.legend(frameon=False)
save(fig, "data_signal_strength.png")

# ---- 5. Recordings and windows per member ----
fig, ax = plt.subplots(figsize=(6.5, 4))
per_member = pd.Series(mid).value_counts().sort_index()
ax.bar(per_member.index, per_member.values, color=ORANGE)
for i, v in enumerate(per_member.values):
    ax.text(i, v + 20, str(v), ha="center", fontsize=9)
ax.set_title("Private data: windows per member"); ax.set_ylabel("Windows (2 s)")
save(fig, "data_windows_per_member.png")
print("\nDone. Files are in:", OUT)
