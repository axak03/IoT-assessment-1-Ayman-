"""Make presentation-ready charts from the result CSV files.

Put this script in the folder that contains the extra_*.csv files
(from train_extra.py) and run:  python make_figures.py
Charts are saved in a "figures" folder next to the script.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.abspath(os.path.join(HERE, ".."))
SEARCH = [HERE, PARENT, os.path.join(PARENT, "training results", "run2_extra")]
RES = os.path.join(PARENT, "training results")
OUT = os.path.join(RES, "figures") if os.path.isdir(RES) else os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
CHANCE = 0.20                                   # 5 members
BLUE, ORANGE, GREEN, GREY = "#2b6cb0", "#dd6b20", "#2f855a", "#718096"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    """Read a CSV from the script folder, or return None with a warning."""
    for d in SEARCH:
        if os.path.exists(os.path.join(d, name)):
            return pd.read_csv(os.path.join(d, name))
    print(f"WARNING: {name} not found - its chart was skipped")
    return None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)
    print("saved", name)


def bars(ax, x, series, labels, colors, width=0.8, fmt="{:.0%}"):
    """Grouped bar chart with value labels."""
    n = len(series)
    w = width / n
    for i, (vals, lab, col) in enumerate(zip(series, labels, colors)):
        pos = np.arange(len(x)) + (i - (n - 1) / 2) * w
        rects = ax.bar(pos, vals, w, label=lab, color=col)
        for r, v in zip(rects, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.01, fmt.format(v), ha="center", fontsize=9)
    ax.set_xticks(range(len(x)))
    ax.set_xticklabels(x)
    ax.set_ylim(0, 1.08)


# 1. Model comparison: public test vs private (balanced accuracy)
d = load("extra_model_comparison.csv")
if d is not None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars(ax, d["model"], [d["public_bal_acc"], d["private_bal_acc"]],
         ["Public test set", "Private (our phones)"], [BLUE, ORANGE])
    ax.set_ylabel("Balanced accuracy"); ax.set_title("Model comparison: public data vs our own phones", pad=32)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.12), ncol=2)
    save(fig, "fig1_model_comparison.png")

# 2. Per-activity recall on private data (heatmap)
d = load("extra_private_recall.csv")
if d is not None:
    m = d.set_index("model")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(m.columns)
    ax.set_yticks(range(m.shape[0])); ax.set_yticklabels(m.index)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else "black")
    ax.set_title("Per-activity recall on our own phones"); fig.colorbar(im, ax=ax, fraction=0.03)
    save(fig, "fig2_private_recall_heatmap.png")

# 3. Preprocessing ablation
d = load("extra_preprocessing.csv")
if d is not None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars(ax, d["preprocessing"], [d["public_test_acc"], d["private_acc"], d["private_standing_recall"]],
         ["Public test accuracy", "Private accuracy", "Private 'standing' recall"], [BLUE, ORANGE, GREY])
    ax.set_title("Preprocessing ablation (Random Forest)", pad=32); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig3_preprocessing_ablation.png")

# 4. Leave-one-member-out
d = load("extra_leave_one_member_out.csv")
if d is not None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars(ax, d["held_out_member"], [d["public_only"], d["private_only_4_members"], d["public_plus_4_members"]],
         ["Public data only", "Private data only (4 members)", "Public + 4 members"], [BLUE, GREY, GREEN], width=0.85)
    ax.set_ylabel("Accuracy on held-out member"); ax.set_title("Leave-one-member-out", pad=32)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig4_leave_one_member_out.png")

# 5. Which sensor leaks identity
d = load("extra_privacy_sensors.csv")
if d is not None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars(ax, d["sensors_used_by_attacker"], [d["identity_accuracy"]], ["Identity accuracy"], [ORANGE], width=0.6)
    ax.axhline(CHANCE, ls="--", color=GREY); ax.text(len(d) - 0.55, CHANCE + 0.015, "chance (20%)", color=GREY, fontsize=9, ha="right")
    ax.set_ylabel("Identity attack accuracy"); ax.set_title("Which sensor reveals who you are?")
    save(fig, "fig5_privacy_sensors.png")

# 6. Which activity leaks identity
d = load("extra_privacy_activities.csv")
if d is not None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars(ax, d["activity"], [d["identity_accuracy"]], ["Identity accuracy"], [ORANGE], width=0.6)
    ax.axhline(CHANCE, ls="--", color=GREY); ax.text(len(d) - 0.55, CHANCE + 0.015, "chance (20%)", color=GREY, fontsize=9, ha="right")
    ax.set_ylabel("Identity attack accuracy"); ax.set_title("Which activity reveals who you are?")
    save(fig, "fig6_privacy_activities.png")

# 7. Defences: identity leak vs activity utility
d = load("extra_privacy_defences.csv")
if d is not None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    bars(ax, d["defence"], [d["identity_accuracy"], d["activity_accuracy"]],
         ["Identity attack (privacy leak)", "Activity recognition (utility)"], [ORANGE, BLUE], width=0.8)
    ax.axhline(CHANCE, ls="--", color=GREY)
    ax.set_title("Effect of simple defences", pad=32); plt.setp(ax.get_xticklabels(), rotation=20)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig7_defences.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(d["activity_accuracy"], d["identity_accuracy"], s=70, color=BLUE)
    for _, r in d.iterrows():
        ax.annotate(r["defence"], (r["activity_accuracy"], r["identity_accuracy"]), fontsize=9,
                    xytext=(5, 5), textcoords="offset points")
    ax.axhline(CHANCE, ls="--", color=GREY)
    ax.set_xlabel("Activity recognition accuracy (utility)"); ax.set_ylabel("Identity attack accuracy (privacy leak)")
    ax.set_title("Privacy-utility trade-off: ideal = bottom right")
    save(fig, "fig8_privacy_utility.png")

print("Done. Charts are in:", OUT)
