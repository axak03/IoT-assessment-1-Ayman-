"""Multi-seed evaluation, learning curves, confusion matrices, feature importance and saved models.

Run in Google Colab (needs TensorFlow):  python train_seeds.py      (about 10-15 minutes)
Needs: public_dataset.csv, public_windows.npz, private_windows.npz in the same folder (or ./data, ../data).

Why: the CNN gave different results in two separate runs, so every model is trained with 5 random seeds
and reported as mean +/- standard deviation. The seed-1 models are saved in ./models.

Saves: results_seeds.txt, extra_seeds_runs.csv, extra_seeds_summary.csv, extra_feature_importance.csv,
       fig9_seeds.png, fig10_learning_curves.png, fig11_feature_importance.png, cm_seed1_*.png, models/
"""
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

warnings.filterwarnings("ignore")

# ---------------- Settings ----------------
SEEDS = [1, 2, 3, 4, 5]
EPOCHS = 20
ACTS = ["walking", "running", "standing", "upstairs", "downstairs"]
CHANNELS = ["acc_x", "acc_y", "acc_z", "acc_mag", "gyro_x", "gyro_y", "gyro_z", "gyro_mag"]
STATS = ["mean", "std", "min", "max"]
HERE = os.path.dirname(os.path.abspath(__file__))


def P(name):
    """Find a file next to this script, in ./data or in ../data; otherwise use the script folder."""
    for d in (HERE, os.path.join(HERE, "data"), os.path.join(HERE, "..", "data")):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return os.path.join(HERE, name)


class Tee:
    """Print to screen and to results_seeds.txt."""
    def __init__(self, path):
        self.f, self.o = open(path, "w", encoding="utf-8"), sys.stdout
    def write(self, s):
        self.o.write(s); self.f.write(s)
    def flush(self):
        self.o.flush(); self.f.flush()


sys.stdout = Tee(P("results_seeds.txt"))
os.makedirs(os.path.join(HERE, "models"), exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- Load ----------------
pub = pd.read_csv(P("public_dataset.csv"))
feat_cols = [c for c in pub.columns if c.endswith(tuple("_" + s for s in STATS))]
tr, va, te = (pub["split"] == s for s in ("train", "val", "test"))
y_pub = np.array([ACTS.index(a) for a in pub["activity"]])
Xp = np.load(P("public_windows.npz"), allow_pickle=True)["X"]
pv = np.load(P("private_windows.npz"), allow_pickle=True)
Xv, y_v = pv["X"], np.array([ACTS.index(a) for a in pv["activity"]])
assert len(Xp) == len(pub), "public_windows.npz does not match public_dataset.csv"


def feats_from_raw(X):
    """Window features (same columns/order as the CSVs) from raw windows (n, win, 6)."""
    full = np.concatenate([X[:, :, 0:3], np.linalg.norm(X[:, :, 0:3], axis=2, keepdims=True),
                           X[:, :, 3:6], np.linalg.norm(X[:, :, 3:6], axis=2, keepdims=True)], axis=2)
    st = {"mean": full.mean(1), "std": full.std(1), "min": full.min(1), "max": full.max(1)}
    cols = {f"{ch}_{s}": v[:, i] for s, v in st.items() for i, ch in enumerate(CHANNELS)}
    return pd.DataFrame(cols)[feat_cols].values


Fp, Fv = feats_from_raw(Xp), feats_from_raw(Xv)
rows = []


def add(model, seed, p_te, p_v, secs):
    """Store the metrics of one trained model."""
    rows.append({"model": model, "seed": seed,
                 "public_acc": accuracy_score(y_pub[te], p_te),
                 "public_bal_acc": balanced_accuracy_score(y_pub[te], p_te),
                 "private_acc": accuracy_score(y_v, p_v),
                 "private_bal_acc": balanced_accuracy_score(y_v, p_v),
                 "private_macro_f1": f1_score(y_v, p_v, average="macro"),
                 "private_walking_recall": (p_v[y_v == 0] == 0).mean(),
                 "train_seconds": secs})
    r = rows[-1]
    print(f"{model:12s} seed {seed}: public acc {r['public_acc']:.3f} | private acc {r['private_acc']:.3f} "
          f"| private walking recall {r['private_walking_recall']:.2f} | {secs:.0f} s")


def save_cm(y, p, title, fname):
    """Save an annotated confusion matrix image."""
    cm = confusion_matrix(y, p, labels=range(len(ACTS)))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(ACTS))); ax.set_xticklabels(ACTS, rotation=45, ha="right")
    ax.set_yticks(range(len(ACTS))); ax.set_yticklabels(ACTS)
    for i in range(len(ACTS)):
        for j in range(len(ACTS)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(P(fname), dpi=150); plt.close(fig)


# ---------------- TensorFlow (optional) ----------------
try:
    import tensorflow as tf
    from tensorflow.keras import callbacks, layers, models
    HAVE_TF = True
    mu, sd = Xp[tr].mean((0, 1)), Xp[tr].std((0, 1)) + 1e-8
    nz = lambda A: ((A - mu) / sd).astype("float32")
    counts = np.bincount(y_pub[tr], minlength=len(ACTS))
    cw = {i: len(y_pub[tr]) / (len(ACTS) * max(c, 1)) for i, c in enumerate(counts)}
    np.savez(os.path.join(HERE, "models", "normalisation.npz"), mu=mu, sd=sd, classes=np.array(ACTS))

    def build(kind):
        inp = layers.Input(Xp.shape[1:])
        if kind == "CNN":
            x = layers.Conv1D(64, 5, activation="relu")(inp); x = layers.MaxPooling1D(2)(x)
            x = layers.Conv1D(64, 5, activation="relu")(x); x = layers.GlobalAveragePooling1D()(x)
        else:
            x = layers.GRU(64)(inp)
        x = layers.Dense(64, activation="relu")(x); x = layers.Dropout(0.3)(x)
        m = models.Model(inp, layers.Dense(len(ACTS), activation="softmax")(x))
        m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
        return m
except Exception as exc:
    HAVE_TF = False
    print(f"WARNING: TensorFlow not available ({exc}); only the Random Forest is run.")

# ---------------- Train with several seeds ----------------
history, importances = {}, None
for seed in SEEDS:
    t0 = time.time()
    rf = RandomForestClassifier(300, n_jobs=-1, random_state=seed, class_weight="balanced").fit(Fp[tr], y_pub[tr])
    p_te, p_v = rf.predict(Fp[te]), rf.predict(Fv)
    add("RandomForest", seed, p_te, p_v, time.time() - t0)
    if seed == SEEDS[0]:
        joblib.dump(rf, os.path.join(HERE, "models", "rf.joblib"))
        importances = pd.DataFrame({"feature": feat_cols, "importance": rf.feature_importances_}) \
                        .sort_values("importance", ascending=False)
    if HAVE_TF:
        for kind in ("CNN", "GRU"):
            tf.keras.utils.set_random_seed(seed)
            model = build(kind)
            t0 = time.time()
            h = model.fit(nz(Xp[tr]), y_pub[tr], validation_data=(nz(Xp[va]), y_pub[va]), epochs=EPOCHS,
                          batch_size=64, class_weight=cw, verbose=0,
                          callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])
            secs = time.time() - t0
            q_te, q_v = model.predict(nz(Xp[te]), verbose=0).argmax(1), model.predict(nz(Xv), verbose=0).argmax(1)
            add(kind, seed, q_te, q_v, secs)
            if seed == SEEDS[0]:
                history[kind] = h.history
                model.save(os.path.join(HERE, "models", f"{kind.lower()}.keras"))
                save_cm(y_pub[te], q_te, f"{kind}: public test (seed {seed})", f"cm_seed1_{kind}_public_test.png")
                save_cm(y_v, q_v, f"{kind}: private (seed {seed})", f"cm_seed1_{kind}_private.png")

# ---------------- Summary ----------------
runs = pd.DataFrame(rows)
runs.round(4).to_csv(P("extra_seeds_runs.csv"), index=False)
metric_cols = ["public_acc", "public_bal_acc", "private_acc", "private_bal_acc", "private_macro_f1",
               "private_walking_recall"]
g = runs.groupby("model", sort=False)[metric_cols]
mean, std = g.mean(), g.std().fillna(0)
summary = pd.DataFrame({c: [f"{m:.3f} +/- {s:.3f}" for m, s in zip(mean[c], std[c])] for c in metric_cols},
                       index=mean.index)
print(f"\n===== MEAN +/- STD OVER {len(SEEDS)} SEEDS =====")
print(summary.to_string())
pd.concat([mean.add_suffix("_mean"), std.add_suffix("_std")], axis=1).round(4).to_csv(P("extra_seeds_summary.csv"))

if importances is not None:
    importances.head(15).round(4).to_csv(P("extra_feature_importance.csv"), index=False)
    print("\nTop 10 Random Forest features:\n", importances.head(10).round(4).to_string(index=False))

# ---------------- Charts ----------------
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(mean))
for off, col, lab, c in [(-0.2, "public_bal_acc", "Public test", "#2b6cb0"), (0.2, "private_bal_acc", "Private (our phones)", "#dd6b20")]:
    ax.bar(x + off, mean[col], 0.4, yerr=std[col], capsize=4, label=lab, color=c)
    for xi, m in zip(x + off, mean[col]):
        ax.text(xi, m + 0.03, f"{m:.0%}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(mean.index); ax.set_ylim(0, 1.1)
ax.set_ylabel("Balanced accuracy (mean +/- std)"); ax.set_title(f"Model comparison over {len(SEEDS)} seeds", pad=30)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout(); fig.savefig(P("fig9_seeds.png"), dpi=200); plt.close(fig)

if history:
    fig, axes = plt.subplots(1, len(history), figsize=(5.5 * len(history), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (kind, h) in zip(axes, history.items()):
        ax.plot(h["accuracy"], label="train", color="#2b6cb0"); ax.plot(h["val_accuracy"], label="validation", color="#dd6b20")
        ax.set_title(f"{kind} learning curve (seed {SEEDS[0]})"); ax.set_xlabel("epoch"); ax.legend(frameon=False)
    axes[0].set_ylabel("accuracy")
    fig.tight_layout(); fig.savefig(P("fig10_learning_curves.png"), dpi=200); plt.close(fig)

if importances is not None:
    top = importances.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance"], color=["#dd6b20" if f.startswith("gyro") else "#2b6cb0" for f in top["feature"]])
    ax.set_title("Top 15 Random Forest features (blue = accelerometer, orange = gyroscope)", fontsize=10)
    fig.tight_layout(); fig.savefig(P("fig11_feature_importance.png"), dpi=200); plt.close(fig)

print("\nSaved: results_seeds.txt, extra_seeds_*.csv, extra_feature_importance.csv, fig9-fig11, cm_seed1_*.png, models/")
