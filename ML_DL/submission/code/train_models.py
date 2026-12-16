"""Train and test the HAR models, then run the privacy experiment.

Put these 4 files in the same folder as this script:
    public_dataset.csv, public_windows.npz   (from convert_public.py)
    private_dataset.csv, private_windows.npz (from zip_to_csv.py)

Run:  python train_models.py      -> prints everything and saves results.txt,
      results_summary.csv, privacy_results.csv and confusion-matrix PNGs.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)

warnings.filterwarnings("ignore")

# ---------------- Settings ----------------
SEED = 42
CNN_EPOCHS = 20
NOISE_LEVELS = [0.5, 1.0, 2.0]       # noise std as a multiple of each channel's std
DOWNSAMPLE = [2, 5]                  # keep every 2nd / 5th sample (25 Hz / 10 Hz)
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
    """Print to the screen and to results.txt at the same time."""
    def __init__(self, path):
        self.f, self.o = open(path, "w", encoding="utf-8"), sys.stdout
    def write(self, s):
        self.o.write(s); self.f.write(s)
    def flush(self):
        self.o.flush(); self.f.flush()


sys.stdout = Tee(P("results.txt"))
results = []


def to_y(labels):
    return np.array([ACTS.index(a) for a in labels])


def evaluate(model, dataset, y_true, y_pred, train_time):
    """Print and store accuracy, balanced accuracy, macro F1, per-class scores and confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"\n=== {model} on {dataset} ({len(y_true)} windows) ===")
    print(f"accuracy={acc:.3f}  balanced_accuracy={bacc:.3f}  macro_F1={f1:.3f}")
    print(classification_report(y_true, y_pred, labels=range(len(ACTS)), target_names=ACTS, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=range(len(ACTS)))
    print("confusion matrix (rows = true, columns = predicted):\n", cm)
    results.append({"model": model, "test_set": dataset, "windows": len(y_true), "accuracy": round(acc, 3),
                    "balanced_accuracy": round(bacc, 3), "macro_f1": round(f1, 3),
                    "train_seconds": round(train_time, 1)})
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(ACTS))); ax.set_xticklabels(ACTS, rotation=45, ha="right")
        ax.set_yticks(range(len(ACTS))); ax.set_yticklabels(ACTS)
        for i in range(len(ACTS)):
            for j in range(len(ACTS)):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{model}: {dataset}")
        fig.tight_layout()
        fig.savefig(P(f"cm_{model}_{dataset}.png".replace(" ", "_")), dpi=150)
        plt.close(fig)
    except Exception:
        pass


# ---------------- Load data ----------------
pub = pd.read_csv(P("public_dataset.csv"))
priv = pd.read_csv(P("private_dataset.csv"))
feat_cols = [c for c in pub.columns if c.endswith(tuple("_" + s for s in STATS))]
missing = [c for c in feat_cols if c not in priv.columns]
if missing:
    raise SystemExit(f"private_dataset.csv is missing feature columns: {missing[:5]}")
y_pub = to_y(pub["activity"])
tr, va, te = (pub["split"] == s for s in ("train", "val", "test"))
print(f"Public windows: {len(pub)} (train {tr.sum()}, val {va.sum()}, test {te.sum()})")

pw = np.load(P("public_windows.npz"), allow_pickle=True)
Xp = pw["X"]
assert len(Xp) == len(pub), "public_windows.npz does not match public_dataset.csv - rerun convert_public.py"


def feats_from_raw(X):
    """Window features (same columns and order as the CSVs) from raw windows (n, win, 6)."""
    full = np.concatenate([X[:, :, 0:3], np.linalg.norm(X[:, :, 0:3], axis=2, keepdims=True),
                           X[:, :, 3:6], np.linalg.norm(X[:, :, 3:6], axis=2, keepdims=True)], axis=2)
    st = {"mean": full.mean(1), "std": full.std(1), "min": full.min(1), "max": full.max(1)}
    cols = {f"{ch}_{s}": v[:, i] for s, v in st.items() for i, ch in enumerate(CHANNELS)}
    return pd.DataFrame(cols)[feat_cols].values


if os.path.exists(P("private_windows.npz")):
    pv = np.load(P("private_windows.npz"), allow_pickle=True)
    Xv, act_v, mem_v, rec_v = pv["X"], pv["activity"], pv["member"], pv["recording_number"]
    Fv = feats_from_raw(Xv)
    print(f"Private windows: {len(Xv)} from {len(set(mem_v))} members (M1-M{len(set(mem_v))})")
else:
    Xv = None
    Fv, act_v = priv[feat_cols].values, priv["activity"].values
    print("WARNING: private_windows.npz not found - CNN on private data and the privacy experiment are skipped.")
y_v = to_y(act_v)

# ---------------- 1. Random Forest ----------------
t0 = time.time()
rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED, class_weight="balanced")
rf.fit(pub.loc[tr, feat_cols].values, y_pub[tr])
rf_time = time.time() - t0
evaluate("RandomForest", "public_val", y_pub[va], rf.predict(pub.loc[va, feat_cols].values), rf_time)
evaluate("RandomForest", "public_test", y_pub[te], rf.predict(pub.loc[te, feat_cols].values), rf_time)
evaluate("RandomForest", "private", y_v, rf.predict(Fv), rf_time)

# ---------------- 2. CNN ----------------
try:
    import tensorflow as tf
    from tensorflow.keras import callbacks, layers, models
    HAVE_TF = True
except Exception as exc:
    HAVE_TF = False
    print(f"\nWARNING: TensorFlow could not be imported ({exc}). CNN skipped. "
          "Run this script in Google Colab or with Python 3.12 to include the CNN.")

if HAVE_TF:
    tf.random.set_seed(SEED)
    mu, sd = Xp[tr].mean((0, 1)), Xp[tr].std((0, 1)) + 1e-8
    nz = lambda A: ((A - mu) / sd).astype("float32")
    counts = np.bincount(y_pub[tr], minlength=len(ACTS))
    cw = {i: len(y_pub[tr]) / (len(ACTS) * max(c, 1)) for i, c in enumerate(counts)}
    cnn = models.Sequential([
        layers.Input((Xp.shape[1], Xp.shape[2])),
        layers.Conv1D(64, 5, activation="relu"), layers.MaxPooling1D(2),
        layers.Conv1D(64, 5, activation="relu"), layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"), layers.Dropout(0.3),
        layers.Dense(len(ACTS), activation="softmax")])
    cnn.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    cnn.fit(nz(Xp[tr]), y_pub[tr], validation_data=(nz(Xp[va]), y_pub[va]), epochs=CNN_EPOCHS,
            batch_size=64, class_weight=cw, verbose=2,
            callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])
    cnn_time = time.time() - t0
    evaluate("CNN", "public_val", y_pub[va], cnn.predict(nz(Xp[va]), verbose=0).argmax(1), cnn_time)
    evaluate("CNN", "public_test", y_pub[te], cnn.predict(nz(Xp[te]), verbose=0).argmax(1), cnn_time)
    if Xv is not None:
        evaluate("CNN", "private", y_v, cnn.predict(nz(Xv), verbose=0).argmax(1), cnn_time)

# ---------------- 3. Privacy experiment (private data) ----------------
if Xv is not None:
    members = sorted(set(mem_v))
    first = sorted(set(rec_v))[0]
    train_i, test_i = rec_v == first, rec_v != first       # train on recording 1, test on recording 2
    chance = 1 / len(members)
    rng = np.random.RandomState(SEED)
    sd_v = Xv.std((0, 1))
    defences = [("none", lambda X: X)]
    defences += [(f"noise x{k}", lambda X, k=k: X + rng.normal(0, 1, X.shape) * k * sd_v) for k in NOISE_LEVELS]
    defences += [(f"downsample /{d}", lambda X, d=d: X[:, ::d, :]) for d in DOWNSAMPLE]

    rows = []
    for name, fn in defences:
        F = feats_from_raw(fn(Xv))
        ident = RandomForestClassifier(200, n_jobs=-1, random_state=SEED).fit(F[train_i], mem_v[train_i])
        activ = RandomForestClassifier(200, n_jobs=-1, random_state=SEED).fit(F[train_i], y_v[train_i])
        rows.append({"defence": name,
                     "identity_accuracy": round(accuracy_score(mem_v[test_i], ident.predict(F[test_i])), 3),
                     "activity_accuracy": round(accuracy_score(y_v[test_i], activ.predict(F[test_i])), 3)})
    priv_res = pd.DataFrame(rows)
    print(f"\n=== Privacy experiment: who is the person? ({len(members)} members, chance = {chance:.2f}) ===")
    print("Attacker trains on recording 1 and tests on recording 2, using the protected data.")
    print(priv_res.to_string(index=False))
    priv_res.to_csv(P("privacy_results.csv"), index=False)
    print("\nRead it like this: identity accuracy far above chance = the motion data identifies people.")
    print("A good defence lowers identity accuracy while activity accuracy stays high.")

pd.DataFrame(results).to_csv(P("results_summary.csv"), index=False)
print("\n===== SUMMARY TABLE =====")
print(pd.DataFrame(results).to_string(index=False))
print("\nSaved: results.txt, results_summary.csv, privacy_results.csv and confusion-matrix PNGs.")
