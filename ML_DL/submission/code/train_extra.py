"""Extra experiments that strengthen the project (run AFTER train_models.py).

Needs the same 4 files in the same folder:
    public_dataset.csv, public_windows.npz, private_windows.npz  (private_dataset.csv not needed)

Experiments
  E1  Preprocessing ablation (does removing sensor bias / smoothing close the public->private gap?)
  E2  Leave-one-member-out: public only vs private only vs public + private
  E3  Model comparison: Random Forest vs CNN vs GRU (an RNN), with per-activity recall
  E4  Privacy: which sensor leaks identity, which activity leaks most, privacy-utility chart

Run:  python train_extra.py     (about 10-15 minutes; set RUN_DEEP = False to skip E3)
Saves: results_extra.txt, extra_*.csv and PNG charts.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

warnings.filterwarnings("ignore")

# ---------------- Settings ----------------
SEED = 42
RUN_DEEP = True              # E3: train CNN and GRU (needs TensorFlow)
EPOCHS = 20
SMOOTH_K = 5                 # moving-average length (samples) for the smoothing variants
NOISE_LEVELS = [0.5, 1.0, 2.0]
DOWNSAMPLE = [2, 5]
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
    """Print to screen and to results_extra.txt."""
    def __init__(self, path):
        self.f, self.o = open(path, "w", encoding="utf-8"), sys.stdout
    def write(self, s):
        self.o.write(s); self.f.write(s)
    def flush(self):
        self.o.flush(); self.f.flush()


sys.stdout = Tee(P("results_extra.txt"))

# ---------------- Load ----------------
pub = pd.read_csv(P("public_dataset.csv"))
feat_cols = [c for c in pub.columns if c.endswith(tuple("_" + s for s in STATS))]
tr, va, te = (pub["split"] == s for s in ("train", "val", "test"))
y_pub = np.array([ACTS.index(a) for a in pub["activity"]])
Xp = np.load(P("public_windows.npz"), allow_pickle=True)["X"]
assert len(Xp) == len(pub), "public_windows.npz does not match public_dataset.csv"
pv = np.load(P("private_windows.npz"), allow_pickle=True)
Xv, act_v, mem_v, rec_v = pv["X"], pv["activity"], pv["member"], pv["recording_number"]
y_v = np.array([ACTS.index(a) for a in act_v])
members = sorted(set(mem_v))
mid = {m: f"M{i + 1}" for i, m in enumerate(members)}          # anonymous labels M1..M5 (alphabetical)
print(f"Public {len(Xp)} windows | private {len(Xv)} windows | members {[mid[m] for m in members]}")


def feats_from_raw(X):
    """Window features (same columns/order as the CSVs) from raw windows (n, win, 6)."""
    full = np.concatenate([X[:, :, 0:3], np.linalg.norm(X[:, :, 0:3], axis=2, keepdims=True),
                           X[:, :, 3:6], np.linalg.norm(X[:, :, 3:6], axis=2, keepdims=True)], axis=2)
    st = {"mean": full.mean(1), "std": full.std(1), "min": full.min(1), "max": full.max(1)}
    cols = {f"{ch}_{s}": v[:, i] for s, v in st.items() for i, ch in enumerate(CHANNELS)}
    return pd.DataFrame(cols)[feat_cols].values


def demean(X):
    """Remove the mean of each accelerometer axis inside every window (removes constant bias)."""
    X = X.copy()
    X[:, :, 0:3] -= X[:, :, 0:3].mean(1, keepdims=True)
    return X


def smooth(X):
    """Moving-average low-pass filter along time (reduces high-frequency sensor noise)."""
    return uniform_filter1d(X, SMOOTH_K, axis=1, mode="nearest")


VARIANTS = {"baseline": lambda X: X, "demean": demean, "smooth": smooth,
            "demean+smooth": lambda X: demean(smooth(X))}
new_rf = lambda n=300: RandomForestClassifier(n, n_jobs=-1, random_state=SEED, class_weight="balanced")
metrics = lambda y, p: (accuracy_score(y, p), balanced_accuracy_score(y, p), f1_score(y, p, average="macro"))
recalls = lambda y, p: [(p[y == i] == i).mean() for i in range(len(ACTS))]

# ======================================================================
# E1. Preprocessing ablation
# ======================================================================
print("\n" + "=" * 70 + "\nE1. Preprocessing ablation (Random Forest, trained on public train split)\n" + "=" * 70)
rows, preds = [], {}
for name, fn in VARIANTS.items():
    Fp, Fv = feats_from_raw(fn(Xp)), feats_from_raw(fn(Xv))
    t0 = time.time()
    m = new_rf().fit(Fp[tr], y_pub[tr])
    fit_time = time.time() - t0
    p_te, p_v = m.predict(Fp[te]), m.predict(Fv)
    preds[name] = (p_te, p_v, fit_time)
    rows.append({"preprocessing": name,
                 "public_test_acc": round(accuracy_score(y_pub[te], p_te), 3),
                 "private_acc": round(accuracy_score(y_v, p_v), 3),
                 "private_balanced_acc": round(balanced_accuracy_score(y_v, p_v), 3),
                 "private_standing_recall": round((p_v[y_v == 2] == 2).mean(), 3)})
e1 = pd.DataFrame(rows)
print(e1.to_string(index=False))
e1.to_csv(P("extra_preprocessing.csv"), index=False)
print("\nNote: choosing the best variant using private data is tuning on the test set, so report ALL "
      "variants as a sensitivity analysis and treat the best one as a diagnostic, not a final claim.")

# ======================================================================
# E2. Leave-one-member-out (baseline preprocessing)
# ======================================================================
print("\n" + "=" * 70 + "\nE2. Leave-one-member-out on private data (Random Forest, accuracy)\n" + "=" * 70)
Fp0, Fv0 = feats_from_raw(Xp), feats_from_raw(Xv)
base = new_rf().fit(Fp0[tr], y_pub[tr])
rows = []
for m in members:
    held, rest = mem_v == m, mem_v != m
    a_pub = accuracy_score(y_v[held], base.predict(Fv0[held]))
    a_priv = accuracy_score(y_v[held], new_rf(200).fit(Fv0[rest], y_v[rest]).predict(Fv0[held]))
    both = new_rf(200).fit(np.vstack([Fp0[tr], Fv0[rest]]), np.concatenate([y_pub[tr], y_v[rest]]))
    a_both = accuracy_score(y_v[held], both.predict(Fv0[held]))
    rows.append({"held_out_member": mid[m], "public_only": round(a_pub, 3),
                 "private_only_4_members": round(a_priv, 3), "public_plus_4_members": round(a_both, 3)})
e2 = pd.DataFrame(rows)
e2.loc[len(e2)] = ["MEAN"] + [round(e2[c].mean(), 3) for c in e2.columns[1:]]
print(e2.to_string(index=False))
e2.to_csv(P("extra_leave_one_member_out.csv"), index=False)
print("\nMeaning: 'public_only' = model never saw your phones. 'public_plus_4_members' = adding a few "
      "in-domain recordings. If it is much higher, domain shift (phones, placement) explains the gap.")

# ======================================================================
# E3. Model comparison: RF vs CNN vs GRU
# ======================================================================
comp, rec_rows = [], []
p_te, p_v, ft = preds["baseline"]
comp.append(["RandomForest", *metrics(y_pub[te], p_te), *metrics(y_v, p_v), ft])
rec_rows.append(["RandomForest", *recalls(y_v, p_v)])

if RUN_DEEP:
    print("\n" + "=" * 70 + "\nE3. Random Forest vs CNN vs GRU (RNN)\n" + "=" * 70)
    try:
        import tensorflow as tf
        from tensorflow.keras import callbacks, layers, models
        tf.random.set_seed(SEED)
        mu, sd = Xp[tr].mean((0, 1)), Xp[tr].std((0, 1)) + 1e-8
        nz = lambda A: ((A - mu) / sd).astype("float32")
        counts = np.bincount(y_pub[tr], minlength=len(ACTS))
        cw = {i: len(y_pub[tr]) / (len(ACTS) * max(c, 1)) for i, c in enumerate(counts)}

        def build(kind):
            inp = layers.Input(Xp.shape[1:])
            if kind == "CNN":
                x = layers.Conv1D(64, 5, activation="relu")(inp); x = layers.MaxPooling1D(2)(x)
                x = layers.Conv1D(64, 5, activation="relu")(x); x = layers.GlobalAveragePooling1D()(x)
            else:
                x = layers.GRU(64)(inp)
            x = layers.Dense(64, activation="relu")(x); x = layers.Dropout(0.3)(x)
            model = models.Model(inp, layers.Dense(len(ACTS), activation="softmax")(x))
            model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
            return model

        for kind in ("CNN", "GRU"):
            model = build(kind)
            t0 = time.time()
            model.fit(nz(Xp[tr]), y_pub[tr], validation_data=(nz(Xp[va]), y_pub[va]), epochs=EPOCHS,
                      batch_size=64, class_weight=cw, verbose=0,
                      callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])
            tt = time.time() - t0
            q_te = model.predict(nz(Xp[te]), verbose=0).argmax(1)
            q_v = model.predict(nz(Xv), verbose=0).argmax(1)
            comp.append([kind, *metrics(y_pub[te], q_te), *metrics(y_v, q_v), tt])
            rec_rows.append([kind, *recalls(y_v, q_v)])
            print(f"{kind} trained in {tt:.0f} s")
    except Exception as exc:
        print(f"WARNING: deep learning skipped ({exc}). Use Google Colab or Python 3.12.")

cols = ["model", "public_acc", "public_bal_acc", "public_macro_f1", "private_acc", "private_bal_acc",
        "private_macro_f1", "train_seconds"]
e3 = pd.DataFrame(comp, columns=cols).round(3)
print("\nModel comparison (public = held-out test split, private = your 5 members):")
print(e3.to_string(index=False))
e3.to_csv(P("extra_model_comparison.csv"), index=False)
e3r = pd.DataFrame(rec_rows, columns=["model"] + ACTS).round(3)
print("\nPer-activity recall on PRIVATE data:")
print(e3r.to_string(index=False))
e3r.to_csv(P("extra_private_recall.csv"), index=False)

# ======================================================================
# E4. Privacy experiment extensions
# ======================================================================
print("\n" + "=" * 70 + "\nE4. Privacy: who is the person? (chance = %.2f)\n" % (1 / len(members)) + "=" * 70)
first = sorted(set(rec_v))[0]
train_i, test_i = rec_v == first, rec_v != first
mem_id = np.array([mid[m] for m in mem_v])
rf_id = lambda: RandomForestClassifier(200, n_jobs=-1, random_state=SEED)

# (a) which sensor leaks identity
idx = {"acc + gyro": list(range(len(feat_cols))),
       "accelerometer only": [i for i, c in enumerate(feat_cols) if c.startswith("acc_")],
       "gyroscope only": [i for i, c in enumerate(feat_cols) if c.startswith("gyro_")]}
rows = []
for name, cidx in idx.items():
    a = accuracy_score(mem_id[test_i], rf_id().fit(Fv0[train_i][:, cidx], mem_id[train_i]).predict(Fv0[test_i][:, cidx]))
    rows.append({"sensors_used_by_attacker": name, "identity_accuracy": round(a, 3)})
e4a = pd.DataFrame(rows)
print("(a) Which sensor leaks identity?\n" + e4a.to_string(index=False))
e4a.to_csv(P("extra_privacy_sensors.csv"), index=False)

# (b) which activity leaks identity most
rows = []
for i, act in enumerate(ACTS):
    mk = y_v == i
    a = accuracy_score(mem_id[test_i & mk], rf_id().fit(Fv0[train_i & mk], mem_id[train_i & mk]).predict(Fv0[test_i & mk]))
    rows.append({"activity": act, "identity_accuracy": round(a, 3)})
e4b = pd.DataFrame(rows).sort_values("identity_accuracy", ascending=False)
print("\n(b) Which activity identifies people best?\n" + e4b.to_string(index=False))
e4b.to_csv(P("extra_privacy_activities.csv"), index=False)

# (c) privacy-utility trade-off of defences
rng = np.random.RandomState(SEED)
sd_v = Xv.std((0, 1))
defences = [("none", lambda X: X)]
defences += [(f"noise x{k}", lambda X, k=k: X + rng.normal(0, 1, X.shape) * k * sd_v) for k in NOISE_LEVELS]
defences += [(f"downsample /{d}", lambda X, d=d: X[:, ::d, :]) for d in DOWNSAMPLE]
defences += [("smoothing", smooth)]
rows = []
for name, fn in defences:
    F = feats_from_raw(fn(Xv))
    ia = accuracy_score(mem_id[test_i], rf_id().fit(F[train_i], mem_id[train_i]).predict(F[test_i]))
    aa = accuracy_score(y_v[test_i], rf_id().fit(F[train_i], y_v[train_i]).predict(F[test_i]))
    rows.append({"defence": name, "identity_accuracy": round(ia, 3), "activity_accuracy": round(aa, 3)})
e4c = pd.DataFrame(rows)
print("\n(c) Privacy-utility trade-off (lower identity = better privacy, higher activity = better utility)")
print(e4c.to_string(index=False))
e4c.to_csv(P("extra_privacy_defences.csv"), index=False)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(e4c["activity_accuracy"], e4c["identity_accuracy"], s=60)
    for _, r in e4c.iterrows():
        ax.annotate(r["defence"], (r["activity_accuracy"], r["identity_accuracy"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.axhline(1 / len(members), ls="--", color="grey"); ax.text(ax.get_xlim()[0], 1 / len(members) + 0.01, "chance", fontsize=8)
    ax.set_xlabel("Activity recognition accuracy (utility)"); ax.set_ylabel("Identity attack accuracy (privacy leak)")
    ax.set_title("Privacy-utility trade-off of defences"); fig.tight_layout()
    fig.savefig(P("extra_privacy_utility.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    w = 0.25
    for j, c in enumerate(["public_only", "private_only_4_members", "public_plus_4_members"]):
        ax.bar(np.arange(len(e2)) + (j - 1) * w, e2[c], w, label=c)
    ax.set_xticks(range(len(e2))); ax.set_xticklabels(e2["held_out_member"]); ax.set_ylabel("Accuracy")
    ax.set_title("Leave-one-member-out"); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(P("extra_leave_one_member_out.png"), dpi=150); plt.close(fig)
except Exception:
    pass

print("\nSaved: results_extra.txt, extra_*.csv, extra_privacy_utility.png, extra_leave_one_member_out.png")
