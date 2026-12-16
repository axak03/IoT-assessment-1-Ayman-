"""Cryptography demo for IoT sensor data (runs in about 1 minute).

Run:  python code\\crypto_demo.py     (needs: python -m pip install cryptography; no scikit-learn needed)
Needs public_dataset.csv and public_windows.npz (same folder, ./data or ../data).

Experiments
  C1  Cost of encrypting sensor windows with AES-256-GCM (and HMAC-SHA256)
  C2  Tampering in transit: does it fool the model, and do HMAC / AES-GCM detect it?
  C3  Hashing is not anonymisation: a hashed ID with a small ID space is easy to reverse

Saves: crypto_results.txt, crypto_results.csv, fig12_crypto.png
"""
import hashlib
import hmac
import os
import secrets
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ACTS = ["walking", "running", "standing", "upstairs", "downstairs"]
CHANNELS = ["acc_x", "acc_y", "acc_z", "acc_mag", "gyro_x", "gyro_y", "gyro_z", "gyro_mag"]
STATS = ["mean", "std", "min", "max"]


def P(name):
    """Find a file next to this script, in ./data or in ../data; otherwise use the script folder."""
    for d in (HERE, os.path.join(HERE, "data"), os.path.join(HERE, "..", "data")):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return os.path.join(HERE, name)


class Tee:
    """Print to screen and to crypto_results.txt."""
    def __init__(self, path):
        self.f, self.o = open(path, "w", encoding="utf-8"), sys.stdout
    def write(self, s):
        self.o.write(s); self.f.write(s)
    def flush(self):
        self.o.flush(); self.f.flush()


sys.stdout = Tee(P("crypto_results.txt"))
rows = []

try:
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    HAVE_AES = True
except Exception:
    HAVE_AES = False
    print("NOTE: 'cryptography' is not installed (python -m pip install cryptography), so AES-GCM parts are skipped.")

# ---------------- Model and data ----------------
pub = pd.read_csv(P("public_dataset.csv"))
feat_cols = [c for c in pub.columns if c.endswith(tuple("_" + s for s in STATS))]
Xp = np.load(P("public_windows.npz"), allow_pickle=True)["X"].astype("float32")
y = np.array([ACTS.index(a) for a in pub["activity"]])
tr, te = (pub["split"] == "train").values, (pub["split"] == "test").values


def feats(X):
    """Same window features as the CSV files, from raw windows (n, 100, 6)."""
    full = np.concatenate([X[:, :, 0:3], np.linalg.norm(X[:, :, 0:3], axis=2, keepdims=True),
                           X[:, :, 3:6], np.linalg.norm(X[:, :, 3:6], axis=2, keepdims=True)], axis=2)
    st = {"mean": full.mean(1), "std": full.std(1), "min": full.min(1), "max": full.max(1)}
    cols = {f"{ch}_{s}": v[:, i] for s, v in st.items() for i, ch in enumerate(CHANNELS)}
    return pd.DataFrame(cols)[feat_cols].values


class NearestCentroid:
    """Tiny numpy-only classifier (stand-in for the Random Forest, so no scikit-learn is needed)."""
    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.c = np.array([Z[y == k].mean(0) for k in range(len(ACTS))])
        return self
    def predict(self, X):
        Z = (X - self.mu) / self.sd
        return ((Z[:, None, :] - self.c[None]) ** 2).sum(2).argmin(1)


model = NearestCentroid().fit(feats(Xp[tr]), y[tr])
print("Model used for the tamper test: nearest-centroid classifier on the same 32 window features.")
Xt, yt = Xp[te], y[te]
N = min(1000, len(Xt))
pick = np.random.RandomState(0).permutation(len(Xt))[:N]      # random windows from all 5 activities
Xs, ys = Xt[pick], yt[pick]
blobs = [Xs[i].tobytes() for i in range(N)]
print(f"Test set: {N} sensor windows of {len(blobs[0])} bytes each (100 samples x 6 channels, float32)\n")

# ---------------- C1: cost of protection ----------------
print("=" * 64 + "\nC1. Cost of protecting each sensor window\n" + "=" * 64)
hkey = secrets.token_bytes(32)
t0 = time.perf_counter()
tags = [hmac.new(hkey, b, hashlib.sha256).digest() for b in blobs]
t_hmac = (time.perf_counter() - t0) / N * 1e6
print(f"HMAC-SHA256 tag: {t_hmac:.1f} microseconds per window, +32 bytes")
rows.append({"experiment": "C1", "item": "HMAC-SHA256 microseconds/window", "value": round(t_hmac, 1)})
if HAVE_AES:
    aes = AESGCM(AESGCM.generate_key(256))
    t0 = time.perf_counter()
    packets = []
    for b in blobs:
        nonce = os.urandom(12)
        packets.append((nonce, aes.encrypt(nonce, b, None)))
    t_enc = (time.perf_counter() - t0) / N * 1e6
    t0 = time.perf_counter()
    ok = all(aes.decrypt(n, c, None) == b for (n, c), b in zip(packets, blobs))
    t_dec = (time.perf_counter() - t0) / N * 1e6
    extra = len(packets[0][0]) + len(packets[0][1]) - len(blobs[0])
    print(f"AES-256-GCM encrypt: {t_enc:.1f} us/window, decrypt: {t_dec:.1f} us/window (round trip correct: {ok})")
    print(f"Size overhead: {extra} bytes per window ({extra / len(blobs[0]):.1%}): 12-byte nonce + 16-byte tag")
    rows += [{"experiment": "C1", "item": "AES-GCM encrypt microseconds/window", "value": round(t_enc, 1)},
             {"experiment": "C1", "item": "AES-GCM decrypt microseconds/window", "value": round(t_dec, 1)},
             {"experiment": "C1", "item": "AES-GCM overhead bytes/window", "value": extra}]
    print("A window arrives every 1 second per sensor, so this cost is tiny even for small IoT devices.")

# ---------------- C2: tampering in transit ----------------
print("\n" + "=" * 64 + "\nC2. An attacker changes the sensor data in transit\n" + "=" * 64)
clean_acc = (model.predict(feats(Xs)) == ys).mean()
Xtam = Xs * 0.1                                              # attack: make every movement look 10x weaker
p_tam = model.predict(feats(Xtam))
tam_acc = (p_tam == ys).mean()
run_to_stand = (p_tam[ys == 1] == 2).mean() if (ys == 1).any() else float("nan")
print(f"Model accuracy on clean data:              {clean_acc:.1%}")
print(f"Model accuracy after tampering, no checks: {tam_acc:.1%}  (running called 'standing': {run_to_stand:.0%})")
rows += [{"experiment": "C2", "item": "accuracy clean", "value": round(clean_acc, 3)},
         {"experiment": "C2", "item": "accuracy tampered, no integrity check", "value": round(tam_acc, 3)}]

tam_blobs = [Xtam[i].tobytes() for i in range(N)]            # attacker re-sends altered data with the OLD tag
accepted = sum(hmac.compare_digest(hmac.new(hkey, b, hashlib.sha256).digest(), t) for b, t in zip(tam_blobs, tags))
det_hmac = 1 - accepted / N
print(f"With HMAC-SHA256: tampered windows accepted {accepted} of {N}  -> detection rate {det_hmac:.0%}")
rows.append({"experiment": "C2", "item": "HMAC detection rate", "value": round(det_hmac, 3)})
det_gcm = float("nan")
if HAVE_AES:
    bad = 0
    for (nonce, ct) in packets:
        flipped = bytearray(ct); flipped[0] ^= 1             # attacker alters the ciphertext
        try:
            aes.decrypt(nonce, bytes(flipped), None)
        except InvalidTag:
            bad += 1
    det_gcm = bad / N
    print(f"With AES-256-GCM: altered packets rejected {bad} of {N} -> detection rate {det_gcm:.0%}")
    rows.append({"experiment": "C2", "item": "AES-GCM detection rate", "value": round(det_gcm, 3)})
print("Limits: this protects data on the way. It does not help if the sending app or sensor is compromised")
print("(a trojan app), if the key is stolen, or against the receiver, who sees the decrypted data.")

# ---------------- C3: hashing is not anonymisation ----------------
print("\n" + "=" * 64 + "\nC3. Hashing an ID with a small ID space does not anonymise it\n" + "=" * 64)
rng = np.random.RandomState(7)
secret_ids = [f"{rng.randint(0, 1_000_000):06d}" for _ in range(5)]        # 6-digit IDs (1,000,000 possibilities)
hashed = {hashlib.sha256(i.encode()).hexdigest(): i for i in secret_ids}
t0 = time.perf_counter()
found = {}
for n in range(1_000_000):
    c = f"{n:06d}"
    h = hashlib.sha256(c.encode()).hexdigest()
    if h in hashed:
        found[h] = c
t_brute = time.perf_counter() - t0
print(f"Plain SHA-256 of 6-digit IDs: recovered {len(found)} of {len(secret_ids)} IDs by brute force in {t_brute:.1f} s")
secret_key = secrets.token_bytes(32)
keyed = {hmac.new(secret_key, i.encode(), hashlib.sha256).hexdigest() for i in secret_ids}
wrong_key = secrets.token_bytes(32)
hits = sum(hmac.new(wrong_key, f"{n:06d}".encode(), hashlib.sha256).hexdigest() in keyed for n in range(100_000))
print(f"Keyed HMAC with a secret key: attacker without the key recovered {hits} IDs (tried 100,000 guesses)")
print("Lesson: pseudonyms (M1..M5 or keyed tokens) are better than plain hashes, and neither stops")
print("re-identification from behaviour, which is what our gait/identity experiment showed.")
rows += [{"experiment": "C3", "item": "IDs recovered from plain SHA-256", "value": len(found)},
         {"experiment": "C3", "item": "seconds to brute-force 1,000,000 IDs", "value": round(t_brute, 1)},
         {"experiment": "C3", "item": "IDs recovered from keyed HMAC", "value": hits}]

# ---------------- Summary and chart ----------------
print("\n" + "=" * 64 + "\nKEY MESSAGE\n" + "=" * 64)
print("Encryption and integrity checks are cheap and stop outsiders reading or changing IoT data in transit.")
print("They do not stop a legitimate or compromised app from analysing the data, so our identity leak remains.")
print("Defence needs both: cryptography AND data minimisation, on-device processing and permission controls.")
pd.DataFrame(rows).to_csv(P("crypto_results.csv"), index=False)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    vals = [clean_acc, tam_acc]
    axes[0].bar(["Clean data", "Tampered,\nno checks"], vals, color=["#2b6cb0", "#dd6b20"])
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.02, f"{v:.0%}", ha="center")
    axes[0].set_ylim(0, 1.1); axes[0].set_ylabel("Activity model accuracy"); axes[0].set_title("Tampering fools the model")
    names_, dets = ["HMAC-SHA256"], [det_hmac]
    if HAVE_AES:
        names_.append("AES-256-GCM"); dets.append(det_gcm)
    axes[1].bar(names_, dets, color="#2f855a")
    for i, v in enumerate(dets):
        axes[1].text(i, v + 0.02, f"{v:.0%}", ha="center")
    axes[1].set_ylim(0, 1.1); axes[1].set_ylabel("Tampered windows detected"); axes[1].set_title("Integrity checks catch it")
    fig.tight_layout(); fig.savefig(P("fig12_crypto.png"), dpi=200); plt.close(fig)
except Exception:
    pass
print("\nSaved: crypto_results.txt, crypto_results.csv, fig12_crypto.png")
