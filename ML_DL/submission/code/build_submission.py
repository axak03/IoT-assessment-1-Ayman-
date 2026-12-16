"""Build the submission folder (without real names) and run safety checks.

Run from anywhere:  python code\\build_submission.py
It creates/updates  <project>\\submission  with:
    code\\               all scripts, README and models (no __pycache__)
    data\\               anonymised private data + public data files
    training results\\   charts and result files
    README.md
It never deletes anything (your PowerPoint can already be in submission\\) and never copies the original
private files that contain real names. At the end it checks for names, missing items and file sizes.
Real names are read from your original data\\private_dataset.csv, so none are stored in this script.
"""
import getpass
import os
import shutil

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CODE, DATA = os.path.join(ROOT, "code"), os.path.join(ROOT, "data")
RES, SUB = os.path.join(ROOT, "training results"), os.path.join(ROOT, "submission")
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints")

# ---- names to look for: real member names (from the original data) + Windows username ----
names = {getpass.getuser().lower()}
orig = os.path.join(DATA, "private_dataset.csv")
if os.path.exists(orig):
    names |= {str(n).lower() for n in pd.read_csv(orig, usecols=["member"])["member"].unique()}
else:
    print("WARNING: data\\private_dataset.csv not found, so only the Windows username is checked.")
names = {n for n in names if len(n) >= 3}

# ---- copy ----
os.makedirs(SUB, exist_ok=True)
shutil.copytree(CODE, os.path.join(SUB, "code"), dirs_exist_ok=True, ignore=IGNORE)
os.makedirs(os.path.join(SUB, "data"), exist_ok=True)
for f in ("private_dataset.csv", "private_windows.npz"):
    src = os.path.join(DATA, "anonymised", f)
    if not os.path.exists(src):
        raise SystemExit(f"Missing data\\anonymised\\{f}. Run code\\anonymise_dataset.py first.")
    shutil.copy2(src, os.path.join(SUB, "data", f))
for f in ("public_dataset.csv", "public_windows.npz"):
    shutil.copy2(os.path.join(DATA, f), os.path.join(SUB, "data", f))
shutil.copytree(RES, os.path.join(SUB, "training results"), dirs_exist_ok=True, ignore=IGNORE)
shutil.copy2(os.path.join(CODE, "README.md"), os.path.join(SUB, "README.md"))
print("Copied code, data, training results and README into:", SUB)

# ---- check 1: names inside files ----
hits = []
for dp, _, files in os.walk(SUB):
    for f in files:
        p = os.path.join(dp, f)
        ext = os.path.splitext(f)[1].lower()
        try:
            if ext in (".txt", ".csv", ".py", ".md", ".json"):
                text = open(p, encoding="utf-8", errors="ignore").read().lower()
                found = [n for n in names if n in text]
            elif ext == ".npz":
                z = np.load(p, allow_pickle=True)
                vals = set()
                for k in z.files:
                    if z[k].dtype.kind in "UO":
                        vals |= {str(v).lower() for v in np.unique(z[k].astype(str))}
                found = [n for n in names if any(n in v for v in vals)]
            else:
                continue
        except Exception as exc:
            print("could not scan", p, exc)
            continue
        if found:
            hits.append((os.path.relpath(p, SUB), found))
print("\nCHECK 1: real names inside submission files")
print("  PROBLEM in: " + ", ".join(f"{p} ({n})" for p, n in hits) if hits else "  OK, no names found")

# ---- check 2: expected items ----
need = {
    "README.md": ["README.md"],
    "scripts": [f"code\\{s}.py" for s in ("zip_to_csv", "convert_public", "explore_data", "train_models",
                                          "train_extra", "train_seeds", "make_figures", "anonymise_dataset")],
    "requirements": ["code\\requirements.txt"],
    "data": [f"data\\{f}" for f in ("public_dataset.csv", "public_windows.npz", "private_dataset.csv", "private_windows.npz")],
    "models": [f"code\\models\\{f}" for f in ("rf.joblib", "cnn.keras", "gru.keras", "normalisation.npz")],
    "seed results": [f"training results\\run3_seeds\\{f}" for f in ("results_seeds.txt", "extra_seeds_summary.csv")],
}
print("\nCHECK 2: expected items")
for group, items in need.items():
    missing = [i for i in items if not os.path.exists(os.path.join(SUB, *i.split("\\")))]
    print(f"  {group:13s}", "OK" if not missing else "MISSING: " + ", ".join(missing))
figs = os.path.join(SUB, "training results", "figures")
have = os.listdir(figs) if os.path.isdir(figs) else []
for pat in ("fig9", "fig10", "fig11", "cm_seed1", "data_counts"):
    print(f"  figure {pat:11s}", "OK" if any(f.startswith(pat) for f in have) else "MISSING")
print("  PowerPoint    ", "OK" if any(f.lower().endswith(".pptx") for f in os.listdir(SUB)) else
      "not in submission yet (add it when your teammate finishes)")

# ---- check 3: size ----
sizes = sorted(((os.path.getsize(os.path.join(dp, f)), os.path.relpath(os.path.join(dp, f), SUB))
                for dp, _, fs in os.walk(SUB) for f in fs), reverse=True)
print(f"\nCHECK 3: total size {sum(s for s, _ in sizes) / 1e6:.1f} MB. Largest files:")
for s, p in sizes[:5]:
    print(f"  {s / 1e6:7.1f} MB  {p}")
print("\nAlso check by hand: PowerPoint author/properties contain no name (File > Info > Inspect Document).")
