import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def find(name):
    """Locate a data file next to this script, in ./data or in ../data."""
    for d in (HERE, os.path.join(HERE, "data"), os.path.join(HERE, "..", "data")):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise SystemExit(f"Could not find {name}")


csv_path, npz_path = find("private_dataset.csv"), find("private_windows.npz")
OUT = os.path.join(os.path.dirname(csv_path), "anonymised")
os.makedirs(OUT, exist_ok=True)

csv = pd.read_csv(csv_path)
names = sorted(csv["member"].unique())
mapping = {n: f"M{i + 1}" for i, n in enumerate(names)}
csv["member"] = csv["member"].map(mapping)
csv = csv.drop(columns=[c for c in ("source_file",) if c in csv.columns])
csv.to_csv(os.path.join(OUT, "private_dataset.csv"), index=False)

npz = np.load(npz_path, allow_pickle=True)
data = {k: npz[k] for k in npz.files}
data["member"] = np.array([mapping[m] for m in data["member"]])
np.savez_compressed(os.path.join(OUT, "private_windows.npz"), **data)

print("Mapping (keep private, do not put in the slides):")
for n, m in mapping.items():
    print(f"  {m} = {n}")
print("Saved anonymised files to:", OUT)
