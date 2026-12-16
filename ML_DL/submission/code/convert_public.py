"""Convert the public Mendeley HAR dataset (text files) into the same windowed-feature
CSV format as the private dataset made by zip_to_csv.py.

Expected layout (put this script inside the "Public Dataset" folder):
    walking/1/accelerometer.txt, gyroscope.txt, magnetometer.txt
    walking/2/...   running/...   standing/...   upstairs/...   downstairs/...
Each text file: header "Time X Y Z", then rows with a millisecond timestamp.

Outputs (saved next to this script):
    public_dataset.csv  - window features + a "split" column (train/val/test)
    public_windows.npz  - raw 2-second windows (n, 100, 6) for the CNN
"""
import os
import time

import numpy as np
import pandas as pd

# ---------------- Settings ----------------
FS = 50                          # target sampling rate (Hz), same as the private data
WINDOW_SECONDS = 2
OVERLAP = 0.5
MAX_GAP_STEPS = 10               # fill gaps up to 10 samples (200 ms); public data is irregular
GRAVITY_SECONDS = 2              # rolling mean used to estimate and remove gravity
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)           # train / val / test, by recording folder
CAPS = {"train": 4000, "val": 1000, "test": 1000}   # max windows per activity per split (None = no cap)
SEED = 42
ACTIVITIES = ["walking", "running", "standing", "upstairs", "downstairs"]

CHANNELS = ["acc_x", "acc_y", "acc_z", "acc_mag", "gyro_x", "gyro_y", "gyro_z", "gyro_mag"]
RAW_IDX = [0, 1, 2, 4, 5, 6]     # acc xyz + gyro xyz, used for the CNN


def find_root():
    """Find the folder that contains the activity folders."""
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (here, os.path.join(here, "Public Dataset"), os.path.join(here, "data", "Public Dataset")):
        if any(os.path.isdir(os.path.join(cand, a)) for a in ACTIVITIES):
            return cand, here
    raise SystemExit("Could not find the activity folders (walking, running, ...). "
                     "Put this script inside the 'Public Dataset' folder.")


def read_sensor(path, prefix):
    """Read one sensor text file onto a 50 Hz grid. Return empty DataFrame if missing/unusable."""
    try:
        df = pd.read_csv(path, sep=r"\s+", on_bad_lines="skip")
        df = df[["Time", "X", "Y", "Z"]].apply(pd.to_numeric, errors="coerce").dropna()
    except Exception:
        return pd.DataFrame()
    if len(df) < 2:
        return pd.DataFrame()
    df.index = pd.to_datetime(df["Time"].astype("int64"), unit="ms")
    df = df[["X", "Y", "Z"]].sort_index()
    df = df[~df.index.duplicated(keep="first")]
    grid = df.resample(f"{1000 // FS}ms").mean()
    grid = grid.interpolate(method="time", limit=MAX_GAP_STEPS, limit_area="inside")
    grid.columns = [f"{prefix}_{c.lower()}" for c in grid.columns]
    return grid


def load_folder(folder):
    """Return a clean 50 Hz DataFrame (gravity removed, magnitudes added) or None."""
    acc = read_sensor(os.path.join(folder, "accelerometer.txt"), "acc")
    gyro = read_sensor(os.path.join(folder, "gyroscope.txt"), "gyro")
    if acc.empty or gyro.empty:
        return None
    data = acc.join(gyro, how="inner").dropna()
    if data.empty:
        return None
    n = max(3, GRAVITY_SECONDS * FS)
    for c in ("acc_x", "acc_y", "acc_z"):        # remove gravity like the private data
        data[c] = data[c] - data[c].rolling(n, center=True, min_periods=1).mean()
    for p in ("acc", "gyro"):
        data[f"{p}_mag"] = np.sqrt(data[f"{p}_x"] ** 2 + data[f"{p}_y"] ** 2 + data[f"{p}_z"] ** 2)
    return data[CHANNELS]


def make_windows(data):
    """Return (feature DataFrame, raw windows array) for overlapping windows, or (None, None)."""
    win = int(WINDOW_SECONDS * FS)
    step = max(1, int(win * (1 - OVERLAP)))
    if len(data) < win:
        return None, None
    w = np.lib.stride_tricks.sliding_window_view(data.values, win, axis=0)[::step]   # (n, 8, win)
    stats = {"mean": w.mean(-1), "std": w.std(-1), "min": w.min(-1), "max": w.max(-1)}
    feats = {f"{ch}_{s}": v[:, i] for s, v in stats.items() for i, ch in enumerate(CHANNELS)}
    raw = w[:, RAW_IDX, :].transpose(0, 2, 1).astype(np.float32)                    # (n, win, 6)
    return pd.DataFrame(feats), raw


def split_name(i, n):
    """Contiguous blocks of folders: first 70% train, next 15% val, last 15% test."""
    a, b = int(n * SPLIT_FRACTIONS[0]), int(n * (SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1]))
    return "train" if i < a else "val" if i < b else "test"


def main():
    root, out_dir = find_root()
    print("Reading from:", root)
    t0 = time.time()
    tables, raws, bad, short = [], [], [], []
    for act in ACTIVITIES:
        adir = os.path.join(root, act)
        if not os.path.isdir(adir):
            print(f"WARNING: folder '{act}' not found - skipped")
            continue
        folders = sorted((d for d in os.listdir(adir) if os.path.isdir(os.path.join(adir, d))),
                         key=lambda s: (0, int(s)) if s.isdigit() else (1, s))
        print(f"{act}: {len(folders)} recording folders")
        valid = []
        for i, name in enumerate(folders):
            data = load_folder(os.path.join(adir, name))
            if data is None:
                bad.append(f"{act}/{name}")
                continue
            feats, raw = make_windows(data)
            if feats is None:
                short.append(f"{act}/{name}")
                continue
            feats.insert(0, "window_index", np.arange(len(feats)))
            feats.insert(0, "label", act)
            feats.insert(0, "recording_number", int(name) if name.isdigit() else -1)
            feats.insert(0, "activity", act)
            feats.insert(0, "member", "public")
            valid.append((feats, raw))
            if (i + 1) % 500 == 0:
                print(f"  {act}: {i + 1}/{len(folders)} done")
        for j, (feats, raw) in enumerate(valid):      # split AFTER skipping, so every split is balanced
            feats["split"] = split_name(j, len(valid))
            tables.append(feats); raws.append(raw)
    if not tables:
        raise SystemExit("No windows produced - check the folder layout.")

    df = pd.concat(tables, ignore_index=True)
    raw_all = np.concatenate(raws)
    print(f"\nWindows before capping: {len(df)}")

    if CAPS:                                     # balance: same cap for every activity in each split
        rng = np.random.RandomState(SEED)
        keep = []
        for (act, sp), idx in df.groupby(["activity", "split"]).indices.items():
            cap = CAPS.get(sp)
            keep.append(np.sort(rng.choice(idx, cap, replace=False)) if cap and len(idx) > cap else idx)
        keep = np.sort(np.concatenate(keep))
        df, raw_all = df.iloc[keep].reset_index(drop=True), raw_all[keep]

    df.to_csv(os.path.join(out_dir, "public_dataset.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "public_windows.npz"), X=raw_all,
                        activity=df["activity"].values, split=df["split"].values,
                        recording=df["recording_number"].values)

    print("\n===== SUMMARY =====")
    print(pd.crosstab(df["activity"], df["split"]).to_string())
    print(f"\nSkipped folders: {len(bad)} unreadable/missing sensor file, {len(short)} shorter than "
          f"{WINDOW_SECONDS} s")
    print("Examples:", (bad + short)[:5])
    print(f"Saved {len(df)} rows x {df.shape[1]} columns to public_dataset.csv")
    print(f"Saved raw windows {raw_all.shape} to public_windows.npz  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
