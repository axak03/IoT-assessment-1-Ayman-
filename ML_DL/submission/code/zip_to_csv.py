"""Convert Sensor Logger ZIP recordings into a windowed-feature CSV (+ raw windows) for HAR.

Outputs: private_dataset.csv (features) and private_windows.npz (raw 2 s windows for the CNN).

Expected ZIP names: <member>_<activity><number>.zip  (e.g. member1_walking1.zip)
Also accepted: member1_walking_01.zip, Member_01_Walking_01-2026-12-10_15-03-12.zip
Each ZIP needs Accelerometer.csv and Gyroscope.csv (time in ns, x, y, z).
"""
import glob
import os
import re
import zipfile

import numpy as np
import pandas as pd

# ---------------- Settings ----------------
FS = 50                      # sampling rate (Hz)
TRIM_SECONDS = 5             # seconds removed at start and end of each recording
WINDOW_SECONDS = 2           # window length in seconds
OVERLAP = 0.5                # 0.5 = 50% overlap
INCLUDE_MIN_MAX = True       # also compute min and max per window
MAX_GAP_STEPS = 5            # fill gaps of up to 5 samples (100 ms)
ACTIVITIES = ["walking", "running", "standing", "upstairs", "downstairs"]  # 5th = downstairs
ACTIVITY_ALIASES = {"jogging": "running"}                                  # optional renames

NAME_RE = re.compile(r"^(?P<member>[A-Za-z]+(?:_?\d+)?)_(?P<activity>[A-Za-z]+)_?(?P<num>\d+)(?:[-_ ].*)?$")
CHANNELS = ["acc_x", "acc_y", "acc_z", "acc_mag", "gyro_x", "gyro_y", "gyro_z", "gyro_mag"]
RAW_IDX = [0, 1, 2, 4, 5, 6]       # acc xyz + gyro xyz, saved as raw windows for the CNN


def read_csv_from_zip(zf, filename):
    """Read a CSV from a ZipFile (any subfolder, any case). Return empty DataFrame if missing/empty."""
    try:
        for member in zf.namelist():
            if os.path.basename(member).lower() == filename.lower():
                with zf.open(member) as f:
                    df = pd.read_csv(f)
                return df if not df.empty else pd.DataFrame()
    except Exception as exc:  # corrupt or unreadable file
        print(f"  warning: could not read {filename}: {exc}")
    return pd.DataFrame()


def parse_filename(zip_path):
    """Return (member, activity, recording_number) from the ZIP name, or None with a warning."""
    stem = os.path.splitext(os.path.basename(zip_path))[0]
    m = NAME_RE.match(stem)
    if not m:
        print(f"WARNING: file name '{stem}' does not match member_activity_number - skipped")
        return None
    activity = m.group("activity").lower()
    activity = ACTIVITY_ALIASES.get(activity, activity)
    if activity not in ACTIVITIES:
        print(f"WARNING: unknown activity '{activity}' in '{stem}' - skipped")
        return None
    member = m.group("member").replace("_", "").lower()   # Member_01 -> member01
    return member, activity, int(m.group("num"))


def to_50hz(df, prefix):
    """Convert one sensor table to a 20 ms grid with columns <prefix>_x/y/z and fill small gaps."""
    if df.empty or not {"time", "x", "y", "z"}.issubset(df.columns):
        return pd.DataFrame()
    df = df[["time", "x", "y", "z"]].apply(pd.to_numeric, errors="coerce").dropna()
    if df.empty:
        return pd.DataFrame()
    df.index = pd.to_datetime(df["time"].astype("int64"), unit="ns")
    df = df[["x", "y", "z"]].sort_index()
    df = df[~df.index.duplicated(keep="first")]
    grid = df.resample(f"{1000 // FS}ms").mean()
    grid = grid.interpolate(method="time", limit=MAX_GAP_STEPS, limit_area="inside")
    return grid.add_prefix(prefix + "_")


def load_recording(zip_path):
    """Return a clean 50 Hz DataFrame (acc + gyro + magnitudes, trimmed) or None if unusable."""
    with zipfile.ZipFile(zip_path) as zf:
        acc = to_50hz(read_csv_from_zip(zf, "Accelerometer.csv"), "acc")
        gyro = to_50hz(read_csv_from_zip(zf, "Gyroscope.csv"), "gyro")
    if acc.empty or gyro.empty:
        print(f"WARNING: missing or empty Accelerometer/Gyroscope in {os.path.basename(zip_path)} - skipped")
        return None
    data = acc.join(gyro, how="inner").dropna()
    if data.empty:
        return None
    start = data.index[0] + pd.Timedelta(seconds=TRIM_SECONDS)
    end = data.index[-1] - pd.Timedelta(seconds=TRIM_SECONDS)
    data = data.loc[start:end]
    for p in ("acc", "gyro"):
        data[f"{p}_mag"] = np.sqrt(data[f"{p}_x"] ** 2 + data[f"{p}_y"] ** 2 + data[f"{p}_z"] ** 2)
    return data[CHANNELS]


def make_windows(data):
    """Split into overlapping windows and return a DataFrame of mean/std(/min/max) per channel."""
    win = int(WINDOW_SECONDS * FS)
    step = max(1, int(win * (1 - OVERLAP)))
    if len(data) < win:
        return pd.DataFrame(), None
    arr = data.values                                              # (n, 8)
    w = np.lib.stride_tricks.sliding_window_view(arr, win, axis=0)[::step]   # (n_windows, 8, win)
    feats = {}
    stats = {"mean": w.mean(-1), "std": w.std(-1)}
    if INCLUDE_MIN_MAX:
        stats.update({"min": w.min(-1), "max": w.max(-1)})
    for stat, vals in stats.items():
        for i, ch in enumerate(CHANNELS):
            feats[f"{ch}_{stat}"] = vals[:, i]
    out = pd.DataFrame(feats)
    out.insert(0, "window_index", np.arange(len(out)))
    raw = w[:, RAW_IDX, :].transpose(0, 2, 1).astype(np.float32)     # (n, win, 6)
    return out, raw


def process_recording(zip_path):
    """Process one ZIP into a labelled window table, or return None if skipped."""
    info = parse_filename(zip_path)
    if info is None:
        return None
    member, activity, num = info
    data = load_recording(zip_path)
    if data is None:
        return None
    windows, raw = make_windows(data)
    if raw is None:
        print(f"WARNING: recording too short after trimming: {os.path.basename(zip_path)} - skipped")
        return None
    windows.insert(0, "label", activity)
    windows.insert(0, "recording_number", num)
    windows.insert(0, "activity", activity)
    windows.insert(0, "member", member)
    return windows, raw


def process_folder(input_dir, output_csv, save_per_recording=False, per_recording_dir="per_recording"):
    """Process every ZIP in input_dir and save one combined CSV (and optional per-recording CSVs)."""
    zips = sorted({p for pat in ("*.zip", "*.ZIP") for p in glob.glob(os.path.join(input_dir, pat))})
    if not zips:
        print(f"No ZIP files found in {input_dir}")
        return None
    if save_per_recording:
        os.makedirs(per_recording_dir, exist_ok=True)
    tables, raws, skipped = [], [], []
    for z in zips:
        print(f"Processing {os.path.basename(z)}")
        try:
            res = process_recording(z)
        except Exception as exc:
            print(f"WARNING: failed on {os.path.basename(z)}: {exc}")
            res = None
        if res is None:
            skipped.append(os.path.basename(z))
            continue
        t, raw = res
        tables.append(t)
        raws.append(raw)
        if save_per_recording:
            name = os.path.splitext(os.path.basename(z))[0] + ".csv"
            t.to_csv(os.path.join(per_recording_dir, name), index=False)
    if not tables:
        print("Nothing to save: every file was skipped.")
        return None
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(output_csv, index=False)
    npz_path = os.path.join(os.path.dirname(os.path.abspath(output_csv)), "private_windows.npz")
    np.savez_compressed(npz_path, X=np.concatenate(raws), member=result["member"].values,
                        activity=result["activity"].values,
                        recording_number=result["recording_number"].values)

    print("\n===== SUMMARY =====")
    print(f"Recordings processed: {len(tables)} of {len(zips)}")
    print("Windows per activity:")
    print(result["activity"].value_counts().to_string())
    print(f"Skipped files: {skipped if skipped else 'none'}")
    print(f"Saved {len(result)} rows x {result.shape[1]} columns to {output_csv}")
    print(f"Saved raw windows to {npz_path}")
    return result


def main(input_dir="ZIP_FILES", output_csv="private_dataset.csv", save_per_recording=False):
    """Run the full conversion."""
    process_folder(input_dir, output_csv, save_per_recording)


if __name__ == "__main__":
    # Uses the folder this script is in. If a ZIP_FILES folder sits next to it, that is used instead.
    HERE = os.path.dirname(os.path.abspath(__file__))
    ZIP_DIR = os.path.join(HERE, "ZIP_FILES")
    if not os.path.isdir(ZIP_DIR):
        ZIP_DIR = HERE
    main(input_dir=ZIP_DIR,
         output_csv=os.path.join(HERE, "private_dataset.csv"),
         save_per_recording=False)
