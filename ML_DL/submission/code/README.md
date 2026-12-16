# IoT Portfolio (CYS6002, Assessment S1): activity recognition, privacy and cryptography for smartphone motion data

## 1. What this project does
1. Trains machine learning (Random Forest) and deep learning (CNN, GRU) models to recognise five activities
   (walking, running, standing, upstairs, downstairs) from phone accelerometer and gyroscope data.
2. Trains on a **public dataset** and tests on a **private dataset** recorded by the group with the Sensor Logger
   app (5 members, 50 recordings).
3. Runs a privacy experiment: can the same "anonymous" motion data identify *who* the person is, and do simple
   defences (noise, lower sampling rate, smoothing) reduce that leak?
4. Runs a small cryptography demo: what encryption and integrity checks cost, whether they detect tampering with
   sensor data in transit, and why hashing an ID is not anonymisation.

## 2. Folder layout
```
README.md             this file
code/                 all Python scripts, requirements.txt and models/
  models/             rf.joblib, cnn.keras, gru.keras, normalisation.npz (seed 1 models)
data/                 public_dataset.csv, public_windows.npz, private_dataset.csv, private_windows.npz
                      (the private files are anonymised: members are M1..M5)
training results/
  run1_baseline/      outputs of train_models.py
  run2_extra/         outputs of train_extra.py
  run3_seeds/         outputs of train_seeds.py (5 seeds)
  run4_cryptography/  outputs of crypto_demo.py
  figures/            charts used in the slides (fig1 to fig11, data_*.png, cm_seed1_*.png)
```
Every script looks for its data files in its own folder, in `./data` or in `../data`, so the scripts can be run
from `code/` without moving files. The training scripts save their outputs next to the script
(`code/`); `explore_data.py` and `make_figures.py` save into `training results/figures`.

## 3. Setup
- Install: `pip install -r requirements.txt` (if `pip` is blocked on your computer, use `python -m pip install -r requirements.txt`).
- **Python versions:** the scripts that use only numpy, pandas, matplotlib and cryptography ran locally on Python 3.14.
  TensorFlow (CNN and GRU) needs Python 3.10 to 3.12 or Google Colab, which already has TensorFlow and a free GPU.
- **scikit-learn** is needed by `train_models.py`, `train_extra.py` and `train_seeds.py`. `crypto_demo.py`
  does not need it. If TensorFlow is missing, the training scripts print a warning and still run the Random Forest parts.
- **cryptography** (Python package) is needed only for the AES-GCM part of `crypto_demo.py`; HMAC and hashing use the standard library.

## 4. Run order
| Step | Script | What it does | Needs | Time |
|---|---|---|---|---|
| 1 | `zip_to_csv.py` | Sensor Logger ZIPs to windowed features and raw windows (private data) | raw ZIPs (not included) | 1 min |
| 2 | `convert_public.py` | Public text files to the same windowed format, balanced and split | raw public dataset (link below, not included) | 5 min |
| 3 | `explore_data.py` | Data tables and charts (window counts, example signals, signal strength) | `data/` files | 1 min |
| 4 | `train_models.py` | Random Forest and CNN trained on public data, tested on public and private data | `data/` files | 2 min on GPU |
| 5 | `train_extra.py` | Preprocessing ablation, leave-one-member-out, RF vs CNN vs GRU, privacy experiments | `data/` files | 10 min |
| 6 | `train_seeds.py` | 5 random seeds (mean and std), learning curves, feature importance, saves `models/` | `data/` files | 10 min |
| 7 | `crypto_demo.py` | Cryptography demo (AES-GCM cost, tamper detection, hashing weakness) | public data files | 1 min |
| 8 | `make_figures.py` | Presentation charts from the CSV results of steps 5 | `extra_*.csv` files | 1 min |

**To test the project quickly:** start at step 4. Steps 1 and 2 need raw data that is not part of this submission, and
the processed files they create are already in `data/`.

**Helper scripts (not needed to reproduce the results):**
- `anonymise_dataset.py` replaced member names with M1..M5. It needs the original, non-anonymised private files, which are not included.
- `build_submission.py` was used to assemble this submission folder and check it for real names. It also needs the original files, so it will not run from this folder.

## 5. Data
- **Public dataset:** Pires, I. and Garcia, N.M. (2020) *Raw dataset with accelerometer, gyroscope and magnetometer data for activities with motion*. Version 2. Mendeley Data. doi: 10.17632/xknhpz5t96.2 (licence CC BY 4.0). Available at: https://data.mendeley.com/datasets/xknhpz5t96/2 (Accessed: 15 December 2026).
- **Private dataset:** 5 consenting group members, phones carried in the pocket, Sensor Logger app at 50 Hz, 5 activities,
  2 recordings of about 2 minutes per activity (50 recordings, 9,285 windows). Only anonymous motion data is stored.
- **Public windows:** 22,728 (train 16,085, validation 3,572, test 3,071).

**Columns in the CSV files:** `member`, `activity`, `recording_number`, `label`, `window_index`, then mean, std, min and
max of 8 channels (acc x/y/z/magnitude, gyro x/y/z/magnitude) per 2-second window (the public file also has `split`).
The `.npz` files hold the raw windows (`X` with shape windows x 100 x 6, channels acc x/y/z then gyro x/y/z) used by the CNN and GRU.

## 6. Method summary
- 50 Hz resampling, 2-second windows with 50% overlap, first and last 5 seconds of each private recording removed.
- Gravity removed from the public accelerometer data (2-second rolling mean) so it matches the private data.
- Public data split into train, validation and test by recording folder; class sizes capped for balance.
- The private data is never used for training in the main experiments. It is the final external test.
  (The leave-one-member-out experiment is the only place where some private members are added to training.)
- Reported with accuracy, balanced accuracy and macro F1; deep models averaged over 5 random seeds.
- Privacy attack: a Random Forest predicts which member produced a window (trained on recording 1, tested on recording 2; chance = 20%).

## 7. Main results (details in `training results/`)
| Model | Public test accuracy | Private (our phones) accuracy |
|---|---|---|
| Random Forest | 85.5% +/- 0.4 | 65.8% +/- 0.3 |
| CNN | 86.7% +/- 2.5 | 50.6% +/- 7.2 |
| GRU | 80.2% +/- 2.1 | 54.1% +/- 3.0 |

(mean +/- standard deviation over 5 seeds, from `run3_seeds/results_seeds.txt`)
- The Random Forest transfers best to our own phones and is the most stable; the deep models drop sharply, especially on walking.
- Adding other members' recordings to training raises accuracy on a held-out member from 66.0% to 73.4% (leave-one-member-out).
- Identity attack: 82.7% accuracy against 20% chance. Noise and downsampling reduce it only at a cost to activity accuracy.

## 8. Cryptography demo (`crypto_demo.py`, results in `run4_cryptography/`)
- **C1, cost:** AES-256-GCM and HMAC-SHA256 timing per 2-second sensor window (2,400 bytes). AES-GCM adds 28 bytes (1.2%).
- **C2, tampering in transit:** an attacker scales the sensor values (every movement looks weaker). A small
  nearest-centroid model (a numpy-only stand-in for the Random Forest) is fooled, while HMAC-SHA256 and AES-GCM detect the tampering.
- **C3, hashing:** a plain SHA-256 hash of a 6-digit ID is reversed by brute force in seconds; a keyed HMAC is not.
- **Limits:** this protects data in transit only. It does not help if the sending app or sensor is compromised, if a key is stolen,
  or against the receiver, who sees the decrypted data, so the identity leak remains. Keys are generated inside the script
  and are not stored; key management is out of scope. The tamper attack is a simple demonstration, not a full threat model.

## 9. Reproducibility notes
- Random Forest results are stable between runs. CNN and GRU results vary between runs (different random initialisation),
  so `train_seeds.py` reports mean and standard deviation over 5 seeds.
- Saved models (seed 1) are in `code/models/`. Example:
  ```python
  import joblib, numpy as np, tensorflow as tf
  rf = joblib.load("models/rf.joblib")                      # expects the 32 window features in CSV column order
  norm = np.load("models/normalisation.npz"); mu, sd = norm["mu"], norm["sd"]
  cnn = tf.keras.models.load_model("models/cnn.keras")      # expects raw windows (n, 100, 6)
  probs = cnn.predict(((windows - mu) / sd).astype("float32"))
  ```
- Class order for all models: walking, running, standing, upstairs, downstairs.

## 10. Limitations
Only 5 members, so the privacy result is a demonstration, not strong evidence. The identity attack trains and tests on the same
person, phone and day, so it may partly learn the device or placement, not only gait. The public split is by recording-folder
blocks and is not verified to be person-independent. Neither dataset has gender labels, so no gender inference is claimed.

## 11. Ethics and consent
All group members agreed to take part. The private data contains only anonymous motion sensor values with no names, locations
or microphone data. Member names are replaced by M1..M5 in the submitted files. The data is used only for this module.

## 12. Use of generative AI tools and cloud compute
I acknowledge the use of Claude (Anthropic, https://claude.ai) to help write and debug the Python scripts (including the
cryptography demo), to suggest experiments, and to explain results, as well as Google Colab (https://colab.research.google.com)
to run deep learning experiments. All code was run, checked and modified by the group, and all results come from our own runs.
No content generated by AI has been presented as research findings.
Harvard reference (check the format against Cite Them Right): Anthropic (2026) *Claude* [Large language model]. Available at:
https://claude.ai (Accessed: 13 December 2026).

## 13. Troubleshooting
- `pip` blocked by a security policy: use `python -m pip`. Compiled packages (for example scikit-learn) can also be blocked; run those scripts in Google Colab.
- TensorFlow will not install: use Python 3.10 to 3.12 or Colab; the scripts skip the CNN and GRU with a warning.
- Numbers differ slightly after rerunning the deep models: expected, see section 9.
