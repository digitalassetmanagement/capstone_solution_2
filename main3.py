from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score

# ----------------------------
# Paths (works from anywhere)
# ----------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

OUT_DIR = ROOT / "outputs"
TEST_SPLIT_PATH = OUT_DIR / "test_split.csv"
TEST_PROBS_PATH = OUT_DIR / "test_probs.npy"
SCORED_OUT_PATH = OUT_DIR / "scored_output.csv"

if not TEST_SPLIT_PATH.exists():
    raise FileNotFoundError(
        f"Missing {TEST_SPLIT_PATH}. Run data/main2.py first (training saves the test split)."
    )

if not TEST_PROBS_PATH.exists():
    raise FileNotFoundError(
        f"Missing {TEST_PROBS_PATH}. Run data/main2.py first (training saves test probabilities)."
    )

# ----------------------------
# Load artifacts
# ----------------------------
test_df = pd.read_csv(TEST_SPLIT_PATH)
probs = np.load(TEST_PROBS_PATH)

# ----------------------------
# Validate
# ----------------------------
required_cols = ["encounter_id", "patient_nbr", "y"]
missing = [c for c in required_cols if c not in test_df.columns]
if missing:
    raise KeyError(f"test_split.csv missing required columns: {missing}")

if probs.ndim != 2 or probs.shape[1] != 3:
    raise ValueError(f"Expected probs shape (N, 3). Got: {probs.shape}")

if len(test_df) != probs.shape[0]:
    raise ValueError(
        f"Row mismatch: test_split.csv has {len(test_df)} rows but test_probs.npy has {probs.shape[0]} rows."
    )

test_df["y"] = pd.to_numeric(test_df["y"], errors="raise").astype("int64")

# ----------------------------
# Attach probabilities
# ----------------------------
test_df["p_no"] = probs[:, 0]
test_df["p_gt30"] = probs[:, 1]
test_df["p_lt30"] = probs[:, 2]

# ----------------------------
# PR curve thresholding for <30 (y==2)
# ----------------------------
y_true_lt30 = (test_df["y"].to_numpy() == 2).astype(int)
p_lt30 = test_df["p_lt30"].to_numpy()

prec, rec, thr = precision_recall_curve(y_true_lt30, p_lt30)
ap = average_precision_score(y_true_lt30, p_lt30)
print("Average precision for <30:", float(ap))

target_recall = 0.70
best_t = 0.5
best_p = -1.0

# thr length is len(prec)-1, so iterate aligned slices
for p, r, t in zip(prec[:-1], rec[:-1], thr):
    if r >= target_recall and p > best_p:
        best_p = float(p)
        best_t = float(t)

# Fallback: if no threshold achieves target recall, choose max-F1 threshold
if best_p < 0:
    f1 = (2 * prec * rec) / (prec + rec + 1e-12)
    best_idx = int(np.argmax(f1[:-1]))
    best_t = float(thr[best_idx])
    best_p = float(prec[best_idx])
    print(f"No threshold met recall >= {target_recall:.2f}. Using max-F1 threshold instead.")

print("Chosen threshold for high-risk <30:", best_t, "with precision:", best_p)

# ----------------------------
# Risk tiers
# ----------------------------
t_high = best_t
t_med = max(0.20, 0.5 * t_high)

def tier(p: float) -> str:
    if p >= t_high:
        return "High"
    if p >= t_med:
        return "Medium"
    return "Low"

test_df["risk_tier"] = test_df["p_lt30"].apply(tier)

# Predicted label by argmax
test_df["pred_class"] = probs.argmax(axis=1).astype(int)
inv = {0: "NO", 1: ">30", 2: "<30"}
test_df["pred_label"] = test_df["pred_class"].map(inv)

# ----------------------------
# Save scored output
# ----------------------------
out_cols = ["encounter_id", "patient_nbr", "pred_label", "p_no", "p_gt30", "p_lt30", "risk_tier"]
test_df[out_cols].to_csv(SCORED_OUT_PATH, index=False)

print(f"\nLoaded: {TEST_SPLIT_PATH}")
print(f"Loaded: {TEST_PROBS_PATH}")
print(f"Saved:  {SCORED_OUT_PATH}")
print(f"Thresholds: t_med={t_med:.4f}, t_high={t_high:.4f}")
