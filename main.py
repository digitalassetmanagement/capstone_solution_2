from pathlib import Path
import pandas as pd
import numpy as np

# ----------------------------
# Robust paths (works from anywhere)
# ----------------------------
BASE_DIR = Path(__file__).resolve().parent  # folder containing this script (main.py)

CANDIDATES = [
    BASE_DIR / "diabetic_data.csv",
    BASE_DIR.parent / "diabetic_data.csv",
    BASE_DIR / "data" / "diabetic_data.csv",
    BASE_DIR.parent / "data" / "diabetic_data.csv",
]

DATA_PATH = next((p for p in CANDIDATES if p.exists()), None)
if DATA_PATH is None:
    tried = "\n".join(str(p) for p in CANDIDATES)
    raise FileNotFoundError(
        "Could not find diabetic_data.csv. Tried these locations:\n" + tried
    )

df = pd.read_csv(DATA_PATH)

# ----------------------------
# Basic cleanup
# ----------------------------
df.columns = [c.strip() for c in df.columns]

if "encounter_id" not in df.columns:
    raise KeyError("Column 'encounter_id' not found in the dataset.")
if "patient_nbr" not in df.columns:
    raise KeyError("Column 'patient_nbr' not found in the dataset.")
if "readmitted" not in df.columns:
    raise KeyError("Column 'readmitted' not found in the dataset.")

df = df.drop_duplicates(subset=["encounter_id"])

# ----------------------------
# Target mapping: NO / >30 / <30
# ----------------------------
y_map = {"NO": 0, ">30": 1, "<30": 2}
df["y"] = df["readmitted"].map(y_map)

if df["y"].isna().any():
    bad_vals = sorted(df.loc[df["y"].isna(), "readmitted"].astype(str).unique().tolist())
    raise ValueError(f"Unexpected values in 'readmitted': {bad_vals}")

df["y"] = df["y"].astype("int64")

# ----------------------------
# Leakage-safe ordering
# Use encounter_id as temporal proxy when timestamps are missing.
# ----------------------------
df = df.sort_values(["patient_nbr", "encounter_id"]).reset_index(drop=True)

# ----------------------------
# Diagnosis bucketing
# ----------------------------
def diag_to_bucket(x) -> str:
    if pd.isna(x):
        return "unknown"
    s = str(x).strip()
    if s in {"?", ""}:
        return "unknown"
    if s.startswith("V"):
        return "supplementary_V"
    if s.startswith("E"):
        return "supplementary_E"

    try:
        code = float(s)
    except ValueError:
        return "other"

    if code == 250:
        return "diabetes"
    if 390 <= code <= 459 or code == 785:
        return "circulatory"
    if 460 <= code <= 519 or code == 786:
        return "respiratory"
    if 520 <= code <= 579 or code == 787:
        return "digestive"
    if 580 <= code <= 629 or code == 788:
        return "genitourinary"
    if 630 <= code <= 679:
        return "pregnancy"
    if 680 <= code <= 709:
        return "skin"
    if 710 <= code <= 739:
        return "musculoskeletal"
    if 740 <= code <= 759:
        return "congenital"
    if 760 <= code <= 779:
        return "perinatal"
    if 780 <= code <= 799:
        return "symptoms"
    if 800 <= code <= 999:
        return "injury"
    if 1 <= code <= 139:
        return "infectious"
    if 140 <= code <= 239:
        return "neoplasms"
    if 240 <= code <= 279:
        return "endocrine_other"
    if 280 <= code <= 289:
        return "blood"
    if 290 <= code <= 319:
        return "mental"
    if 320 <= code <= 389:
        return "nervous"
    return "other"

for c in ["diag_1", "diag_2", "diag_3"]:
    if c in df.columns:
        df[c + "_bucket"] = df[c].apply(diag_to_bucket)

# ----------------------------
# Leakage-safe history features
# ----------------------------
util_cols = ["number_outpatient", "number_emergency", "number_inpatient"]
for c in util_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype("int64")

g = df.groupby("patient_nbr", sort=False)

# IMPORTANT: use transform() so the result aligns to df's index (no MultiIndex issues)
for c in util_cols:
    if c in df.columns:
        df[f"prev_{c}_sum"] = (
            g[c]
            .transform(lambda s: s.cumsum().shift(1))
            .fillna(0)
            .astype("int64")
        )

df["prev_encounters"] = g.cumcount()

# ----------------------------
# Rare category consolidation
# ----------------------------
def consolidate_rare(series: pd.Series, min_count: int = 100) -> pd.Series:
    s = series.fillna("unknown").astype(str)
    vc = s.value_counts(dropna=False)
    rare = vc[vc < min_count].index
    return s.where(~s.isin(rare), other="other_rare")

if "medical_specialty" in df.columns:
    df["medical_specialty_clean"] = consolidate_rare(df["medical_specialty"], min_count=100)

if "payer_code" in df.columns:
    df["payer_code_clean"] = consolidate_rare(df["payer_code"], min_count=100)

# ----------------------------
# Save engineered dataset
# ----------------------------
OUT_DIR = BASE_DIR.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PATH = OUT_DIR / "engineered.csv"
df.to_csv(OUT_PATH, index=False)

print(f"Loaded: {DATA_PATH}")
print(f"Saved:  {OUT_PATH} with shape {df.shape}")
