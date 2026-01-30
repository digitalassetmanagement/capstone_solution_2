from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

# ----------------------------
# Paths (works from anywhere)
# ----------------------------
HERE = Path(__file__).resolve().parent          # .../readmitguard/readmitguard/data
ROOT = HERE.parent                              # .../readmitguard/readmitguard

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

ENGINEERED_PATH = OUT_DIR / "engineered.csv"
TEST_SPLIT_PATH = OUT_DIR / "test_split.csv"
TEST_PROBS_PATH = OUT_DIR / "test_probs.npy"
MODEL_PATH = MODELS_DIR / "readmitguard.keras"

if not ENGINEERED_PATH.exists():
    raise FileNotFoundError(f"Missing {ENGINEERED_PATH}. Run your engineering script first.")

# ----------------------------
# Reproducibility
# ----------------------------
tf.keras.utils.set_random_seed(42)

# ----------------------------
# Load data
# ----------------------------
df = pd.read_csv(ENGINEERED_PATH)

target = "y"
group = "patient_nbr"

required_cols = ["encounter_id", "patient_nbr", "y"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise KeyError(f"engineered.csv missing required columns: {missing}")

# Ensure target is int
df[target] = pd.to_numeric(df[target], errors="raise").astype("int64")

# ----------------------------
# Feature selection
# ----------------------------
cat_cols = [
    "age", "race", "gender",
    "admission_type_id", "admission_source_id", "discharge_disposition_id",
    "payer_code_clean", "medical_specialty_clean",
    "diag_1_bucket", "diag_2_bucket", "diag_3_bucket",
    "max_glu_serum", "A1Cresult", "insulin", "change", "diabetesMed",
]
cat_cols = [c for c in cat_cols if c in df.columns]

num_cols = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    "prev_number_outpatient_sum", "prev_number_emergency_sum", "prev_number_inpatient_sum",
    "prev_encounters",
]
num_cols = [c for c in num_cols if c in df.columns]

if not cat_cols and not num_cols:
    raise ValueError("No usable features found in engineered.csv (cat_cols and num_cols are empty).")

# ----------------------------
# Leakage-safe split by patient
# ----------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(gss.split(df, df[target], groups=df[group]))

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

gss2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
tr_idx, val_idx = next(gss2.split(train_df, train_df[target], groups=train_df[group]))

tr_df = train_df.iloc[tr_idx].copy()
val_df = train_df.iloc[val_idx].copy()

# Save exact held-out test set for downstream scoring
test_df.to_csv(TEST_SPLIT_PATH, index=False)
print(f"Saved test split: {TEST_SPLIT_PATH} with shape {test_df.shape}")

# ----------------------------
# Categorical vocabs + encoding
# ----------------------------
def build_vocab(train_series: pd.Series) -> dict:
    s = train_series.fillna("unknown").astype(str)
    # 0 reserved for unknown/unseen
    return {v: i + 1 for i, v in enumerate(s.unique())}

def encode_cat(df_in: pd.DataFrame, col: str, vocab: dict) -> np.ndarray:
    s = df_in[col].fillna("unknown").astype(str)
    arr = s.map(lambda x: vocab.get(x, 0)).astype("int64").to_numpy()
    return arr.reshape(-1, 1)  # IMPORTANT: (batch, 1)

vocabs = {c: build_vocab(tr_df[c]) for c in cat_cols}

# ----------------------------
# Numeric scaling
# ----------------------------
if num_cols:
    scaler = StandardScaler()
    tr_num = scaler.fit_transform(tr_df[num_cols].fillna(0)).astype("float32")
    val_num = scaler.transform(val_df[num_cols].fillna(0)).astype("float32")
    te_num = scaler.transform(test_df[num_cols].fillna(0)).astype("float32")
else:
    tr_num = np.zeros((len(tr_df), 0), dtype="float32")
    val_num = np.zeros((len(val_df), 0), dtype="float32")
    te_num = np.zeros((len(test_df), 0), dtype="float32")

def make_inputs(df_in: pd.DataFrame, num_array: np.ndarray) -> dict:
    inputs = {"num": num_array}
    for c in cat_cols:
        inputs[c] = encode_cat(df_in, c, vocabs[c])
    return inputs

X_tr = make_inputs(tr_df, tr_num)
X_val = make_inputs(val_df, val_num)
X_te = make_inputs(test_df, te_num)

y_tr = tr_df[target].to_numpy().astype("int64")
y_val = val_df[target].to_numpy().astype("int64")
y_te = test_df[target].to_numpy().astype("int64")

# ----------------------------
# Class weights
# ----------------------------
classes, counts = np.unique(y_tr, return_counts=True)
total = counts.sum()
class_weight = {int(c): float(total / (len(classes) * n)) for c, n in zip(classes, counts)}

# ----------------------------
# Build embedding model
# ----------------------------
inputs = []
embeddings = []

for c in cat_cols:
    inp = tf.keras.Input(shape=(1,), name=c, dtype=tf.int64)

    # ids are in [0..K], so input_dim = K+1
    input_dim = len(vocabs[c]) + 1

    dim = int(min(50, max(4, round(input_dim ** 0.25))))  # heuristic
    emb = tf.keras.layers.Embedding(input_dim=input_dim, output_dim=dim, name=f"emb_{c}")(inp)
    emb = tf.keras.layers.Reshape((dim,))(emb)

    inputs.append(inp)
    embeddings.append(emb)

num_inp = tf.keras.Input(shape=(len(num_cols),), name="num", dtype=tf.float32)
inputs.append(num_inp)

x = tf.keras.layers.Concatenate()(embeddings + [num_inp])
x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-5))(x)
x = tf.keras.layers.Dropout(0.35)(x)
x = tf.keras.layers.Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-5))(x)
x = tf.keras.layers.Dropout(0.25)(x)
out = tf.keras.layers.Dense(3, activation="softmax", name="probs")(x)

model = tf.keras.Model(inputs=inputs, outputs=out)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_loss", save_best_only=True),
]

# ----------------------------
# Train
# ----------------------------
history = model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=1024,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1,
)

# ----------------------------
# Predict + save test probabilities
# ----------------------------
probs = model.predict(X_te, batch_size=2048, verbose=0)
np.save(TEST_PROBS_PATH, probs)
print(f"Saved test probabilities: {TEST_PROBS_PATH} with shape {probs.shape}")

# ----------------------------
# Evaluate
# ----------------------------
pred = probs.argmax(axis=1)

print("\nConfusion matrix:")
print(confusion_matrix(y_te, pred))

print("\nClassification report:")
print(classification_report(y_te, pred, digits=4))

print("\nMacro F1:", f1_score(y_te, pred, average="macro"))
print("Weighted F1:", f1_score(y_te, pred, average="weighted"))

print(f"\nLoaded engineered: {ENGINEERED_PATH}")
print(f"Saved model:       {MODEL_PATH}")
