
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

files = list(RAW_DIR.glob("*.xlsx"))

if len(files) != 1:
    raise FileNotFoundError(
        f"Expected one Excel dataset, found {len(files)}"
    )

df = pd.read_excel(files[0], engine="openpyxl")

df.columns = df.columns.astype(str).str.strip()

# --------------------------------------------------
# 3. SELECT FEATURES
# --------------------------------------------------

FEATURES = [
    "Age",
    "Gender",
    "ESR",
    "CRP",
    "RF",
    "Anti-CCP"
]

TARGET = "Disease"

missing_columns = [
    column for column in FEATURES + [TARGET]
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[TARGET].isna().any():
    raise ValueError("Target column contains missing values.")

# --------------------------------------------------
# 4. CREATE BINARY TARGET
# --------------------------------------------------

y = (
    df[TARGET]
    .astype("string")
    .str.strip()
    .str.casefold()
    .eq("rheumatoid arthritis")
    .astype("int8")
)

X = df[FEATURES].copy()

# --------------------------------------------------
# 5. STRATIFIED TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# 6. COMBINE FEATURES AND TARGET
# --------------------------------------------------

train_df = X_train.copy()
train_df["RA_Target"] = y_train

test_df = X_test.copy()
test_df["RA_Target"] = y_test

# --------------------------------------------------
# 7. SAVE DATASETS
# --------------------------------------------------

train_path = PROCESSED_DIR / "train.csv"
test_path = PROCESSED_DIR / "test.csv"

train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)

# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("=" * 55)
print("TRAIN-TEST SPLIT COMPLETED")
print("=" * 55)

print(f"\nOriginal records: {len(df)}")

print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

print("\nTraining class distribution:")
print(train_df["RA_Target"].value_counts())

print("\nTesting class distribution:")
print(test_df["RA_Target"].value_counts())

print("\nTraining class percentages:")
print(
    (train_df["RA_Target"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nTesting class percentages:")
print(
    (test_df["RA_Target"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nMissing values preserved:")
print(train_df[FEATURES].isna().sum())

print("\nSaved files:")
print(train_path)
print(test_path)

print("\nNo imputation or scaling performed yet.")

print("=" * 55)
