
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. FEATURE CONFIGURATION
# --------------------------------------------------

FEATURES = [
    "Age",
    "Gender",
    "ESR",
    "CRP",
    "RF",
    "Anti-CCP"
]

TARGET = "RA_Target"


# --------------------------------------------------
# 3. LOAD TRAINING AND TESTING DATA
# --------------------------------------------------

train_path = PROCESSED_DIR / "train.csv"
test_path = PROCESSED_DIR / "test.csv"

if not train_path.exists() or not test_path.exists():
    raise FileNotFoundError(
        "Training or testing CSV not found. "
        "Run 03_create_train_test_split.py first."
    )

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("=" * 55)
print("DATA PREPROCESSING")
print("=" * 55)


# --------------------------------------------------
# 4. VALIDATE INPUT DATA
# --------------------------------------------------

for name, df in [
    ("Training", train_df),
    ("Testing", test_df)
]:
    missing_columns = [
        col for col in FEATURES + [TARGET]
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name} data is missing columns: {missing_columns}"
        )

    if df[TARGET].isna().any():
        raise ValueError(
            f"{name} target contains missing values."
        )


# --------------------------------------------------
# 5. ENCODE GENDER
# --------------------------------------------------

def encode_gender(df):

    df = df.copy()

    gender_values = (
        df["Gender"]
        .astype("string")
        .str.strip()
        .str.casefold()
    )

    gender_mapping = {
        "female": 0,
        "male": 1
    }

    encoded = gender_values.map(gender_mapping)

    if encoded.isna().any():
        raise ValueError(
            "Unexpected or missing Gender values found."
        )

    df["Gender"] = encoded.astype("int8")

    return df


train_df = encode_gender(train_df)
test_df = encode_gender(test_df)


# --------------------------------------------------
# 6. SEPARATE INPUTS AND TARGETS
# --------------------------------------------------

X_train = train_df[FEATURES]
X_test = test_df[FEATURES]

y_train = train_df[TARGET]
y_test = test_df[TARGET]


# --------------------------------------------------
# 7. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

preprocessor = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    )
])


# --------------------------------------------------
# 8. FIT ONLY ON TRAINING DATA
# --------------------------------------------------

X_train_processed = preprocessor.fit_transform(X_train)

# Transform test data using training statistics
X_test_processed = preprocessor.transform(X_test)


# --------------------------------------------------
# 9. CHECK PROCESSED DATA
# --------------------------------------------------

if not np.isfinite(X_train_processed).all():
    raise ValueError("Invalid values found in training data.")

if not np.isfinite(X_test_processed).all():
    raise ValueError("Invalid values found in testing data.")


# --------------------------------------------------
# 10. SAVE PROCESSED DATA
# --------------------------------------------------

train_processed = pd.DataFrame(
    X_train_processed,
    columns=FEATURES
)

train_processed[TARGET] = y_train.to_numpy()

test_processed = pd.DataFrame(
    X_test_processed,
    columns=FEATURES
)

test_processed[TARGET] = y_test.to_numpy()

train_processed.to_csv(
    PROCESSED_DIR / "train_preprocessed.csv",
    index=False
)

test_processed.to_csv(
    PROCESSED_DIR / "test_preprocessed.csv",
    index=False
)


# --------------------------------------------------
# 11. SAVE PREPROCESSOR
# --------------------------------------------------

joblib.dump(
    preprocessor,
    MODELS_DIR / "preprocessor.joblib"
)


# --------------------------------------------------
# 12. DISPLAY RESULTS
# --------------------------------------------------

print("\nTraining records:", len(X_train_processed))
print("Testing records:", len(X_test_processed))

print("\nInput features:", FEATURES)

print("\nTraining data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)

print("\nRemaining missing values:")
print(
    train_processed[FEATURES].isna().sum().to_string()
)

print("\nTraining feature means:")
print(
    train_processed[FEATURES].mean().round(3).to_string()
)

print("\nTraining feature standard deviations:")
print(
    train_processed[FEATURES].std(ddof=0).round(3).to_string()
)

print("\nSaved artifacts:")
print("data/processed/train_preprocessed.csv")
print("data/processed/test_preprocessed.csv")
print("models/preprocessor.joblib")

print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 55)
