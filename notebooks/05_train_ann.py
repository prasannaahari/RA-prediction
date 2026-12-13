
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. CONFIGURATION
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

RANDOM_STATE = 42
CLASSIFICATION_THRESHOLD = 0.50


# --------------------------------------------------
# 3. LOAD TRAINING AND TESTING DATA
# --------------------------------------------------

train_path = PROCESSED_DIR / "train.csv"
test_path = PROCESSED_DIR / "test.csv"

if not train_path.exists() or not test_path.exists():
    raise FileNotFoundError(
        "train.csv or test.csv not found. "
        "Run 03_create_train_test_split.py first."
    )

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("=" * 60)
print("RA PREDICTION - ANN MODEL TRAINING")
print("=" * 60)


# --------------------------------------------------
# 4. VALIDATE DATA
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
            f"{name} dataset missing columns: {missing_columns}"
        )

    if df[TARGET].isna().any():
        raise ValueError(
            f"{name} dataset contains missing target values."
        )

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError(
            f"{name} target must contain only 0 and 1."
        )


# --------------------------------------------------
# 5. PREPARE FEATURES
# --------------------------------------------------

def encode_gender(data):

    data = data.copy()

    gender_mapping = {
        "female": 0,
        "male": 1
    }

    gender = (
        data["Gender"]
        .astype("string")
        .str.strip()
        .str.casefold()
    )

    encoded = gender.map(gender_mapping)

    if encoded.isna().any():
        raise ValueError(
            "Unexpected or missing Gender values."
        )

    data["Gender"] = encoded.astype("int64")

    return data


X_train = encode_gender(train_df[FEATURES])
X_test = encode_gender(test_df[FEATURES])

y_train = train_df[TARGET].astype(int)
y_test = test_df[TARGET].astype(int)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 6. BUILD ANN PIPELINE
# --------------------------------------------------

ann_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "scaler",
        StandardScaler()
    ),

    (
        "ann",
        MLPClassifier(
            hidden_layer_sizes=(9, 4),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=1500,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=RANDOM_STATE
        )
    )
])


# --------------------------------------------------
# 7. FIVE-FOLD CROSS-VALIDATION
# --------------------------------------------------

print("\n" + "=" * 60)
print("FIVE-FOLD STRATIFIED CROSS-VALIDATION")
print("=" * 60)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc"
]

cv_results = cross_validate(
    ann_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
    n_jobs=1
)

cross_validation_results = {}

for metric in scoring:

    scores = cv_results[f"test_{metric}"]

    mean_score = scores.mean()
    std_score = scores.std()

    cross_validation_results[metric] = {
        "mean": float(mean_score),
        "std": float(std_score)
    }

    print(
        f"{metric.upper():20} "
        f"{mean_score:.4f} +/- {std_score:.4f}"
    )


# --------------------------------------------------
# 8. TRAIN FINAL ANN ON ALL TRAINING DATA
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL ANN TRAINING")
print("=" * 60)

ann_pipeline.fit(X_train, y_train)

print("ANN training completed.")

print(
    "Training iterations:",
    ann_pipeline.named_steps["ann"].n_iter_
)


# --------------------------------------------------
# 9. TEST ON UNSEEN DATA
# --------------------------------------------------

print("\n" + "=" * 60)
print("TEST SET EVALUATION")
print("=" * 60)

predicted_probabilities = ann_pipeline.predict_proba(
    X_test
)[:, 1]

predictions = (
    predicted_probabilities >= CLASSIFICATION_THRESHOLD
).astype(int)


# --------------------------------------------------
# 10. CALCULATE PERFORMANCE METRICS
# --------------------------------------------------

test_metrics = {
    "accuracy": accuracy_score(y_test, predictions),
    "balanced_accuracy": balanced_accuracy_score(
        y_test, predictions
    ),
    "precision": precision_score(
        y_test, predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, predictions, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, predictions, zero_division=0
    ),
    "roc_auc": roc_auc_score(
        y_test, predicted_probabilities
    )
}

for metric, value in test_metrics.items():
    print(f"{metric.upper():22}: {value:.4f}")


# --------------------------------------------------
# 11. CONFUSION MATRIX AND REPORT
# --------------------------------------------------

print("\nCONFUSION MATRIX")
print("Rows: Actual | Columns: Predicted")
print(
    confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Non-RA", "RA"],
        zero_division=0
    )
)


# --------------------------------------------------
# 12. SAVE COMPLETE MODEL PIPELINE
# --------------------------------------------------

model_path = MODELS_DIR / "ra_ann_pipeline.joblib"

joblib.dump(
    ann_pipeline,
    model_path
)

print("\nSaved model:", model_path)


# --------------------------------------------------
# 13. SAVE MODEL METADATA
# --------------------------------------------------

metadata = {
    "project": "Rheumatoid Arthritis Prediction",
    "model": "MLPClassifier",
    "architecture": [6, 9, 4, 1],
    "features": FEATURES,
    "gender_mapping": {
        "Female": 0,
        "Male": 1
    },
    "classification_threshold": CLASSIFICATION_THRESHOLD,
    "random_state": RANDOM_STATE,
    "cross_validation": cross_validation_results,
    "test_metrics": {
        key: float(value)
        for key, value in test_metrics.items()
    }
}

metadata_path = MODELS_DIR / "model_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("Saved metadata:", metadata_path)

print("\n" + "=" * 60)
print("ANN MODEL DEVELOPMENT COMPLETED")
print("=" * 60)
