
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Locate dataset
files = list(RAW_DIR.glob("*.xlsx"))

if len(files) != 1:
    raise FileNotFoundError(
        f"Expected exactly one Excel file. Found: {len(files)}"
    )

df = pd.read_excel(files[0], engine="openpyxl")

# Selected six features
features = [
    "Age",
    "Gender",
    "ESR",
    "CRP",
    "RF",
    "Anti-CCP"
]

# Create binary target
df["RA_Target"] = (
    df["Disease"]
    .astype("string")
    .str.strip()
    .str.casefold()
    .eq("rheumatoid arthritis")
).astype(int)

df["RA_Group"] = df["RA_Target"].map({
    1: "RA",
    0: "Non-RA"
})

print("\n" + "=" * 55)
print("RA CLASS DISTRIBUTION")
print("=" * 55)

print(df["RA_Group"].value_counts())
print(
    "\nPercentage distribution:"
)
print(
    (df["RA_Group"].value_counts(normalize=True) * 100).round(2)
)

# Missing values in selected features
print("\n" + "=" * 55)
print("MISSING VALUES IN SELECTED FEATURES")
print("=" * 55)

missing = pd.DataFrame({
    "Missing Count": df[features].isna().sum(),
    "Missing Percentage": (
        df[features].isna().mean() * 100
    ).round(2)
})

print(missing.to_string())

# Check how many complete records exist
print("\n" + "=" * 55)
print("COMPLETE CASE ANALYSIS")
print("=" * 55)

complete_mask = df[features].notna().all(axis=1)

print(f"Total records: {len(df)}")
print(f"Complete records: {complete_mask.sum()}")
print(f"Records with missing values: {(~complete_mask).sum()}")

print("\nComplete records by class:")

complete_by_class = (
    df.assign(Complete=complete_mask)
    .groupby("RA_Group")["Complete"]
    .agg(["sum", "count"])
)

print(complete_by_class.to_string())

# Missing values by target class
print("\n" + "=" * 55)
print("MISSINGNESS BY RA GROUP (%)")
print("=" * 55)

missing_by_group = (
    df.groupby("RA_Group")[features]
    .agg(lambda column: column.isna().mean() * 100)
    .round(2)
)

print(missing_by_group.to_string())

# Gender distribution by target
print("\n" + "=" * 55)
print("GENDER DISTRIBUTION")
print("=" * 55)

print(pd.crosstab(df["Gender"], df["RA_Group"], margins=True))

# Numerical summaries by target
print("\n" + "=" * 55)
print("NUMERICAL FEATURES BY RA GROUP")
print("=" * 55)

numerical_features = [
    "Age", "ESR", "CRP", "RF", "Anti-CCP"
]

summary = (
    df.groupby("RA_Group")[numerical_features]
    .agg(["count", "mean", "median"])
    .round(2)
)

print(summary.to_string())

print("\n" + "=" * 55)
print("DATA QUALITY ANALYSIS COMPLETED")
print("=" * 55)
