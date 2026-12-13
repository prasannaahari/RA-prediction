
from pathlib import Path
import pandas as pd

# Locate the project and dataset directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Find the downloaded Excel file
excel_files = list(RAW_DIR.glob("*.xlsx"))

if not excel_files:
    raise FileNotFoundError(
        "No .xlsx file found inside data/raw. "
        "Please download the dataset first."
    )

if len(excel_files) > 1:
    raise RuntimeError(
        f"Found multiple Excel files: {excel_files}. "
        "Keep only the intended dataset in data/raw."
    )

file_path = excel_files[0]

print("=" * 55)
print("RA DATASET INSPECTION")
print("=" * 55)

print(f"\nDataset: {file_path.name}")

# Read the Excel dataset
df = pd.read_excel(file_path, engine="openpyxl")

# 1. Dataset dimensions
print("\n1. DATASET DIMENSIONS")
print("-" * 35)
print(f"Total records: {df.shape[0]}")
print(f"Total columns: {df.shape[1]}")

# 2. Column names
print("\n2. COLUMN NAMES")
print("-" * 35)
for column in df.columns:
    print(column)

# 3. Data types and missing values
print("\n3. DATA TYPES AND MISSING VALUES")
print("-" * 35)

report = pd.DataFrame({
    "Data Type": df.dtypes.astype(str),
    "Missing Values": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

print(report.to_string())

# 4. Duplicate records
print("\n4. DUPLICATE RECORDS")
print("-" * 35)
print(f"Total duplicates: {df.duplicated().sum()}")

# 5. Identify and inspect target column
print("\n5. TARGET DISTRIBUTION")
print("-" * 35)

target_column = next(
    (
        col for col in df.columns
        if col.strip().lower() in {
            "disease", "diagnosis", "target", "class"
        }
    ),
    None
)

if target_column:
    print(f"Target column: {target_column}")
    print(df[target_column].value_counts(dropna=False))
else:
    print("Target column not identified.")

# 6. Numerical feature statistics
print("\n6. NUMERICAL FEATURE SUMMARY")
print("-" * 35)

numeric_summary = df.describe().T

if not numeric_summary.empty:
    print(
        numeric_summary[
            ["min", "max", "mean", "std"]
        ].round(2).to_string()
    )

# 7. Categorical feature values
print("\n7. CATEGORICAL FEATURE VALUES")
print("-" * 35)

for column in df.select_dtypes(
    include=["object", "category", "str"]
).columns:

    if df[column].nunique(dropna=True) <= 20:
        print(f"\n{column}:")
        print(df[column].value_counts(dropna=False).to_string())

print("\n" + "=" * 55)
print("DATASET INSPECTION COMPLETED")
print("=" * 55)
