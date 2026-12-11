
from pathlib import Path
import json
import pandas as pd

# ============================================================
# PROOFPATH AI - TRAINING DATA QUALITY AUDIT
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = ROOT / "data" / "processed" / "ml_training_dataset.csv"
OUTPUT_DIR = ROOT / "reports" / "ml"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("PROOFPATH AI - ML TRAINING DATA QUALITY AUDIT")
print("=" * 75)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Training dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

print("\n1. DATASET OVERVIEW")
print("-" * 75)

print("Dataset shape:", df.shape)
print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))

print("\nColumn names:")
for column in df.columns:
    print(f"- {column}")

print("\n2. DATA TYPES")
print("-" * 75)
print(df.dtypes.to_string())

print("\n3. MISSING VALUES")
print("-" * 75)

missing = df.isnull().sum()

missing_report = pd.DataFrame({
    "column": missing.index,
    "missing_count": missing.values,
    "missing_percentage": (
        missing.values / max(len(df), 1) * 100
    ).round(2)
})

print(missing_report.to_string(index=False))

print("\n4. DUPLICATE RECORDS")
print("-" * 75)

print("Exact duplicate rows:", int(df.duplicated().sum()))

possible_commit_columns = [
    "commit_sha",
    "sha",
    "commit",
    "commit_id"
]

commit_column = next(
    (
        column for column in possible_commit_columns
        if column in df.columns
    ),
    None
)

if commit_column:
    print(
        "Unique commits:",
        int(df[commit_column].nunique())
    )
    print(
        "Repeated commit records:",
        int(df[commit_column].duplicated().sum())
    )
else:
    print("No recognized commit identifier column found.")

print("\n5. TARGET LABEL DISTRIBUTION")
print("-" * 75)

possible_label_columns = [
    "technical_domain",
    "skill",
    "label",
    "target",
    "verified_domain"
]

label_column = next(
    (
        column for column in possible_label_columns
        if column in df.columns
    ),
    None
)

if label_column:
    distribution = df[label_column].value_counts(
        dropna=False
    )

    print("Target column:", label_column)
    print(distribution.to_string())

    percentages = (
        df[label_column].value_counts(normalize=True) * 100
    ).round(2)

    print("\nClass percentages:")
    print(percentages.to_string())

    if len(distribution):
        print(
            "\nLargest-to-smallest class ratio:",
            round(
                distribution.iloc[0] /
                max(distribution.iloc[-1], 1),
                2
            )
        )
else:
    distribution = pd.Series(dtype=int)
    print("No recognized target label column found.")

print("\n6. ATTRIBUTION STATUS")
print("-" * 75)

if "attribution_status" in df.columns:
    print(
        df["attribution_status"]
        .value_counts(dropna=False)
        .to_string()
    )

if "is_merge_commit" in df.columns:
    print("\nMerge commit distribution:")
    print(
        df["is_merge_commit"]
        .value_counts(dropna=False)
        .to_string()
    )

print("\n7. LABEL QUALITY")
print("-" * 75)

if "label_type" in df.columns:
    print(df["label_type"].value_counts(dropna=False).to_string())
else:
    print("No label_type column found.")

if "verified_domain" in df.columns:
    verified = df["verified_domain"].notna()
    print("\nRows with a verified domain:", int(verified.sum()))
    print("Rows without a verified domain:", int((~verified).sum()))

print("\n8. SAMPLE RECORDS")
print("-" * 75)

print(df.head(10).to_string(index=False))

print("\n9. AUTOMATED DATA QUALITY WARNINGS")
print("-" * 75)

warnings = []

if len(df) < 500:
    warnings.append(
        "Small dataset: fewer than 500 records."
    )

if commit_column and df[commit_column].nunique() < 100:
    warnings.append(
        "Low commit diversity: fewer than 100 unique commits."
    )

if label_column:
    if df[label_column].nunique() < 2:
        warnings.append(
            "Only one target class is available."
        )

    if len(df[label_column].value_counts()):
        counts = df[label_column].value_counts()

        if counts.iloc[0] / max(len(df), 1) > 0.70:
            warnings.append(
                "Severe class imbalance: one class represents "
                "more than 70% of the records."
            )

if "label_type" in df.columns:
    if df["label_type"].nunique() == 1:
        warnings.append(
            "Only one label-quality category is present."
        )

if "verified_domain" in df.columns:
    if df["verified_domain"].notna().sum() == 0:
        warnings.append(
            "No human-verified domain labels are available."
        )

if warnings:
    for number, warning in enumerate(warnings, start=1):
        print(f"{number}. {warning}")
else:
    print("No automatic warnings detected.")

print("\n10. SAVE AUDIT REPORT")
print("-" * 75)

report = {
    "dataset": str(DATASET_PATH),
    "total_records": int(len(df)),
    "total_columns": int(len(df.columns)),
    "columns": list(df.columns),
    "duplicate_rows": int(df.duplicated().sum()),
    "commit_column": commit_column,
    "unique_commits": (
        int(df[commit_column].nunique())
        if commit_column else None
    ),
    "label_column": label_column,
    "class_distribution": (
        {
            str(key): int(value)
            for key, value in df[label_column]
            .value_counts(dropna=False).items()
        }
        if label_column else {}
    ),
    "warnings": warnings
}

report_path = OUTPUT_DIR / "data_quality_audit.json"

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4, ensure_ascii=False)

print("Audit saved to:", report_path)

print("\n" + "=" * 75)
print("DATA QUALITY AUDIT COMPLETED")
print("=" * 75)
