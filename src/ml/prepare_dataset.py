
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "developer_commit_evidence_torvalds.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "ml_training_dataset.csv"


def classify_technical_domain(filename: str) -> str:
    """
    Assign a weak technical-domain label using the changed file path.

    These labels are heuristic labels, not verified ground truth.
    """

    path = str(filename).replace("\\", "/").lower()

    if path.startswith("drivers/") or "/drivers/" in path:
        return "Device Drivers"

    if path.startswith("kernel/") or "/kernel/" in path:
        return "Kernel Development"

    if path.startswith("arch/") or "/arch/" in path:
        return "Systems Programming"

    if path.startswith("rust/") or "/rust/" in path:
        return "Rust"

    if path.endswith((".py",)):
        return "Python"

    if path.endswith((".c", ".h")):
        return "C"

    if path.endswith((".rs",)):
        return "Rust"

    if path.endswith((".cpp", ".cc", ".cxx", ".hpp")):
        return "C++"

    if path.endswith((".sh", ".bash")):
        return "Shell"

    if path.endswith((".yml", ".yaml")):
        return "Configuration"

    if path.endswith(("makefile", "gnumakefile")) or path.endswith(".mk"):
        return "Build Systems"

    if path.endswith((".md", ".rst", ".txt")):
        return "Documentation"

    return "Other"


def prepare_dataset():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    required_columns = [
        "commit_sha",
        "commit_message",
        "filename",
        "attribution_status",
        "is_merge_commit",
        "additions",
        "deletions",
        "changes",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Preserve all records and their attribution status.
    df["is_merge_commit"] = (
        df["is_merge_commit"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

    df["technical_domain"] = (
        df["filename"]
        .fillna("")
        .apply(classify_technical_domain)
    )

    df["commit_message"] = (
        df["commit_message"]
        .fillna("")
        .astype(str)
    )

    df["filename"] = (
        df["filename"]
        .fillna("")
        .astype(str)
    )

    # Model input combines commit description and changed path.
    df["model_text"] = (
        df["commit_message"].str.slice(0, 3000)
        + " "
        + df["filename"]
    ).str.strip()

    # Keep merge records identifiable.
    df["eligible_for_developer_analysis"] = (
        (df["attribution_status"] == "DIRECT_AUTHOR_ASSOCIATION")
        & (df["is_merge_commit"] == False)
    )

    # Explicitly mark these labels as heuristic.
    df["label_type"] = "WEAK_HEURISTIC_LABEL"

    output_columns = [
        "commit_sha",
        "repository",
        "commit_date",
        "commit_message",
        "filename",
        "extension",
        "attribution_status",
        "is_merge_commit",
        "additions",
        "deletions",
        "changes",
        "technical_domain",
        "model_text",
        "eligible_for_developer_analysis",
        "label_type",
    ]

    available_columns = [
        column for column in output_columns
        if column in df.columns
    ]

    prepared_df = df[available_columns].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prepared_df.to_csv(OUTPUT_PATH, index=False)

    print("=" * 65)
    print("PROOFPATH AI - ML DATA PREPARATION")
    print("=" * 65)

    print("\nOriginal records:", len(df))
    print("Prepared records:", len(prepared_df))

    print("\nTechnical domain distribution:")
    print(
        prepared_df["technical_domain"]
        .value_counts()
        .to_string()
    )

    print("\nAttribution distribution:")
    print(
        prepared_df["attribution_status"]
        .value_counts()
        .to_string()
    )

    print("\nEligible direct developer records:")
    print(
        prepared_df["eligible_for_developer_analysis"]
        .sum()
    )

    print("\nLabel type:")
    print(prepared_df["label_type"].unique())

    print("\nSaved dataset:")
    print(OUTPUT_PATH)

    print("\nIMPORTANT:")
    print("Labels are heuristic and require human verification.")
    print("Merge-review records are not treated as direct contributions.")

    print("\nDATA PREPARATION COMPLETED")


if __name__ == "__main__":
    prepare_dataset()
