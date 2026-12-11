
"""
ProofPath AI - Human-Verified Dataset Builder

Purpose:
1. Read the human annotation queue.
2. Keep only genuinely VERIFIED labels.
3. Reject missing or invalid labels.
4. Prefer actual reviewed diff text as model input.
5. Prevent metadata-only records from silently becoming training data.
6. Audit independent commit coverage before ML training.

This script does NOT train a model.
"""

from pathlib import Path
from collections import Counter
import json
import re

import pandas as pd


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "human_annotation_queue.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "human_verified_training_dataset.csv"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ml"
    / "human_verified_dataset_audit.json"
)

VALID_STATUSES = {
    "VERIFIED",
    "UNCERTAIN",
    "NOT_RELEVANT",
    "UNREVIEWED",
}

MINIMUM_INDEPENDENT_COMMITS_PER_CLASS = 3


# ============================================================
# 2. HELPERS
# ============================================================

def clean_text(value):

    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value)
    ).strip()


def normalize_status(value):

    return clean_text(value).upper()


def normalize_domain(value):

    return clean_text(value)


def make_model_text(row):

    """
    Prefer actual reviewed diff text.

    If no reviewed diff exists, use commit message and filename
    only as contextual metadata. Such records are NOT eligible
    for model training.
    """

    diff_text = clean_text(
        row.get("reviewed_diff_text", "")
    )

    if diff_text:

        return {
            "model_text": diff_text,
            "feature_source": "REVIEWED_DIFF",
            "training_eligible": True,
        }

    commit_message = clean_text(
        row.get("commit_message", "")
    )

    filename = clean_text(
        row.get("filename", "")
    )

    metadata_text = " ".join(
        part
        for part in [commit_message, filename]
        if part
    )

    return {
        "model_text": metadata_text,
        "feature_source": "METADATA_ONLY",
        "training_eligible": False,
    }


def safe_int(value):

    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


# ============================================================
# 3. LOAD ANNOTATION QUEUE
# ============================================================

def load_queue():

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            "Human annotation queue not found.\n"
            f"Expected location: {INPUT_PATH}\n"
            "Run: python -m src.ml.prepare_annotation_queue"
        )

    df = pd.read_csv(
        INPUT_PATH,
        keep_default_na=False
    )

    required_columns = [
        "annotation_id",
        "commit_sha",
        "repository",
        "commit_message",
        "filename",
        "suggested_domain",
        "human_verified_domain",
        "annotation_status",
        "reviewer_notes",
        "reviewed_by",
        "reviewed_at",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "The annotation queue is missing required columns: "
            + ", ".join(missing_columns)
        )

    return df


# ============================================================
# 4. AUDIT ANNOTATION STATUSES
# ============================================================

def audit_statuses(df):

    statuses = (
        df["annotation_status"]
        .apply(normalize_status)
    )

    unknown_statuses = sorted(
        set(statuses) - VALID_STATUSES
    )

    status_counts = Counter(statuses)

    return {
        "status_counts": dict(status_counts),
        "unknown_statuses": unknown_statuses,
        "verified_records": int(
            (statuses == "VERIFIED").sum()
        ),
        "unreviewed_records": int(
            (statuses == "UNREVIEWED").sum()
        ),
        "uncertain_records": int(
            (statuses == "UNCERTAIN").sum()
        ),
        "not_relevant_records": int(
            (statuses == "NOT_RELEVANT").sum()
        ),
    }


# ============================================================
# 5. SELECT VERIFIED RECORDS
# ============================================================

def select_verified_records(df):

    working = df.copy()

    working["normalized_status"] = (
        working["annotation_status"]
        .apply(normalize_status)
    )

    verified = working[
        working["normalized_status"] == "VERIFIED"
    ].copy()

    valid_labels = (
        verified["human_verified_domain"]
        .apply(normalize_domain)
    )

    verified["target_domain"] = valid_labels

    missing_label_count = int(
        (verified["target_domain"] == "").sum()
    )

    verified = verified[
        verified["target_domain"] != ""
    ].copy()

    # A verified label must be associated with a commit SHA.
    verified["commit_sha"] = (
        verified["commit_sha"]
        .apply(clean_text)
    )

    missing_commit_count = int(
        (verified["commit_sha"] == "").sum()
    )

    verified = verified[
        verified["commit_sha"] != ""
    ].copy()

    # Remove duplicate annotation records for the same file
    # within the same commit and repository.
    before_deduplication = len(verified)

    verified = verified.drop_duplicates(
        subset=[
            "repository",
            "commit_sha",
            "filename",
        ],
        keep="last"
    )

    duplicates_removed = (
        before_deduplication - len(verified)
    )

    return (
        verified,
        {
            "verified_records_without_domain": missing_label_count,
            "verified_records_without_commit_sha": missing_commit_count,
            "duplicate_records_removed": duplicates_removed,
        }
    )


# ============================================================
# 6. BUILD MODEL INPUT DATASET
# ============================================================

def build_dataset(verified):

    records = []

    for _, row in verified.iterrows():

        feature_data = make_model_text(row)

        record = {
            "annotation_id": clean_text(
                row.get("annotation_id", "")
            ),

            "repository": clean_text(
                row.get("repository", "")
            ),

            "commit_sha": clean_text(
                row.get("commit_sha", "")
            ),

            "filename": clean_text(
                row.get("filename", "")
            ),

            "commit_message": clean_text(
                row.get("commit_message", "")
            ),

            "model_text": feature_data["model_text"],

            "feature_source": feature_data["feature_source"],

            "training_eligible": feature_data["training_eligible"],

            "target_domain": clean_text(
                row.get("target_domain", "")
            ),

            "annotation_status": normalize_status(
                row.get("annotation_status", "")
            ),

            "reviewer_notes": clean_text(
                row.get("reviewer_notes", "")
            ),

            "reviewed_by": clean_text(
                row.get("reviewed_by", "")
            ),

            "reviewed_at": clean_text(
                row.get("reviewed_at", "")
            ),
        }

        records.append(record)

    columns = [
        "annotation_id",
        "repository",
        "commit_sha",
        "filename",
        "commit_message",
        "model_text",
        "feature_source",
        "training_eligible",
        "target_domain",
        "annotation_status",
        "reviewer_notes",
        "reviewed_by",
        "reviewed_at",
    ]

    return pd.DataFrame(
        records,
        columns=columns
    )


# ============================================================
# 7. AUDIT TRAINING READINESS
# ============================================================

def audit_training_readiness(dataset):

    if dataset.empty:

        return {
            "training_ready": False,
            "reason": "No valid human-verified records exist yet.",
            "eligible_records": 0,
            "unique_commits": 0,
            "class_distribution": {},
            "class_commit_coverage": {},
            "classes_with_insufficient_commit_coverage": [],
            "metadata_only_records": 0,
        }

    eligible = dataset[
        dataset["training_eligible"] == True
    ].copy()

    class_distribution = (
        eligible["target_domain"]
        .value_counts()
        .to_dict()
    )

    class_commit_coverage = (
        eligible.groupby("target_domain")["commit_sha"]
        .nunique()
        .to_dict()
    )

    insufficient_classes = [
        domain
        for domain, count in class_commit_coverage.items()
        if count < MINIMUM_INDEPENDENT_COMMITS_PER_CLASS
    ]

    unique_commits = int(
        eligible["commit_sha"].nunique()
    )

    metadata_only = int(
        (
            dataset["feature_source"] == "METADATA_ONLY"
        ).sum()
    )

    enough_records = len(eligible) >= 15

    enough_commits = unique_commits >= 5

    enough_classes = len(class_distribution) >= 2

    enough_class_coverage = (
        len(insufficient_classes) == 0
    )

    training_ready = all([
        enough_records,
        enough_commits,
        enough_classes,
        enough_class_coverage,
    ])

    reasons = []

    if not enough_records:
        reasons.append(
            "At least 15 eligible reviewed-diff records are required."
        )

    if not enough_commits:
        reasons.append(
            "At least 5 independent commits are required."
        )

    if not enough_classes:
        reasons.append(
            "At least 2 technical-domain classes are required."
        )

    if not enough_class_coverage:
        reasons.append(
            "Each class needs at least "
            f"{MINIMUM_INDEPENDENT_COMMITS_PER_CLASS} "
            "independent commits."
        )

    if metadata_only:
        reasons.append(
            f"{metadata_only} records contain metadata only "
            "and are excluded from model training."
        )

    if training_ready:
        reasons.append(
            "Minimum dataset checks passed. Further validation "
            "and grouped evaluation are still required."
        )

    return {
        "training_ready": training_ready,
        "reason": reasons,
        "eligible_records": int(len(eligible)),
        "unique_commits": unique_commits,
        "number_of_classes": len(class_distribution),
        "class_distribution": {
            key: int(value)
            for key, value in class_distribution.items()
        },
        "class_commit_coverage": {
            key: int(value)
            for key, value in class_commit_coverage.items()
        },
        "classes_with_insufficient_commit_coverage": (
            insufficient_classes
        ),
        "metadata_only_records": metadata_only,
        "minimum_independent_commits_per_class": (
            MINIMUM_INDEPENDENT_COMMITS_PER_CLASS
        ),
    }


# ============================================================
# 8. SAVE OUTPUTS
# ============================================================

def save_outputs(dataset, report):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset.to_csv(
        OUTPUT_PATH,
        index=False
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 72)
    print("PROOFPATH AI - HUMAN-VERIFIED DATASET AUDIT")
    print("=" * 72)

    df = load_queue()

    print(f"\nInput annotation records: {len(df)}")

    status_audit = audit_statuses(df)

    print("\nANNOTATION STATUS")
    print("-" * 72)

    for status, count in status_audit["status_counts"].items():

        print(f"{status}: {count}")

    if status_audit["unknown_statuses"]:

        print(
            "\nWARNING - Unknown annotation statuses:",
            status_audit["unknown_statuses"]
        )

    verified, selection_audit = select_verified_records(df)

    print("\nVERIFIED LABEL AUDIT")
    print("-" * 72)

    print(
        "Verified records without a domain:",
        selection_audit["verified_records_without_domain"]
    )

    print(
        "Verified records without commit SHA:",
        selection_audit["verified_records_without_commit_sha"]
    )

    print(
        "Duplicate records removed:",
        selection_audit["duplicate_records_removed"]
    )

    dataset = build_dataset(verified)

    readiness = audit_training_readiness(dataset)

    eligible_count = int(
        dataset["training_eligible"].sum()
    ) if not dataset.empty else 0

    metadata_count = int(
        (
            dataset["feature_source"] == "METADATA_ONLY"
        ).sum()
    ) if not dataset.empty else 0

    report = {
        "project": "ProofPath AI",
        "report_type": "HUMAN_VERIFIED_DATASET_AUDIT",
        "input_records": int(len(df)),
        "verified_records": int(len(verified)),
        "eligible_records": eligible_count,
        "metadata_only_records": metadata_count,
        "selection_audit": selection_audit,
        "status_audit": status_audit,
        "training_readiness": readiness,
        "label_policy": (
            "Only VERIFIED records with a non-empty "
            "human_verified_domain are considered."
        ),
        "feature_policy": (
            "Actual reviewed diff text is required for model "
            "training. Metadata-only records are retained for "
            "audit but excluded from training."
        ),
        "evaluation_policy": (
            "Future evaluation must split by commit SHA so that "
            "files from the same commit cannot appear in both "
            "training and testing."
        ),
        "limitations": [
            "Human labels still require careful reviewer judgement.",
            "A verified domain label does not verify individual authorship.",
            "A small dataset cannot support reliable generalisation.",
            "Passing readiness checks does not guarantee model quality.",
        ],
    }

    save_outputs(
        dataset,
        report
    )

    print("\nDATASET SUMMARY")
    print("-" * 72)

    print("Verified records:", len(verified))
    print("Training-eligible records:", eligible_count)
    print("Metadata-only records:", metadata_count)

    print("\nTRAINING READINESS")
    print("-" * 72)

    print(
        "Ready:",
        "YES" if readiness["training_ready"] else "NO"
    )

    print(
        "Independent commits:",
        readiness["unique_commits"]
    )

    print(
        "Technical-domain classes:",
        readiness.get("number_of_classes", 0)
    )

    if readiness["class_distribution"]:

        print("\nClass distribution:")

        for domain, count in readiness["class_distribution"].items():

            print(f"  {domain}: {count}")

    print("\nReadiness notes:")

    for reason in readiness["reason"]:
        print(" -", reason)

    print("\nSAVED FILES")
    print("-" * 72)

    print("Dataset:", OUTPUT_PATH)
    print("Audit report:", REPORT_PATH)

    print("\n" + "=" * 72)
    print("HUMAN-VERIFIED DATASET AUDIT COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
