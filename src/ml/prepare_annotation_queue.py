
from pathlib import Path
import json
import pandas as pd

# ============================================================
# PROOFPATH AI - HUMAN LABEL ANNOTATION QUEUE
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data" / "processed" / "ml_feature_dataset.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "ml"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

QUEUE_PATH = OUTPUT_DIR / "human_annotation_queue.csv"
SUMMARY_PATH = REPORT_DIR / "annotation_queue_summary.json"


def main():

    print("=" * 75)
    print("PROOFPATH AI - HUMAN LABEL ANNOTATION QUEUE")
    print("=" * 75)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "commit_sha",
        "repository",
        "commit_message",
        "filename",
        "extension",
        "technical_domain"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # --------------------------------------------------------
    # 1. BUILD REVIEW QUEUE
    # --------------------------------------------------------

    queue_columns = [
        "commit_sha",
        "repository",
        "commit_message",
        "filename",
        "extension",
        "technical_domain"
    ]

    queue = df[queue_columns].copy()

    # Preserve original label as a suggestion only.
    queue = queue.rename(
        columns={
            "technical_domain": "suggested_domain"
        }
    )

    # --------------------------------------------------------
    # 2. PRESERVE ATTRIBUTION CONTEXT
    # --------------------------------------------------------

    if "attribution_status" in df.columns:
        queue["attribution_status"] = (
            df["attribution_status"].values
        )
    else:
        queue["attribution_status"] = (
            "ATTRIBUTION_NOT_ESTABLISHED"
        )

    # --------------------------------------------------------
    # 3. ADD HUMAN REVIEW FIELDS
    # --------------------------------------------------------

    queue["human_verified_domain"] = ""

    queue["annotation_status"] = "UNREVIEWED"

    queue["reviewer_notes"] = ""

    queue["reviewed_by"] = ""

    queue["reviewed_at"] = ""

    # --------------------------------------------------------
    # 4. REMOVE EXACT DUPLICATES
    # --------------------------------------------------------

    before = len(queue)

    queue = queue.drop_duplicates(
        subset=[
            "commit_sha",
            "filename"
        ]
    ).reset_index(drop=True)

    removed = before - len(queue)

    # --------------------------------------------------------
    # 5. ASSIGN REVIEW IDENTIFIERS
    # --------------------------------------------------------

    queue.insert(
        0,
        "annotation_id",
        [
            f"PP-{index:05d}"
            for index in range(1, len(queue) + 1)
        ]
    )

    # --------------------------------------------------------
    # 6. SAVE QUEUE
    # --------------------------------------------------------

    queue.to_csv(
        QUEUE_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 7. GENERATE SUMMARY
    # --------------------------------------------------------

    summary = {

        "project": "ProofPath AI",

        "purpose": (
            "Create a human-verification workflow for "
            "technical-domain classification."
        ),

        "input_records": int(len(df)),

        "annotation_records": int(len(queue)),

        "exact_duplicates_removed": int(removed),

        "unique_commits": int(
            queue["commit_sha"].nunique()
        ),

        "domains_to_review": sorted(
            queue["suggested_domain"].dropna().unique().tolist()
        ),

        "annotation_status": "UNREVIEWED",

        "verified_labels_created": 0,

        "important_note": (
            "Suggested domains are heuristic labels. "
            "They must not be treated as human-verified ground truth."
        )

    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # 8. DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nANNOTATION QUEUE SUMMARY")
    print("-" * 75)

    print("Input records:", len(df))
    print("Annotation records:", len(queue))
    print("Exact duplicates removed:", removed)

    print(
        "Unique commits:",
        queue["commit_sha"].nunique()
    )

    print("\nSuggested domain distribution:")

    print(
        queue["suggested_domain"]
        .value_counts()
        .to_string()
    )

    print("\nAnnotation columns:")

    for column in [
        "human_verified_domain",
        "annotation_status",
        "reviewer_notes",
        "reviewed_by",
        "reviewed_at"
    ]:
        print("-", column)

    print("\nSAVED FILES")
    print("-" * 75)

    print("Annotation queue:", QUEUE_PATH)
    print("Summary:", SUMMARY_PATH)

    print("\nIMPORTANT")
    print(
        "No human-verified labels have been created yet."
    )

    print(
        "Existing suggested domains remain unverified."
    )

    print("\n" + "=" * 75)
    print("ANNOTATION QUEUE PREPARATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
