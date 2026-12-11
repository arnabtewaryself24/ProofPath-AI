
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_training_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "ml_labeling_queue.csv"


def build_labeling_queue():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}\n"
            "Run python -m src.ml.prepare_dataset first."
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "commit_sha",
        "repository",
        "commit_message",
        "filename",
        "technical_domain",
        "attribution_status",
        "is_merge_commit",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # One review item per commit and changed file.
    df = df.drop_duplicates(
        subset=["commit_sha", "filename"]
    ).copy()

    queue = pd.DataFrame({
        "commit_sha": df["commit_sha"],
        "repository": df["repository"],
        "commit_message": df["commit_message"],
        "filename": df["filename"],
        "suggested_domain": df["technical_domain"],
        "attribution_status": df["attribution_status"],
        "is_merge_commit": df["is_merge_commit"],
    })

    # Fields for human reviewers.
    queue["verified_domain"] = ""
    queue["review_decision"] = "PENDING"
    queue["reviewer_notes"] = ""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    queue.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("=" * 65)
    print("PROOFPATH AI - HUMAN LABELING QUEUE")
    print("=" * 65)

    print("\nTotal review items:", len(queue))

    print("\nSuggested domain distribution:")
    print(
        queue["suggested_domain"]
        .value_counts()
        .to_string()
    )

    print("\nAttribution distribution:")
    print(
        queue["attribution_status"]
        .value_counts()
        .to_string()
    )

    print("\nReview decisions:")
    print(queue["review_decision"].value_counts().to_string())

    print("\nSaved to:")
    print(OUTPUT_PATH)

    print("\nNEXT ACTION:")
    print("Open ml_labeling_queue.csv in Excel.")
    print("Review each suggested technical domain.")
    print("Enter the verified domain.")
    print("Set review_decision to ACCEPTED, CHANGED, or UNCERTAIN.")

    print("\nIMPORTANT:")
    print("Review technical domains, not developer proficiency.")
    print("Merge records remain unverified for individual attribution.")

    print("\nLABELING QUEUE CREATED SUCCESSFULLY")


if __name__ == "__main__":
    build_labeling_queue()
