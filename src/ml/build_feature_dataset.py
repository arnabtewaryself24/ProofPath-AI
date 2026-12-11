
from pathlib import Path
import json
import re

import pandas as pd

# ============================================================
# PROOFPATH AI - FEATURE ENGINEERING PIPELINE
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data" / "processed" / "ml_training_dataset.csv"

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "ml"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "ml_feature_dataset.csv"
SUMMARY_PATH = REPORT_DIR / "feature_dataset_summary.json"


# ============================================================
# TEXT PREPROCESSING
# ============================================================

def clean_text(value):

    if pd.isna(value):
        return ""

    value = str(value).lower()

    value = value.replace("\\", " / ")

    value = re.sub(r"https?://\S+", " ", value)

    value = re.sub(r"[^a-z0-9_./+-]", " ", value)

    value = re.sub(r"\s+", " ", value)

    return value.strip()


def extract_directory(filename):

    filename = str(filename).replace("\\", "/")

    if "/" not in filename:
        return "root"

    return filename.rsplit("/", 1)[0].lower()


def extract_filename(filename):

    filename = str(filename).replace("\\", "/")

    return filename.rsplit("/", 1)[-1].lower()


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("=" * 75)
    print("PROOFPATH AI - FEATURE ENGINEERING")
    print("=" * 75)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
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

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("\nOriginal dataset:", df.shape)

    # --------------------------------------------------------
    # 1. CLEAN INPUT FIELDS
    # --------------------------------------------------------

    for column in [
        "commit_message",
        "filename",
        "extension",
        "repository",
        "technical_domain"
    ]:

        df[column] = df[column].fillna("").astype(str).str.strip()

    # --------------------------------------------------------
    # 2. EXTRACT FILE FEATURES
    # --------------------------------------------------------

    df["clean_commit_message"] = (
        df["commit_message"].apply(clean_text)
    )

    df["clean_filename"] = (
        df["filename"].apply(clean_text)
    )

    df["clean_extension"] = (
        df["extension"].apply(clean_text)
    )

    df["directory_path"] = (
        df["filename"].apply(extract_directory)
    )

    df["base_filename"] = (
        df["filename"].apply(extract_filename)
    )

    df["directory_path"] = (
        df["directory_path"].apply(clean_text)
    )

    df["base_filename"] = (
        df["base_filename"].apply(clean_text)
    )

    # --------------------------------------------------------
    # 3. CREATE CONTEXTUAL MODEL INPUT
    # --------------------------------------------------------

    df["model_text_v2"] = (
        "commit_message "
        + df["clean_commit_message"]
        + " filename "
        + df["clean_filename"]
        + " extension "
        + df["clean_extension"]
        + " directory "
        + df["directory_path"]
        + " basename "
        + df["base_filename"]
    )

    df["model_text_v2"] = (
        df["model_text_v2"].str.strip()
    )

    # --------------------------------------------------------
    # 4. ADD STRUCTURED FEATURES
    # --------------------------------------------------------

    df["message_length"] = (
        df["clean_commit_message"].str.len()
    )

    df["filename_length"] = (
        df["clean_filename"].str.len()
    )

    df["directory_depth"] = (
        df["filename"].str.count("/")
    )

    df["has_test_keyword"] = (
        df["model_text_v2"].str.contains(
            r"\b(test|tests|testing|spec)\b",
            regex=True
        )
    )

    df["has_documentation_keyword"] = (
        df["model_text_v2"].str.contains(
            r"\b(doc|docs|documentation|readme)\b",
            regex=True
        )
    )

    df["has_configuration_keyword"] = (
        df["model_text_v2"].str.contains(
            r"\b(config|configuration|settings)\b",
            regex=True
        )
    )

    # --------------------------------------------------------
    # 5. DATA QUALITY FLAGS
    # --------------------------------------------------------

    df["has_valid_commit"] = (
        df["commit_sha"].notna()
        & df["commit_sha"].astype(str).str.len().ge(7)
    )

    df["has_valid_filename"] = (
        df["filename"].str.len() > 0
    )

    df["has_valid_label"] = (
        df["technical_domain"].str.len() > 0
    )

    df["is_training_candidate"] = (
        df["has_valid_commit"]
        & df["has_valid_filename"]
        & df["has_valid_label"]
        & df["model_text_v2"].str.len().gt(0)
    )

    # --------------------------------------------------------
    # 6. PRESERVE ATTRIBUTION INFORMATION
    # --------------------------------------------------------

    if "attribution_status" in df.columns:

        df["is_direct_author_evidence"] = (
            df["attribution_status"]
            == "DIRECT_AUTHOR_ASSOCIATION"
        )

    else:

        df["is_direct_author_evidence"] = False

    if "is_merge_commit" in df.columns:

        df["requires_merge_review"] = (
            df["is_merge_commit"].fillna(False).astype(bool)
        )

    else:

        df["requires_merge_review"] = False

    # --------------------------------------------------------
    # 7. SAVE FEATURE DATASET
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 8. GENERATE SUMMARY
    # --------------------------------------------------------

    summary = {

        "pipeline": "ProofPath AI Feature Engineering",

        "input_records": int(len(pd.read_csv(INPUT_PATH))),

        "output_records": int(len(df)),

        "unique_commits": int(df["commit_sha"].nunique()),

        "technical_domains": int(
            df["technical_domain"].nunique()
        ),

        "training_candidates": int(
            df["is_training_candidate"].sum()
        ),

        "direct_author_records": int(
            df["is_direct_author_evidence"].sum()
        ),

        "merge_review_records": int(
            df["requires_merge_review"].sum()
        ),

        "generated_features": [

            "clean_commit_message",
            "clean_filename",
            "clean_extension",
            "directory_path",
            "base_filename",
            "model_text_v2",
            "message_length",
            "filename_length",
            "directory_depth",
            "has_test_keyword",
            "has_documentation_keyword",
            "has_configuration_keyword"

        ],

        "target": "technical_domain",

        "label_quality": "WEAK_HEURISTIC_LABEL",

        "limitations": [

            "Labels are heuristic and are not human verified.",

            "Multiple file records can belong to the same commit.",

            "Commit-grouped evaluation is required.",

            "Technical-domain prediction does not establish "
            "individual authorship or developer proficiency."

        ]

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
    # 9. DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nFEATURE ENGINEERING RESULTS")
    print("-" * 75)

    print("Original records:", len(df))
    print("Unique commits:", df["commit_sha"].nunique())

    print(
        "Training candidates:",
        int(df["is_training_candidate"].sum())
    )

    print(
        "Direct author records:",
        int(df["is_direct_author_evidence"].sum())
    )

    print(
        "Merge review records:",
        int(df["requires_merge_review"].sum())
    )

    print("\nTechnical domain distribution:")

    print(
        df["technical_domain"]
        .value_counts()
        .to_string()
    )

    print("\nGenerated features:")

    for feature in summary["generated_features"]:
        print("-", feature)

    print("\nSaved feature dataset:")
    print(OUTPUT_PATH)

    print("\nSaved summary:")
    print(SUMMARY_PATH)

    print("\n" + "=" * 75)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
