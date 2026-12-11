
import json
from pathlib import Path

import pandas as pd


# ==========================================
# PROOFPATH AI
# EXPLAINABILITY ENGINE
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"

PROCESSED_DIR = DATA_DIR / "processed"

RAW_DIR = DATA_DIR / "raw"


# Input datasets

SKILL_EVIDENCE_FILE = PROCESSED_DIR / "skill_evidence.csv"

SKILL_PROFILES_FILE = PROCESSED_DIR / "skill_profiles.csv"

SKILL_SCORES_FILE = PROCESSED_DIR / "skill_scores.csv"

REPOSITORY_EVIDENCE_FILE = RAW_DIR / "github_repository_evidence.csv"


# Output datasets

OUTPUT_CSV = PROCESSED_DIR / "skill_explanations.csv"

OUTPUT_JSON = PROCESSED_DIR / "skill_explanations.json"


def load_dataset(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


def clean_list(value):

    if pd.isna(value) or not str(value).strip():
        return []

    return [
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    ]


def safe_int(value):

    try:
        if pd.isna(value):
            return 0

        return int(float(value))

    except (ValueError, TypeError):
        return 0


def safe_float(value):

    try:
        if pd.isna(value):
            return 0.0

        return round(float(value), 2)

    except (ValueError, TypeError):
        return 0.0


def generate_interpretation(classification):

    explanations = {

        "Strong": (
            "Multiple forms of repository evidence support "
            "this skill. The available evidence provides "
            "relatively high confidence in the repository-level "
            "association."
        ),

        "Moderate": (
            "The available evidence provides a reasonable "
            "indication of this skill, but additional independent "
            "verification would improve confidence."
        ),

        "Preliminary": (
            "The available evidence is limited. This skill "
            "should be treated as a preliminary indication "
            "rather than a verified competency."
        )

    }

    return explanations.get(
        classification,
        "Insufficient information to interpret this classification."
    )


def generate_evidence_summary(skill_rows, repository_lookup):

    evidence_details = []

    for _, row in skill_rows.iterrows():

        repository = str(row["repository"])

        repository_data = repository_lookup.get(
            repository, {}
        )

        evidence_sources = clean_list(
            row["evidence_sources"]
        )

        detail = {

            "repository": repository,

            "evidence_sources": evidence_sources,

            "source_count": safe_int(
                row["source_count"]
            ),

            "language_bytes": safe_int(
                row["language_bytes"]
            ),

            "repository_readme_available": (
                str(
                    repository_data.get(
                        "readme_available", False
                    )
                ).lower() == "true"
            ),

            "recent_commit_count": safe_int(
                repository_data.get(
                    "recent_commit_count", 0
                )
            ),

            "repository_files_count": len(
                clean_list(
                    repository_data.get(
                        "top_level_files", ""
                    ).strip("[]").replace("'", "")
                )
            ),

            "api_errors": str(
                repository_data.get(
                    "api_errors", "[]"
                )
            )

        }

        evidence_details.append(detail)

    return evidence_details


def generate_limitations(sources, evidence_details):

    limitations = []

    normalized_sources = " ".join(sources).lower()

    if "github language statistics" in normalized_sources:

        limitations.append(
            "Language statistics demonstrate technology "
            "presence in repositories but do not independently "
            "establish individual proficiency."
        )

    if "readme documentation" in normalized_sources:

        limitations.append(
            "README documentation may describe project "
            "capabilities without proving personal implementation."
        )

    if "commit messages" in normalized_sources:

        limitations.append(
            "Commit activity must be checked against verified "
            "author identities before attributing work to an individual."
        )

    if "repository files" in normalized_sources:

        limitations.append(
            "Repository file presence does not independently "
            "verify code authorship or competency."
        )

    if any(
        detail["api_errors"] not in ("[]", "None", "")
        for detail in evidence_details
    ):

        limitations.append(
            "Some repository API requests reported errors. "
            "Affected evidence should be reviewed."
        )

    limitations.append(
        "This report assesses repository-associated evidence, "
        "not independently verified individual skills."
    )

    return limitations


def generate_recommendations(sources):

    recommendations = []

    normalized_sources = " ".join(sources).lower()

    if "github language statistics" in normalized_sources:

        recommendations.append(
            "Verify relevant code contributions and commit authorship."
        )

    if "readme documentation" in normalized_sources:

        recommendations.append(
            "Inspect actual source code to validate documented capabilities."
        )

    if "commit messages" in normalized_sources:

        recommendations.append(
            "Verify contributor identity and inspect associated code changes."
        )

    if "repository files" in normalized_sources:

        recommendations.append(
            "Inspect implementation details in relevant source files."
        )

    recommendations.append(
        "Request a technical assessment or practical coding demonstration."
    )

    return recommendations


def generate_skill_explanation(
    score_row,
    profile_row,
    skill_rows,
    repository_lookup
):

    skill = str(score_row["skill"])

    classification = str(
        score_row["classification"]
    )

    coverage = safe_float(
        score_row["coverage_score"]
    )

    diversity = safe_float(
        score_row["diversity_score"]
    )

    confidence = safe_float(
        score_row["confidence_score"]
    )

    repository_count = safe_int(
        profile_row["repository_count"]
    )

    sources = clean_list(
        profile_row["evidence_sources"]
    )

    evidence_details = generate_evidence_summary(
        skill_rows,
        repository_lookup
    )

    explanation = {

        "skill": skill,

        "classification": classification,

        "confidence_score": confidence,

        "coverage_score": coverage,

        "diversity_score": diversity,

        "repository_count": repository_count,

        "evidence_source_count": safe_int(
            profile_row["source_count"]
        ),

        "evidence_sources": sources,

        "interpretation": generate_interpretation(
            classification
        ),

        "evidence_details": evidence_details,

        "limitations": generate_limitations(
            sources,
            evidence_details
        ),

        "recommended_verification": generate_recommendations(
            sources
        )

    }

    return explanation


def main():

    print("\n======================================")

    print("          PROOFPATH AI")

    print("       EXPLAINABILITY ENGINE")

    print("======================================")

    # Load datasets

    print("\nLoading datasets...")

    evidence_df = load_dataset(
        SKILL_EVIDENCE_FILE
    )

    profiles_df = load_dataset(
        SKILL_PROFILES_FILE
    )

    scores_df = load_dataset(
        SKILL_SCORES_FILE
    )

    repository_df = load_dataset(
        REPOSITORY_EVIDENCE_FILE
    )

    print("All datasets loaded successfully.")

    # Create repository lookup

    repository_lookup = {

        row["repository"]: row.to_dict()

        for _, row in repository_df.iterrows()

    }

    # Group skill evidence

    evidence_groups = {

        skill: group

        for skill, group in evidence_df.groupby("skill")

    }

    # Create profile lookup

    profile_lookup = {

        row["skill"]: row.to_dict()

        for _, row in profiles_df.iterrows()

    }

    print("\nGenerating skill explanations...")

    all_explanations = []

    for _, score_row in scores_df.iterrows():

        skill = str(score_row["skill"])

        if skill not in profile_lookup:

            print(
                f"Warning: Profile missing for {skill}"
            )

            continue

        skill_rows = evidence_groups.get(
            skill,
            pd.DataFrame()
        )

        explanation = generate_skill_explanation(

            score_row,

            profile_lookup[skill],

            skill_rows,

            repository_lookup

        )

        all_explanations.append(explanation)

    # Save outputs

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_explanations,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Flatten nested JSON for CSV

    flattened = []

    for item in all_explanations:

        flattened.append({

            "skill": item["skill"],

            "classification": item["classification"],

            "confidence_score": item["confidence_score"],

            "coverage_score": item["coverage_score"],

            "diversity_score": item["diversity_score"],

            "repository_count": item["repository_count"],

            "evidence_source_count": item["evidence_source_count"],

            "evidence_sources": ", ".join(
                item["evidence_sources"]
            ),

            "interpretation": item["interpretation"],

            "limitations": " | ".join(
                item["limitations"]
            ),

            "recommended_verification": " | ".join(
                item["recommended_verification"]
            )

        })

    explanation_df = pd.DataFrame(flattened)

    explanation_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    # Summary

    print("\n======================================")

    print("EXPLAINABILITY SUMMARY")

    print("======================================")

    print(
        "Skills explained:",
        len(all_explanations)
    )

    print("\nClassification summary:")

    print(
        explanation_df["classification"].value_counts()
    )

    print("\nOUTPUT FILES SAVED")

    print(OUTPUT_CSV)

    print(OUTPUT_JSON)

    print("\nPROOFPATH AI EXPLAINABILITY COMPLETED!")


if __name__ == "__main__":

    main()
