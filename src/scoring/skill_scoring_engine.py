
import json
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROFILE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "skill_profiles.csv"
)

REPOSITORY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "github_repositories_cleaned.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "skill_scores.csv"
)

OUTPUT_JSON = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "skill_scores.json"
)

COVERAGE_WEIGHT = 0.70
DIVERSITY_WEIGHT = 0.30

MAX_EVIDENCE_SOURCES = 3


def load_datasets():

    profiles = pd.read_csv(PROFILE_FILE)

    repositories = pd.read_csv(REPOSITORY_FILE)

    total_repositories = (
        repositories["full_name"]
        .dropna()
        .nunique()
    )

    if total_repositories == 0:
        raise ValueError(
            "No repositories found in dataset."
        )

    required_columns = [
        "skill",
        "repository_count",
        "source_count",
        "evidence_sources"
    ]

    missing = [
        column
        for column in required_columns
        if column not in profiles.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    return profiles, total_repositories


def calculate_coverage(repository_count, total_repositories):

    score = (
        repository_count / total_repositories
    ) * 100

    return round(min(score, 100), 2)


def calculate_diversity(source_count):

    score = (
        source_count / MAX_EVIDENCE_SOURCES
    ) * 100

    return round(min(score, 100), 2)



def calculate_confidence(coverage, diversity):

    score = (
        coverage * COVERAGE_WEIGHT
        +
        diversity * DIVERSITY_WEIGHT
    )

    return round(score, 2)


def classify_confidence(score):

    if score >= 80:
        return "Strong"

    elif score >= 60:
        return "Moderate"

    return "Preliminary"


def generate_explanation(
    repository_count,
    total_repositories,
    source_count,
    evidence_sources,
    coverage,
    diversity,
    confidence
):

    explanation = []

    explanation.append(
        f"Skill appears in {repository_count} "
        f"out of {total_repositories} repositories."
    )

    explanation.append(
        f"Repository coverage is {coverage}%."
    )

    explanation.append(
        f"Supported by {source_count} evidence types."
    )

    explanation.append(
        f"Evidence diversity score is {diversity}%."
    )

    if confidence >= 80:

        explanation.append(
            "Strong evidence coverage and diversity."
        )

    elif confidence >= 60:

        explanation.append(
            "Moderate evidence. Additional "
            "independent evidence may improve confidence."
        )

    else:

        explanation.append(
            "Limited evidence. Further verification "
            "is recommended."
        )

    explanation.append(
        f"Evidence sources: {evidence_sources}"
    )

    return " ".join(explanation)


def score_skills(profiles, total_repositories):

    results = []

    for _, row in profiles.iterrows():

        skill = row["skill"]

        repository_count = int(
            row["repository_count"]
        )

        source_count = int(
            row["source_count"]
        )

        evidence_sources = str(
            row["evidence_sources"]
        )

        if repository_count < 0 or source_count < 0:
            raise ValueError(
                f"Invalid counts for skill: {skill}"
            )

        if repository_count > total_repositories:
            raise ValueError(
                f"Repository count exceeds dataset size: {skill}"
            )

        if source_count > MAX_EVIDENCE_SOURCES:
            raise ValueError(
                f"Unexpected evidence source count: {skill}"
            )

        coverage = calculate_coverage(
            repository_count,
            total_repositories
        )

        diversity = calculate_diversity(
            source_count
        )

        confidence = calculate_confidence(
            coverage,
            diversity
        )

        classification = classify_confidence(
            confidence
        )

        explanation = generate_explanation(
            repository_count,
            total_repositories,
            source_count,
            evidence_sources,
            coverage,
            diversity,
            confidence
        )

        results.append({

            "skill": skill,

            "repository_count": repository_count,

            "total_repositories": total_repositories,

            "coverage_score": coverage,

            "source_count": source_count,

            "evidence_sources": evidence_sources,

            "diversity_score": diversity,

            "confidence_score": confidence,

            "classification": classification,

            "explanation": explanation

        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="confidence_score",
        ascending=False
    )

    return results_df


def save_results(results):

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    results.to_json(
        OUTPUT_JSON,
        orient="records",
        indent=4,
        force_ascii=False
    )

    print("\nOUTPUT FILES SAVED")

    print(OUTPUT_CSV)

    print(OUTPUT_JSON)



def main():

    print("\n====================================")
    print("          PROOFPATH AI")
    print("       SKILL SCORING ENGINE")
    print("====================================")

    if not PROFILE_FILE.exists():

        print("Error: Skill profiles not found.")

        return

    if not REPOSITORY_FILE.exists():

        print("Error: Repository dataset not found.")

        return

    try:

        profiles, total_repositories = load_datasets()

        print(
            f"\nTotal repositories: {total_repositories}"
        )

        print(
            f"Total skills: {len(profiles)}"
        )

        results = score_skills(
            profiles,
            total_repositories
        )

        print("\nTOP 10 SKILLS BY CONFIDENCE")

        print(
            results[
                [
                    "skill",
                    "coverage_score",
                    "diversity_score",
                    "confidence_score",
                    "classification"
                ]
            ].head(10).to_string(index=False)
        )

        save_results(results)

        print("\nCLASSIFICATION SUMMARY")

        print(
            results["classification"]
            .value_counts()
            .to_string()
        )

        print(
            "\nPROOFPATH AI SCORING COMPLETED!"
        )

    except Exception as error:

        print("\nERROR:", error)


if __name__ == "__main__":

    main()
