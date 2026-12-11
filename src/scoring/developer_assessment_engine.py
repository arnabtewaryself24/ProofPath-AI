
import json
import argparse
import re
import pandas as pd

from pathlib import Path


# ============================================================
# PROOFPATH AI - DEVELOPER ASSESSMENT ENGINE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVELOPER_EVIDENCE_TEMPLATE = (
    "developer_skill_evidence_{username}.csv"
)

DEVELOPER_PROFILE_TEMPLATE = (
    "developer_skill_profile_{username}.csv"
)

REPOSITORY_EVIDENCE_FILE = (
    DATA_DIR / "repository_skill_evidence.csv"
)

REQUIRED_DEVELOPER_COLUMNS = [
    "github_author_login",
    "github_committer_login",
    "skill",
    "repository",
    "commit_sha",
    "filename",
    "evidence_source",
    "attribution_status",
    "is_merge_commit",
    "parent_count",
    "additions",
    "deletions"
]

REQUIRED_PROFILE_COLUMNS = [
    "skill",
    "repository_count",
    "commit_count",
    "changed_file_count",
    "total_additions",
    "total_deletions",
    "evidence_source",
    "assessment_type"
]

REQUIRED_REPOSITORY_COLUMNS = [
    "repository",
    "skill",
    "evidence_source",
    "language_bytes",
    "evidence_strength"
]


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def normalize(value):

    return str(value).strip().lower()


def safe_number(value):

    result = pd.to_numeric(
        pd.Series([value]),
        errors="coerce"
    ).iloc[0]

    if pd.isna(result):
        return 0

    return float(result)


def load_csv(file_path, required_columns):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    df.columns = df.columns.str.strip()

    missing = set(required_columns) - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing columns in {file_path.name}: {missing}"
        )

    if df.empty:

        raise ValueError(
            f"Dataset is empty: {file_path.name}"
        )

    return df


def save_report(data, output_name):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = OUTPUT_DIR / f"{output_name}.csv"

    json_path = OUTPUT_DIR / f"{output_name}.json"

    data.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    data.to_json(
        json_path,
        orient="records",
        indent=4,
        force_ascii=False
    )

    print(f"Saved: {csv_path}")

    print(f"Saved: {json_path}")


# ============================================================
# 3. DEVELOPER ACTIVITY SCORING
# ============================================================

def calculate_activity_score(
    repository_count,
    commit_count,
    changed_file_count
):
    """
    Measures observed repository activity.

    This is NOT a measure of coding proficiency.

    Maximum contribution:
        Commits:       50 points
        Changed files: 30 points
        Repositories:  25 points
    """

    commit_component = min(
        commit_count, 50
    )

    file_component = min(
        changed_file_count * 0.15, 30
    )

    repository_component = min(
        repository_count * 5, 25
    )

    score = (
        commit_component
        + file_component
        + repository_component
    )

    return round(min(score, 100), 2)


def classify_activity(score):

    if score >= 70:

        return "High observed activity"

    elif score >= 35:

        return "Moderate observed activity"

    return "Limited observed activity"


# ============================================================
# 4. DEVELOPER ASSESSMENT
# ============================================================

def assess_developer(username):

    print("\nProcessing developer assessment...")

    evidence_file = (
        DATA_DIR /
        DEVELOPER_EVIDENCE_TEMPLATE.format(
            username=username
        )
    )

    evidence = load_csv(
        evidence_file,
        REQUIRED_DEVELOPER_COLUMNS
    )

    # --------------------------------------------------------
    # STEP 1: Verify developer identity
    # --------------------------------------------------------

    evidence = evidence[
        evidence["github_author_login"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        == username.lower()
    ].copy()

    # --------------------------------------------------------
    # STEP 2: Verify attribution status
    # --------------------------------------------------------

    evidence["attribution_status"] = (
        evidence["attribution_status"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    evidence["parent_count"] = pd.to_numeric(
        evidence["parent_count"],
        errors="coerce"
    )

    # Identify merge commits.

    merge_flags = (
        evidence["is_merge_commit"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    # Only direct author-associated commits
    # with exactly one parent are accepted.

    direct_mask = (
        (evidence["attribution_status"] ==
         "DIRECT_AUTHOR_ASSOCIATION")
        & (~merge_flags)
        & (evidence["parent_count"] == 1)
    )

    rejected_count = int(
        (~direct_mask).sum()
    )

    evidence = evidence[direct_mask].copy()

    print(
        "Direct author-associated evidence records:",
        len(evidence)
    )

    print(
        "Rejected records:",
        rejected_count
    )

    if evidence.empty:

        raise ValueError(
            f"No valid direct author-associated evidence "
            f"found for {username}."
        )

    # --------------------------------------------------------
    # STEP 3: Aggregate verified evidence only
    # --------------------------------------------------------

    evidence_summary = (
        evidence.groupby("skill")
        .agg(

            verified_evidence_records=(
                "commit_sha",
                "count"
            ),

            verified_commits=(
                "commit_sha",
                "nunique"
            ),

            repository_count=(
                "repository",
                "nunique"
            ),

            changed_file_count=(
                "filename",
                "nunique"
            ),

            total_additions=(
                "additions",
                "sum"
            ),

            total_deletions=(
                "deletions",
                "sum"
            ),

            evidence_source_count=(
                "evidence_source",
                "nunique"
            )

        )
        .reset_index()
    )

    # --------------------------------------------------------
    # STEP 4: Calculate developer activity score
    # --------------------------------------------------------

    assessments = []

    for _, row in evidence_summary.iterrows():

        skill = str(row["skill"])

        repository_count = int(
            safe_number(
                row["repository_count"]
            )
        )

        commit_count = int(
            safe_number(
                row["verified_commits"]
            )
        )

        changed_file_count = int(
            safe_number(
                row["changed_file_count"]
            )
        )

        additions = int(
            safe_number(
                row["total_additions"]
            )
        )

        deletions = int(
            safe_number(
                row["total_deletions"]
            )
        )

        activity_score = calculate_activity_score(
            repository_count,
            commit_count,
            changed_file_count
        )

        assessments.append({

            "developer": username,

            "skill": skill,

            "assessment_type": "Developer-level",

            "repository_count": repository_count,

            "commit_count": commit_count,

            "changed_file_count": changed_file_count,

            "total_additions": additions,

            "total_deletions": deletions,

            "verified_evidence_records": int(
                row["verified_evidence_records"]
            ),

            "verified_commits": commit_count,

            "evidence_repositories": repository_count,

            "evidence_source_count": int(
                row["evidence_source_count"]
            ),

            "activity_score": activity_score,

            "classification": classify_activity(
                activity_score
            ),

            "attribution_status":
                "DIRECT_AUTHOR_ASSOCIATION",

            "interpretation": (
                f"Observed {commit_count} direct "
                f"author-associated commits and "
                f"{changed_file_count} changed files "
                f"across {repository_count} repositories "
                f"associated with this skill."
            ),

            "limitations": (
                "Activity metrics do not establish "
                "coding proficiency or independent "
                "ownership of every change. "
                "Merge commits and unverified records "
                "are excluded. Direct author association "
                "does not prove line-level authorship."
            )

        })

    # --------------------------------------------------------
    # STEP 5: Generate developer assessment report
    # --------------------------------------------------------

    developer_results = pd.DataFrame(
        assessments
    )

    developer_results = developer_results.sort_values(
        "activity_score",
        ascending=False
    )

    output_name = (
        f"developer_assessment_{username}"
    )

    save_report(
        developer_results,
        output_name
    )

    return developer_results


# ============================================================
# 5. REPOSITORY ASSESSMENT
# ============================================================

def assess_repository(repository):

    print("\nProcessing repository assessment...")

    evidence = load_csv(
        REPOSITORY_EVIDENCE_FILE,
        REQUIRED_REPOSITORY_COLUMNS
    )

    # Match the requested repository.

    evidence = evidence[
        evidence["repository"]
        .fillna("")
        .astype(str)
        .apply(normalize)
        == normalize(repository)
    ].copy()

    if evidence.empty:

        raise ValueError(
            f"No repository evidence found for {repository}."
        )

    print(
        f"Repository evidence records: {len(evidence)}"
    )

    evidence["language_bytes"] = pd.to_numeric(
        evidence["language_bytes"],
        errors="coerce"
    )

    # Group repository evidence by skill.

    results = (
        evidence.groupby("skill")
        .agg(

            evidence_record_count=(
                "skill",
                "size"
            ),

            evidence_source_count=(
                "evidence_source",
                "nunique"
            ),

            evidence_sources=(
                "evidence_source",
                lambda x: ", ".join(
                    sorted(
                        set(
                            x.dropna().astype(str)
                        )
                    )
                )
            ),

            language_bytes=(
                "language_bytes",
                lambda x: x.sum(min_count=1)
            ),

            evidence_strength=(
                "evidence_strength",
                lambda x: ", ".join(
                    sorted(
                        set(
                            x.dropna().astype(str)
                        )
                    )
                )
            )

        )
        .reset_index()
    )

    total_language_bytes = evidence[
        "language_bytes"
    ].sum()

    if pd.isna(total_language_bytes):

        total_language_bytes = 0

    # Calculate language share only where byte data exists.

    if total_language_bytes > 0:

        results["repository_language_share_pct"] = (
            results["language_bytes"]
            .fillna(0)
            / total_language_bytes
            * 100
        ).round(2)

    else:

        results["repository_language_share_pct"] = None

    results.insert(
        0,
        "repository",
        repository
    )

    results.insert(
        1,
        "assessment_type",
        "Repository-level"
    )

    results["interpretation"] = (
        "This skill is supported by repository-level "
        "evidence. This does not establish which "
        "individual contributor implemented it."
    )

    results["limitations"] = (
        "Language statistics and repository structure "
        "cannot independently verify individual "
        "contributor skills."
    )

    results = results.sort_values(
        "evidence_record_count",
        ascending=False
    )

    output_name = (
        "repository_assessment_"
        + re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            repository
        )
    )

    save_report(
        results,
        output_name
    )

    return results


# ============================================================
# 6. COMBINED ASSESSMENT REPORT
# ============================================================

def save_combined_report(
    username,
    repository,
    developer_results,
    repository_results
):

    report = {

        "project": "ProofPath AI",

        "assessment_version": "Day 5",

        "developer": username,

        "repository": repository,

        "assessment_scope": [

            "Developer-level assessment",

            "Repository-level assessment"

        ],

        "developer_skill_count": (

            len(developer_results)

            if developer_results is not None

            else 0

        ),

        "repository_skill_count": (

            len(repository_results)

            if repository_results is not None

            else 0

        ),

        "developer_assessment": (

            developer_results.to_dict(
                orient="records"
            )

            if developer_results is not None

            else []

        ),

        "repository_assessment": (

            repository_results.to_dict(
                orient="records"
            )

            if repository_results is not None

            else []

        ),

        "global_limitation": (

            "ProofPath AI evaluates available GitHub evidence. "

            "It does not independently certify professional "

            "competence or guarantee individual authorship."

        )

    }

    output_file = (
        OUTPUT_DIR /
        f"combined_assessment_{username}.json"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"\nCombined report saved: {output_file}"
    )


# ============================================================
# 7. MAIN FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "ProofPath AI Developer and "
            "Repository Assessment Engine"
        )
    )

    parser.add_argument(
        "--username",
        type=str,
        help="GitHub username to assess"
    )

    parser.add_argument(
        "--repository",
        type=str,
        help="GitHub repository in owner/repo format"
    )

    args = parser.parse_args()

    if not args.username and not args.repository:

        parser.error(
            "Provide at least --username or --repository."
        )

    print("\n" + "=" * 55)

    print("             PROOFPATH AI")

    print("       DEVELOPER ASSESSMENT ENGINE")

    print("=" * 55)

    developer_results = None

    repository_results = None

    try:

        if args.username:

            developer_results = assess_developer(
                args.username.strip()
            )

            print(
                "\nDEVELOPER ASSESSMENT SUMMARY"
            )

            print(
                developer_results[
                    [
                        "skill",
                        "activity_score",
                        "classification"
                    ]
                ].to_string(index=False)
            )

        if args.repository:

            repository_results = assess_repository(
                args.repository.strip()
            )

            print(
                "\nREPOSITORY ASSESSMENT SUMMARY"
            )

            print(
                repository_results[
                    [
                        "skill",
                        "evidence_record_count",
                        "evidence_source_count",
                        "repository_language_share_pct"
                    ]
                ].to_string(index=False)
            )

        if args.username and args.repository:

            save_combined_report(
                args.username,
                args.repository,
                developer_results,
                repository_results
            )

        print("\n" + "=" * 55)

        print(
            "PROOFPATH AI ASSESSMENT COMPLETED!"
        )

        print("=" * 55)

    except Exception as error:

        print(
            "\nASSESSMENT ERROR:",
            error
        )

        raise


# ============================================================
# 8. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
