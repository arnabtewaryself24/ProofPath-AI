
import json
import re
import sys

from pathlib import Path
from collections import defaultdict, Counter

import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. ATTRIBUTION RULES
# ============================================================

DIRECT_ATTRIBUTION = "DIRECT_AUTHOR_ASSOCIATION"
MERGE_REVIEW = "MERGE_REQUIRES_REVIEW"
AUTHOR_MISMATCH = "AUTHOR_MISMATCH"
UNVERIFIED = "UNVERIFIED"


# ============================================================
# 3. FILE EXTENSION TO SKILL MAPPING
# ============================================================

EXTENSION_SKILLS = {
    ".py": "Python",
    ".ipynb": "Python",
    ".c": "C",
    ".h": "C",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".hpp": "C++",
    ".java": "Java",
    ".rs": "Rust",
    ".go": "Go",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".html": "HTML",
    ".css": "CSS",
    ".php": "PHP",
    ".rb": "Ruby",
    ".swift": "Swift",
    ".kt": "Kotlin",
    ".sql": "SQL",
    ".r": "R",
    ".m": "MATLAB",
    ".sh": "Shell",
    ".bash": "Shell",
    ".ps1": "PowerShell",
    ".pl": "Perl",
    ".scala": "Scala",
    ".lua": "Lua"
}


# ============================================================
# 4. REPOSITORY LANGUAGE MAPPING
# ============================================================

LANGUAGE_SKILLS = {
    "Python": "Python",
    "C": "C",
    "C++": "C++",
    "Java": "Java",
    "Rust": "Rust",
    "Go": "Go",
    "JavaScript": "JavaScript",
    "TypeScript": "TypeScript",
    "HTML": "HTML",
    "CSS": "CSS",
    "PHP": "PHP",
    "Ruby": "Ruby",
    "Swift": "Swift",
    "Kotlin": "Kotlin",
    "SQL": "SQL",
    "R": "R",
    "MATLAB": "MATLAB",
    "Shell": "Shell",
    "PowerShell": "PowerShell",
    "Perl": "Perl"
}


# ============================================================
# 5. COMMIT MESSAGE CONTEXT
# ============================================================

ACTIVITY_PATTERNS = {
    "Testing": [
        r"\btest\b",
        r"\btests\b",
        r"\btesting\b",
        r"\bunit test\b"
    ],

    "Debugging": [
        r"\bdebug\b",
        r"\bdebugging\b",
        r"\bfix\b",
        r"\bbug\b",
        r"\bcrash\b"
    ],

    "Documentation": [
        r"\breadme\b",
        r"\bdocs\b",
        r"\bdocumentation\b"
    ],

    "Security": [
        r"\bsecurity\b",
        r"\bvulnerability\b",
        r"\bauthentication\b",
        r"\bauthorization\b"
    ],

    "Performance": [
        r"\bperformance\b",
        r"\boptimization\b",
        r"\boptimize\b",
        r"\bmemory leak\b"
    ],

    "Networking": [
        r"\bnetwork\b",
        r"\bnetworking\b",
        r"\btcp\b",
        r"\bhttp\b"
    ]
}


# ============================================================
# 6. LOAD JSON DATASET
# ============================================================

def load_json(file_path):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# 7. IDENTIFY SKILL FROM FILE
# ============================================================

def identify_file_skill(filename):

    name = Path(filename).name.lower()

    special_files = {
        "makefile": "Build Systems",
        "dockerfile": "Docker",
        "cmakelists.txt": "CMake",
        "jenkinsfile": "CI/CD",
        "justfile": "Build Systems"
    }

    if name in special_files:
        return special_files[name]

    extension = Path(filename).suffix.lower()

    return EXTENSION_SKILLS.get(extension)


# ============================================================
# 8. EXTRACT COMMIT ACTIVITY TAGS
# ============================================================

def extract_activity_tags(message):

    tags = []

    message = str(message).lower()

    for category, patterns in ACTIVITY_PATTERNS.items():

        if any(
            re.search(pattern, message)
            for pattern in patterns
        ):

            tags.append(category)

    return tags


# ============================================================
# 9. SAFE VALUE HELPERS
# ============================================================

def safe_int(value):

    try:

        if pd.isna(value):
            return 0

        return int(value)

    except (TypeError, ValueError):

        return 0


def normalize_login(value):

    if value is None or pd.isna(value):
        return ""

    return str(value).strip().lower()


def parse_parent_shas(value):

    if value is None or pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    try:

        result = json.loads(str(value))

        if isinstance(result, list):
            return result

    except (json.JSONDecodeError, TypeError):

        pass

    return []


# ============================================================
# 10. DEVELOPER EVIDENCE ATTRIBUTION
# ============================================================

def build_developer_evidence(
    username,
    developer_data
):

    print("\nProcessing developer evidence...")

    input_file = (
        RAW_DIR /
        f"developer_commit_evidence_{username}.csv"
    )

    if not input_file.exists():

        raise FileNotFoundError(
            f"Developer evidence missing: {input_file}"
        )

    df = pd.read_csv(input_file)

    # Required attribution metadata.
    required_columns = {
        "developer",
        "repository",
        "commit_sha",
        "commit_message",
        "filename",
        "additions",
        "deletions",
        "github_author_login",
        "github_committer_login",
        "parent_count",
        "parent_shas",
        "is_merge_commit",
        "attribution_status"
    }

    missing = required_columns - set(df.columns)

    if missing:

        raise ValueError(
            "\nAttribution metadata is missing from the CSV.\n"
            f"Missing columns: {sorted(missing)}\n\n"
            "Please rerun the updated developer assessment "
            "collector before running this analyzer."
        )

    # --------------------------------------------------------
    # A. Filter CSV to the requested developer
    # --------------------------------------------------------

    df = df[
        df["developer"].astype(str).str.lower()
        == username.lower()
    ].copy()

    df["commit_sha"] = (
        df["commit_sha"].astype(str).str.strip()
    )

    df["attribution_status"] = (
        df["attribution_status"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------
    # B. Verify commits against original JSON dataset
    # --------------------------------------------------------

    json_commits = {}

    for item in developer_data.get(
        "author_associated_commits", []
    ):

        sha = str(
            item.get("commit_sha") or ""
        ).strip()

        if not sha:
            continue

        json_commits[sha] = item

    evidence_records = []
    merge_review_records = []
    rejected_counts = Counter()

    # --------------------------------------------------------
    # C. Inspect each changed-file record
    # --------------------------------------------------------

    for _, row in df.iterrows():

        sha = str(row["commit_sha"]).strip()

        csv_status = str(
            row["attribution_status"]
        ).strip()

        json_commit = json_commits.get(sha)

        # Commit must exist in original JSON.
        if json_commit is None:

            rejected_counts["NOT_FOUND_IN_JSON"] += 1
            continue

        json_status = str(
            json_commit.get("attribution_status") or ""
        ).strip()

        csv_author = normalize_login(
            row["github_author_login"]
        )

        json_author = normalize_login(
            json_commit.get("github_author_login")
        )

        # Both datasets must agree on developer identity.
        if (
            csv_author != username.lower()
            or json_author != username.lower()
        ):

            rejected_counts[AUTHOR_MISMATCH] += 1
            continue

        # Both datasets must agree on attribution status.
        if csv_status != json_status:

            rejected_counts["STATUS_MISMATCH"] += 1
            continue

        is_merge = str(
            row["is_merge_commit"]
        ).strip().lower() in {
            "true",
            "1",
            "yes"
        }

        parent_count = safe_int(
            row["parent_count"]
        )

        # ----------------------------------------------------
        # D. Keep merge commits separate for manual review
        # ----------------------------------------------------

        if (
            csv_status == MERGE_REVIEW
            or is_merge
            or parent_count > 1
        ):

            rejected_counts[MERGE_REVIEW] += 1

            filename = str(row["filename"])

            merge_review_records.append({

                "assessment_type": "developer_merge_review",

                "developer": username,

                "github_author_login": csv_author,

                "github_committer_login": normalize_login(
                    row["github_committer_login"]
                ),

                "repository": row["repository"],

                "commit_sha": sha,

                "filename": filename,

                "skill": identify_file_skill(filename),

                "commit_message": str(
                    row["commit_message"]
                )[:500],

                "parent_count": parent_count,

                "parent_shas": parse_parent_shas(
                    row["parent_shas"]
                ),

                "is_merge_commit": is_merge,

                "attribution_status": csv_status,

                "evidence_source":
                    "Merge commit retained for manual attribution review",

                "additions": safe_int(
                    row["additions"]
                ),

                "deletions": safe_int(
                    row["deletions"]
                )

            })

            continue

        # ----------------------------------------------------
        # E. Reject non-direct or unknown statuses
        # ----------------------------------------------------

        if csv_status != DIRECT_ATTRIBUTION:

            rejected_counts[
                csv_status or "MISSING_ATTRIBUTION_STATUS"
            ] += 1

            continue

        # Direct author-associated commits should have
        # exactly one parent.
        if parent_count != 1:

            rejected_counts[
                "INVALID_DIRECT_PARENT_COUNT"
            ] += 1

            continue

        filename = str(row["filename"])

        skill = identify_file_skill(filename)

        if not skill:
            continue

        # ----------------------------------------------------
        # F. Create direct author-associated evidence
        # ----------------------------------------------------

        evidence_records.append({

            "assessment_type": "developer",

            "developer": username,

            "github_author_login": csv_author,

            "github_committer_login": normalize_login(
                row["github_committer_login"]
            ),

            "skill": skill,

            "repository": row["repository"],

            "commit_sha": sha,

            "filename": filename,

            "extension": Path(filename).suffix.lower(),

            "parent_count": parent_count,

            "parent_shas": parse_parent_shas(
                row["parent_shas"]
            ),

            "is_merge_commit": False,

            "attribution_status": DIRECT_ATTRIBUTION,

            "evidence_source":
                "Direct author-associated changed file; "
                "verified against collector JSON and CSV",

            "commit_message": str(
                row["commit_message"]
            )[:500],

            "activity_tags": ", ".join(
                extract_activity_tags(
                    row["commit_message"]
                )
            ),

            "additions": safe_int(
                row["additions"]
            ),

            "deletions": safe_int(
                row["deletions"]
            )

        })

    # --------------------------------------------------------
    # G. Print attribution summary
    # --------------------------------------------------------

    print("\nAttribution filtering summary")
    print("--------------------------------------")

    print(
        "Direct author-associated file records:",
        len(evidence_records)
    )

    print(
        "Merge review file records:",
        len(merge_review_records)
    )

    print("\nExcluded or reviewed records:")

    if rejected_counts:

        for status, count in sorted(
            rejected_counts.items()
        ):

            print(
                f"{status}: {count}"
            )

    else:

        print("No excluded records.")

    return (
        evidence_records,
        merge_review_records,
        dict(rejected_counts)
    )


# ============================================================
# 11. DEVELOPER SKILL PROFILE
# ============================================================

def build_developer_profiles(evidence_records):

    profiles = defaultdict(
        lambda: {
            "repositories": set(),
            "commits": set(),
            "files": set(),
            "additions": 0,
            "deletions": 0
        }
    )

    for item in evidence_records:

        skill = item["skill"]

        profile = profiles[skill]

        profile["repositories"].add(
            item["repository"]
        )

        profile["commits"].add(
            item["commit_sha"]
        )

        profile["files"].add(
            (
                item["repository"],
                item["filename"]
            )
        )

        profile["additions"] += item["additions"]

        profile["deletions"] += item["deletions"]

    results = []

    for skill, profile in profiles.items():

        results.append({

            "skill": skill,

            "repository_count": len(
                profile["repositories"]
            ),

            "commit_count": len(
                profile["commits"]
            ),

            "changed_file_count": len(
                profile["files"]
            ),

            "total_additions": profile["additions"],

            "total_deletions": profile["deletions"],

            "evidence_source":
                "Direct author-associated changed files",

            "attribution_status": DIRECT_ATTRIBUTION,

            "assessment_type": "developer"

        })

    return results


# ============================================================
# 12. REPOSITORY EVIDENCE
# ============================================================

def build_repository_evidence():

    print("\nProcessing repository evidence...")

    input_file = (
        RAW_DIR /
        "repository_assessment.json"
    )

    data = load_json(input_file)

    repository = data.get("repository")

    languages = data.get("languages", {})

    records = []

    # Extract programming languages.

    for language, language_bytes in languages.items():

        skill = LANGUAGE_SKILLS.get(language)

        if not skill:
            continue

        records.append({

            "assessment_type": "repository",

            "repository": repository,

            "skill": skill,

            "evidence_source":
                "GitHub language statistics",

            "language_bytes": safe_int(
                language_bytes
            ),

            "evidence_strength":
                "Repository-level evidence"

        })

    # Extract build tools and configuration files.

    for filename in data.get("top_level_files", []):

        skill = identify_file_skill(filename)

        if not skill:
            continue

        records.append({

            "assessment_type": "repository",

            "repository": repository,

            "skill": skill,

            "evidence_source":
                "Repository structure",

            "language_bytes": 0,

            "evidence_strength":
                "Structural evidence"

        })

    return records


# ============================================================
# 13. SAVE OUTPUTS
# ============================================================

def save_outputs(
    username,
    developer_evidence,
    developer_profiles,
    repository_evidence,
    merge_review_records,
    rejected_counts,
    include_repository=True
):

    outputs = {

        f"developer_skill_evidence_{username}":
            developer_evidence,

        f"developer_skill_profile_{username}":
            developer_profiles,

        f"developer_merge_review_{username}":
            merge_review_records,

        f"developer_attribution_summary_{username}":
            [
                {
                    "attribution_status": status,
                    "record_count": count
                }
                for status, count in rejected_counts.items()
            ]

    }

    # Do not overwrite repository evidence during
    # developer-only assessment.
    if include_repository:

        outputs["repository_skill_evidence"] = (
            repository_evidence
        )

    for filename, records in outputs.items():

        json_path = (
            PROCESSED_DIR / f"{filename}.json"
        )

        csv_path = (
            PROCESSED_DIR / f"{filename}.csv"
        )

        with open(
            json_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                records,
                file,
                indent=4,
                ensure_ascii=False
            )

        pd.DataFrame(records).to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig"
        )

        print("\nSaved:", csv_path)

        print("Saved:", json_path)


# ============================================================
# 14. REPOSITORY-ONLY PROCESSING
# ============================================================

def process_repository_assessment():

    repository_evidence = build_repository_evidence()

    json_path = (
        PROCESSED_DIR /
        "repository_skill_evidence.json"
    )

    csv_path = (
        PROCESSED_DIR /
        "repository_skill_evidence.csv"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            repository_evidence,
            file,
            indent=4,
            ensure_ascii=False
        )

    pd.DataFrame(repository_evidence).to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        "Repository evidence saved:",
        csv_path
    )

    print(
        "Repository evidence records:",
        len(repository_evidence)
    )

    return repository_evidence


# ============================================================
# 15. MAIN ENGINE
# ============================================================

def main(username=None, include_repository=True):

    print("\n======================================")
    print("          PROOFPATH AI")
    print("      EVIDENCE ATTRIBUTION ENGINE")
    print("======================================")

    # Accept a username directly from Streamlit.
    # Retain terminal input for command-line execution.

    if username is None:

        if len(sys.argv) > 1:

            username = sys.argv[1].strip()

        else:

            username = input(
                "\nEnter GitHub username: "
            ).strip()

    else:

        username = str(username).strip()

    if not username:

        raise ValueError(
            "GitHub username cannot be empty."
        )

    # --------------------------------------------------------
    # A. Load developer assessment JSON
    # --------------------------------------------------------

    developer_file = (
        RAW_DIR /
        f"developer_assessment_{username}.json"
    )

    developer_data = load_json(
        developer_file
    )

    actual_username = developer_data.get(
        "developer", {}
    ).get("username")

    if (
        not actual_username
        or actual_username.lower() != username.lower()
    ):

        raise ValueError(
            "Developer profile does not match "
            "the requested username."
        )

    # --------------------------------------------------------
    # B. Process developer evidence
    # --------------------------------------------------------

    (
        developer_evidence,
        merge_review_records,
        rejected_counts
    ) = build_developer_evidence(
        username,
        developer_data
    )

    # --------------------------------------------------------
    # C. Generate developer skill profiles
    # --------------------------------------------------------

    developer_profiles = build_developer_profiles(
        developer_evidence
    )

    # --------------------------------------------------------
    # D. Process repository evidence only when requested
    # --------------------------------------------------------

    if include_repository:

        repository_evidence = build_repository_evidence()

    else:

        repository_evidence = []

    # --------------------------------------------------------
    # E. Save outputs
    # --------------------------------------------------------

    save_outputs(
        username,
        developer_evidence,
        developer_profiles,
        repository_evidence,
        merge_review_records,
        rejected_counts,
        include_repository=include_repository
    )

    # --------------------------------------------------------
    # F. Final summary
    # --------------------------------------------------------

    print("\n======================================")
    print("EVIDENCE ATTRIBUTION SUMMARY")
    print("======================================")

    print("Developer:", username)

    print(
        "Direct developer evidence records:",
        len(developer_evidence)
    )

    print(
        "Developer skills identified:",
        len(developer_profiles)
    )

    print(
        "Merge review records:",
        len(merge_review_records)
    )

    if include_repository:

        print(
            "Repository evidence records:",
            len(repository_evidence)
        )

    print("\nDEVELOPER SKILLS")

    for profile in developer_profiles:

        print(
            profile["skill"],
            "| Repositories:",
            profile["repository_count"],
            "| Commits:",
            profile["commit_count"]
        )

    print("\nMERGE REVIEW")

    print(
        "Merge-related file records saved separately:",
        len(merge_review_records)
    )

    print(
        "\nPROOFPATH AI EVIDENCE ATTRIBUTION COMPLETED!"
    )

    return {
        "username": username,
        "developer_evidence": developer_evidence,
        "developer_profiles": developer_profiles,
        "merge_review_records": merge_review_records,
        "rejected_counts": rejected_counts,
        "repository_evidence": repository_evidence
    }


# ============================================================
# 16. EXECUTION
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        RuntimeError
    ) as error:

        print("\nERROR:", error)

    except Exception as error:

        print(
            "\nUNEXPECTED ERROR:",
            type(error).__name__,
            str(error)
        )
