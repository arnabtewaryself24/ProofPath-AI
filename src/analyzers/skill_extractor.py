
import ast
import json
import re
from pathlib import Path

import pandas as pd


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "github_repository_evidence.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. TECHNICAL SKILL KEYWORDS
# ==========================================

SKILL_PATTERNS = {
    "Linux": [
        "linux", "linux kernel", "linux operating system"
    ],

    "Kernel Development": [
        "kernel development", "kernel hacking",
        "kernel internals", "kernel subsystem"
    ],

    "Operating Systems": [
        "operating system", "system calls",
        "process management"
    ],

    "Systems Programming": [
        "systems programming", "low-level programming",
        "memory management"
    ],

    "Networking": [
        "networking", "network driver",
        "tcp/ip", "network protocol"
    ],

    "Cybersecurity": [
        "cybersecurity", "security hardening",
        "vulnerability analysis", "security features"
    ],

    "Device Drivers": [
        "device driver", "device drivers",
        "driver development", "driver api"
    ],

    "Build Systems": [
        "build system", "build systems",
        "makefile", "cmake", "kbuild"
    ],

    "Git": [
        "git", "git configuration",
        "version control", "git repository"
    ],

    "Debugging": [
        "debugging", "debugger",
        "bug fixing", "troubleshooting"
    ],

    "Testing": [
        "unit testing", "integration testing",
        "test framework", "automated testing"
    ],

    "Concurrency": [
        "concurrency", "parallel processing",
        "thread synchronization"
    ],

    "Memory Management": [
        "memory management", "memory allocation",
        "memory leak"
    ],

    "Embedded Systems": [
        "embedded systems", "microcontroller",
        "firmware"
    ],

    "Rust": [
        "rust programming", "rust language"
    ],

    "Python": [
        "python programming", "python script"
    ]
}


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def safe_parse(value, default):
    """
    Convert string representations of Python
    dictionaries and lists into actual objects.
    """

    if pd.isna(value):
        return default

    if isinstance(value, (dict, list)):
        return value

    try:
        return ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return default


def safe_text(value):
    """
    Safely convert a dataset value into text.
    """

    if pd.isna(value):
        return ""

    return str(value).lower()


def contains_keyword(text, keyword):
    """
    Check for a keyword without accidentally
    matching it inside unrelated words.
    """

    pattern = (
        r"(?<![a-zA-Z0-9_])"
        + re.escape(keyword)
        + r"(?![a-zA-Z0-9_])"
    )

    return bool(re.search(pattern, text, re.IGNORECASE))


def get_evidence_strength(repository_count, source_count):
    """
    Estimate how much supporting evidence exists.

    This is an evidence classification,
    not a measurement of actual proficiency.
    """

    if repository_count >= 3:
        return "Strong"

    if repository_count >= 2 or source_count >= 2:
        return "Moderate"

    return "Preliminary"


# ==========================================
# 4. MAIN SKILL EXTRACTION FUNCTION
# ==========================================

def extract_skills():

    print("\n" + "=" * 45)
    print("       PROOFPATH AI")
    print("       SKILL EXTRACTION ENGINE")
    print("=" * 45)

    # Load collected GitHub evidence

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print(f"\nRepositories loaded: {len(df)}")

    required_columns = [
        "repository",
        "readme_content",
        "languages",
        "top_level_files",
        "recent_commit_messages"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Stores evidence for every skill/repository pair

    evidence = {}

    def add_evidence(skill, repository, source, language_bytes=0):

        if skill not in evidence:
            evidence[skill] = {}

        if repository not in evidence[skill]:
            evidence[skill][repository] = {
                "sources": set(),
                "language_bytes": 0
            }

        evidence[skill][repository]["sources"].add(source)

        evidence[skill][repository]["language_bytes"] += (
            language_bytes
        )

    # ======================================
    # 5. PROCESS EACH REPOSITORY
    # ======================================

    for _, row in df.iterrows():

        repository = str(row["repository"])

        print(f"\nAnalyzing: {repository}")

        readme = safe_text(row["readme_content"])

        languages = safe_parse(
            row["languages"], {}
        )

        files = safe_parse(
            row["top_level_files"], []
        )

        commits = safe_parse(
            row["recent_commit_messages"], []
        )

        # ----------------------------------
        # A. PROGRAMMING LANGUAGE EVIDENCE
        # ----------------------------------

        if isinstance(languages, dict):

            for language, byte_count in languages.items():

                try:
                    byte_count = int(byte_count)
                except (ValueError, TypeError):
                    continue

                if byte_count > 0:
                    add_evidence(
                        str(language),
                        repository,
                        "GitHub language statistics",
                        byte_count
                    )

        # ----------------------------------
        # B. README KEYWORD ANALYSIS
        # ----------------------------------

        for skill, keywords in SKILL_PATTERNS.items():

            for keyword in keywords:

                if contains_keyword(readme, keyword):

                    add_evidence(
                        skill,
                        repository,
                        "README documentation"
                    )

                    break

        # ----------------------------------
        # C. FILE STRUCTURE ANALYSIS
        # ----------------------------------

        file_text = " ".join(
            str(item).lower() for item in files
        )

        for skill, keywords in SKILL_PATTERNS.items():

            for keyword in keywords:

                if contains_keyword(file_text, keyword):

                    add_evidence(
                        skill,
                        repository,
                        "Repository files"
                    )

                    break

        # ----------------------------------
        # D. COMMIT MESSAGE ANALYSIS
        # ----------------------------------

        if isinstance(commits, list):
            commit_text = " ".join(
                str(message).lower()
                for message in commits
            )
        else:
            commit_text = str(commits).lower()

        for skill, keywords in SKILL_PATTERNS.items():

            for keyword in keywords:

                if contains_keyword(commit_text, keyword):

                    add_evidence(
                        skill,
                        repository,
                        "Commit messages"
                    )

                    break

    # ======================================
    # 6. BUILD REPOSITORY-LEVEL RESULTS
    # ======================================

    repository_results = []

    for skill, repositories in evidence.items():

        for repository, details in repositories.items():

            sources = sorted(details["sources"])

            repository_results.append({

                "skill": skill,

                "repository": repository,

                "evidence_sources": ", ".join(sources),

                "source_count": len(sources),

                "language_bytes": details["language_bytes"],

                "evidence_strength": get_evidence_strength(
                    1, len(sources)
                )
            })

    repository_df = pd.DataFrame(repository_results)

    # ======================================
    # 7. BUILD OVERALL SKILL PROFILES
    # ======================================

    profile_results = []

    for skill, repositories in evidence.items():

        all_repositories = list(repositories.keys())

        all_sources = set()

        total_bytes = 0

        for details in repositories.values():

            all_sources.update(details["sources"])

            total_bytes += details["language_bytes"]

        profile_results.append({

            "skill": skill,

            "repository_count": len(all_repositories),

            "repositories": ", ".join(all_repositories),

            "evidence_sources": ", ".join(
                sorted(all_sources)
            ),

            "source_count": len(all_sources),

            "language_bytes": total_bytes,

            "evidence_strength": get_evidence_strength(
                len(all_repositories),
                len(all_sources)
            )
        })

    profile_df = pd.DataFrame(profile_results)

    # Sort by supporting repository count

    if not profile_df.empty:

        profile_df = profile_df.sort_values(
            by=["repository_count", "source_count"],
            ascending=False
        )

    # ======================================
    # 8. SAVE RESULTS
    # ======================================

    evidence_csv = OUTPUT_DIR / "skill_evidence.csv"

    profile_csv = OUTPUT_DIR / "skill_profiles.csv"

    profile_json = OUTPUT_DIR / "skill_profiles.json"

    repository_df.to_csv(
        evidence_csv,
        index=False,
        encoding="utf-8-sig"
    )

    profile_df.to_csv(
        profile_csv,
        index=False,
        encoding="utf-8-sig"
    )

    profile_df.to_json(
        profile_json,
        orient="records",
        indent=4,
        force_ascii=False
    )

    # ======================================
    # 9. DISPLAY RESULTS
    # ======================================

    print("\n" + "=" * 45)
    print("       EXTRACTED SKILL PROFILES")
    print("=" * 45)

    if not profile_df.empty:

        print(
            profile_df[
                [
                    "skill",
                    "repository_count",
                    "evidence_strength"
                ]
            ].to_string(index=False)
        )

    else:

        print("No technical skills were identified.")

    print("\n" + "=" * 45)
    print("       OUTPUT FILES SAVED")
    print("=" * 45)

    print(f"\nSkill evidence: {evidence_csv}")

    print(f"Skill profiles: {profile_csv}")

    print(f"JSON profiles: {profile_json}")

    print("\nSKILL EXTRACTION COMPLETED SUCCESSFULLY!")


# ==========================================
# 10. EXECUTE PROGRAM
# ==========================================

if __name__ == "__main__":

    try:
        extract_skills()

    except Exception as error:

        print("\nERROR:", error)
