
import os
import json
import time
import requests
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "github_repositories_cleaned.csv"
)

OUTPUT_JSON = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "github_repository_evidence.json"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "github_repository_evidence.csv"
)

load_dotenv(PROJECT_ROOT / ".env")

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

BASE_URL = "https://api.github.com"

HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
}

if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"


session = requests.Session()
session.headers.update(HEADERS)


# ============================================================
# 2. API REQUEST HANDLER
# ============================================================

def make_request(url, accept=None):

    headers = {}

    if accept:
        headers["Accept"] = accept

    transient_retries = 0
    rate_limit_waits = 0

    while True:

        try:

            response = session.get(
                url,
                headers=headers,
                timeout=30
            )

        except requests.exceptions.RequestException as error:

            if transient_retries < 3:

                transient_retries += 1

                wait = 2 ** transient_retries

                print(
                    f"Network error. Retrying in {wait}s..."
                )

                time.sleep(wait)
                continue

            return None, str(error)

        # Resource not available

        if response.status_code == 404:
            return None, None

        # GitHub rate-limit handling

        if response.status_code in (403, 429):

            remaining = response.headers.get(
                "X-RateLimit-Remaining"
            )

            reset = response.headers.get(
                "X-RateLimit-Reset"
            )

            retry_after = response.headers.get(
                "Retry-After"
            )

            is_primary_limit = (
                remaining == "0"
                or "rate limit exceeded"
                in response.text.lower()
            )

            if is_primary_limit and rate_limit_waits < 2:

                rate_limit_waits += 1

                try:

                    wait = max(
                        1,
                        int(reset) - int(time.time()) + 3
                    )

                except (TypeError, ValueError):

                    wait = 60

                print(
                    f"GitHub rate limit reached. "
                    f"Waiting {wait} seconds..."
                )

                time.sleep(wait)
                continue

            if retry_after and transient_retries < 3:

                transient_retries += 1

                wait = min(
                    int(retry_after),
                    120
                )

                print(
                    f"Secondary rate limit. "
                    f"Retrying in {wait} seconds..."
                )

                time.sleep(wait)
                continue

            return (
                None,
                f"GitHub API error {response.status_code}: "
                f"{response.text[:300]}"
            )

        # Retry temporary server errors

        if response.status_code >= 500:

            if transient_retries < 3:

                transient_retries += 1

                time.sleep(2 ** transient_retries)
                continue

            return (
                None,
                f"GitHub server error: {response.status_code}"
            )

        try:

            response.raise_for_status()

            return response, None

        except requests.exceptions.RequestException as error:

            return None, str(error)


# ============================================================
# 3. FETCH JSON DATA
# ============================================================

def fetch_json(url):

    response, error = make_request(url)

    if error or response is None:
        return None, error

    try:

        return response.json(), None

    except ValueError:

        return None, "Invalid JSON response"


# ============================================================
# 4. FETCH README
# ============================================================

def fetch_readme(full_name):

    url = f"{BASE_URL}/repos/{full_name}/readme"

    response, error = make_request(
        url,
        accept="application/vnd.github.raw+json"
    )

    if error or response is None:
        return None, error

    return response.text[:20000], None


# ============================================================
# 5. COLLECT REPOSITORY EVIDENCE
# ============================================================

def collect_repository_evidence(full_name):

    print(f"\nCollecting evidence: {full_name}")

    evidence = {

        "repository": full_name,

        "readme_available": False,

        "readme_content": None,

        "languages": {},

        "top_level_files": [],

        "recent_commit_count": 0,

        "latest_commit_date": None,

        "recent_commit_messages": [],

        "api_errors": []

    }

    # README COLLECTION

    readme, error = fetch_readme(full_name)

    if error:

        evidence["api_errors"].append(
            f"README: {error}"
        )

    elif readme:

        evidence["readme_available"] = True

        evidence["readme_content"] = readme

        print("README collected successfully.")

    else:

        print("README not available.")

    time.sleep(0.3)

    # LANGUAGE COLLECTION

    languages_url = (
        f"{BASE_URL}/repos/{full_name}/languages"
    )

    languages, error = fetch_json(languages_url)

    if error:

        evidence["api_errors"].append(
            f"Languages: {error}"
        )

    elif isinstance(languages, dict):

        evidence["languages"] = languages

        print("Programming languages collected.")

    time.sleep(0.3)

    # REPOSITORY STRUCTURE

    contents_url = (
        f"{BASE_URL}/repos/{full_name}/contents"
    )

    contents, error = fetch_json(contents_url)

    if error:

        evidence["api_errors"].append(
            f"Contents: {error}"
        )

    elif isinstance(contents, list):

        evidence["top_level_files"] = [
            item["name"]
            for item in contents
            if "name" in item
        ]

        print("Repository structure collected.")

    time.sleep(0.3)

    # RECENT COMMITS

    commits_url = (
        f"{BASE_URL}/repos/{full_name}/commits?per_page=5"
    )

    commits, error = fetch_json(commits_url)

    if error:

        evidence["api_errors"].append(
            f"Commits: {error}"
        )

    elif isinstance(commits, list):

        evidence["recent_commit_count"] = len(commits)

        for commit in commits:

            commit_data = commit.get(
                "commit", {}
            )

            message = commit_data.get(
                "message", ""
            )

            author_data = commit_data.get(
                "author", {}
            ) or {}

            date = author_data.get("date")

            evidence["recent_commit_messages"].append(
                message
            )

            if evidence["latest_commit_date"] is None:
                evidence["latest_commit_date"] = date

        print("Commit activity collected.")

    if evidence["api_errors"]:

        print(
            "Repository collected with API warnings:",
            len(evidence["api_errors"])
        )

    else:

        print("Evidence collection completed successfully.")

    return evidence


# ============================================================
# 6. SAVE DATA INCREMENTALLY
# ============================================================

def save_evidence(all_evidence):

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save JSON

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_evidence,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save CSV

    evidence_df = pd.DataFrame(all_evidence)

    evidence_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    print("\n======================================")
    print("             PROOFPATH AI")
    print("       GITHUB EVIDENCE EXTRACTION")
    print("======================================")

    if not GITHUB_TOKEN:

        print(
            "\nWARNING: No GitHub token detected."
        )

        print(
            "Unauthenticated API rate limits may apply."
        )

    else:

        print("\nGitHub authentication token detected.")

    # Check input file

    if not INPUT_FILE.exists():

        print("\nERROR: Cleaned dataset not found.")

        return

    # Load repositories

    df = pd.read_csv(INPUT_FILE)

    if "full_name" not in df.columns:

        print("ERROR: full_name column is missing.")

        return

    repositories = (
        df["full_name"]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda x: x != ""]
        .drop_duplicates()
        .tolist()
    )

    print(
        f"\nTotal repositories: {len(repositories)}"
    )

    all_evidence = []

    # Process every repository

    for index, repo in enumerate(
        repositories,
        start=1
    ):

        print("\n--------------------------------------")

        print(
            f"Repository {index}/{len(repositories)}"
        )

        print("--------------------------------------")

        try:

            evidence = collect_repository_evidence(
                repo
            )

        except Exception as error:

            print(
                f"Unexpected error for {repo}: {error}"
            )

            evidence = {
                "repository": repo,
                "readme_available": False,
                "readme_content": None,
                "languages": {},
                "top_level_files": [],
                "recent_commit_count": 0,
                "latest_commit_date": None,
                "recent_commit_messages": [],
                "api_errors": [
                    f"Unexpected error: {error}"
                ]
            }

        # Always retain the repository record

        all_evidence.append(evidence)

        # Save after each repository

        save_evidence(all_evidence)

        print(
            f"Progress: {len(all_evidence)}/{len(repositories)}"
        )

        time.sleep(0.5)

    # ========================================================
    # 8. FINAL SUMMARY
    # ========================================================

    print("\n======================================")

    print("       PROOFPATH AI SUMMARY")

    print("======================================")

    successful = sum(
        len(item["api_errors"]) == 0
        for item in all_evidence
    )

    failed_or_partial = (
        len(all_evidence) - successful
    )

    print(
        "Repositories processed:",
        len(all_evidence)
    )

    print(
        "Repositories without API errors:",
        successful
    )

    print(
        "Repositories with API errors:",
        failed_or_partial
    )

    print(
        "README files found:",
        sum(
            item["readme_available"]
            for item in all_evidence
        )
    )

    print(
        "Repositories with languages:",
        sum(
            bool(item["languages"])
            for item in all_evidence
        )
    )

    print(
        "Repositories with commit data:",
        sum(
            item["recent_commit_count"] > 0
            for item in all_evidence
        )
    )

    print("\nOUTPUT FILES:")

    print(OUTPUT_JSON)

    print(OUTPUT_CSV)

    print("\nGITHUB EVIDENCE COLLECTION COMPLETED!")

    if len(all_evidence) == len(repositories):

        print(
            "\nAll repository records have been processed."
        )

    else:

        print(
            "\nWARNING: Some repository records are missing."
        )


if __name__ == "__main__":

    main()

