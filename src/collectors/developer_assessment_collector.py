
import os
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import requests
import pandas as pd

from dotenv import load_dotenv


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
# 2. GITHUB API REQUEST
# ============================================================

def github_get(endpoint, params=None):

    url = f"{BASE_URL}{endpoint}"

    response = session.get(
        url,
        params=params,
        timeout=25
    )

    if response.status_code == 404:
        return None

    if response.status_code in (403, 429):

        remaining = response.headers.get(
            "X-RateLimit-Remaining"
        )

        if remaining == "0" or response.status_code == 429:
            raise RuntimeError(
                "GitHub API rate limit reached."
            )

    response.raise_for_status()

    return response.json()


# ============================================================
# 3. DEVELOPER PROFILE
# ============================================================

def fetch_user_profile(username):

    print(f"\nFetching developer profile: {username}")

    profile = github_get(
        f"/users/{username}"
    )

    if profile is None:
        raise ValueError(
            f"GitHub user '{username}' was not found."
        )

    return {
        "username": profile.get("login"),
        "name": profile.get("name"),
        "bio": profile.get("bio"),
        "company": profile.get("company"),
        "location": profile.get("location"),
        "public_repositories": profile.get("public_repos"),
        "followers": profile.get("followers"),
        "following": profile.get("following"),
        "profile_url": profile.get("html_url"),
        "created_at": profile.get("created_at")
    }


# ============================================================
# 4. DEVELOPER PUBLIC REPOSITORIES
# ============================================================

def fetch_user_repositories(username):

    print("\nCollecting public repositories...")

    repositories = github_get(
        f"/users/{username}/repos",
        params={
            "type": "all",
            "sort": "pushed",
            "direction": "desc",
            "per_page": 100,
            "page": 1
        }
    )

    if not repositories:
        return []

    results = []

    for repo in repositories[:25]:

        results.append({

            "repository": repo.get("full_name"),

            "description": repo.get("description"),

            "language": repo.get("language"),

            "stars": repo.get("stargazers_count"),

            "forks": repo.get("forks_count"),

            "is_fork": repo.get("fork"),

            "updated_at": repo.get("updated_at"),

            "repository_url": repo.get("html_url")

        })

    print("Repositories collected:", len(results))

    return results


# ============================================================
# 5. COMMIT ATTRIBUTION METADATA
# ============================================================

def extract_commit_attribution(detail, username):

    """
    Extract commit authorship and parent information.

    A GitHub author association is not conclusive proof
    that a developer independently wrote every changed line.

    Merge commits are retained for further investigation.
    They are not automatically treated as direct contributions.
    """

    commit_data = detail.get("commit", {}) or {}

    author_data = commit_data.get("author", {}) or {}

    committer_data = commit_data.get("committer", {}) or {}

    github_author = detail.get("author") or {}

    github_committer = detail.get("committer") or {}

    parents = detail.get("parents", []) or []

    parent_shas = [
        parent.get("sha")
        for parent in parents
        if parent.get("sha")
    ]

    parent_count = len(parent_shas)

    is_merge_commit = parent_count > 1

    author_login = github_author.get("login")

    committer_login = github_committer.get("login")

    if not author_login:
        attribution_status = "UNVERIFIED"

    elif author_login.lower() != username.lower():
        attribution_status = "AUTHOR_MISMATCH"

    elif is_merge_commit:
        attribution_status = "MERGE_REQUIRES_REVIEW"

    elif parent_count == 1:
        attribution_status = "DIRECT_AUTHOR_ASSOCIATION"

    else:
        attribution_status = "UNVERIFIED"

    return {

        "github_author_login": author_login,

        "github_committer_login": committer_login,

        "commit_author_name": author_data.get("name"),

        "commit_author_email": author_data.get("email"),

        "commit_committer_name": committer_data.get("name"),

        "commit_committer_email": committer_data.get("email"),

        "parent_count": parent_count,

        "parent_shas": parent_shas,

        "is_merge_commit": is_merge_commit,

        "attribution_status": attribution_status

    }


# ============================================================
# 6. DEVELOPER COMMIT EVIDENCE
# ============================================================

def fetch_user_commits(username, max_commits=25):

    print("\nSearching for developer contributions...")

    search_result = github_get(
        "/search/commits",
        params={
            "q": f"author:{username}",
            "per_page": 100,
            "page": 1
        }
    )

    if not search_result:
        return []

    commits = search_result.get("items", [])

    evidence_records = []

    for item in commits:

        author = item.get("author") or {}

        author_login = author.get("login")

        # Keep only commits associated with
        # the requested GitHub account.

        if not author_login:
            continue

        if author_login.lower() != username.lower():
            continue

        repository = item.get(
            "repository", {}
        ).get("full_name")

        sha = item.get("sha")

        if not repository or not sha:
            continue

        print(f"Inspecting commit: {repository}")

        detail = github_get(
            f"/repos/{repository}/commits/{sha}"
        )

        if detail is None:
            continue

        commit_data = detail.get("commit", {}) or {}

        author_data = commit_data.get(
            "author", {}
        ) or {}

        attribution = extract_commit_attribution(
            detail,
            username
        )

        files = detail.get("files", []) or []

        changed_files = []

        for file in files:

            filename = file.get("filename", "")

            changed_files.append({

                "filename": filename,

                "extension": Path(filename).suffix.lower(),

                "status": file.get("status"),

                "additions": file.get("additions", 0),

                "deletions": file.get("deletions", 0),

                "changes": file.get("changes", 0)

            })

        evidence_records.append({

            "developer": username,

            "github_author_login": author_login,

            "repository": repository,

            "commit_sha": sha,

            "commit_message": commit_data.get(
                "message", ""
            )[:500],

            "commit_date": author_data.get("date"),

            "commit_url": item.get("html_url"),

            **attribution,

            "changed_files": changed_files,

            "changed_file_count": len(changed_files)

        })

        if len(evidence_records) >= max_commits:
            break

    print(
        "Author-associated commits collected:",
        len(evidence_records)
    )

    direct_count = sum(
        1 for item in evidence_records
        if item["attribution_status"]
        == "DIRECT_AUTHOR_ASSOCIATION"
    )

    merge_count = sum(
        1 for item in evidence_records
        if item["is_merge_commit"]
    )

    unverified_count = sum(
        1 for item in evidence_records
        if item["attribution_status"]
        == "UNVERIFIED"
    )

    print("Direct author-associated commits:", direct_count)

    print("Merge commits requiring review:", merge_count)

    print("Unverified commits:", unverified_count)

    return evidence_records


# ============================================================
# 7. COMPLETE DEVELOPER ASSESSMENT
# ============================================================

def assess_developer(username):

    print("\n====================================")
    print("       PROOFPATH AI")
    print("    DEVELOPER ASSESSMENT")
    print("====================================")

    profile = fetch_user_profile(username)

    repositories = fetch_user_repositories(
        username
    )

    commits = fetch_user_commits(
        username
    )

    result = {

        "assessment_type": "developer",

        "developer": profile,

        "repositories": repositories,

        "repository_count": len(repositories),

        "author_associated_commits": commits,

        "commit_count": len(commits),

        "direct_author_association_count": sum(
            1 for item in commits
            if item["attribution_status"]
            == "DIRECT_AUTHOR_ASSOCIATION"
        ),

        "merge_review_count": sum(
            1 for item in commits
            if item["is_merge_commit"]
        ),

        "unverified_commit_count": sum(
            1 for item in commits
            if item["attribution_status"]
            == "UNVERIFIED"
        ),

        "assessment_limitations": [

            "Only publicly accessible repositories are assessed.",

            "Repository languages are contextual evidence, not proof of individual authorship.",

            "Commit author association does not independently establish technical competence.",

            "GitHub commit search is not a complete history of every contribution.",

            "Merge commits require further investigation before attributing changed files to an individual.",

            "Non-merge commits are classified as direct author associations, not conclusive proof of independent authorship."

        ]

    }

    output_file = (
        OUTPUT_DIR /
        f"developer_assessment_{username}.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Create one CSV row per changed file.

    rows = []

    for commit in commits:

        for changed_file in commit["changed_files"]:

            rows.append({

                "developer": username,

                "github_author_login": commit[
                    "github_author_login"
                ],

                "github_committer_login": commit[
                    "github_committer_login"
                ],

                "repository": commit["repository"],

                "commit_sha": commit["commit_sha"],

                "commit_date": commit["commit_date"],

                "commit_message": commit["commit_message"],

                "parent_count": commit["parent_count"],

                "parent_shas": json.dumps(
                    commit["parent_shas"]
                ),

                "is_merge_commit": commit["is_merge_commit"],

                "attribution_status": commit[
                    "attribution_status"
                ],

                **changed_file

            })

    csv_columns = [

        "developer",

        "github_author_login",

        "github_committer_login",

        "repository",

        "commit_sha",

        "commit_date",

        "commit_message",

        "parent_count",

        "parent_shas",

        "is_merge_commit",

        "attribution_status",

        "filename",

        "extension",

        "status",

        "additions",

        "deletions",

        "changes"

    ]

    evidence_df = pd.DataFrame(
        rows,
        columns=csv_columns
    )

    csv_file = (
        OUTPUT_DIR /
        f"developer_commit_evidence_{username}.csv"
    )

    evidence_df.to_csv(
        csv_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDEVELOPER ASSESSMENT SUMMARY")

    print("Username:", username)

    print("Repositories:", len(repositories))

    print("Author-associated commits:", len(commits))

    print(
        "Direct author associations:",
        result["direct_author_association_count"]
    )

    print(
        "Merge commits requiring review:",
        result["merge_review_count"]
    )

    print(
        "Unverified commits:",
        result["unverified_commit_count"]
    )

    print("Changed-file records:", len(rows))

    print("\nJSON saved:", output_file)

    print("CSV saved:", csv_file)

    return result


# ============================================================
# 8. REPOSITORY URL VALIDATION
# ============================================================

def parse_repository_url(repository_url):

    parsed = urlparse(repository_url.strip())

    if parsed.netloc.lower() not in (
        "github.com",
        "www.github.com"
    ):
        raise ValueError(
            "Please provide a valid GitHub repository URL."
        )

    parts = [
        part for part in parsed.path.strip("/").split("/")
        if part
    ]

    if len(parts) != 2:
        raise ValueError(
            "URL must have the format: "
            "https://github.com/owner/repository"
        )

    owner, repository = parts

    repository = re.sub(
        r"\.git$",
        "",
        repository,
        flags=re.IGNORECASE
    )

    return owner, repository


# ============================================================
# 9. REPOSITORY ASSESSMENT
# ============================================================

def fetch_repository_assessment(repository_url):

    owner, repository = parse_repository_url(
        repository_url
    )

    full_name = f"{owner}/{repository}"

    print("\n====================================")
    print("       PROOFPATH AI")
    print("    REPOSITORY ASSESSMENT")
    print("====================================")

    repo_data = github_get(
        f"/repos/{full_name}"
    )

    if repo_data is None:
        raise ValueError(
            "Repository not found or not publicly accessible."
        )

    languages = github_get(
        f"/repos/{full_name}/languages"
    ) or {}

    contents = github_get(
        f"/repos/{full_name}/contents"
    ) or []

    commits = github_get(
        f"/repos/{full_name}/commits",
        params={"per_page": 10}
    ) or []

    result = {

        "assessment_type": "repository",

        "repository": full_name,

        "description": repo_data.get("description"),

        "owner": repo_data.get("owner", {}).get("login"),

        "stars": repo_data.get("stargazers_count"),

        "forks": repo_data.get("forks_count"),

        "is_fork": repo_data.get("fork"),

        "default_branch": repo_data.get("default_branch"),

        "created_at": repo_data.get("created_at"),

        "updated_at": repo_data.get("updated_at"),

        "languages": languages,

        "top_level_files": [

            item.get("name")

            for item in contents

            if isinstance(item, dict) and item.get("name")

        ],

        "recent_commits": [

            {

                "sha": item.get("sha"),

                "author_login": (
                    item.get("author") or {}
                ).get("login"),

                "message": item.get(
                    "commit", {}
                ).get("message", "")[:500],

                "date": item.get(
                    "commit", {}
                ).get("author", {}).get("date")

            }

            for item in commits

        ],

        "assessment_limitations": [

            "Repository-wide languages do not establish individual proficiency.",

            "Commit history alone does not prove technical competence.",

            "Only publicly accessible repository information is assessed."

        ]

    }

    output_file = (
        OUTPUT_DIR / "repository_assessment.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nREPOSITORY ASSESSMENT SUMMARY")

    print("Repository:", full_name)

    print("Languages:", list(languages.keys()))

    print("Top-level files:", len(result["top_level_files"]))

    print("Recent commits:", len(result["recent_commits"]))

    print("\nJSON saved:", output_file)

    return result


# ============================================================
# 10. MAIN APPLICATION
# ============================================================

def main():

    print("\n====================================")
    print("         PROOFPATH AI")
    print("   DEVELOPER ASSESSMENT ENGINE")
    print("====================================")

    print("\nSelect assessment mode:")

    print("1. Developer assessment")

    print("2. Repository assessment")

    choice = input("\nEnter choice (1/2): ").strip()

    try:

        if choice == "1":

            username = input(
                "Enter GitHub username: "
            ).strip()

            if not username:
                raise ValueError(
                    "GitHub username cannot be empty."
                )

            assess_developer(username)

        elif choice == "2":

            repository_url = input(
                "Enter GitHub repository URL: "
            ).strip()

            if not repository_url:
                raise ValueError(
                    "Repository URL cannot be empty."
                )

            fetch_repository_assessment(
                repository_url
            )

        else:

            print("Invalid choice. Select 1 or 2.")

            return

        print("\nASSESSMENT COMPLETED SUCCESSFULLY!")

    except (
        ValueError,
        RuntimeError,
        requests.exceptions.RequestException
    ) as error:

        print("\nASSESSMENT ERROR:", error)


if __name__ == "__main__":

    main()
