
# ============================================================
# PROOFPATH AI
# GitHub Repository Data Collector
# ============================================================

# 1. Import required libraries

import requests
import json
import pandas as pd

from pathlib import Path


# 2. GitHub API configuration

GITHUB_API_URL = "https://api.github.com"


# 3. Fetch public repositories from GitHub

def fetch_public_repositories(username):
    """
    Fetch public repositories belonging to a GitHub user.
    """

    username = username.strip()

    if not username:
        raise ValueError("GitHub username cannot be empty.")

    url = f"{GITHUB_API_URL}/users/{username}/repos"

    params = {
        "per_page": 100,
        "sort": "updated",
        "type": "owner"
    }

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "ProofPath-AI"
    }

    print("\nConnecting to GitHub API...")

    response = requests.get(
        url,
        params=params,
        headers=headers,
        timeout=20
    )

    if response.status_code == 404:
        raise ValueError("GitHub user not found.")

    if response.status_code == 403:
        raise RuntimeError(
            "GitHub API rate limit reached or access restricted."
        )

    response.raise_for_status()

    repositories = response.json()

    collected_data = []

    for repo in repositories:

        repository = {
            "name": repo["name"],
            "full_name": repo["full_name"],
            "description": repo["description"],
            "url": repo["html_url"],
            "language": repo["language"],
            "stars": repo["stargazers_count"],
            "forks": repo["forks_count"],
            "created_at": repo["created_at"],
            "updated_at": repo["updated_at"],
            "default_branch": repo["default_branch"],
            "is_fork": repo["fork"],
            "is_archived": repo["archived"]
        }

        collected_data.append(repository)

    return collected_data


# 4. Save collected data as JSON and CSV

def save_repositories(repositories):
    """
    Save collected GitHub repositories
    in JSON and CSV formats.
    """

    # Locate the main project directory

    project_root = Path(__file__).resolve().parents[2]

    # Create the raw data folder

    output_dir = project_root / "data" / "raw"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Define output file paths

    json_path = output_dir / "github_repositories.json"

    csv_path = output_dir / "github_repositories.csv"

    # Save data as JSON

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            repositories,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save data as CSV

    columns = [
        "name",
        "full_name",
        "description",
        "url",
        "language",
        "stars",
        "forks",
        "created_at",
        "updated_at",
        "default_branch",
        "is_fork",
        "is_archived"
    ]

    df = pd.DataFrame(
        repositories,
        columns=columns
    )

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nData saved successfully!")

    print("JSON file:", json_path)

    print("CSV file:", csv_path)


# 5. Main program execution

if __name__ == "__main__":

    print("\n===================================")
    print("       PROOFPATH AI")
    print("   GitHub Repository Analyzer")
    print("===================================")

    username = input("\nEnter GitHub username: ")

    try:

        # Fetch repository information

        repositories = fetch_public_repositories(username)

        # Save collected information

        save_repositories(repositories)

        # Display collection summary

        print(
            f"\nTotal repositories collected: "
            f"{len(repositories)}"
        )

        # Display first five repositories

        print("\nTOP 5 COLLECTED REPOSITORIES")

        for repo in repositories[:5]:

            print("\n-----------------------------------")

            print("Repository:", repo["name"])

            print("Language:", repo["language"])

            print("Stars:", repo["stars"])

            print("Forks:", repo["forks"])

            print("Description:", repo["description"])

            print("URL:", repo["url"])

        print("\n===================================")

        print("PROOFPATH AI COLLECTION COMPLETED")

        print("===================================")

    except (
        ValueError,
        RuntimeError,
        requests.exceptions.RequestException
    ) as error:

        print("\nError:", error)
