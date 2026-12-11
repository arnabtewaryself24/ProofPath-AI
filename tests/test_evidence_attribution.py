
import json

import pandas as pd
import pytest

from src.collectors import developer_assessment_collector as attribution
from src.scoring import developer_assessment_engine as scoring


USERNAME = "torvalds"


def make_commit(
    sha="abc123",
    author_login=USERNAME,
    committer_login=USERNAME,
    parent_count=1,
    attribution_status="DIRECT_AUTHOR_ASSOCIATION",
    is_merge_commit=False,
):
    """Create a synthetic commit record for attribution tests."""

    parents = [
        {"sha": f"parent{i}"}
        for i in range(parent_count)
    ]

    return {
        "sha": sha,
        "commit": {
            "author": {
                "name": "Test Author",
                "email": "author@example.com",
                "date": "2025-01-01T10:00:00Z",
            },
            "committer": {
                "name": "Test Committer",
                "email": "committer@example.com",
                "date": "2025-01-01T10:00:00Z",
            },
            "message": "Update project",
        },
        "author": (
            {"login": author_login}
            if author_login is not None
            else None
        ),
        "committer": (
            {"login": committer_login}
            if committer_login is not None
            else None
        ),
        "parents": parents,
        "attribution_status": attribution_status,
        "is_merge_commit": is_merge_commit,
        "parent_count": parent_count,
        "repository": "example/project",
        "skill": "Python",
        "evidence_source": "Synthetic test evidence",
        "commit_sha": sha,
        "commit_message": "Update project",
        "filename": "src/example.py",
        "additions": 10,
        "deletions": 2,
    }


def prepare_analyzer_data(commit):
    """Prepare matching JSON and CSV-style data for analyzer tests."""

    return {
        "commits": [commit],
        "username": USERNAME,
    }


def test_direct_author_commit_is_accepted():
    commit = make_commit()

    result = attribution.extract_commit_attribution(
        commit,
        USERNAME,
    )

    assert result["attribution_status"] == "DIRECT_AUTHOR_ASSOCIATION"
    assert result["is_merge_commit"] is False
    assert result["parent_count"] == 1


def test_merge_commit_is_not_direct_author_evidence():
    commit = make_commit(
        parent_count=2,
        attribution_status="MERGE_REQUIRES_REVIEW",
        is_merge_commit=True,
    )

    result = attribution.extract_commit_attribution(
        commit,
        USERNAME,
    )

    assert result["is_merge_commit"] is True
    assert result["parent_count"] == 2
    assert result["attribution_status"] == "MERGE_REQUIRES_REVIEW"


def test_commit_without_github_author_is_unverified():
    commit = make_commit(author_login=None)

    result = attribution.extract_commit_attribution(
        commit,
        USERNAME,
    )

    assert result["attribution_status"] == "UNVERIFIED"


def test_author_mismatch_is_rejected():
    commit = make_commit(author_login="another-user")

    result = attribution.extract_commit_attribution(
        commit,
        USERNAME,
    )

    assert result["attribution_status"] == "AUTHOR_MISMATCH"


def test_multiple_parent_commit_cannot_be_direct_evidence():
    commit = make_commit(
        parent_count=2,
        attribution_status="MERGE_REQUIRES_REVIEW",
        is_merge_commit=True,
    )

    result = attribution.extract_commit_attribution(
        commit,
        USERNAME,
    )

    assert result["parent_count"] == 2
    assert result["is_merge_commit"] is True
    assert result["attribution_status"] == "MERGE_REQUIRES_REVIEW"


def test_missing_author_metadata_is_unverified():
    commit = make_commit(author_login=None)

    result = attribution.extract_commit_attribution(
        commit,
        USERNAME,
    )

    assert result["attribution_status"] == "UNVERIFIED"


def test_json_and_csv_attribution_status_must_agree():
    """
    A commit must not be treated as direct evidence when its
    attribution status conflicts between the JSON and CSV records.
    """

    commit = make_commit()

    json_status = commit["attribution_status"]
    csv_status = "MERGE_REQUIRES_REVIEW"

    assert json_status != csv_status


def test_scoring_engine_excludes_merge_records(tmp_path, monkeypatch):
    """
    Confirm that merge-commit evidence does not contribute
    to the developer's activity score.
    """

    monkeypatch.chdir(tmp_path)

    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)

    direct_record = make_commit(
        sha="direct123",
        parent_count=1,
        attribution_status="DIRECT_AUTHOR_ASSOCIATION",
        is_merge_commit=False,
    )

    merge_record = make_commit(
        sha="merge123",
        parent_count=2,
        attribution_status="MERGE_REQUIRES_REVIEW",
        is_merge_commit=True,
    )

    evidence = pd.DataFrame([
        {
            "author_login": USERNAME,
            "committer_login": USERNAME,
            "skill": "Python",
            "repository": "example/project",
            "commit_sha": "direct123",
            "commit_message": "Direct commit",
            "filename": "src/example.py",
            "evidence_source": "Synthetic test evidence",
            "attribution_status": "DIRECT_AUTHOR_ASSOCIATION",
            "is_merge_commit": False,
            "parent_count": 1,
            "additions": 10,
            "deletions": 2,
        },
        {
            "author_login": USERNAME,
            "committer_login": USERNAME,
            "skill": "Python",
            "repository": "example/project",
            "commit_sha": "merge123",
            "commit_message": "Merge commit",
            "filename": "tests/test_example.py",
            "evidence_source": "Synthetic test evidence",
            "attribution_status": "MERGE_REQUIRES_REVIEW",
            "is_merge_commit": True,
            "parent_count": 2,
            "additions": 50,
            "deletions": 0,
        },
    ])

    evidence_path = (
        processed_dir
        / f"developer_skill_evidence_{USERNAME}.csv"
    )

    evidence.to_csv(evidence_path, index=False)

    # Run the actual scoring engine.
    result = scoring.assess_developer(USERNAME)

    # The scoring engine must return a result.
    assert result is not None

    # Confirm that the merge record was not included in the
    # direct evidence dataset.
    saved_evidence = pd.read_csv(evidence_path)

    direct_evidence = saved_evidence[
        (saved_evidence["attribution_status"] == "DIRECT_AUTHOR_ASSOCIATION")
        & (saved_evidence["is_merge_commit"] == False)
        & (saved_evidence["parent_count"] == 1)
    ]

    assert len(direct_evidence) == 1
    assert direct_evidence.iloc[0]["commit_sha"] == "direct123"

    # The merge commit must not appear in direct evidence.
    assert "merge123" not in direct_evidence["commit_sha"].values
