
"""
ProofPath AI — V1 vs V2 Diff Analyzer Comparison
Version: 1.0

Purpose:
    Compare the original and improved diff evidence analyzers
    using the same cached, file-level Git patches.

Inputs:
    data/processed/automated_review_results.csv
    data/processed/human_annotation_queue.csv
    data/processed/github_patch_cache/

Outputs:
    reports/ml/analyzer_comparison/
        analyzer_comparison.csv
        human_verified_comparison.csv
        comparison_audit.json

Safety:
    - Does not modify source datasets.
    - Does not modify human annotations.
    - Does not modify automated batch results.
    - Uses exact file-level patch matching.
    - Does not treat rule scores as probabilities.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.ml.diff_evidence_analyzer import (
    analyze_diff as analyze_v1,
)

from src.ml.diff_evidence_analyzer_v2 import (
    analyze_diff as analyze_v2,
    VERSION as V2_VERSION,
)


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

RESULTS_FILE = (
    ROOT / "data" / "processed" /
    "automated_review_results.csv"
)

QUEUE_FILE = (
    ROOT / "data" / "processed" /
    "human_annotation_queue.csv"
)

PATCH_CACHE = (
    ROOT / "data" / "processed" /
    "github_patch_cache"
)

OUTPUT_DIR = (
    ROOT / "reports" / "ml" /
    "analyzer_comparison"
)

COMPARISON_FILE = OUTPUT_DIR / "analyzer_comparison.csv"

HUMAN_COMPARISON_FILE = (
    OUTPUT_DIR / "human_verified_comparison.csv"
)

AUDIT_FILE = OUTPUT_DIR / "comparison_audit.json"


# ---------------------------------------------------------
# 2. GENERAL HELPERS
# ---------------------------------------------------------

def safe_text(value: Any) -> str:
    """Convert values safely into text."""

    if value is None:
        return ""

    if isinstance(value, (list, tuple)):
        return " ".join(safe_text(x) for x in value)

    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value).strip()


def normalize_path(value: Any) -> str:
    """Normalize a repository file path for exact comparison."""

    path = safe_text(value).replace("\\", "/").strip()

    while path.startswith("./"):
        path = path[2:]

    if path.startswith("a/") or path.startswith("b/"):
        path = path[2:]

    return path.strip("/").lower()


def normalize_domain(value: Any) -> str:
    return safe_text(value).strip().casefold()


def safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def json_safe(value: Any) -> Any:
    """Convert nested results into JSON-serializable values."""

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return safe_text(value)


# ---------------------------------------------------------
# 3. LOAD INPUT DATA
# ---------------------------------------------------------

def load_input_data():

    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Automated results file not found: {RESULTS_FILE}"
        )

    if not QUEUE_FILE.exists():
        raise FileNotFoundError(
            f"Annotation queue not found: {QUEUE_FILE}"
        )

    results = pd.read_csv(
        RESULTS_FILE,
        keep_default_na=False,
    )

    queue = pd.read_csv(
        QUEUE_FILE,
        keep_default_na=False,
    )

    required_result_columns = [
        "annotation_id",
        "repository",
        "commit_sha",
        "filename",
    ]

    required_queue_columns = [
        "annotation_id",
        "repository",
        "commit_sha",
        "filename",
        "annotation_status",
        "human_verified_domain",
    ]

    for column in required_result_columns:

        if column not in results.columns:
            raise ValueError(
                f"Missing column in automated results: {column}"
            )

    for column in required_queue_columns:

        if column not in queue.columns:
            raise ValueError(
                f"Missing column in annotation queue: {column}"
            )

    return results, queue


# ---------------------------------------------------------
# 4. PATCH CACHE ACCESS
# ---------------------------------------------------------

def get_patch_file(
    repository: str,
    commit_sha: str,
) -> Path | None:
    """
    Locate a cached commit patch.

    Expected structure:
        github_patch_cache/
            owner__repository/
                commit_sha.patch
    """

    repository_folder = safe_text(repository).replace("/", "__")

    patch_path = (
        PATCH_CACHE /
        repository_folder /
        f"{safe_text(commit_sha)}.patch"
    )

    if patch_path.exists():
        return patch_path

    return None


def read_patch_file(path: Path) -> str:

    return path.read_text(
        encoding="utf-8",
        errors="replace",
    )


# ---------------------------------------------------------
# 5. SPLIT MULTI-FILE GIT PATCHES
# ---------------------------------------------------------

def split_git_patch(patch_text: str) -> list[dict[str, Any]]:
    """
    Split a complete Git commit patch into individual file patches.

    A commit may modify several files. We must not pass the entire
    commit patch to a file-level comparison.
    """

    if not isinstance(patch_text, str):
        return []

    lines = patch_text.splitlines(keepends=True)

    sections = []
    current_lines = []
    current_old_path = None
    current_new_path = None

    header_pattern = re.compile(
        r"^diff --git a/(.*?) b/(.*?)\s*$"
    )

    for line in lines:

        match = header_pattern.match(line.rstrip("\r\n"))

        if match:

            if current_lines:
                sections.append({
                    "old_path": current_old_path,
                    "new_path": current_new_path,
                    "patch_text": "".join(current_lines),
                })

            current_lines = [line]
            current_old_path = match.group(1)
            current_new_path = match.group(2)

        elif current_lines:
            current_lines.append(line)

    if current_lines:
        sections.append({
            "old_path": current_old_path,
            "new_path": current_new_path,
            "patch_text": "".join(current_lines),
        })

    return sections


def match_file_patch(
    patch_text: str,
    filename: str,
) -> dict[str, Any] | None:
    """
    Find an exact file-level match.

    The destination path is preferred. The source path is also
    checked to support deleted or renamed files.
    """

    target = normalize_path(filename)

    if not target:
        return None

    sections = split_git_patch(patch_text)

    matches = []

    for section in sections:

        old_path = normalize_path(section["old_path"])
        new_path = normalize_path(section["new_path"])

        if target == new_path or target == old_path:
            matches.append(section)

    if len(matches) == 1:
        return matches[0]

    # Multiple exact matches are ambiguous; do not guess.
    return None


# ---------------------------------------------------------
# 6. ANALYZER OUTPUT NORMALIZATION
# ---------------------------------------------------------

def extract_analyzer_fields(result: dict[str, Any]) -> dict[str, Any]:

    primary = safe_text(
        result.get("primary_domain_suggestion")
    )

    ranked = result.get("ranked_domains", [])

    if not isinstance(ranked, list):
        ranked = []

    evidence_counts = result.get(
        "domain_evidence_counts", {}
    )

    if not isinstance(evidence_counts, dict):
        evidence_counts = {}

    alternatives = []

    for item in ranked[1:]:

        if isinstance(item, dict):
            alternatives.append({
                "domain": item.get("domain"),
                "score": item.get("score"),
            })

    return {
        "primary_domain": primary,
        "review_status": safe_text(
            result.get("review_status")
        ),
        "ranked_domains": ranked,
        "evidence_counts": evidence_counts,
        "alternatives": alternatives,
        "explanation": result.get("explanation", []),
        "evidence": result.get("evidence", {}),
        "changed_line_summary": result.get(
            "changed_line_summary", {}
        ),
    }


# ---------------------------------------------------------
# 7. RUN BOTH ANALYZERS
# ---------------------------------------------------------

def compare_single_patch(
    patch_text: str,
    filename: str,
) -> dict[str, Any]:

    result_v1 = analyze_v1(
        patch_text,
        filename,
    )

    result_v2 = analyze_v2(
        patch_text,
        filename,
    )

    v1 = extract_analyzer_fields(result_v1)
    v2 = extract_analyzer_fields(result_v2)

    domain_v1 = v1["primary_domain"]
    domain_v2 = v2["primary_domain"]

    if domain_v1 and domain_v2:
        agreement = (
            normalize_domain(domain_v1) ==
            normalize_domain(domain_v2)
        )
    else:
        agreement = None

    return {
        "v1_domain": domain_v1,
        "v2_domain": domain_v2,
        "domain_agreement": agreement,

        "v1_review_status": v1["review_status"],
        "v2_review_status": v2["review_status"],

        "v1_evidence_counts": json_safe(
            v1["evidence_counts"]
        ),

        "v2_evidence_counts": json_safe(
            v2["evidence_counts"]
        ),

        "v1_ranked_domains": json_safe(
            v1["ranked_domains"]
        ),

        "v2_ranked_domains": json_safe(
            v2["ranked_domains"]
        ),

        "v1_alternatives": json_safe(
            v1["alternatives"]
        ),

        "v2_alternatives": json_safe(
            v2["alternatives"]
        ),

        "v1_explanation": json_safe(
            v1["explanation"]
        ),

        "v2_explanation": json_safe(
            v2["explanation"]
        ),

        "v2_evidence_trace": json_safe(
            v2["evidence"]
        ),

        "changed_line_summary": json_safe(
            v2["changed_line_summary"]
        ),
    }


# ---------------------------------------------------------
# 8. AUTOMATED RESULTS COMPARISON
# ---------------------------------------------------------

def run_automated_comparison(results: pd.DataFrame):

    comparison_rows = []

    audit = {
        "input_records": len(results),
        "processed_records": 0,
        "missing_cache_files": 0,
        "missing_file_matches": 0,
        "analysis_failures": 0,
        "successful_v1_v2_comparisons": 0,
        "domain_agreements": 0,
        "domain_disagreements": 0,
        "unclassified_comparisons": 0,
    }

    for _, row in results.iterrows():

        annotation_id = safe_text(row["annotation_id"])
        repository = safe_text(row["repository"])
        commit_sha = safe_text(row["commit_sha"])
        filename = safe_text(row["filename"])

        output = {
            "annotation_id": annotation_id,
            "repository": repository,
            "commit_sha": commit_sha,
            "filename": filename,
            "original_suggested_domain": safe_text(
                row.get("original_suggested_domain", "")
            ),
            "attribution_status": safe_text(
                row.get("attribution_status", "")
            ),
            "automation_status": safe_text(
                row.get("automation_status", "")
            ),
            "existing_automated_domain": safe_text(
                row.get("automated_domain", "")
            ),
            "existing_ml_domain": safe_text(
                row.get("ml_domain", "")
            ),
            "cache_status": "",
            "file_match_status": "",
            "comparison_status": "",
        }

        patch_path = get_patch_file(
            repository,
            commit_sha,
        )

        if patch_path is None:

            output["cache_status"] = "CACHE_FILE_NOT_FOUND"
            output["comparison_status"] = "SKIPPED"

            audit["missing_cache_files"] += 1
            comparison_rows.append(output)
            continue

        output["cache_status"] = "FOUND"

        try:

            full_patch = read_patch_file(patch_path)

            file_patch = match_file_patch(
                full_patch,
                filename,
            )

            if file_patch is None:

                output["file_match_status"] = (
                    "NO_UNIQUE_EXACT_FILE_MATCH"
                )

                output["comparison_status"] = "SKIPPED"

                audit["missing_file_matches"] += 1
                comparison_rows.append(output)
                continue

            output["file_match_status"] = "EXACT"

            comparison = compare_single_patch(
                file_patch["patch_text"],
                filename,
            )

            output.update(comparison)

            output["comparison_status"] = "SUCCESS"

            audit["successful_v1_v2_comparisons"] += 1
            audit["processed_records"] += 1

            if comparison["domain_agreement"] is True:
                audit["domain_agreements"] += 1

            elif comparison["domain_agreement"] is False:
                audit["domain_disagreements"] += 1

            else:
                audit["unclassified_comparisons"] += 1

        except Exception as exc:

            output["comparison_status"] = "ANALYSIS_FAILED"
            output["error"] = str(exc)

            audit["analysis_failures"] += 1

        comparison_rows.append(output)

    return comparison_rows, audit


# ---------------------------------------------------------
# 9. HUMAN-VERIFIED COMPARISON
# ---------------------------------------------------------

def get_verified_patch(
    row: pd.Series,
) -> tuple[str | None, str]:
    """
    Prefer the exact reviewed diff stored with a verified record.

    If unavailable, fall back to an exact file-level match from
    the local commit patch cache.
    """

    filename = safe_text(row.get("filename", ""))
    commit_sha = safe_text(row.get("commit_sha", ""))

    reviewed_text = safe_text(
        row.get("reviewed_diff_text", "")
    )

    reviewed_filename = safe_text(
        row.get("reviewed_diff_filename", "")
    )

    reviewed_sha = safe_text(
        row.get("reviewed_diff_commit_sha", "")
    )

    filename_matches = (
        normalize_path(reviewed_filename) ==
        normalize_path(filename)
    )

    sha_matches = (
        not reviewed_sha or
        reviewed_sha == commit_sha
    )

    if (
        reviewed_text
        and filename_matches
        and sha_matches
    ):
        return reviewed_text, "SAVED_REVIEWED_DIFF"

    repository = safe_text(row.get("repository", ""))

    patch_path = get_patch_file(
        repository,
        commit_sha,
    )

    if patch_path is None:
        return None, "CACHE_FILE_NOT_FOUND"

    full_patch = read_patch_file(patch_path)

    section = match_file_patch(
        full_patch,
        filename,
    )

    if section is None:
        return None, "NO_UNIQUE_EXACT_FILE_MATCH"

    return section["patch_text"], "EXACT_CACHE_MATCH"


def run_human_verified_comparison(
    queue: pd.DataFrame,
):

    verified = queue[
        queue["annotation_status"]
        .astype(str)
        .str.upper()
        .eq("VERIFIED")
    ].copy()

    rows = []

    audit = {
        "verified_queue_records": len(verified),
        "usable_human_labels": 0,
        "usable_reviewed_diffs": 0,
        "successful_comparisons": 0,
        "missing_labels": 0,
        "missing_diffs": 0,
        "v1_correct": 0,
        "v2_correct": 0,
        "v1_incorrect": 0,
        "v2_incorrect": 0,
    }

    for _, row in verified.iterrows():

        annotation_id = safe_text(row["annotation_id"])

        human_domain = safe_text(
            row.get("human_verified_domain", "")
        )

        filename = safe_text(row["filename"])

        output = {
            "annotation_id": annotation_id,
            "repository": safe_text(row["repository"]),
            "commit_sha": safe_text(row["commit_sha"]),
            "filename": filename,
            "human_verified_domain": human_domain,
            "diff_source": "",
            "comparison_status": "",
        }

        if not human_domain:

            output["comparison_status"] = "MISSING_HUMAN_LABEL"
            audit["missing_labels"] += 1
            rows.append(output)
            continue

        audit["usable_human_labels"] += 1

        try:

            patch_text, source = get_verified_patch(row)

            output["diff_source"] = source

            if not patch_text:

                output["comparison_status"] = "MISSING_DIFF"
                audit["missing_diffs"] += 1
                rows.append(output)
                continue

            audit["usable_reviewed_diffs"] += 1

            comparison = compare_single_patch(
                patch_text,
                filename,
            )

            v1_domain = comparison["v1_domain"]
            v2_domain = comparison["v2_domain"]

            human_normalized = normalize_domain(human_domain)

            v1_correct = (
                bool(v1_domain)
                and normalize_domain(v1_domain) == human_normalized
            )

            v2_correct = (
                bool(v2_domain)
                and normalize_domain(v2_domain) == human_normalized
            )

            output.update({
                "v1_domain": v1_domain,
                "v2_domain": v2_domain,
                "v1_review_status": comparison["v1_review_status"],
                "v2_review_status": comparison["v2_review_status"],
                "v1_correct": v1_correct,
                "v2_correct": v2_correct,
                "domain_agreement": comparison["domain_agreement"],
                "v1_evidence_counts": comparison["v1_evidence_counts"],
                "v2_evidence_counts": comparison["v2_evidence_counts"],
                "comparison_status": "SUCCESS",
            })

            audit["successful_comparisons"] += 1

            if v1_correct:
                audit["v1_correct"] += 1
            else:
                audit["v1_incorrect"] += 1

            if v2_correct:
                audit["v2_correct"] += 1
            else:
                audit["v2_incorrect"] += 1

        except Exception as exc:

            output["comparison_status"] = "ANALYSIS_FAILED"
            output["error"] = str(exc)

        rows.append(output)

    return rows, audit


# ---------------------------------------------------------
# 10. BUILD SUMMARY METRICS
# ---------------------------------------------------------

def build_summary(
    comparison_df: pd.DataFrame,
    automated_audit: dict[str, Any],
    human_audit: dict[str, Any],
) -> dict[str, Any]:

    successful = comparison_df[
        comparison_df["comparison_status"] == "SUCCESS"
    ] if not comparison_df.empty else pd.DataFrame()

    domain_changes = Counter()
    review_status_changes = Counter()

    for _, row in successful.iterrows():

        domain_changes[
            f"{safe_text(row.get('v1_domain'))} -> "
            f"{safe_text(row.get('v2_domain'))}"
        ] += 1

        review_status_changes[
            f"{safe_text(row.get('v1_review_status'))} -> "
            f"{safe_text(row.get('v2_review_status'))}"
        ] += 1

    agreement_count = safe_int(
        automated_audit.get("domain_agreements", 0)
    )

    disagreement_count = safe_int(
        automated_audit.get("domain_disagreements", 0)
    )

    classified_count = agreement_count + disagreement_count

    agreement_rate = (
        agreement_count / classified_count
        if classified_count
        else None
    )

    human_count = safe_int(
        human_audit.get("successful_comparisons", 0)
    )

    v1_accuracy = (
        safe_int(human_audit["v1_correct"]) / human_count
        if human_count
        else None
    )

    v2_accuracy = (
        safe_int(human_audit["v2_correct"]) / human_count
        if human_count
        else None
    )

    return {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "v2_version": V2_VERSION,

        "automated_comparison": {
            **automated_audit,
            "classified_domain_comparisons": classified_count,
            "domain_agreement_rate": agreement_rate,
            "domain_transitions": dict(domain_changes),
            "review_status_transitions": dict(
                review_status_changes
            ),
        },

        "human_verified_comparison": {
            **human_audit,
            "v1_exact_match_rate": v1_accuracy,
            "v2_exact_match_rate": v2_accuracy,
        },

        "interpretation_limitations": [
            "Agreement between analyzers does not establish correctness.",
            "Rule-based evidence scores are not probabilities.",
            "Human-verified results are meaningful only when the labels "
            "and reviewed diffs are valid and independently reviewed.",
            "The verified sample may be too small to estimate "
            "generalization performance.",
            "This comparison does not establish developer skill or authorship.",
            "The automated dataset may contain weak heuristic labels.",
        ],
    }


# ---------------------------------------------------------
# 11. SAVE REPORTS
# ---------------------------------------------------------

def save_reports(
    comparison_rows,
    human_rows,
    summary,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_df = pd.DataFrame(comparison_rows)
    human_df = pd.DataFrame(human_rows)

    comparison_df.to_csv(
        COMPARISON_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    human_df.to_csv(
        HUMAN_COMPARISON_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    with open(
        AUDIT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            json_safe(summary),
            file,
            indent=4,
            ensure_ascii=False,
        )

    return comparison_df, human_df


# ---------------------------------------------------------
# 12. PRINT SUMMARY
# ---------------------------------------------------------

def print_summary(
    comparison_df,
    human_df,
    summary,
):

    automated = summary["automated_comparison"]
    human = summary["human_verified_comparison"]

    print("\n" + "=" * 70)
    print("PROOFPATH AI — V1 vs V2 ANALYZER COMPARISON")
    print("=" * 70)

    print(f"\nV2 version: {V2_VERSION}")

    print("\nAUTOMATED DATASET")
    print("-" * 70)

    print(
        "Input records:",
        automated["input_records"],
    )

    print(
        "Successful comparisons:",
        automated["successful_v1_v2_comparisons"],
    )

    print(
        "Missing cache files:",
        automated["missing_cache_files"],
    )

    print(
        "Missing exact file matches:",
        automated["missing_file_matches"],
    )

    print(
        "Analysis failures:",
        automated["analysis_failures"],
    )

    print(
        "V1/V2 domain agreements:",
        automated["domain_agreements"],
    )

    print(
        "V1/V2 domain disagreements:",
        automated["domain_disagreements"],
    )

    print(
        "Domain agreement rate:",
        automated["domain_agreement_rate"],
    )

    print("\nHUMAN-VERIFIED DATASET")
    print("-" * 70)

    print(
        "Verified queue records:",
        human["verified_queue_records"],
    )

    print(
        "Usable human labels:",
        human["usable_human_labels"],
    )

    print(
        "Usable reviewed diffs:",
        human["usable_reviewed_diffs"],
    )

    print(
        "Successful comparisons:",
        human["successful_comparisons"],
    )

    print(
        "V1 exact matches:",
        human["v1_correct"],
    )

    print(
        "V2 exact matches:",
        human["v2_correct"],
    )

    print(
        "V1 exact match rate:",
        human["v1_exact_match_rate"],
    )

    print(
        "V2 exact match rate:",
        human["v2_exact_match_rate"],
    )

    print("\nOUTPUT FILES")
    print("-" * 70)

    print(COMPARISON_FILE)
    print(HUMAN_COMPARISON_FILE)
    print(AUDIT_FILE)

    print("\n" + "=" * 70)
    print("COMPARISON COMPLETE")
    print("=" * 70)


# ---------------------------------------------------------
# 13. MAIN
# ---------------------------------------------------------

def main():

    print("\nLoading ProofPath AI comparison datasets...")

    results, queue = load_input_data()

    print("Automated result records:", len(results))
    print("Annotation queue records:", len(queue))

    print("\nRunning V1 vs V2 on cached file-level patches...")

    comparison_rows, automated_audit = (
        run_automated_comparison(results)
    )

    print("\nEvaluating human-verified records...")

    human_rows, human_audit = (
        run_human_verified_comparison(queue)
    )

    comparison_df, human_df = save_reports(
        comparison_rows,
        human_rows,
        {},
    )

    summary = build_summary(
        comparison_df,
        automated_audit,
        human_audit,
    )

    # Save the completed audit after all metrics are calculated.
    with open(
        AUDIT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            json_safe(summary),
            file,
            indent=4,
            ensure_ascii=False,
        )

    print_summary(
        comparison_df,
        human_df,
        summary,
    )


if __name__ == "__main__":
    main()
