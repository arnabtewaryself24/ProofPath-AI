
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

QUEUE_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "human_annotation_queue.csv"
)

RESULTS_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "automated_review_results.csv"
)

AUDIT_PATH = (
    PROJECT_ROOT / "reports" / "ml"
    / "automated_batch_audit.json"
)

PATCH_CACHE_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "github_patch_cache"
)

REQUEST_TIMEOUT = 30
MAX_RETRIES = 4
REQUEST_DELAY_SECONDS = 0.5
USER_AGENT = "ProofPath-AI-Automated-Review/2.0"

# Automation statuses. These are NOT human-verification statuses.
AUTO_CLASSIFIED = "AUTO_CLASSIFIED"
NEEDS_REVIEW = "NEEDS_REVIEW"
RETRIEVAL_FAILED = "RETRIEVAL_FAILED"
ANALYSIS_FAILED = "ANALYSIS_FAILED"

# A conservative minimum ML confidence.
ML_CONFIDENCE_THRESHOLD = 60.0

# A conservative minimum weighted diff evidence score.
MIN_DIFF_EVIDENCE_SCORE = 3


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_text(value: Any) -> str:
    """
    Convert values to safe text.

    Handles:
    - None
    - NaN and pd.NA
    - NumPy scalar values
    - NumPy arrays
    - Pandas Series
    - Lists and tuples
    - Dictionaries
    """

    if value is None:
        return ""

    if isinstance(value, (list, tuple)):
        return " | ".join(
            safe_text(item) for item in value
        )

    if isinstance(value, dict):
        return json.dumps(
            value,
            ensure_ascii=False,
            default=str
        )

    if isinstance(value, np.ndarray):
        return " | ".join(
            safe_text(item) for item in value.tolist()
        )

    if isinstance(value, pd.Series):
        return " | ".join(
            safe_text(item) for item in value.tolist()
        )

    try:
        missing = pd.isna(value)

        # pd.isna can return an array for non-scalar inputs.
        # Never evaluate an array as a single Boolean.
        if isinstance(missing, (bool, np.bool_)):
            if missing:
                return ""

    except (TypeError, ValueError):
        pass

    return str(value).strip()


def json_text(value: Any) -> str:
    """Serialize structured values safely for CSV storage."""

    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            default=str
        )
    except (TypeError, ValueError):
        return json.dumps(str(value), ensure_ascii=False)


def atomic_write_csv(
    dataframe: pd.DataFrame,
    destination: Path
) -> None:

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = destination.with_name(
        destination.stem + ".tmp" + destination.suffix
    )

    dataframe.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8"
    )

    temporary_path.replace(destination)


def atomic_write_json(
    data: dict,
    destination: Path
) -> None:

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = destination.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    temporary_path.replace(destination)


def normalize_repository(value: str) -> str:

    value = safe_text(value)

    value = value.replace(
        "https://github.com/", ""
    )

    value = value.replace(
        "http://github.com/", ""
    )

    value = value.strip("/")

    if value.endswith(".git"):
        value = value[:-4]

    parts = value.split("/")

    if len(parts) != 2 or not all(parts):
        raise ValueError(
            f"Invalid GitHub repository value: {value}"
        )

    if any(part in (".", "..") for part in parts):
        raise ValueError("Invalid repository path.")

    return f"{parts[0]}/{parts[1]}"


def normalize_filename(value: str) -> str:

    value = safe_text(value).replace("\\", "/")

    return value.lstrip("./")


# ============================================================
# 3. LOAD ANNOTATION QUEUE
# ============================================================

def load_annotation_queue() -> pd.DataFrame:

    if not QUEUE_PATH.exists():
        raise FileNotFoundError(
            f"Annotation queue not found: {QUEUE_PATH}"
        )

    dataframe = pd.read_csv(
        QUEUE_PATH,
        keep_default_na=False
    )

    required_columns = [
        "annotation_id",
        "commit_sha",
        "repository",
        "commit_message",
        "filename",
        "suggested_domain",
        "attribution_status",
        "annotation_status"
    ]

    missing = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            "The annotation queue is missing required columns: "
            + ", ".join(missing)
        )

    if dataframe.columns.duplicated().any():
        duplicates = dataframe.columns[
            dataframe.columns.duplicated()
        ].tolist()

        raise ValueError(
            f"Duplicate columns found in annotation queue: {duplicates}"
        )

    dataframe["annotation_status"] = (
        dataframe["annotation_status"]
        .astype(str)
        .str.strip()
        .str.upper()
        .replace("", "UNREVIEWED")
    )

    dataframe["annotation_id"] = (
        dataframe["annotation_id"].astype(str)
    )

    return dataframe


# ============================================================
# 4. GITHUB PATCH RETRIEVAL
# ============================================================

def cache_file_for(
    repository: str,
    commit_sha: str
) -> Path:

    safe_repository = repository.replace("/", "__")

    return (
        PATCH_CACHE_PATH
        / safe_repository
        / f"{commit_sha}.patch"
    )


def fetch_commit_patch(
    repository: str,
    commit_sha: str
) -> tuple[str, str]:

    repository = normalize_repository(repository)
    commit_sha = safe_text(commit_sha)

    if not re.fullmatch(
        r"[a-fA-F0-9]{7,64}",
        commit_sha
    ):
        raise ValueError("Commit SHA is invalid.")

    cache_path = cache_file_for(
        repository,
        commit_sha
    )

    # Reuse an existing cached patch.
    if cache_path.exists():

        cached_patch = cache_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        if cached_patch.strip():

            commit_url = (
                f"https://github.com/{repository}"
                f"/commit/{commit_sha}"
            )

            return cached_patch, commit_url

    patch_url = (
        f"https://github.com/{repository}"
        f"/commit/{quote(commit_sha, safe='')}.patch"
    )

    commit_url = (
        f"https://github.com/{repository}"
        f"/commit/{commit_sha}"
    )

    headers = {
        "Accept": "application/vnd.github.v3.patch",
        "User-Agent": USER_AGENT
    }

    last_error = "Unknown GitHub retrieval error."

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = requests.get(
                patch_url,
                headers=headers,
                timeout=REQUEST_TIMEOUT
            )

            if response.status_code == 200:

                patch_text = response.text

                if not patch_text.strip():
                    raise RuntimeError(
                        "GitHub returned an empty patch."
                    )

                cache_path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                temporary_path = cache_path.with_suffix(
                    ".tmp"
                )

                temporary_path.write_text(
                    patch_text,
                    encoding="utf-8"
                )

                temporary_path.replace(cache_path)

                time.sleep(REQUEST_DELAY_SECONDS)

                return patch_text, commit_url

            if response.status_code == 404:
                raise RuntimeError(
                    "Commit not found or patch unavailable (HTTP 404)."
                )

            if response.status_code in (403, 429):

                retry_after = response.headers.get(
                    "Retry-After"
                )

                if retry_after and retry_after.isdigit():
                    wait_seconds = int(retry_after)
                else:
                    wait_seconds = min(2 ** attempt, 30)

                last_error = (
                    "GitHub rate limit or access restriction "
                    f"(HTTP {response.status_code})."
                )

                if attempt < MAX_RETRIES:
                    time.sleep(wait_seconds)
                    continue

                raise RuntimeError(last_error)

            if response.status_code >= 500:

                last_error = (
                    f"GitHub server error: HTTP "
                    f"{response.status_code}."
                )

                if attempt < MAX_RETRIES:
                    time.sleep(2 ** attempt)
                    continue

                raise RuntimeError(last_error)

            raise RuntimeError(
                f"GitHub returned HTTP {response.status_code}."
            )

        except requests.RequestException as error:

            last_error = str(error)

            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
                continue

            raise RuntimeError(
                f"GitHub request failed after {MAX_RETRIES} "
                f"attempts: {last_error}"
            ) from error

    raise RuntimeError(last_error)


# ============================================================
# 5. SPLIT COMMIT PATCH INTO INDIVIDUAL FILE PATCHES
# ============================================================

def extract_file_patches(
    patch_text: str
) -> list[dict]:

    sections = re.split(
        r"(?=^diff --git )",
        patch_text,
        flags=re.MULTILINE
    )

    file_patches = []

    for section in sections:

        if not section.startswith("diff --git "):
            continue

        match = re.search(
            r"^diff --git a/(.*?) b/(.*?)$",
            section,
            flags=re.MULTILINE
        )

        if not match:
            continue

        file_patches.append({
            "old_path": match.group(1),
            "new_path": match.group(2),
            "patch": section.strip()
        })

    return file_patches


def match_file_patch(
    file_patches: list[dict],
    requested_filename: str
) -> tuple[dict | None, str]:

    target = normalize_filename(requested_filename)

    exact_matches = []
    suffix_matches = []

    for item in file_patches:

        old_path = normalize_filename(item["old_path"])
        new_path = normalize_filename(item["new_path"])

        if target in (old_path, new_path):
            exact_matches.append(item)

        elif (
            old_path.endswith("/" + target)
            or new_path.endswith("/" + target)
        ):
            suffix_matches.append(item)

    if len(exact_matches) == 1:
        return exact_matches[0], "EXACT"

    if len(exact_matches) > 1:
        return None, "AMBIGUOUS"

    if len(suffix_matches) == 1:
        return suffix_matches[0], "SUFFIX"

    if len(suffix_matches) > 1:
        return None, "AMBIGUOUS"

    return None, "NOT_FOUND"


# ============================================================
# 6. LOAD EXISTING AI COMPONENTS
# ============================================================

def load_existing_components():

    predictor = None

    try:

        from src.ml.predict_skill import (
            TechnicalDomainPredictor
        )

        predictor = TechnicalDomainPredictor()

        print("[INFO] ML predictor loaded successfully.")

    except Exception as error:

        print(
            "[WARNING] ML predictor could not be loaded: "
            f"{error}"
        )

    try:

        from src.ml.diff_evidence_analyzer import (
            analyze_diff
        )

    except Exception as error:

        raise RuntimeError(
            "Could not import the existing diff analyser. "
            "Expected src.ml.diff_evidence_analyzer.analyze_diff. "
            f"Details: {error}"
        ) from error

    return predictor, analyze_diff


# ============================================================
# 7. ML PREDICTION
# ============================================================

def run_ml_prediction(
    predictor,
    commit_message: str
) -> dict:

    if predictor is None:

        return {
            "domain": "",
            "confidence_percent": None,
            "review_status": "MODEL_UNAVAILABLE",
            "alternatives": [],
            "model_name": "Unavailable",
            "error": "ML predictor could not be loaded."
        }

    commit_message = safe_text(commit_message)

    if not commit_message:

        return {
            "domain": "",
            "confidence_percent": None,
            "review_status": "NO_COMMIT_MESSAGE",
            "alternatives": [],
            "model_name": "Existing ProofPath classifier",
            "error": "Commit message is empty."
        }

    try:

        result = predictor.predict(commit_message)

        confidence = result.get(
            "confidence_percentage"
        )

        confidence = (
            float(confidence)
            if confidence is not None
            else None
        )

        return {
            "domain": safe_text(
                result.get("predicted_domain", "")
            ),
            "confidence_percent": confidence,
            "review_status": safe_text(
                result.get("review_status", "UNKNOWN")
            ).upper(),
            "alternatives": result.get(
                "alternatives", []
            ),
            "model_name": result.get(
                "model_name",
                "Existing ProofPath classifier"
            ),
            "error": ""
        }

    except Exception as error:

        return {
            "domain": "",
            "confidence_percent": None,
            "review_status": "PREDICTION_FAILED",
            "alternatives": [],
            "model_name": "Existing ProofPath classifier",
            "error": str(error)
        }


# ============================================================
# 8. AUTOMATED DECISION ENGINE
# ============================================================

def choose_automated_outcome(
    diff_result: dict,
    ml_result: dict,
    match_type: str,
    attribution_status: str
) -> tuple[str, str, list[str]]:

    reasons = []

    if match_type != "EXACT":

        reasons.append(
            f"File match was {match_type}; exact match required."
        )

        return NEEDS_REVIEW, "", reasons

    if not isinstance(diff_result, dict):

        reasons.append(
            "Diff analyser returned an invalid result."
        )

        return ANALYSIS_FAILED, "", reasons

    review_status = safe_text(
        diff_result.get("review_status", "")
    ).upper()

    diff_domain = safe_text(
        diff_result.get("primary_domain_suggestion", "")
    )

    evidence_counts = diff_result.get(
        "domain_evidence_counts", {}
    )

    if not isinstance(evidence_counts, dict):
        evidence_counts = {}

    try:

        diff_score = float(
            evidence_counts.get(diff_domain, 0)
        )

    except (TypeError, ValueError):
        diff_score = 0.0

    # Require a clear domain suggestion.
    if not diff_domain:

        reasons.append(
            "Diff analyser did not return a primary domain."
        )

        return NEEDS_REVIEW, "", reasons

    # Only the strongest diff status is eligible for automation.
    if review_status != "DOMAIN_SIGNALS_FOUND":

        reasons.append(
            f"Diff evidence status is {review_status}; "
            "human review is required."
        )

        return NEEDS_REVIEW, diff_domain, reasons

    if diff_score < MIN_DIFF_EVIDENCE_SCORE:

        reasons.append(
            f"Diff evidence score {diff_score} is below "
            f"the minimum {MIN_DIFF_EVIDENCE_SCORE}."
        )

        return NEEDS_REVIEW, diff_domain, reasons

    # Require a usable ML prediction.
    ml_domain = safe_text(
        ml_result.get("domain", "")
    )

    ml_confidence = ml_result.get(
        "confidence_percent"
    )

    if not ml_domain or ml_confidence is None:

        reasons.append(
            "ML prediction is unavailable; human review required."
        )

        return NEEDS_REVIEW, diff_domain, reasons

    try:
        ml_confidence = float(ml_confidence)
    except (TypeError, ValueError):

        reasons.append(
            "ML confidence could not be interpreted."
        )

        return NEEDS_REVIEW, diff_domain, reasons

    if ml_confidence < ML_CONFIDENCE_THRESHOLD:

        reasons.append(
            f"ML confidence {ml_confidence:.2f}% is below "
            f"the {ML_CONFIDENCE_THRESHOLD:.2f}% threshold."
        )

        return NEEDS_REVIEW, diff_domain, reasons

    # Both systems must agree on the domain.
    if ml_domain.casefold() != diff_domain.casefold():

        reasons.append(
            "ML commit-message prediction and diff-based "
            "domain suggestion disagree."
        )

        return NEEDS_REVIEW, diff_domain, reasons

    # Keep authorship warnings separate from domain classification.
    attribution_status = safe_text(
        attribution_status
    ).upper()

    if attribution_status == "MERGE_REQUIRES_REVIEW":

        reasons.append(
            "Merge record: technical-domain classification "
            "does not establish individual authorship."
        )

    reasons.append(
        "Exact file match, strong diff evidence, "
        "sufficient ML confidence and domain agreement."
    )

    # This remains an automated suggestion, not human verification.
    return AUTO_CLASSIFIED, diff_domain, reasons


# ============================================================
# 9. PROCESS ONE ANNOTATION RECORD
# ============================================================

def process_record(
    record: dict,
    predictor,
    analyze_diff
) -> dict:

    annotation_id = safe_text(
        record.get("annotation_id")
    )

    repository = safe_text(
        record.get("repository")
    )

    commit_sha = safe_text(
        record.get("commit_sha")
    )

    filename = safe_text(
        record.get("filename")
    )

    commit_message = safe_text(
        record.get("commit_message")
    )

    attribution_status = safe_text(
        record.get("attribution_status")
    )

    base_result = {
        "annotation_id": annotation_id,
        "repository": repository,
        "commit_sha": commit_sha,
        "filename": filename,
        "commit_message": commit_message,
        "original_suggested_domain": safe_text(
            record.get("suggested_domain")
        ),
        "attribution_status": attribution_status,
        "processed_at": utc_now(),
        "automation_status": "",
        "automated_domain": "",
        "diff_review_status": "",
        "diff_evidence_counts": "",
        "diff_explanation": "",
        "ml_domain": "",
        "ml_confidence_percent": None,
        "ml_review_status": "",
        "ml_alternatives": "",
        "file_match_type": "",
        "commit_url": "",
        "reason_flags": "",
        "error": "",
        "human_verified": False
    }

    try:

        # ----------------------------------------------------
        # Retrieve patch
        # ----------------------------------------------------

        patch_text, commit_url = fetch_commit_patch(
            repository,
            commit_sha
        )

        base_result["commit_url"] = commit_url

        file_patches = extract_file_patches(
            patch_text
        )

        matched_patch, match_type = match_file_patch(
            file_patches,
            filename
        )

        base_result["file_match_type"] = match_type

        if matched_patch is None:

            base_result["automation_status"] = NEEDS_REVIEW

            base_result["reason_flags"] = (
                f"File matching result: {match_type}."
            )

            return base_result

        # ----------------------------------------------------
        # Analyse actual file diff
        # ----------------------------------------------------

        file_diff = matched_patch["patch"]

        diff_result = analyze_diff(
            file_diff,
            filename
        )

        if not isinstance(diff_result, dict):

            raise RuntimeError(
                "Diff analyser returned an unexpected result."
            )

        base_result["diff_review_status"] = safe_text(
            diff_result.get("review_status", "")
        )

        evidence_counts = diff_result.get(
            "domain_evidence_counts", {}
        )

        base_result["diff_evidence_counts"] = json_text(
            evidence_counts
        )

        # IMPORTANT:
        # The diff analyser returns explanation as a LIST.
        # Convert it safely instead of passing it to pd.isna().
        explanation = diff_result.get(
            "explanation", []
        )

        if isinstance(explanation, (list, tuple)):

            base_result["diff_explanation"] = " ".join(
                safe_text(item)
                for item in explanation
            )

        else:

            base_result["diff_explanation"] = safe_text(
                explanation
            )

        # ----------------------------------------------------
        # Run ML prediction
        # ----------------------------------------------------

        ml_result = run_ml_prediction(
            predictor,
            commit_message
        )

        base_result["ml_domain"] = ml_result["domain"]

        base_result["ml_confidence_percent"] = (
            ml_result["confidence_percent"]
        )

        base_result["ml_review_status"] = (
            ml_result["review_status"]
        )

        base_result["ml_alternatives"] = json_text(
            ml_result["alternatives"]
        )

        # ----------------------------------------------------
        # Choose outcome
        # ----------------------------------------------------

        outcome, selected_domain, reasons = (
            choose_automated_outcome(
                diff_result,
                ml_result,
                match_type,
                attribution_status
            )
        )

        base_result["automation_status"] = outcome

        base_result["automated_domain"] = selected_domain

        base_result["reason_flags"] = " | ".join(
            reasons
        )

        if ml_result.get("error"):

            base_result["error"] = safe_text(
                ml_result["error"]
            )

        return base_result

    except Exception as error:

        base_result["automation_status"] = ANALYSIS_FAILED

        base_result["error"] = (
            f"{type(error).__name__}: {error}"
        )

        return base_result


# ============================================================
# 10. LOAD AND SAVE EXISTING RESULTS
# ============================================================

def load_existing_results() -> pd.DataFrame:

    if not RESULTS_PATH.exists():
        return pd.DataFrame()

    try:

        return pd.read_csv(
            RESULTS_PATH,
            keep_default_na=False
        )

    except Exception as error:

        # Never silently discard a damaged results file.
        backup_path = RESULTS_PATH.with_name(
            RESULTS_PATH.stem
            + ".unreadable_backup"
            + RESULTS_PATH.suffix
        )

        raise RuntimeError(
            "Could not read the existing automated results file. "
            "No file was overwritten. "
            f"Read error: {error}. "
            f"Please inspect: {backup_path}"
        ) from error


def save_result_checkpoint(
    existing_results: pd.DataFrame,
    new_result: dict
) -> pd.DataFrame:

    new_row = pd.DataFrame([new_result])

    if existing_results.empty:

        updated = new_row

    else:

        updated = pd.concat(
            [
                existing_results,
                new_row
            ],
            ignore_index=True
        )

        if "annotation_id" in updated.columns:

            updated = updated.drop_duplicates(
                subset=["annotation_id"],
                keep="last"
            )

    atomic_write_csv(
        updated,
        RESULTS_PATH
    )

    return updated


# ============================================================
# 11. BATCH PROCESSING
# ============================================================

def run_batch(force: bool = False) -> dict:

    print("\n==============================================")
    print("       PROOFPATH AI AUTOMATED BATCH REVIEW")
    print("==============================================\n")

    queue = load_annotation_queue()

    print(
        f"Total annotation records: {len(queue)}"
    )

    # Never modify the original annotation queue.
    human_verified = queue[
        queue["annotation_status"].str.upper() == "VERIFIED"
    ].copy()

    eligible = queue[
        queue["annotation_status"].str.upper() != "VERIFIED"
    ].copy()

    print(
        "Existing human-verified records preserved: "
        f"{len(human_verified)}"
    )

    print(
        f"Records eligible for automation: {len(eligible)}"
    )

    existing_results = load_existing_results()

    completed_ids = set()

    if not force and not existing_results.empty:

        if (
            "annotation_id" in existing_results.columns
            and "automation_status" in existing_results.columns
        ):

            # Only successful terminal outcomes are skipped.
            # ANALYSIS_FAILED and RETRIEVAL_FAILED are retried.
            completed_statuses = [
                AUTO_CLASSIFIED,
                NEEDS_REVIEW
            ]

            completed_ids = set(
                existing_results.loc[
                    existing_results["automation_status"]
                    .astype(str)
                    .str.upper()
                    .isin(completed_statuses),
                    "annotation_id"
                ].astype(str)
            )

    if force:

        print(
            "\nFORCE MODE: all eligible records will be "
            "reprocessed."
        )

        # Existing results are retained until replaced by
        # new checkpoints. Human queue data is never changed.
        completed_ids = set()

    pending_records = eligible[
        ~eligible["annotation_id"]
        .astype(str)
        .isin(completed_ids)
    ]

    print(
        "\nAlready processed successfully: "
        f"{len(completed_ids)}"
    )

    print(
        "Records to process or retry: "
        f"{len(pending_records)}\n"
    )

    predictor, analyze_diff = load_existing_components()

    results = existing_results.copy()

    total = len(pending_records)

    for position, (_, row) in enumerate(
        pending_records.iterrows(),
        start=1
    ):

        record = row.to_dict()

        annotation_id = safe_text(
            record.get("annotation_id")
        )

        print(
            f"[{position}/{total}] "
            f"Processing {annotation_id} | "
            f"{safe_text(record.get('filename'))}"
        )

        result = process_record(
            record,
            predictor,
            analyze_diff
        )

        results = save_result_checkpoint(
            results,
            result
        )

        print(
            f"    Result: {result['automation_status']} | "
            f"Domain: {result['automated_domain'] or 'None'}"
        )

        if result["error"]:
            print(
                f"    Detail: {result['error']}"
            )

        if result["reason_flags"]:
            print(
                f"    Reason: {result['reason_flags']}"
            )

    # --------------------------------------------------------
    # FINAL AUDIT
    # --------------------------------------------------------

    if results.empty:

        status_counts = {}

    else:

        status_counts = (
            results["automation_status"]
            .value_counts()
            .to_dict()
        )

    audit = {
        "project": "ProofPath AI",
        "run_completed_at": utc_now(),
        "source_queue": str(QUEUE_PATH),
        "results_file": str(RESULTS_PATH),
        "total_queue_records": int(len(queue)),
        "human_verified_records_preserved": int(
            len(human_verified)
        ),
        "eligible_records": int(len(eligible)),
        "automated_results_saved": int(len(results)),
        "automation_status_counts": {
            str(key): int(value)
            for key, value in status_counts.items()
        },
        "automation_policy": {
            "exact_file_match_required": True,
            "required_diff_status": "DOMAIN_SIGNALS_FOUND",
            "minimum_diff_evidence_score": (
                MIN_DIFF_EVIDENCE_SCORE
            ),
            "minimum_ml_confidence_percent": (
                ML_CONFIDENCE_THRESHOLD
            ),
            "ml_and_diff_must_agree": True,
            "human_review_required_for_weak_or_ambiguous_evidence": True
        },
        "human_verification_policy": (
            "Automated classifications are never written "
            "as human-verified annotations."
        ),
        "attribution_policy": (
            "Merge-review records retain an authorship warning. "
            "Technical-domain classification does not prove "
            "individual authorship."
        ),
        "model_limitations": [
            "The existing ML classifier predicts from commit-message text.",
            "The diff analyser uses transparent weighted pattern rules.",
            "The training labels are weakly labelled.",
            "Model confidence is not proof of correctness.",
            "Automated classification does not establish developer proficiency.",
            "File-level classification does not establish individual authorship.",
            "A successful automated classification is not human verification."
        ],
        "retry_policy": (
            "ANALYSIS_FAILED and RETRIEVAL_FAILED records are "
            "eligible for retry on the next normal run."
        )
    }

    atomic_write_json(
        audit,
        AUDIT_PATH
    )

    print("\n==============================================")
    print("AUTOMATED BATCH REVIEW FINISHED")
    print("==============================================")

    print(
        f"Results CSV: {RESULTS_PATH}"
    )

    print(
        f"Audit JSON:  {AUDIT_PATH}"
    )

    print("\nAutomation status summary:")

    for status, count in audit[
        "automation_status_counts"
    ].items():

        print(
            f"  {status}: {count}"
        )

    print(
        "\nHuman-verified queue records were not modified."
    )

    print(
        "Failed records can be retried on the next normal run."
    )

    return audit


# ============================================================
# 12. COMMAND-LINE ENTRY POINT
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run ProofPath AI automated GitHub evidence review."
        )
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Reprocess all eligible records, including "
            "records with existing results."
        )
    )

    args = parser.parse_args()

    try:

        run_batch(
            force=args.force
        )

    except KeyboardInterrupt:

        print(
            "\nBatch review interrupted. "
            "Saved checkpoints will be available "
            "on the next run."
        )

        sys.exit(130)

    except Exception as error:

        print(
            f"\nFATAL ERROR: {error}"
        )

        sys.exit(1)


if __name__ == "__main__":
    main()
