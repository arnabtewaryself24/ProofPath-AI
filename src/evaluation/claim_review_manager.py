
"""
ProofPath AI - AI Claim Review Manager

Responsibilities:
1. Read the Grounding Validator report.
2. Extract claims from capability_results[].claims[].
3. Identify claims requiring human review.
4. Create and maintain a persistent review queue.
5. Preserve previous reviewer decisions when refreshing the queue.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GROUNDING_REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "proofpath_grounding_report.json"
)

REVIEW_QUEUE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ai_claim_review_queue.csv"
)


# ============================================================
# 2. REVIEW CONFIGURATION
# ============================================================

REVIEW_STATUSES = [
    "PENDING",
    "ACCEPTED",
    "REJECTED",
    "NEEDS_MORE_EVIDENCE",
]

QUEUE_COLUMNS = [
    "claim_id",
    "capability",
    "claim",
    "grounding_status",
    "concept_coverage",
    "concept_results",
    "supporting_sources",
    "review_status",
    "reviewer",
    "reviewer_notes",
    "reviewed_at",
    "created_at",
]


# ============================================================
# 3. JSON UTILITIES
# ============================================================

def load_json(file_path):
    """Load a JSON file safely."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def serialize_field(value):
    """Convert structured values into CSV-compatible JSON strings."""

    if value is None:
        return ""

    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)

    return str(value)


# ============================================================
# 4. CLAIM EXTRACTION
# ============================================================

def find_claim_results(report):
    """
    Extract claims from the Grounding Validator V2 report.

    Expected structure:

    {
        "capability_results": [
            {
                "capability": "Python Programming",
                "claims": [
                    {
                        "claim": "...",
                        "grounding_status": "...",
                        "concept_coverage": 0.5
                    }
                ]
            }
        ]
    }
    """

    if not isinstance(report, dict):
        raise ValueError(
            "Grounding report must be a JSON object."
        )

    capability_results = report.get(
        "capability_results", []
    )

    if not isinstance(capability_results, list):
        raise ValueError(
            "'capability_results' must be a list."
        )

    extracted_claims = []

    for capability_result in capability_results:

        if not isinstance(capability_result, dict):
            continue

        capability = capability_result.get(
            "capability",
            "Unknown Capability"
        )

        claims = capability_result.get("claims", [])

        if not isinstance(claims, list):
            continue

        for claim in claims:

            if not isinstance(claim, dict):
                continue

            claim_record = claim.copy()

            # Capability is stored in the parent object.
            claim_record["capability"] = capability

            extracted_claims.append(claim_record)

    if not extracted_claims:
        raise ValueError(
            "No claim records found inside "
            "'capability_results[].claims[]'."
        )

    return extracted_claims


# ============================================================
# 5. IDENTIFY CLAIMS REQUIRING HUMAN REVIEW
# ============================================================

def is_manual_review_claim(claim):
    """Check whether a claim requires human review."""

    status = str(
        claim.get("grounding_status", "")
    ).strip().lower()

    manual_review_statuses = {
        "manual_review_required",
        "manual review required",
        "requires_manual_review",
    }

    return status in manual_review_statuses


# ============================================================
# 6. GENERATE STABLE CLAIM ID
# ============================================================

def make_claim_id(capability, claim_text):
    """
    Generate a stable ID using capability and claim text.

    The same claim receives the same ID when the queue
    is refreshed.
    """

    unique_text = (
        f"{capability.strip().lower()}|"
        f"{claim_text.strip().lower()}"
    )

    digest = hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()

    return digest[:16].upper()


# ============================================================
# 7. REVIEW QUEUE STORAGE
# ============================================================

def save_queue(dataframe):
    """Save the review queue safely using a temporary file."""

    REVIEW_QUEUE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe = dataframe.reindex(
        columns=QUEUE_COLUMNS
    )

    temporary_path = REVIEW_QUEUE_PATH.with_suffix(
        ".tmp"
    )

    dataframe.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8"
    )

    temporary_path.replace(REVIEW_QUEUE_PATH)


def load_queue():
    """Load the existing review queue."""

    if not REVIEW_QUEUE_PATH.exists():
        return pd.DataFrame(columns=QUEUE_COLUMNS)

    dataframe = pd.read_csv(
        REVIEW_QUEUE_PATH,
        dtype=str,
        keep_default_na=False
    )

    for column in QUEUE_COLUMNS:
        if column not in dataframe.columns:
            dataframe[column] = ""

    return dataframe[QUEUE_COLUMNS]


# ============================================================
# 8. BUILD OR REFRESH THE REVIEW QUEUE
# ============================================================

def build_review_queue():
    """
    Build a queue containing only claims requiring
    manual review.

    Existing reviewer decisions are preserved.
    """

    print("\nReading grounding validation report...")

    report = load_json(GROUNDING_REPORT_PATH)

    claim_results = find_claim_results(report)

    print(
        f"Total claims extracted: {len(claim_results)}"
    )

    existing_queue = load_queue()

    # Preserve previous reviewer decisions.
    previous_decisions = {}

    for _, row in existing_queue.iterrows():

        claim_id = row.get("claim_id", "")

        if claim_id:
            previous_decisions[claim_id] = row.to_dict()

    new_records = []

    current_time = datetime.now(
        timezone.utc
    ).isoformat()

    for claim in claim_results:

        if not is_manual_review_claim(claim):
            continue

        capability = str(
            claim.get(
                "capability",
                "Unknown Capability"
            )
        )

        claim_text = str(
            claim.get("claim", "")
        )

        claim_id = make_claim_id(
            capability,
            claim_text
        )

        previous = previous_decisions.get(
            claim_id,
            {}
        )

        record = {
            "claim_id": claim_id,

            "capability": capability,

            "claim": claim_text,

            "grounding_status": claim.get(
                "grounding_status",
                ""
            ),

            "concept_coverage": claim.get(
                "concept_coverage",
                ""
            ),

            "concept_results": serialize_field(
                claim.get("concept_results", [])
            ),

            "supporting_sources": serialize_field(
                claim.get("supporting_sources", [])
            ),

            # Preserve old decisions when refreshing.
            "review_status": previous.get(
                "review_status",
                "PENDING"
            ),

            "reviewer": previous.get(
                "reviewer",
                ""
            ),

            "reviewer_notes": previous.get(
                "reviewer_notes",
                ""
            ),

            "reviewed_at": previous.get(
                "reviewed_at",
                ""
            ),

            "created_at": previous.get(
                "created_at",
                current_time
            ),
        }

        new_records.append(record)

    queue = pd.DataFrame(
        new_records,
        columns=QUEUE_COLUMNS
    )

    save_queue(queue)

    return queue


# ============================================================
# 9. SAVE A HUMAN REVIEW DECISION
# ============================================================

def save_review_decision(
    claim_id,
    review_status,
    reviewer,
    reviewer_notes=""
):
    """
    Save a reviewer's decision for a claim.

    Valid decisions:
    ACCEPTED
    REJECTED
    NEEDS_MORE_EVIDENCE
    """

    review_status = str(
        review_status
    ).strip().upper()

    if review_status not in REVIEW_STATUSES:
        raise ValueError(
            f"Invalid review status: {review_status}"
        )

    if review_status == "PENDING":
        raise ValueError(
            "PENDING is the initial status, "
            "not a review decision."
        )

    queue = load_queue()

    if queue.empty:
        raise ValueError(
            "The AI claim review queue is empty."
        )

    matching_rows = (
        queue["claim_id"] == claim_id
    )

    if not matching_rows.any():
        raise ValueError(
            f"Claim ID not found: {claim_id}"
        )

    queue.loc[
        matching_rows,
        "review_status"
    ] = review_status

    queue.loc[
        matching_rows,
        "reviewer"
    ] = str(reviewer).strip()

    queue.loc[
        matching_rows,
        "reviewer_notes"
    ] = str(reviewer_notes).strip()

    queue.loc[
        matching_rows,
        "reviewed_at"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    save_queue(queue)

    return True


# ============================================================
# 10. REVIEW SUMMARY
# ============================================================

def get_review_summary():
    """Return review queue statistics."""

    queue = load_queue()

    if queue.empty:
        return {
            "total_claims": 0,
            "pending": 0,
            "accepted": 0,
            "rejected": 0,
            "needs_more_evidence": 0,
        }

    statuses = (
        queue["review_status"]
        .fillna("PENDING")
        .str.upper()
    )

    return {
        "total_claims": len(queue),

        "pending": int(
            (statuses == "PENDING").sum()
        ),

        "accepted": int(
            (statuses == "ACCEPTED").sum()
        ),

        "rejected": int(
            (statuses == "REJECTED").sum()
        ),

        "needs_more_evidence": int(
            (
                statuses == "NEEDS_MORE_EVIDENCE"
            ).sum()
        ),
    }


# ============================================================
# 11. COMMAND-LINE EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("PROOFPATH AI - AI CLAIM REVIEW MANAGER")
    print("=" * 65)

    try:

        queue = build_review_queue()

        summary = get_review_summary()

        print("\nREVIEW QUEUE SUMMARY")
        print("-" * 65)

        for key, value in summary.items():
            print(f"{key}: {value}")

        print("\nCLAIMS REQUIRING HUMAN REVIEW")
        print("-" * 65)

        if queue.empty:

            print(
                "No claims currently require manual review."
            )

        else:

            for _, row in queue.iterrows():

                print(
                    f"\nCapability: {row['capability']}"
                )

                print(
                    f"Claim: {row['claim']}"
                )

                print(
                    f"Grounding status: "
                    f"{row['grounding_status']}"
                )

                print(
                    f"Review status: "
                    f"{row['review_status']}"
                )

                print(
                    f"Claim ID: {row['claim_id']}"
                )

        print("\n" + "=" * 65)
        print("AI CLAIM REVIEW QUEUE CREATED SUCCESSFULLY")
        print("=" * 65)

        print(
            f"\nSaved to:\n{REVIEW_QUEUE_PATH}"
        )

    except Exception as error:

        print("\nERROR:", error)

        raise


if __name__ == "__main__":
    main()
