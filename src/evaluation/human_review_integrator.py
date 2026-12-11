
"""
ProofPath AI - Human Review Integration Engine

Responsibilities:
1. Load the automated Master Evaluation Report.
2. Load the persistent AI Claim Review Queue.
3. Integrate human decisions with automated claim evaluation.
4. Preserve reviewer names, notes and timestamps.
5. Calculate human-review completion metrics.
6. Preserve the original automated evaluation status.
7. Generate a separate integrated evaluation report.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MASTER_REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "proofpath_master_evaluation_report.json"
)

HUMAN_REVIEW_QUEUE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ai_claim_review_queue.csv"
)

INTEGRATED_REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "proofpath_integrated_evaluation_report.json"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

VALID_REVIEW_STATUSES = {
    "PENDING",
    "ACCEPTED",
    "REJECTED",
    "NEEDS_MORE_EVIDENCE",
}


# ============================================================
# 3. FILE UTILITIES
# ============================================================

def load_json(file_path):
    """Load a JSON file."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required JSON file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_review_queue():
    """Load the AI claim review queue."""

    if not HUMAN_REVIEW_QUEUE_PATH.exists():
        raise FileNotFoundError(
            "AI claim review queue not found: "
            f"{HUMAN_REVIEW_QUEUE_PATH}"
        )

    dataframe = pd.read_csv(
        HUMAN_REVIEW_QUEUE_PATH,
        dtype=str,
        keep_default_na=False,
    )

    required_columns = {
        "claim_id",
        "capability",
        "claim",
        "grounding_status",
        "review_status",
        "reviewer",
        "reviewer_notes",
        "reviewed_at",
        "created_at",
    }

    missing_columns = (
        required_columns - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "Review queue is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    return dataframe


def save_json(data, file_path):
    """Save JSON safely using a temporary file."""

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = file_path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    temporary_path.replace(file_path)


# ============================================================
# 4. REVIEW STATUS VALIDATION
# ============================================================

def validate_review_queue(queue):
    """Validate review statuses and claim identifiers."""

    if queue["claim_id"].duplicated().any():

        duplicates = queue.loc[
            queue["claim_id"].duplicated(),
            "claim_id",
        ].tolist()

        raise ValueError(
            f"Duplicate claim IDs found: {duplicates}"
        )

    invalid_statuses = (
        set(queue["review_status"].str.upper())
        - VALID_REVIEW_STATUSES
    )

    if invalid_statuses:
        raise ValueError(
            "Invalid review statuses found: "
            f"{sorted(invalid_statuses)}"
        )

    for _, row in queue.iterrows():

        status = row["review_status"].strip().upper()

        if status != "PENDING":

            if not row["reviewer"].strip():
                raise ValueError(
                    "A completed review has no reviewer name: "
                    f"{row['claim_id']}"
                )

            if not row["reviewed_at"].strip():
                raise ValueError(
                    "A completed review has no timestamp: "
                    f"{row['claim_id']}"
                )

            if not row["reviewer_notes"].strip():
                raise ValueError(
                    "A completed review has no reviewer notes: "
                    f"{row['claim_id']}"
                )


# ============================================================
# 5. INTEGRATE HUMAN DECISIONS
# ============================================================

def build_human_review_records(queue):
    """Convert CSV rows into structured JSON records."""

    records = []

    for _, row in queue.iterrows():

        records.append({

            "claim_id": row["claim_id"],

            "capability": row["capability"],

            "claim": row["claim"],

            "automated_grounding_status": (
                row["grounding_status"]
            ),

            "human_review": {

                "status": row["review_status"].upper(),

                "reviewer": row["reviewer"],

                "reviewer_notes": row["reviewer_notes"],

                "reviewed_at": row["reviewed_at"],

                "created_at": row["created_at"],
            },

            "concept_coverage": row.get(
                "concept_coverage",
                "",
            ),

            "concept_results": row.get(
                "concept_results",
                "",
            ),

            "supporting_sources": row.get(
                "supporting_sources",
                "",
            ),
        })

    return records


# ============================================================
# 6. CALCULATE HUMAN REVIEW SUMMARY
# ============================================================

def calculate_review_summary(queue):
    """Calculate human-review progress metrics."""

    statuses = (
        queue["review_status"]
        .fillna("PENDING")
        .str.strip()
        .str.upper()
    )

    total = len(queue)

    pending = int(
        (statuses == "PENDING").sum()
    )

    accepted = int(
        (statuses == "ACCEPTED").sum()
    )

    rejected = int(
        (statuses == "REJECTED").sum()
    )

    needs_more_evidence = int(
        (statuses == "NEEDS_MORE_EVIDENCE").sum()
    )

    completed = total - pending

    completion_rate = (
        round((completed / total) * 100, 2)
        if total > 0
        else 100.0
    )

    return {

        "total_claims_for_human_review": total,

        "completed_reviews": completed,

        "pending_reviews": pending,

        "accepted_claims": accepted,

        "rejected_claims": rejected,

        "needs_more_evidence": needs_more_evidence,

        "review_completion_rate": completion_rate,

        "all_reviews_completed": pending == 0,
    }


# ============================================================
# 7. DETERMINE INTEGRATED WORKFLOW STATUS
# ============================================================

def determine_integrated_status(summary):
    """
    Determine human-review workflow status.

    Important:
    Human-review completion does not mean that evidence
    gaps have been resolved or that professional competence
    has been certified.
    """

    if summary["pending_reviews"] > 0:

        status = "REVIEW_REQUIRED"

        message = (
            "Some flagged AI claims are still awaiting "
            "human review."
        )

    elif summary["needs_more_evidence"] > 0:

        status = (
            "HUMAN_REVIEW_COMPLETED_WITH_OPEN_EVIDENCE_REQUESTS"
        )

        message = (
            "All flagged claims have received human decisions, "
            "but some require additional evidence."
        )

    else:

        status = "HUMAN_REVIEW_COMPLETED"

        message = (
            "All flagged claims have received human decisions. "
            "This does not independently certify the truth of "
            "AI-generated claims or professional competence."
        )

    return {

        "status": status,

        "interpretation": message,

        "human_review_completed": (
            summary["pending_reviews"] == 0
        ),

        "evidence_requests_outstanding": (
            summary["needs_more_evidence"]
        ),
    }


# ============================================================
# 8. BUILD INTEGRATED REPORT
# ============================================================

def generate_integrated_report():

    print("\n" + "=" * 70)
    print("PROOFPATH AI - HUMAN REVIEW INTEGRATION ENGINE")
    print("=" * 70)

    # --------------------------------------------------------
    # Load original automated report
    # --------------------------------------------------------

    print("\nLoading automated Master Evaluation Report...")

    master_report = load_json(MASTER_REPORT_PATH)

    print("Master report loaded successfully.")

    # --------------------------------------------------------
    # Load human review queue
    # --------------------------------------------------------

    print("\nLoading human review queue...")

    queue = load_review_queue()

    print(
        f"Human review records loaded: {len(queue)}"
    )

    # --------------------------------------------------------
    # Validate queue
    # --------------------------------------------------------

    print("\nValidating review records...")

    validate_review_queue(queue)

    print("Review records validated successfully.")

    # --------------------------------------------------------
    # Build human review data
    # --------------------------------------------------------

    human_review_records = (
        build_human_review_records(queue)
    )

    review_summary = calculate_review_summary(queue)

    integrated_status = determine_integrated_status(
        review_summary
    )

    # --------------------------------------------------------
    # Preserve original automated status
    # --------------------------------------------------------

    automated_status = master_report.get(
        "overall_status",
        {},
    )

    # --------------------------------------------------------
    # Construct integrated report
    # --------------------------------------------------------

    integrated_report = master_report.copy()

    integrated_report["integrated_at"] = (
        datetime.now(timezone.utc).isoformat()
    )

    integrated_report["report_type"] = (
        "PROOFPATH_INTEGRATED_EVALUATION_REPORT"
    )

    integrated_report["pipeline_version"] = (
        "Human Review Integration V1"
    )

    integrated_report["automated_evaluation"] = {

        "original_overall_status": automated_status,

        "evaluation_summary": master_report.get(
            "evaluation_summary",
            {},
        ),

        "individual_reports": master_report.get(
            "individual_reports",
            {},
        ),
    }

    integrated_report["human_review"] = {

        "review_source": str(
            HUMAN_REVIEW_QUEUE_PATH.relative_to(
                PROJECT_ROOT
            )
        ),

        "summary": review_summary,

        "integrated_claims": human_review_records,

        "status": integrated_status,
    }

    integrated_report["integrated_overview"] = {

        "automated_evaluation_status": (
            automated_status.get(
                "status",
                "UNKNOWN",
            )
            if isinstance(automated_status, dict)
            else "UNKNOWN"
        ),

        "human_review_status": (
            integrated_status["status"]
        ),

        "total_human_review_claims": (
            review_summary[
                "total_claims_for_human_review"
            ]
        ),

        "completed_human_reviews": (
            review_summary["completed_reviews"]
        ),

        "pending_human_reviews": (
            review_summary["pending_reviews"]
        ),

        "evidence_requests_outstanding": (
            review_summary["needs_more_evidence"]
        ),

        "review_completion_rate": (
            review_summary["review_completion_rate"]
        ),
    }

    integrated_report["integration_limitations"] = [

        (
            "Human review decisions represent reviewer "
            "judgments about the available repository evidence."
        ),

        (
            "NEEDS_MORE_EVIDENCE means the available evidence "
            "was insufficient for a broader conclusion."
        ),

        (
            "A human review decision does not independently "
            "certify professional competence."
        ),

        (
            "Automated evaluation results are preserved "
            "separately from human review decisions."
        ),

        (
            "The integration includes claims present in the "
            "AI human-review queue; it does not imply that "
            "all repository capabilities were individually "
            "reviewed by a human."
        ),
    ]

    # --------------------------------------------------------
    # Save integrated report
    # --------------------------------------------------------

    save_json(
        integrated_report,
        INTEGRATED_REPORT_PATH,
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("INTEGRATED EVALUATION SUMMARY")
    print("=" * 70)

    print(
        "\nAutomated evaluation status:",
        integrated_report[
            "integrated_overview"
        ]["automated_evaluation_status"],
    )

    print(
        "Human review status:",
        integrated_status["status"],
    )

    print("\nHUMAN REVIEW METRICS")
    print("-" * 70)

    for key, value in review_summary.items():
        print(f"{key}: {value}")

    print("\nINTEGRATED HUMAN DECISIONS")
    print("-" * 70)

    for record in human_review_records:

        print(
            f"\nCapability: {record['capability']}"
        )

        print(
            f"Claim: {record['claim']}"
        )

        print(
            "Decision:",
            record["human_review"]["status"],
        )

        print(
            "Reviewer:",
            record["human_review"]["reviewer"],
        )

        print(
            "Reviewed at:",
            record["human_review"]["reviewed_at"],
        )

    print("\n" + "=" * 70)
    print("INTEGRATED REPORT GENERATED SUCCESSFULLY")
    print("=" * 70)

    print(
        f"\nOutput file:\n{INTEGRATED_REPORT_PATH}"
    )

    return integrated_report


# ============================================================
# 9. COMMAND-LINE ENTRY POINT
# ============================================================

def main():

    try:

        generate_integrated_report()

    except Exception as error:

        print("\nINTEGRATION ERROR:", error)

        raise


if __name__ == "__main__":
    main()
