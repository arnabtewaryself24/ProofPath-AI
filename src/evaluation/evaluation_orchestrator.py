
"""
ProofPath AI - Evaluation Orchestrator

Runs the three evaluation validators and combines their results:
1. Evidence Validator
2. Grounding Validator
3. Consistency Validator

The orchestrator does not change the logic of individual validators.
"""

import json
from pathlib import Path
from datetime import datetime, timezone

from src.evaluation.evidence_validator import validate_evidence
from src.evaluation.grounding_validator import validate_grounding
from src.evaluation.consistency_validator import validate_consistency


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

ASSESSMENT_REPORT = DATA_DIR / "proofpath_assessment_report.json"
AI_REPORT = DATA_DIR / "proofpath_ai_intelligence_report.json"

EVIDENCE_REPORT = DATA_DIR / "proofpath_evaluation_report.json"
GROUNDING_REPORT = DATA_DIR / "proofpath_grounding_report.json"
CONSISTENCY_REPORT = DATA_DIR / "proofpath_consistency_report.json"

MASTER_REPORT = DATA_DIR / "proofpath_master_evaluation_report.json"


# ---------------------------------------------------------
# 2. FILE HANDLING
# ---------------------------------------------------------

def load_json(path):
    """Load a JSON file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    """Save a JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ---------------------------------------------------------
# 3. SUMMARY EXTRACTION
# ---------------------------------------------------------

def extract_summary(report):
    """
    Extract a summary dictionary from a validator report.

    Supports the summary key used by the current validators.
    """
    if not isinstance(report, dict):
        return {}

    summary = report.get("summary", {})

    if isinstance(summary, dict):
        return summary

    return {}


def get_count(summary, *possible_keys):
    """Return the first available numeric summary value."""
    for key in possible_keys:
        value = summary.get(key)

        if isinstance(value, (int, float)):
            return value

    return 0


# ---------------------------------------------------------
# 4. RUN INDIVIDUAL VALIDATORS
# ---------------------------------------------------------

def run_evidence_validator(assessment_report, ai_report):
    """Run the Evidence Validator."""
    print("\n[1/3] Running Evidence Validator...")

    result = validate_evidence(
        assessment_report,
        ai_report
    )

    save_json(result, EVIDENCE_REPORT)

    print("Evidence Validator completed.")
    print(f"Report: {EVIDENCE_REPORT}")

    return result


def run_grounding_validator(assessment_report, ai_report):
    """Run the Grounding Validator."""
    print("\n[2/3] Running Grounding Validator...")

    result = validate_grounding(
        assessment_report,
        ai_report
    )

    save_json(result, GROUNDING_REPORT)

    print("Grounding Validator completed.")
    print(f"Report: {GROUNDING_REPORT}")

    return result


def run_consistency_validator(assessment_report, ai_report):
    """Run the Consistency Validator."""
    print("\n[3/3] Running Consistency Validator...")

    result = validate_consistency(
        assessment_report,
        ai_report
    )

    save_json(result, CONSISTENCY_REPORT)

    print("Consistency Validator completed.")
    print(f"Report: {CONSISTENCY_REPORT}")

    return result


# ---------------------------------------------------------
# 5. BUILD MASTER EVALUATION SUMMARY
# ---------------------------------------------------------

def build_master_summary(
    evidence_result,
    grounding_result,
    consistency_result
):
    """Combine the summary metrics from all validators."""

    evidence_summary = extract_summary(evidence_result)
    grounding_summary = extract_summary(grounding_result)
    consistency_summary = extract_summary(consistency_result)

    evidence_coverage = get_count(
        evidence_summary,
        "evidence_coverage_rate"
    )

    source_traceability = get_count(
        evidence_summary,
        "source_traceability_rate"
    )

    grounding_supported = get_count(
        grounding_summary,
        "supported_claims"
    )

    grounding_partial = get_count(
        grounding_summary,
        "partially_supported_claims"
    )

    grounding_unverified = get_count(
        grounding_summary,
        "unverified_claims"
    )

    grounding_manual_review = get_count(
        grounding_summary,
        "manual_review_claims"
    )

    consistency_rate = get_count(
        consistency_summary,
        "consistency_rate"
    )

    conflicts = get_count(
        consistency_summary,
        "potential_conflicts"
    )

    consistency_manual_review = get_count(
        consistency_summary,
        "manual_review_required"
    )

    return {
        "evidence_validation": {
            "evidence_coverage_rate": evidence_coverage,
            "source_traceability_rate": source_traceability,
            "total_evidence_items": get_count(
                evidence_summary,
                "total_evidence_items"
            ),
            "traceable_evidence_items": get_count(
                evidence_summary,
                "traceable_evidence_items"
            )
        },

        "grounding_validation": {
            "total_claims": get_count(
                grounding_summary,
                "total_claims"
            ),
            "supported_claims": grounding_supported,
            "partially_supported_claims": grounding_partial,
            "unverified_claims": grounding_unverified,
            "manual_review_claims": grounding_manual_review,
            "supported_rate": get_count(
                grounding_summary,
                "supported_rate"
            )
        },

        "consistency_validation": {
            "total_capabilities_compared": get_count(
                consistency_summary,
                "total_capabilities_compared"
            ),
            "consistent_capabilities": get_count(
                consistency_summary,
                "consistent_capabilities"
            ),
            "potential_conflicts": conflicts,
            "manual_review_required": consistency_manual_review,
            "consistency_rate": consistency_rate
        }
    }


# ---------------------------------------------------------
# 6. BUILD OVERALL EVALUATION STATUS
# ---------------------------------------------------------

def determine_evaluation_status(master_summary):
    """
    Produce a transparent evaluation status.

    This is a workflow status, not a model accuracy score.
    """

    grounding = master_summary["grounding_validation"]
    consistency = master_summary["consistency_validation"]

    issues = []

    if grounding["unverified_claims"] > 0:
        issues.append("Unverified AI claims require review.")

    if grounding["manual_review_claims"] > 0:
        issues.append("Some AI claims require manual review.")

    if consistency["potential_conflicts"] > 0:
        issues.append("Potential disagreements between assessments were found.")

    if consistency["manual_review_required"] > 0:
        issues.append("Some capability comparisons require manual review.")

    if issues:
        status = "REVIEW_REQUIRED"
    else:
        status = "VALIDATION_COMPLETED"

    return {
        "status": status,
        "issues": issues,
        "interpretation": (
            "All configured evaluation checks completed. "
            "This does not certify the truth of AI-generated claims "
            "or professional competence."
        )
    }


# ---------------------------------------------------------
# 7. MASTER EVALUATION ORCHESTRATOR
# ---------------------------------------------------------

def run_evaluation_pipeline():
    """Execute the complete ProofPath AI evaluation pipeline."""

    print("\n" + "=" * 70)
    print("PROOFPATH AI - MASTER EVALUATION PIPELINE")
    print("=" * 70)

    print("\nLoading assessment reports...")

    assessment_report = load_json(ASSESSMENT_REPORT)
    ai_report = load_json(AI_REPORT)

    print("Assessment report loaded.")
    print("AI intelligence report loaded.")

    # Run all three validators.
    evidence_result = run_evidence_validator(
        assessment_report,
        ai_report
    )

    grounding_result = run_grounding_validator(
        assessment_report,
        ai_report
    )

    consistency_result = run_consistency_validator(
        assessment_report,
        ai_report
    )

    # Combine their summaries.
    master_summary = build_master_summary(
        evidence_result,
        grounding_result,
        consistency_result
    )

    overall_status = determine_evaluation_status(
        master_summary
    )

    # Build final report.
    master_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),

        "project": "ProofPath AI",

        "report_type": "Master Evaluation Report",

        "pipeline_version": "1.0",

        "overall_status": overall_status,

        "evaluation_summary": master_summary,

        "individual_reports": {
            "evidence_validator": str(
                EVIDENCE_REPORT.relative_to(PROJECT_ROOT)
            ),
            "grounding_validator": str(
                GROUNDING_REPORT.relative_to(PROJECT_ROOT)
            ),
            "consistency_validator": str(
                CONSISTENCY_REPORT.relative_to(PROJECT_ROOT)
            )
        },

        "evaluation_limitations": [
            "Evidence coverage is not a measure of developer competence.",
            "Source traceability does not prove that a claim is true.",
            "Grounding validation uses configured evidence patterns.",
            "Consistency validation compares interpretations, not factual accuracy.",
            "Manual review remains important for ambiguous or high-impact claims.",
            "Insufficient repository evidence does not mean the developer lacks a skill."
        ]
    }

    save_json(
        master_report,
        MASTER_REPORT
    )

    # Display final summary.
    print("\n" + "=" * 70)
    print("MASTER EVALUATION SUMMARY")
    print("=" * 70)

    print(
        "\nOverall status:",
        overall_status["status"]
    )

    print("\nEVIDENCE VALIDATION")
    for key, value in master_summary["evidence_validation"].items():
        print(f"{key}: {value}")

    print("\nGROUNDING VALIDATION")
    for key, value in master_summary["grounding_validation"].items():
        print(f"{key}: {value}")

    print("\nCONSISTENCY VALIDATION")
    for key, value in master_summary["consistency_validation"].items():
        print(f"{key}: {value}")

    print("\nREVIEW NOTES")
    if overall_status["issues"]:
        for issue in overall_status["issues"]:
            print(f"- {issue}")
    else:
        print("No configured review flags were raised.")

    print("\n" + "=" * 70)
    print("EVALUATION PIPELINE COMPLETED")
    print("=" * 70)

    print(f"\nMaster report saved to:\n{MASTER_REPORT}")

    return master_report


# ---------------------------------------------------------
# 8. ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    run_evaluation_pipeline()
