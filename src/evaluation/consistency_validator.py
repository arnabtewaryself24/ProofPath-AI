
import json
import re
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ASSESSMENT_REPORT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "proofpath_assessment_report.json"
)

AI_REPORT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "proofpath_ai_intelligence_report.json"
)

OUTPUT_REPORT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "proofpath_consistency_report.json"
)


# Phrases that indicate the interpretation Gemini is making.
ABSENCE_PATTERNS = [
    r"\bno evidence\b",
    r"\binsufficient evidence\b",
    r"\bno clear evidence\b",
    r"\bnot demonstrated\b",
    r"\bnot found in the repository\b",
    r"\bdoes not demonstrate\b",
    r"\bcannot establish\b",
]

PARTIAL_PATTERNS = [
    r"\bpartial evidence\b",
    r"\blimited evidence\b",
    r"\bsome evidence\b",
    r"\bsuggests\b",
    r"\bindicates some\b",
    r"\bbasic evidence\b",
    r"\binitial evidence\b",
]

POSITIVE_PATTERNS = [
    r"\bevidence demonstrates\b",
    r"\bdemonstrates\b",
    r"\bshows evidence of\b",
    r"\bevidence supports\b",
    r"\bshows capability in\b",
    r"\bimplemented\b",
    r"\bperformed\b",
    r"\bused\b",
]

STRONG_CLAIM_PATTERNS = [
    r"\bexpert\b",
    r"\bproficient\b",
    r"\badvanced expertise\b",
    r"\bmastery\b",
    r"\bhighly skilled\b",
    r"\bprofessional-level\b",
]


def load_json(path):
    """Load a JSON file and return its contents."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    """Save a dictionary as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def get_nested(data, keys, default=None):
    """Safely retrieve a nested dictionary value."""
    current = data

    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]

    return current


def as_list(value):
    """Normalize a value into a list."""
    if value is None:
        return []

    if isinstance(value, list):
        return value

    return [value]


def normalize_text(value):
    """Convert text or a list of text values into lowercase searchable text."""
    if value is None:
        return ""

    if isinstance(value, str):
        return value.lower()

    if isinstance(value, list):
        return " ".join(normalize_text(item) for item in value)

    if isinstance(value, dict):
        return " ".join(normalize_text(item) for item in value.values())

    return str(value).lower()


def get_deterministic_assessments(report):
    """Read capability assessments from the deterministic report."""
    assessments = get_nested(
        report,
        ["capability_assessment", "assessments"],
        []
    )

    if not assessments:
        assessments = report.get("assessments", [])

    return [
        item for item in as_list(assessments)
        if isinstance(item, dict)
    ]


def get_ai_capability_insights(report):
    """Read Gemini's capability-level interpretations."""
    insights = get_nested(
        report,
        ["intelligence", "capability_insights"],
        []
    )

    if not insights:
        insights = report.get("capability_insights", [])

    return [
        item for item in as_list(insights)
        if isinstance(item, dict)
    ]


def classify_ai_interpretation(insight):
    """
    Classify Gemini's interpretation using conservative phrase matching.

    This is a rule-based consistency check, not an understanding or
    truth-detection system.
    """
    assessment_text = normalize_text(insight.get("assessment"))

    shows_text = normalize_text(
        insight.get("what_the_evidence_shows", [])
    )

    limitations_text = normalize_text(
        insight.get("what_cannot_be_concluded", [])
    )

    combined_text = " ".join([
        assessment_text,
        shows_text,
        limitations_text
    ])

    # Strong capability claims are separated from ordinary positive evidence.
    strong_claims = [
        pattern for pattern in STRONG_CLAIM_PATTERNS
        if re.search(pattern, assessment_text)
    ]

    if strong_claims:
        return {
            "classification": "strong_claim",
            "matched_patterns": strong_claims,
            "reason": "Gemini uses language suggesting a high level of proficiency."
        }

    absence_matches = [
        pattern for pattern in ABSENCE_PATTERNS
        if re.search(pattern, assessment_text)
    ]

    # Absence language in the assessment takes precedence over positive
    # words that may appear in the evidence description.
    if absence_matches:
        return {
            "classification": "absence",
            "matched_patterns": absence_matches,
            "reason": "Gemini indicates that evidence is absent or insufficient."
        }

    partial_matches = [
        pattern for pattern in PARTIAL_PATTERNS
        if re.search(pattern, assessment_text)
    ]

    if partial_matches:
        return {
            "classification": "partial",
            "matched_patterns": partial_matches,
            "reason": "Gemini describes limited or partial evidence."
        }

    positive_matches = [
        pattern for pattern in POSITIVE_PATTERNS
        if re.search(pattern, assessment_text)
    ]

    if positive_matches:
        return {
            "classification": "positive",
            "matched_patterns": positive_matches,
            "reason": "Gemini describes evidence of capability."
        }

    # Check whether Gemini explicitly describes evidence in its evidence list.
    if shows_text.strip():
        return {
            "classification": "positive",
            "matched_patterns": ["what_the_evidence_shows is not empty"],
            "reason": "Gemini provides evidence descriptions but no clear assessment phrase."
        }

    if limitations_text.strip():
        return {
            "classification": "unclear",
            "matched_patterns": [],
            "reason": "Gemini lists limitations without a clear capability interpretation."
        }

    return {
        "classification": "unclear",
        "matched_patterns": [],
        "reason": "The AI interpretation could not be classified confidently."
    }


def normalize_deterministic_status(status):
    """Map deterministic assessment labels to consistent categories."""
    text = normalize_text(status)

    if "insufficient" in text:
        return "insufficient"

    if "partial" in text:
        return "partial"

    if "evidence found" in text or text.strip() == "supported":
        return "evidence_found"

    return "unknown"


def compare_interpretations(deterministic_status, ai_classification):
    """Compare the two interpretations and explain any disagreement."""
    if deterministic_status == "unknown":
        return {
            "consistency_status": "manual_review_required",
            "reason": "The deterministic assessment status is not recognized."
        }

    if ai_classification == "unclear":
        return {
            "consistency_status": "manual_review_required",
            "reason": "Gemini's interpretation is too ambiguous for automatic comparison."
        }

    if ai_classification == "strong_claim":
        if deterministic_status in ["insufficient", "partial"]:
            return {
                "consistency_status": "potential_conflict",
                "reason": (
                    "Gemini uses strong proficiency language, while the "
                    "deterministic assessment provides only limited evidence."
                )
            }

        return {
            "consistency_status": "manual_review_required",
            "reason": (
                "Gemini makes a strong proficiency claim. Repository evidence "
                "alone should not be treated as proof of professional proficiency."
            )
        }

    if deterministic_status == "insufficient":
        if ai_classification in ["positive", "partial"]:
            return {
                "consistency_status": "potential_conflict",
                "reason": (
                    "Gemini describes capability evidence, but the deterministic "
                    "assessment found no configured signals for this capability."
                )
            }

        return {
            "consistency_status": "consistent",
            "reason": (
                "Both assessments indicate that sufficient repository evidence "
                "was not found."
            )
        }

    if deterministic_status == "partial":
        if ai_classification == "absence":
            return {
                "consistency_status": "potential_conflict",
                "reason": (
                    "The deterministic assessment found partial evidence, "
                    "but Gemini describes the evidence as absent."
                )
            }

        return {
            "consistency_status": "consistent",
            "reason": (
                "Gemini's interpretation does not directly contradict the "
                "deterministic finding of partial evidence."
            )
        }

    if deterministic_status == "evidence_found":
        if ai_classification == "absence":
            return {
                "consistency_status": "potential_conflict",
                "reason": (
                    "The deterministic assessment found evidence, but Gemini "
                    "describes the evidence as absent."
                )
            }

        return {
            "consistency_status": "consistent",
            "reason": (
                "Gemini's interpretation is compatible with the deterministic "
                "finding that evidence was found."
            )
        }

    return {
        "consistency_status": "manual_review_required",
        "reason": "No comparison rule was available for this combination."
    }


def validate_consistency(assessment_report, ai_report):
    """Compare every capability present in both reports."""
    deterministic_items = get_deterministic_assessments(assessment_report)
    ai_items = get_ai_capability_insights(ai_report)

    deterministic_lookup = {
        normalize_text(item.get("capability")): item
        for item in deterministic_items
        if item.get("capability")
    }

    ai_lookup = {
        normalize_text(item.get("capability")): item
        for item in ai_items
        if item.get("capability")
    }

    all_capabilities = sorted(
        set(deterministic_lookup) | set(ai_lookup)
    )

    results = []

    for capability_key in all_capabilities:
        deterministic = deterministic_lookup.get(capability_key)
        ai_insight = ai_lookup.get(capability_key)

        if deterministic is None or ai_insight is None:
            results.append({
                "capability": (
                    (deterministic or ai_insight).get("capability")
                ),
                "consistency_status": "manual_review_required",
                "reason": (
                    "Capability is missing from one of the two reports."
                ),
                "deterministic_status": (
                    deterministic.get("status") if deterministic else None
                ),
                "ai_interpretation": (
                    ai_insight.get("assessment") if ai_insight else None
                )
            })
            continue

        deterministic_status = normalize_deterministic_status(
            deterministic.get("status")
        )

        ai_result = classify_ai_interpretation(ai_insight)

        comparison = compare_interpretations(
            deterministic_status,
            ai_result["classification"]
        )

        results.append({
            "capability": deterministic.get("capability"),
            "deterministic_status": deterministic.get("status"),
            "deterministic_signal_count": deterministic.get(
                "total_signals_found", 0
            ),
            "ai_interpretation": ai_insight.get("assessment", ""),
            "ai_classification": ai_result["classification"],
            "ai_matched_patterns": ai_result["matched_patterns"],
            "consistency_status": comparison["consistency_status"],
            "reason": comparison["reason"],
            "classification_reason": ai_result["reason"]
        })

    total = len(results)

    consistent = sum(
        item["consistency_status"] == "consistent"
        for item in results
    )

    conflicts = sum(
        item["consistency_status"] == "potential_conflict"
        for item in results
    )

    manual_review = sum(
        item["consistency_status"] == "manual_review_required"
        for item in results
    )

    summary = {
        "total_capabilities_compared": total,
        "consistent_capabilities": consistent,
        "potential_conflicts": conflicts,
        "manual_review_required": manual_review,
        "consistency_rate": (
            round((consistent / total) * 100, 2)
            if total else 0.0
        ),
        "note": (
            "Consistency rate measures agreement between two assessment "
            "outputs. It is not a measure of model accuracy or developer skill."
        )
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validator": "ProofPath AI Consistency Validator",
        "validator_version": "1.0",
        "summary": summary,
        "capability_results": results,
        "limitations": [
            "This validator uses phrase patterns and deterministic status comparisons.",
            "It does not independently establish whether Gemini's claims are true.",
            "A consistent result does not prove that a capability is professionally mastered.",
            "Ambiguous or strong proficiency claims may require human review.",
            "The comparison is limited to the repository evidence collected by ProofPath AI."
        ]
    }


def run_consistency_validation():
    """Load reports, validate consistency, and save the result."""
    assessment_report = load_json(ASSESSMENT_REPORT)
    ai_report = load_json(AI_REPORT)

    result = validate_consistency(
        assessment_report,
        ai_report
    )

    save_json(result, OUTPUT_REPORT)

    print("\n" + "=" * 65)
    print("PROOFPATH AI — CONSISTENCY VALIDATOR")
    print("=" * 65)

    print("\nSUMMARY")
    for key, value in result["summary"].items():
        print(f"{key}: {value}")

    print("\nCAPABILITY RESULTS")

    for item in result["capability_results"]:
        print(f"\nCapability: {item['capability']}")
        print(
            f"Deterministic status: "
            f"{item.get('deterministic_status', 'Not available')}"
        )
        print(
            f"AI classification: "
            f"{item.get('ai_classification', 'Not available')}"
        )
        print(
            f"Consistency: {item['consistency_status']}"
        )
        print(f"Reason: {item['reason']}")

    print("\n" + "=" * 65)
    print(f"Report saved to: {OUTPUT_REPORT}")
    print("=" * 65)

    return result


if __name__ == "__main__":
    run_consistency_validation()
