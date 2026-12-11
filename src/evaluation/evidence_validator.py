
"""
ProofPath AI - Evidence Validator

Purpose:
    Compare Gemini capability insights with the deterministic
    capability assessment and identify whether repository evidence
    is available for review.

Important:
    Evidence availability does not prove that an AI-generated claim
    is factually correct. This module performs traceability checks,
    not full semantic fact verification.
"""

from typing import Any


def _as_list(value: Any) -> list:
    """Return a list without failing on missing or unexpected values."""
    if isinstance(value, list):
        return value

    if isinstance(value, dict):
        return [value]

    return []


def _get_assessments(assessment_report: dict) -> list:
    """Extract deterministic capability assessments."""
    section = assessment_report.get("capability_assessment", {})
    return _as_list(section.get("assessments", []))


def _get_gemini_insights(ai_report: dict) -> list:
    """Extract Gemini capability insights."""
    intelligence = ai_report.get("intelligence", {})
    return _as_list(intelligence.get("capability_insights", []))


def _extract_evidence(assessment: dict) -> list:
    """
    Collect evidence from detected signals and supporting evidence.

    Evidence is deduplicated using source file, cell/line location,
    and evidence text.
    """
    evidence_items = []

    detected_signals = _as_list(
        assessment.get("detected_signals", [])
    )

    for signal in detected_signals:
        signal_name = signal.get("name") or signal.get("label")
        signal_id = signal.get("signal_id")

        sources = _as_list(signal.get("sources", []))

        for source in sources:
            evidence_items.append({
                "source_file": source.get("source_file"),
                "source_url": source.get("source_url"),
                "evidence_type": source.get("evidence_type"),
                "cell_index": source.get("cell_index"),
                "line_start": source.get("line_start"),
                "line_end": source.get("line_end"),
                "text": source.get("text", ""),
                "signal_id": signal_id,
                "signal_name": signal_name,
            })

    supporting_evidence = _as_list(
        assessment.get("supporting_evidence", [])
    )

    for item in supporting_evidence:
        matched_signals = _as_list(item.get("matched_signals", []))

        signal_names = [
            signal.get("name") or signal.get("label")
            for signal in matched_signals
        ]

        evidence_items.append({
            "source_file": item.get("source_file"),
            "source_url": item.get("source_url"),
            "evidence_type": item.get("evidence_type"),
            "cell_index": item.get("cell_index"),
            "line_start": item.get("line_start"),
            "line_end": item.get("line_end"),
            "text": item.get("text", ""),
            "signal_id": None,
            "signal_name": ", ".join(
                name for name in signal_names if name
            ),
        })

    # Remove duplicate evidence records.
    unique_evidence = []
    seen = set()

    for item in evidence_items:
        key = (
            item.get("source_file"),
            item.get("cell_index"),
            item.get("line_start"),
            item.get("line_end"),
            item.get("text"),
        )

        if key not in seen:
            seen.add(key)
            unique_evidence.append(item)

    return unique_evidence


def _source_location_status(evidence: dict) -> str:
    """Determine whether an evidence item has a usable source location."""
    if not evidence.get("source_file"):
        return "missing_source_file"

    if evidence.get("cell_index") is not None:
        return "traceable_to_notebook_cell"

    if evidence.get("line_start") is not None:
        return "traceable_to_source_lines"

    return "source_file_known_location_unavailable"


def validate_evidence(
    assessment_report: dict,
    ai_report: dict
) -> dict:
    """
    Validate evidence availability for Gemini capability insights.

    Checks:
        1. Whether Gemini refers to a known capability.
        2. Whether deterministic evidence exists for that capability.
        3. Whether evidence has source references.
        4. Whether evidence locations are available.
        5. Whether Gemini describes evidence for a capability
           with no deterministic evidence.

    This does not independently prove the factual correctness
    of individual natural-language claims.
    """

    assessments = _get_assessments(assessment_report)
    insights = _get_gemini_insights(ai_report)

    assessment_lookup = {}

    for assessment in assessments:
        capability = assessment.get("capability")

        if capability:
            assessment_lookup[capability.strip().lower()] = assessment

    results = []

    for insight in insights:
        capability = insight.get("capability", "")
        lookup_key = capability.strip().lower()

        deterministic = assessment_lookup.get(lookup_key)

        if deterministic is None:
            results.append({
                "capability": capability or "Unknown",
                "validation_status": "unknown_capability",
                "deterministic_status": None,
                "detected_signal_count": 0,
                "evidence_item_count": 0,
                "traceable_evidence_count": 0,
                "untraceable_evidence_count": 0,
                "ai_claim_count": len(
                    _as_list(insight.get("what_the_evidence_shows"))
                ),
                "claim_review_status":
                    "manual_review_required",
                "message":
                    "Gemini returned a capability not found in the "
                    "deterministic assessment.",
                "evidence": [],
            })
            continue

        evidence = _extract_evidence(deterministic)

        detected_signals = _as_list(
            deterministic.get("detected_signals", [])
        )

        claims = _as_list(
            insight.get("what_the_evidence_shows", [])
        )

        traceable_count = 0
        untraceable_count = 0

        evidence_results = []

        for item in evidence:
            location_status = _source_location_status(item)

            if location_status in (
                "traceable_to_notebook_cell",
                "traceable_to_source_lines",
            ):
                traceable_count += 1
            else:
                untraceable_count += 1

            evidence_results.append({
                **item,
                "location_status": location_status,
            })

        if not evidence:
            validation_status = "no_deterministic_evidence"
            message = (
                "No supporting evidence was found in the "
                "deterministic assessment."
            )
            claim_review_status = "unverified"
        elif traceable_count > 0:
            validation_status = "evidence_available"
            message = (
                "Deterministic evidence exists and at least one "
                "evidence item has a traceable source location."
            )
            claim_review_status = "manual_semantic_review_required"
        else:
            validation_status = "evidence_location_incomplete"
            message = (
                "Evidence exists, but its precise source location "
                "could not be established."
            )
            claim_review_status = "manual_review_required"

        results.append({
            "capability": capability,
            "validation_status": validation_status,
            "deterministic_status": deterministic.get("status"),
            "detected_signal_count": len(detected_signals),
            "evidence_item_count": len(evidence),
            "traceable_evidence_count": traceable_count,
            "untraceable_evidence_count": untraceable_count,
            "ai_claim_count": len(claims),
            "claim_review_status": claim_review_status,
            "message": message,
            "ai_claims_for_review": claims,
            "evidence": evidence_results,
        })

    total_insights = len(results)

    capabilities_with_evidence = sum(
        1 for item in results
        if item["evidence_item_count"] > 0
    )

    capabilities_without_evidence = sum(
        1 for item in results
        if item["validation_status"] == "no_deterministic_evidence"
    )

    unknown_capabilities = sum(
        1 for item in results
        if item["validation_status"] == "unknown_capability"
    )

    total_evidence = sum(
        item["evidence_item_count"] for item in results
    )

    total_traceable = sum(
        item["traceable_evidence_count"] for item in results
    )

    coverage_rate = (
        capabilities_with_evidence / total_insights * 100
        if total_insights else 0
    )

    traceability_rate = (
        total_traceable / total_evidence * 100
        if total_evidence else 0
    )

    return {
        "validator": "ProofPath Evidence Validator",
        "validator_version": "1.0",
        "validation_scope": (
            "Evidence availability and source traceability. "
            "Individual AI claims are not semantically verified."
        ),
        "summary": {
            "total_ai_capability_insights": total_insights,
            "capabilities_with_evidence": capabilities_with_evidence,
            "capabilities_without_evidence": capabilities_without_evidence,
            "unknown_capabilities": unknown_capabilities,
            "total_evidence_items": total_evidence,
            "traceable_evidence_items": total_traceable,
            "evidence_coverage_rate": round(coverage_rate, 2),
            "source_traceability_rate": round(traceability_rate, 2),
        },
        "capability_results": results,
        "limitations": [
            "Evidence availability does not prove an AI claim is true.",
            "Natural-language claims require semantic or human review.",
            "Static evidence inspection does not execute the repository code.",
            "Source references do not independently establish code authorship.",
            "A missing repository signal does not prove a developer lacks a skill.",
        ],
    }
