
"""
ProofPath AI - Hybrid Capability Assessor

Produces cautious evidence coverage assessments.

Similarity is not treated as proficiency probability.
Deterministic signals are inspected independently.
All signal-bearing evidence returned by the ranker is considered.
"""

from src.semantic.evidence_ranker import rank_evidence


def assess_capabilities(
    evidence_items,
    claimed_skills=None,
    top_k=5,
):
    ranked = rank_evidence(
        evidence_items=evidence_items,
        claimed_skills=claimed_skills,
        top_k=top_k,
    )

    assessments = []

    for capability, matches in ranked.items():

        all_signals = {}
        supporting_evidence = []

        for item in matches:
            signals = item.get("matched_signals", [])

            if signals:
                supporting_evidence.append(item)

            for signal in signals:
                signal_id = signal["signal_id"]

                if signal_id not in all_signals:
                    all_signals[signal_id] = {
                        **signal,
                        "name": signal.get(
                            "name",
                            signal.get("label", signal_id),
                        ),
                        "label": signal.get(
                            "label",
                            signal.get("name", signal_id),
                        ),
                        "sources": [],
                    }

                source = {
                    "source_file": item.get(
                        "source_file", "Unknown"
                    ),
                    "source_url": item.get("source_url", ""),
                    "evidence_type": item.get(
                        "evidence_type",
                        "Repository content",
                    ),
                    "cell_index": item.get("cell_index"),
                    "line_start": item.get("line_start"),
                    "line_end": item.get("line_end"),
                    "text": item.get("text", ""),
                }

                if source not in all_signals[signal_id]["sources"]:
                    all_signals[signal_id]["sources"].append(source)

        total_signals = len(all_signals)

        stronger_signals = sum(
            1
            for signal in all_signals.values()
            if signal["strong"]
        )

        best_similarity = (
            max(item["similarity"] for item in matches)
            if matches
            else 0.0
        )

        # Conservative evidence coverage rules.
        if total_signals >= 2 and stronger_signals >= 1:
            status = "Evidence found"

            explanation = (
                f"Found {total_signals} distinct implementation "
                f"signals, including {stronger_signals} stronger "
                "evidence signal(s). Inspect the cited sources "
                "to understand the demonstrated work."
            )

        elif total_signals >= 1:
            status = "Partial evidence"

            explanation = (
                f"Found {total_signals} implementation signal(s), "
                "but the evidence is not yet sufficient for broader "
                "coverage of this capability."
            )

        else:
            status = "Insufficient evidence"

            explanation = (
                "No configured implementation signals were detected "
                "in the inspected evidence. This does not mean the "
                "developer lacks this capability."
            )

        supporting_evidence.sort(
            key=lambda item: (
                len(item["matched_signals"]),
                item["hybrid_score"],
            ),
            reverse=True,
        )

        assessments.append({
            "capability": capability,
            "status": status,
            "best_similarity": round(best_similarity, 4),
            "total_signals_found": total_signals,
            "stronger_signals_found": stronger_signals,
            "detected_signals": list(all_signals.values()),
            "explanation": explanation,
            "supporting_evidence": supporting_evidence,
            "evidence_count": len(supporting_evidence),
        })

    return {
        "assessment_type": "HYBRID_CAPABILITY_ASSESSMENT",
        "model": "all-MiniLM-L6-v2",
        "assessment_method": {
            "semantic_matching": True,
            "deterministic_signal_detection": True,
            "cross_cell_evidence_aggregation": True,
            "all_signal_bearing_evidence_retained": True,
        },
        "assessments": assessments,
        "limitations": [
            "Similarity is a retrieval signal, not a probability of proficiency.",
            "Configured patterns are indicators, not proof of competence.",
            "The rubric requires evaluation against manually reviewed examples.",
            "Repository evidence does not independently establish authorship.",
            "Only the supplied evidence items are considered.",
            "Insufficient evidence does not mean absence of ability.",
        ],
    }
