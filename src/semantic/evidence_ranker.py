
"""
ProofPath AI - Hybrid Evidence Ranker

Combines:
1. Semantic similarity
2. Deterministic implementation signals
3. Source-level evidence provenance

All evidence containing detected implementation signals is retained,
even when it falls outside the semantic top_k results.
"""

from src.semantic.capability_rubric import CAPABILITY_RUBRIC
from src.semantic.semantic_matcher import match_texts


def build_capability_queries(claimed_skills=None):
    if claimed_skills:
        requested = {skill.lower() for skill in claimed_skills}

        selected = {
            name: details
            for name, details in CAPABILITY_RUBRIC.items()
            if name.lower() in requested
        }
    else:
        selected = CAPABILITY_RUBRIC

    queries = []

    for capability, details in selected.items():
        query = (
            f"{capability}. "
            f"{details['description']} "
            f"Evidence signals: "
            f"{', '.join(details['signals'])}. "
            f"Stronger signals: "
            f"{', '.join(details['stronger_signals'])}."
        )

        queries.append({
            "capability": capability,
            "query": query,
        })

    return queries


def detect_signals(text, capability_details):
    """Detect configured implementation patterns in evidence."""

    normalized = str(text).lower()
    detected = []

    for pattern in capability_details.get("patterns", []):
        matched_terms = [
            term
            for term in pattern["terms"]
            if term.lower() in normalized
        ]

        if matched_terms:
            detected.append({
                "signal_id": pattern["id"],
                "name": pattern["label"],
                "label": pattern["label"],
                "matched_terms": matched_terms,
                "strong": pattern["strong"],
            })

    return detected


def rank_evidence(evidence_items, claimed_skills=None, top_k=5):
    valid_evidence = [
        item
        for item in evidence_items
        if isinstance(item, dict)
        and str(item.get("text", "")).strip()
    ]

    queries = build_capability_queries(claimed_skills)

    if not valid_evidence:
        return {
            item["capability"]: []
            for item in queries
        }

    query_texts = [item["query"] for item in queries]

    evidence_texts = [
        str(item["text"])
        for item in valid_evidence
    ]

    similarity_matrix = match_texts(
        query_texts,
        evidence_texts,
    )

    ranked_results = {}

    for query_index, query in enumerate(queries):
        capability = query["capability"]
        details = CAPABILITY_RUBRIC[capability]
        scores = similarity_matrix[query_index]

        capability_results = []

        for index, original in enumerate(valid_evidence):
            similarity = float(scores[index])

            signals = detect_signals(
                original["text"],
                details,
            )

            signal_strength = min(len(signals) / 3.0, 1.0)

            hybrid_score = (
                0.35 * max(similarity, 0.0)
                + 0.65 * signal_strength
            )

            capability_results.append({
                "capability": capability,
                "similarity": round(similarity, 4),
                "signal_strength": round(signal_strength, 4),
                "hybrid_score": round(hybrid_score, 4),
                "matched_signals": signals,
                "text": original["text"],
                "source_file": original.get(
                    "source_file", "Unknown"
                ),
                "source_url": original.get(
                    "source_url", ""
                ),
                "evidence_type": original.get(
                    "evidence_type", "Repository content"
                ),
                "cell_index": original.get("cell_index"),
                "line_start": original.get("line_start"),
                "line_end": original.get("line_end"),
            })

        capability_results.sort(
            key=lambda item: (
                len(item["matched_signals"]),
                item["hybrid_score"],
                item["similarity"],
            ),
            reverse=True,
        )

        # Retain the semantic top_k and every chunk containing
        # a deterministic implementation signal.
        selected_results = capability_results[:top_k]

        selected_ids = {
            id(item) for item in selected_results
        }

        for item in capability_results:
            if item["matched_signals"] and id(item) not in selected_ids:
                selected_results.append(item)
                selected_ids.add(id(item))

        ranked_results[capability] = selected_results

    return ranked_results
