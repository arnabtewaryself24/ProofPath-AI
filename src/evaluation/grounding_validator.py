
"""
ProofPath AI - Grounding Validator v2

Uses concept-based matching instead of generic keyword overlap.

The validator:
1. Extracts Gemini's evidence claims.
2. Retrieves deterministic evidence for each capability.
3. Identifies concepts that the claim requires.
4. Searches source text and signal metadata for those concepts.
5. Produces claim-level results with source references.

Important:
This is a deterministic evidence-screening system.
It does not independently establish semantic truth.
"""

import re
from typing import Any


# ---------------------------------------------------------
# 1. CONCEPT DEFINITIONS
# ---------------------------------------------------------

CLAIM_CONCEPTS = {
    "python_imports": {
        "claim_patterns": [
            r"\bimport(?:ing)?\b",
            r"\blibrar(?:y|ies)\b",
            r"\bmodules?\b",
        ],
        "evidence_patterns": [
            r"\bimport\s+",
            r"\bfrom\s+\w+\s+import\b",
        ],
    },

    "mathematical_operations": {
        "claim_patterns": [
            r"\bmathematical\b",
            r"\bmath(?:ematical)? operations\b",
        ],
        "evidence_patterns": [
            r"\bmath\.",
            r"\bsqrt\s*\(",
            r"\bmean\s*\(",
            r"\bsum\s*\(",
        ],
    },

    "pandas_dataframe": {
        "claim_patterns": [
            r"\bpandas\b",
            r"\bdataframes?\b",
        ],
        "evidence_patterns": [
            r"\bpd\.dataframe\s*\(",
            r"\bpandas\.dataframe\s*\(",
            r"\bdataframe\s*\(",
        ],
    },

    "null_value_check": {
        "claim_patterns": [
            r"\bnull\b",
            r"\bmissing values?\b",
            r"\bnull values?\b",
        ],
        "evidence_patterns": [
            r"\.isnull\s*\(",
            r"\.isna\s*\(",
            r"\bisnull\s*\(",
            r"\bisna\s*\(",
        ],
    },

    "seaborn_visualization": {
        "claim_patterns": [
            r"\bseaborn\b",
            r"\bpairplots?\b",
        ],
        "evidence_patterns": [
            r"\bsns\.pairplot\s*\(",
            r"\bseaborn\.pairplot\s*\(",
        ],
    },

    "knn_classifier": {
        "claim_patterns": [
            r"\bknn\b",
            r"\bk[- ]?nearest\b",
            r"\bkneighborsclassifier\b",
        ],
        "evidence_patterns": [
            r"\bkneighborsclassifier\b",
            r"\bkneighbors\s*\(",
        ],
    },

    "model_training": {
        "claim_patterns": [
            r"\bfitting\b",
            r"\bfitted\b",
            r"\bmodel training\b",
            r"\btraining a model\b",
        ],
        "evidence_patterns": [
            r"\.fit\s*\(",
        ],
    },

    "model_prediction": {
        "claim_patterns": [
            r"\bpredict(?:ion|ions)?\b",
        ],
        "evidence_patterns": [
            r"\.predict\s*\(",
        ],
    },

    "train_test_split": {
        "claim_patterns": [
            r"\btrain_test_split\b",
            r"\bsplitting data\b",
            r"\btraining and testing\b",
        ],
        "evidence_patterns": [
            r"\btrain_test_split\s*\(",
        ],
    },

    "accuracy_evaluation": {
        "claim_patterns": [
            r"\baccuracy\b",
            r"\baccuracy_score\b",
            r"\bevaluating performance\b",
        ],
        "evidence_patterns": [
            r"\baccuracy_score\s*\(",
            r"\baccuracy\s*\(",
        ],
    },

    "standard_scaler": {
        "claim_patterns": [
            r"\bstandardscaler\b",
            r"\bfeature normalization\b",
            r"\bfeature scaling\b",
            r"\bnormalization\b",
        ],
        "evidence_patterns": [
            r"\bstandardscaler\b",
            r"\bfit_transform\s*\(",
            r"\.transform\s*\(",
        ],
    },

    "reusable_code": {
        "claim_patterns": [
            r"\breusable\b",
            r"\bfunctions?\b",
            r"\bobject[- ]oriented\b",
            r"\bclasses\b",
            r"\bmodules\b",
        ],
        "evidence_patterns": [
            r"^\s*def\s+\w+\s*\(",
            r"^\s*class\s+\w+",
        ],
    },

    "automated_testing": {
        "claim_patterns": [
            r"\bautomated tests?\b",
            r"\bunit tests?\b",
            r"\bpytest\b",
            r"\btesting framework\b",
        ],
        "evidence_patterns": [
            r"\bpytest\b",
            r"\bunittest\b",
            r"\bassert\s+",
            r"\btest_\w+\s*\(",
        ],
    },

    "exception_handling": {
        "claim_patterns": [
            r"\bexception handling\b",
            r"\berror handling\b",
        ],
        "evidence_patterns": [
            r"\btry\s*:",
            r"\bexcept\b",
        ],
    },

    "ai_api": {
        "claim_patterns": [
            r"\bai model api\b",
            r"\bexternal ai api\b",
            r"\bgenerative ai api\b",
            r"\bllm api\b",
        ],
        "evidence_patterns": [
            r"\bgeneratecontent\b",
            r"\bchatcompletion\b",
            r"\bopenai\b",
            r"\bgemini\b",
            r"\banthropic\b",
        ],
    },

    "embeddings": {
        "claim_patterns": [
            r"\bembeddings?\b",
            r"\btext embeddings?\b",
        ],
        "evidence_patterns": [
            r"\bembedding\b",
            r"\bsentence_transformer\b",
            r"\bencode\s*\(",
        ],
    },

    "retrieval_augmented_generation": {
        "claim_patterns": [
            r"\brag\b",
            r"\bretrieval[- ]augmented generation\b",
        ],
        "evidence_patterns": [
            r"\bretrieval augmented generation\b",
            r"\bvectorstore\b",
            r"\bvector database\b",
        ],
    },
}


# ---------------------------------------------------------
# 2. GENERAL HELPERS
# ---------------------------------------------------------

def as_list(value: Any) -> list:
    """Convert a value into a list safely."""
    if isinstance(value, list):
        return value

    if isinstance(value, dict):
        return [value]

    return []


def matches_any(text: str, patterns: list) -> bool:
    """Check whether text matches any regular expression."""
    if not isinstance(text, str):
        return False

    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


# ---------------------------------------------------------
# 3. LOAD DETERMINISTIC ASSESSMENTS
# ---------------------------------------------------------

def get_assessment_lookup(assessment_report: dict) -> dict:
    """Create a capability-to-assessment lookup."""

    section = assessment_report.get(
        "capability_assessment", {}
    )

    assessments = as_list(
        section.get("assessments", [])
    )

    lookup = {}

    for assessment in assessments:
        capability = assessment.get("capability")

        if capability:
            lookup[capability.strip().lower()] = assessment

    return lookup


# ---------------------------------------------------------
# 4. EXTRACT CAPABILITY EVIDENCE
# ---------------------------------------------------------

def get_capability_evidence(assessment: dict) -> list:
    """Extract source evidence from detected signals and ranked evidence."""

    evidence = []

    signals = as_list(
        assessment.get("detected_signals", [])
    )

    for signal in signals:

        sources = as_list(
            signal.get("sources", [])
        )

        for source in sources:
            evidence.append({
                "text": source.get("text", ""),
                "source_file": source.get("source_file"),
                "source_url": source.get("source_url"),
                "cell_index": source.get("cell_index"),
                "line_start": source.get("line_start"),
                "line_end": source.get("line_end"),
                "signal_id": signal.get("signal_id"),
                "signal_name": (
                    signal.get("name")
                    or signal.get("label")
                ),
            })

    supporting = as_list(
        assessment.get("supporting_evidence", [])
    )

    for item in supporting:

        matched_signals = as_list(
            item.get("matched_signals", [])
        )

        if not matched_signals:
            evidence.append({
                "text": item.get("text", ""),
                "source_file": item.get("source_file"),
                "source_url": item.get("source_url"),
                "cell_index": item.get("cell_index"),
                "line_start": item.get("line_start"),
                "line_end": item.get("line_end"),
                "signal_id": None,
                "signal_name": None,
            })

        for signal in matched_signals:
            evidence.append({
                "text": item.get("text", ""),
                "source_file": item.get("source_file"),
                "source_url": item.get("source_url"),
                "cell_index": item.get("cell_index"),
                "line_start": item.get("line_start"),
                "line_end": item.get("line_end"),
                "signal_id": signal.get("signal_id"),
                "signal_name": (
                    signal.get("name")
                    or signal.get("label")
                ),
            })

    # Deduplicate identical source records.
    unique = []
    seen = set()

    for item in evidence:
        key = (
            item.get("source_file"),
            item.get("cell_index"),
            item.get("line_start"),
            item.get("text"),
            item.get("signal_id"),
        )

        if key not in seen:
            seen.add(key)
            unique.append(item)

    return unique


# ---------------------------------------------------------
# 5. IDENTIFY CLAIM CONCEPTS
# ---------------------------------------------------------

def identify_claim_concepts(claim: str) -> list:
    """Identify technical concepts mentioned in a claim."""

    concepts = []

    for concept, rules in CLAIM_CONCEPTS.items():

        if matches_any(
            claim,
            rules["claim_patterns"]
        ):
            concepts.append(concept)

    return concepts


# ---------------------------------------------------------
# 6. MATCH CONCEPTS AGAINST EVIDENCE
# ---------------------------------------------------------

def find_concept_evidence(
    concept: str,
    evidence: list
) -> list:
    """Find evidence records matching a particular concept."""

    rules = CLAIM_CONCEPTS[concept]

    matched_evidence = []

    for item in evidence:

        text = item.get("text", "")
        signal_id = item.get("signal_id", "")
        signal_name = item.get("signal_name", "")

        searchable_text = " ".join([
            str(text),
            str(signal_id),
            str(signal_name),
        ])

        if matches_any(
            searchable_text,
            rules["evidence_patterns"]
        ):
            matched_evidence.append(item)

    return matched_evidence


# ---------------------------------------------------------
# 7. VALIDATE ONE CLAIM
# ---------------------------------------------------------

def validate_claim(
    claim: str,
    evidence: list
) -> dict:
    """Evaluate the concepts contained in one Gemini claim."""

    concepts = identify_claim_concepts(claim)

    if not concepts:
        return {
            "claim": claim,
            "grounding_status": "manual_review_required",
            "concept_count": 0,
            "matched_concept_count": 0,
            "concept_coverage": 0.0,
            "concept_results": [],
            "supporting_sources": [],
            "message": (
                "No configured technical concepts were identified. "
                "Manual review is required."
            ),
        }

    concept_results = []
    matched_sources = []

    for concept in concepts:

        concept_evidence = find_concept_evidence(
            concept,
            evidence
        )

        is_supported = len(concept_evidence) > 0

        concept_results.append({
            "concept": concept,
            "supported": is_supported,
            "evidence_count": len(concept_evidence),
        })

        matched_sources.extend(concept_evidence)

    matched_count = sum(
        1 for item in concept_results
        if item["supported"]
    )

    coverage = matched_count / len(concepts)

    if matched_count == len(concepts):
        status = "supported"
        message = (
            "All identified claim concepts have matching "
            "repository evidence."
        )

    elif matched_count > 0:
        status = "partially_supported"
        message = (
            "Some identified claim concepts have supporting "
            "evidence, but others remain unverified."
        )

    else:
        status = "unverified"
        message = (
            "No matching repository evidence was found "
            "for the identified claim concepts."
        )

    # Keep only unique source references.
    unique_sources = []
    seen_sources = set()

    for item in matched_sources:

        key = (
            item.get("source_file"),
            item.get("cell_index"),
            item.get("line_start"),
            item.get("signal_id"),
        )

        if key not in seen_sources:
            seen_sources.add(key)

            unique_sources.append({
                "source_file": item.get("source_file"),
                "source_url": item.get("source_url"),
                "cell_index": item.get("cell_index"),
                "line_start": item.get("line_start"),
                "signal_id": item.get("signal_id"),
                "signal_name": item.get("signal_name"),
            })

    return {
        "claim": claim,
        "grounding_status": status,
        "concept_count": len(concepts),
        "matched_concept_count": matched_count,
        "concept_coverage": round(coverage, 4),
        "concept_results": concept_results,
        "supporting_sources": unique_sources,
        "message": message,
    }


# ---------------------------------------------------------
# 8. VALIDATE ALL GEMINI CLAIMS
# ---------------------------------------------------------

def validate_grounding(
    assessment_report: dict,
    ai_report: dict
) -> dict:
    """Evaluate all Gemini capability claims."""

    assessment_lookup = get_assessment_lookup(
        assessment_report
    )

    intelligence = ai_report.get("intelligence", {})

    insights = as_list(
        intelligence.get("capability_insights", [])
    )

    capability_results = []

    total_claims = 0
    supported = 0
    partially_supported = 0
    unverified = 0
    manual_review = 0

    for insight in insights:

        capability = insight.get(
            "capability", "Unknown"
        )

        assessment = assessment_lookup.get(
            capability.strip().lower()
        )

        claims = as_list(
            insight.get("what_the_evidence_shows", [])
        )

        if assessment is None:
            capability_results.append({
                "capability": capability,
                "validation_status": "unknown_capability",
                "claims": [],
            })
            continue

        evidence = get_capability_evidence(
            assessment
        )

        claim_results = []

        for claim in claims:

            result = validate_claim(
                claim,
                evidence
            )

            total_claims += 1

            status = result["grounding_status"]

            if status == "supported":
                supported += 1

            elif status == "partially_supported":
                partially_supported += 1

            elif status == "unverified":
                unverified += 1

            else:
                manual_review += 1

            claim_results.append(result)

        capability_results.append({
            "capability": capability,
            "deterministic_status": assessment.get("status"),
            "evidence_item_count": len(evidence),
            "claim_count": len(claim_results),
            "claims": claim_results,
        })

    supported_rate = (
        supported / total_claims * 100
        if total_claims else 0
    )

    return {
        "validator": "ProofPath Grounding Validator",
        "validator_version": "2.0",
        "method": "Concept-based deterministic evidence matching",
        "summary": {
            "total_claims": total_claims,
            "supported_claims": supported,
            "partially_supported_claims": partially_supported,
            "unverified_claims": unverified,
            "manual_review_claims": manual_review,
            "supported_rate": round(supported_rate, 2),
        },
        "capability_results": capability_results,
        "limitations": [
            "Concept matching does not establish complete semantic correctness.",
            "A matched source may support only part of a compound claim.",
            "Configured patterns may miss valid implementations.",
            "The validator does not execute repository code.",
            "Claims about professional competence require broader evaluation.",
            "Human review is recommended for important conclusions.",
        ],
    }
