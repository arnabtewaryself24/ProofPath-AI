
"""
ProofPath AI - Human Review Interface for AI Claims

This module adds a human review workflow for claims
flagged by the Grounding Validator.

It does not modify the existing GitHub commit annotation system.
"""

import json
import sys
from pathlib import Path

import streamlit as st
import pandas as pd


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.evaluation.claim_review_manager import (
    build_review_queue,
    load_queue,
    save_review_decision,
    get_review_summary,
    REVIEW_QUEUE_PATH,
)


# ============================================================
# HELPERS
# ============================================================

def parse_json_field(value):
    """Safely parse JSON stored inside CSV fields."""

    if not value:
        return []

    try:
        parsed = json.loads(value)

        if isinstance(parsed, list):
            return parsed

        return [parsed]

    except (json.JSONDecodeError, TypeError):
        return []


def display_sources(sources):
    """Display supporting source locations."""

    if not sources:
        st.info(
            "No supporting source locations were attached "
            "to this claim."
        )
        return

    st.markdown("#### Supporting repository evidence")

    for index, source in enumerate(sources, start=1):

        if not isinstance(source, dict):
            continue

        source_file = source.get(
            "source_file", "Unknown file"
        )

        source_url = source.get("source_url", "")

        cell_index = source.get("cell_index")

        line_start = source.get("line_start")

        signal_name = source.get(
            "signal_name", "Evidence signal"
        )

        with st.expander(
            f"{index}. {source_file} — {signal_name}"
        ):

            st.write(f"**File:** {source_file}")

            if cell_index is not None:
                st.write(f"**Notebook cell:** {cell_index}")

            if line_start is not None:
                st.write(f"**Starting line:** {line_start}")

            if source_url:
                st.markdown(
                    f"[Open source file]({source_url})"
                )


def display_concepts(concepts):
    """Display concept-level grounding results."""

    if not concepts:
        st.info("No concept-level results available.")
        return

    st.markdown("#### Concept verification")

    concept_rows = []

    for concept in concepts:

        if not isinstance(concept, dict):
            continue

        concept_rows.append({
            "Concept": concept.get("concept", "Unknown"),
            "Evidence found": (
                "Yes" if concept.get("supported") else "No"
            ),
            "Evidence count": concept.get(
                "evidence_count", 0
            ),
        })

    if concept_rows:
        st.dataframe(
            pd.DataFrame(concept_rows),
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# MAIN REVIEW INTERFACE
# ============================================================

def render_ai_claim_review():

    st.divider()

    st.title("AI Claim Review")

    st.caption(
        "Human verification of AI-generated capability claims "
        "flagged by the Grounding Validator."
    )

    st.info(
        "Human review evaluates whether the claim is justified "
        "by the inspected repository evidence. Insufficient "
        "repository evidence does not establish that a developer "
        "lacks a capability."
    )

    # --------------------------------------------------------
    # REFRESH QUEUE
    # --------------------------------------------------------

    refresh_col, path_col = st.columns([1, 2])

    with refresh_col:

        if st.button(
            "Refresh claim queue",
            use_container_width=True,
            key="refresh_ai_claim_queue",
        ):

            try:
                build_review_queue()

                st.success(
                    "Claim queue refreshed. Previous decisions "
                    "have been preserved."
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Could not refresh the queue: {error}"
                )

    with path_col:
        st.caption(
            f"Queue file: {REVIEW_QUEUE_PATH}"
        )

    # --------------------------------------------------------
    # LOAD QUEUE
    # --------------------------------------------------------

    try:
        queue = load_queue()
        summary = get_review_summary()

    except Exception as error:

        st.error(f"Unable to load review queue: {error}")
        return

    if queue.empty:

        st.success(
            "There are currently no claims requiring human review."
        )
        return

    # --------------------------------------------------------
    # REVIEW METRICS
    # --------------------------------------------------------

    st.subheader("Review progress")

    metric_columns = st.columns(5)

    metrics = [
        ("Total", summary["total_claims"]),
        ("Pending", summary["pending"]),
        ("Accepted", summary["accepted"]),
        ("Rejected", summary["rejected"]),
        (
            "More evidence",
            summary["needs_more_evidence"],
        ),
    ]

    for column, (label, value) in zip(
        metric_columns, metrics
    ):

        column.metric(label, value)

    st.divider()

    # --------------------------------------------------------
    # FILTERS
    # --------------------------------------------------------

    st.subheader("Review queue")

    filter_col, status_col = st.columns(2)

    with filter_col:

        capability_options = [
            "All capabilities"
        ] + sorted(
            queue["capability"].dropna().unique().tolist()
        )

        selected_capability = st.selectbox(
            "Filter by capability",
            capability_options,
            key="claim_capability_filter",
        )

    with status_col:

        status_options = [
            "All statuses",
            "PENDING",
            "ACCEPTED",
            "REJECTED",
            "NEEDS_MORE_EVIDENCE",
        ]

        selected_status = st.selectbox(
            "Filter by review status",
            status_options,
            key="claim_status_filter",
        )

    filtered_queue = queue.copy()

    if selected_capability != "All capabilities":

        filtered_queue = filtered_queue[
            filtered_queue["capability"]
            == selected_capability
        ]

    if selected_status != "All statuses":

        filtered_queue = filtered_queue[
            filtered_queue["review_status"].str.upper()
            == selected_status
        ]

    if filtered_queue.empty:

        st.info("No claims match the selected filters.")
        return

    # --------------------------------------------------------
    # CLAIM SELECTION
    # --------------------------------------------------------

    claim_options = {}

    for _, row in filtered_queue.iterrows():

        claim_id = row["claim_id"]

        label = (
            f"{row['capability']} | "
            f"{row['claim'][:90]} | "
            f"{row['review_status']}"
        )

        claim_options[label] = claim_id

    selected_label = st.selectbox(
        "Select a claim to inspect",
        list(claim_options.keys()),
        key="selected_ai_claim",
    )

    selected_claim_id = claim_options[selected_label]

    selected_rows = queue[
        queue["claim_id"] == selected_claim_id
    ]

    if selected_rows.empty:
        st.error("Selected claim could not be found.")
        return

    claim = selected_rows.iloc[0]

    st.divider()

    # --------------------------------------------------------
    # CLAIM DETAILS
    # --------------------------------------------------------

    st.subheader("Claim details")

    st.markdown(
        f"**Capability:** {claim['capability']}"
    )

    st.markdown("**AI-generated claim:**")

    st.write(claim["claim"])

    detail_col1, detail_col2, detail_col3 = st.columns(3)

    detail_col1.metric(
        "Grounding status",
        claim["grounding_status"],
    )

    try:
        coverage = float(claim["concept_coverage"])
    except (ValueError, TypeError):
        coverage = 0.0

    detail_col2.metric(
        "Concept coverage",
        f"{coverage * 100:.1f}%",
    )

    detail_col3.metric(
        "Review status",
        claim["review_status"],
    )

    st.caption(
        f"Claim ID: {claim['claim_id']}"
    )

    # --------------------------------------------------------
    # CONCEPT RESULTS
    # --------------------------------------------------------

    concepts = parse_json_field(
        claim["concept_results"]
    )

    display_concepts(concepts)

    # --------------------------------------------------------
    # SOURCE EVIDENCE
    # --------------------------------------------------------

    sources = parse_json_field(
        claim["supporting_sources"]
    )

    display_sources(sources)

    st.divider()

    # --------------------------------------------------------
    # REVIEW DECISION
    # --------------------------------------------------------

    st.subheader("Human review decision")

    st.write(
        "Inspect the claim and its available evidence before "
        "recording your decision."
    )

    with st.form(
        key=f"claim_review_form_{selected_claim_id}"
    ):

        reviewer = st.text_input(
            "Reviewer name",
            value=claim["reviewer"],
            placeholder="Enter reviewer name",
        )

        decision_options = [
            "ACCEPTED",
            "REJECTED",
            "NEEDS_MORE_EVIDENCE",
        ]

        current_status = claim["review_status"]

        default_index = (
            decision_options.index(current_status)
            if current_status in decision_options
            else 0
        )

        decision = st.selectbox(
            "Review decision",
            decision_options,
            index=default_index,
            format_func=lambda value: {
                "ACCEPTED": "Accept claim",
                "REJECTED": "Reject claim",
                "NEEDS_MORE_EVIDENCE": "Request more evidence",
            }.get(value, value),
        )

        reviewer_notes = st.text_area(
            "Reviewer notes",
            value=claim["reviewer_notes"],
            placeholder=(
                "Explain why this claim is accepted, rejected, "
                "or requires additional evidence."
            ),
            height=130,
        )

        submitted = st.form_submit_button(
            "Save review decision",
            use_container_width=True,
        )

        if submitted:

            if not reviewer.strip():

                st.error(
                    "Please enter the reviewer name."
                )

            elif not reviewer_notes.strip():

                st.error(
                    "Please provide reviewer notes."
                )

            else:

                try:

                    save_review_decision(
                        claim_id=selected_claim_id,
                        review_status=decision,
                        reviewer=reviewer,
                        reviewer_notes=reviewer_notes,
                    )

                    st.success(
                        "Human review decision saved successfully."
                    )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Could not save decision: {error}"
                    )

    # --------------------------------------------------------
    # REVIEW HISTORY / QUEUE OVERVIEW
    # --------------------------------------------------------

    st.divider()

    st.subheader("All flagged claims")

    overview_columns = [
        "capability",
        "claim",
        "grounding_status",
        "review_status",
        "reviewer",
        "reviewed_at",
    ]

    st.dataframe(
        queue[overview_columns],
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    st.download_button(
        label="Download claim review queue (CSV)",
        data=queue.to_csv(index=False).encode("utf-8"),
        file_name="ai_claim_review_queue.csv",
        mime="text/csv",
        use_container_width=True,
    )
