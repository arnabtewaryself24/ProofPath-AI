
"""
ProofPath AI - Integrated Evaluation Overview Dashboard

Displays:
1. Evidence Validator
2. Grounding Validator
3. Consistency Validator
4. Human Review Integration
"""

import json
import sys
import subprocess
from pathlib import Path

import pandas as pd
import streamlit as st


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "processed"

MASTER_REPORT = DATA_DIR / "proofpath_master_evaluation_report.json"
GROUNDING_REPORT = DATA_DIR / "proofpath_grounding_report.json"
EVIDENCE_REPORT = DATA_DIR / "proofpath_evaluation_report.json"
CONSISTENCY_REPORT = DATA_DIR / "proofpath_consistency_report.json"
INTEGRATED_REPORT = DATA_DIR / "proofpath_integrated_evaluation_report.json"


# =========================================================
# 2. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ProofPath AI | Evaluation Overview",
    page_icon="🔎",
    layout="wide"
)


# =========================================================
# 3. FILE HANDLING
# =========================================================

def load_json(path):
    """Load a JSON report safely."""

    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError) as error:
        st.error(f"Could not read {path.name}: {error}")
        return None


def get_summary(master_report, section):
    """Retrieve a section from the master evaluation summary."""

    return (
        master_report
        .get("evaluation_summary", {})
        .get(section, {})
    )


def safe_number(value, default=0):
    """Convert a value into a number safely."""

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def format_timestamp(value):
    """Format a timestamp for display."""

    if not value:
        return "Not available"

    return str(value).replace("T", " ").split(".")[0]


# =========================================================
# 4. HEADER
# =========================================================

st.title("🔎 ProofPath AI — Evaluation Overview")

st.markdown(
    """
    Review how ProofPath AI validates repository evidence,
    evaluates AI-generated interpretations, and incorporates
    human decisions into the final assessment.

    This dashboard combines automated validation with
    human oversight.
    """
)

st.divider()


# =========================================================
# 5. RUN EVALUATION PIPELINE
# =========================================================

left, right = st.columns([3, 1])

with left:
    st.subheader("Master Evaluation Pipeline")

    st.caption(
        "Run the automated validators and then integrate "
        "the latest human review decisions."
    )

with right:
    run_button = st.button(
        "▶ Run Evaluation",
        type="primary",
        use_container_width=True
    )


if run_button:

    try:

        with st.spinner("Running automated evaluation..."):

            automated_result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.evaluation.evaluation_orchestrator"
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True
            )

        st.success("Automated evaluation completed.")

        with st.expander("Automated evaluation output"):
            st.code(automated_result.stdout)

        with st.spinner("Integrating human review decisions..."):

            human_result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.evaluation.human_review_integrator"
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True
            )

        st.success("Human review integration completed.")

        with st.expander("Human review integration output"):
            st.code(human_result.stdout)

        st.rerun()

    except subprocess.CalledProcessError as error:

        st.error("Evaluation pipeline failed.")

        if error.stdout:
            st.code(error.stdout)

        if error.stderr:
            st.code(error.stderr)

    except Exception as error:

        st.error(f"Unexpected error: {error}")


# =========================================================
# 6. LOAD MASTER REPORT
# =========================================================

master_report = load_json(MASTER_REPORT)

if master_report is None:

    st.warning(
        "Master evaluation report not found. "
        "Run the evaluation pipeline first."
    )

    st.code(
        "python -m src.evaluation.evaluation_orchestrator",
        language="powershell"
    )

    st.stop()


# =========================================================
# 7. OVERALL AUTOMATED STATUS
# =========================================================

overall_status = master_report.get("overall_status", {})

status = overall_status.get("status", "UNKNOWN")

st.subheader("Overall Automated Evaluation Status")

if status == "VALIDATION_COMPLETED":

    st.success("Validation completed — no configured review flags.")

elif status == "REVIEW_REQUIRED":

    st.warning(
        "Review required — some AI-generated claims need attention."
    )

else:

    st.info(f"Evaluation status: {status}")


st.caption(
    overall_status.get("interpretation", "")
)

st.divider()


# =========================================================
# 8. EVIDENCE VALIDATION
# =========================================================

st.subheader("1. Evidence Validation")

evidence = get_summary(
    master_report,
    "evidence_validation"
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Evidence Coverage",
        f"{safe_number(evidence.get('evidence_coverage_rate')):.1f}%"
    )

with col2:

    st.metric(
        "Source Traceability",
        f"{safe_number(evidence.get('source_traceability_rate')):.1f}%"
    )

with col3:

    st.metric(
        "Traceable Evidence Items",
        (
            f"{evidence.get('traceable_evidence_items', 0)}"
            f" / {evidence.get('total_evidence_items', 0)}"
        )
    )

st.caption(
    "Evidence coverage measures capabilities with collected evidence. "
    "Traceability measures whether evidence items have source locations."
)

with st.expander("View Evidence Validator Report"):

    report = load_json(EVIDENCE_REPORT)

    if report is not None:
        st.json(report)
    else:
        st.info("Evidence report is not available.")


st.divider()


# =========================================================
# 9. GROUNDING VALIDATION
# =========================================================

st.subheader("2. Grounding Validation")

grounding = get_summary(
    master_report,
    "grounding_validation"
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total AI Claims",
        grounding.get("total_claims", 0)
    )

with col2:

    st.metric(
        "Supported Claims",
        grounding.get("supported_claims", 0)
    )

with col3:

    st.metric(
        "Partially Supported",
        grounding.get("partially_supported_claims", 0)
    )


col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Unverified Claims",
        grounding.get("unverified_claims", 0)
    )

with col2:

    st.metric(
        "Manual Review",
        grounding.get("manual_review_claims", 0)
    )

with col3:

    st.metric(
        "Supported Rate",
        f"{safe_number(grounding.get('supported_rate')):.1f}%"
    )

st.caption(
    "Supported rate is a configured claim-grounding measure, "
    "not a measure of overall AI accuracy."
)

with st.expander("View Grounding Validator Report"):

    report = load_json(GROUNDING_REPORT)

    if report is not None:
        st.json(report)
    else:
        st.info("Grounding report is not available.")


st.divider()


# =========================================================
# 10. CONSISTENCY VALIDATION
# =========================================================

st.subheader("3. Consistency Validation")

consistency = get_summary(
    master_report,
    "consistency_validation"
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Capabilities Compared",
        consistency.get("total_capabilities_compared", 0)
    )

with col2:

    st.metric(
        "Consistent Capabilities",
        consistency.get("consistent_capabilities", 0)
    )

with col3:

    st.metric(
        "Consistency Rate",
        f"{safe_number(consistency.get('consistency_rate')):.1f}%"
    )


col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Potential Conflicts",
        consistency.get("potential_conflicts", 0)
    )

with col2:

    st.metric(
        "Manual Review Required",
        consistency.get("manual_review_required", 0)
    )


with st.expander("View Consistency Validator Report"):

    report = load_json(CONSISTENCY_REPORT)

    if report is not None:
        st.json(report)
    else:
        st.info("Consistency report is not available.")


st.divider()


# =========================================================
# 11. HUMAN REVIEW INTEGRATION
# =========================================================

st.header("4. Human Review Integration")

st.markdown(
    """
    This section combines automated claim validation with
    human reviewer decisions.

    Human reviewers inspect claims that automated grounding
    checks cannot confidently resolve.
    """
)


integrated_report = load_json(INTEGRATED_REPORT)


if integrated_report is None:

    st.warning(
        "Integrated evaluation report is not available. "
        "Run the Human Review Integration Engine first."
    )

    st.code(
        "python -m src.evaluation.human_review_integrator",
        language="powershell"
    )

else:

    human_review = integrated_report.get("human_review", {})

    human_summary = human_review.get("summary", {})

    human_status = human_review.get("status", {})

    overview = integrated_report.get("integrated_overview", {})

    # -----------------------------------------------------
    # INTEGRATED STATUS
    # -----------------------------------------------------

    st.subheader("Integrated Evaluation Status")

    status_col1, status_col2 = st.columns(2)

    with status_col1:

        st.markdown("**Automated Evaluation**")

        automated_status = overview.get(
            "automated_evaluation_status",
            "UNKNOWN"
        )

        if automated_status == "REVIEW_REQUIRED":
            st.warning(automated_status)
        else:
            st.success(automated_status)

    with status_col2:

        st.markdown("**Human Review**")

        review_status = overview.get(
            "human_review_status",
            "UNKNOWN"
        )

        if review_status == (
            "HUMAN_REVIEW_COMPLETED_WITH_OPEN_EVIDENCE_REQUESTS"
        ):
            st.warning(review_status)
        elif review_status == "HUMAN_REVIEW_COMPLETED":
            st.success(review_status)
        else:
            st.info(review_status)


    # -----------------------------------------------------
    # HUMAN REVIEW METRICS
    # -----------------------------------------------------

    st.subheader("Human Review Progress")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Claims",
            human_summary.get("total_claims_for_human_review", 0)
        )

    with col2:

        st.metric(
            "Completed Reviews",
            human_summary.get("completed_reviews", 0)
        )

    with col3:

        st.metric(
            "Pending Reviews",
            human_summary.get("pending_reviews", 0)
        )

    with col4:

        st.metric(
            "Review Completion",
            (
                f"{safe_number(human_summary.get('review_completion_rate')):.1f}%"
            )
        )


    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Accepted Claims",
            human_summary.get("accepted_claims", 0)
        )

    with col2:

        st.metric(
            "Rejected Claims",
            human_summary.get("rejected_claims", 0)
        )

    with col3:

        st.metric(
            "Needs More Evidence",
            human_summary.get("needs_more_evidence", 0)
        )


    # -----------------------------------------------------
    # EVIDENCE REQUESTS
    # -----------------------------------------------------

    outstanding_requests = human_status.get(
        "evidence_requests_outstanding",
        overview.get("evidence_requests_outstanding", 0)
    )

    st.subheader("Outstanding Evidence Requests")

    if outstanding_requests > 0:

        st.warning(
            f"{outstanding_requests} claim(s) still require additional evidence."
        )

    else:

        st.success("No outstanding evidence requests.")


    st.caption(
        "Review completion measures whether a reviewer recorded a decision. "
        "It does not mean every claim was accepted or resolved."
    )


    # -----------------------------------------------------
    # INDIVIDUAL HUMAN DECISIONS
    # -----------------------------------------------------

    st.divider()

    st.subheader("Human-Reviewed Claims")

    integrated_claims = human_review.get(
        "integrated_claims",
        []
    )

    if integrated_claims:

        table_rows = []

        for item in integrated_claims:

            review = item.get("human_review", {})

            table_rows.append({

                "Capability": item.get("capability", "Unknown"),

                "AI-Generated Claim": item.get("claim", ""),

                "Automated Grounding": item.get(
                    "automated_grounding_status",
                    "Unknown"
                ),

                "Human Decision": review.get(
                    "status",
                    "PENDING"
                ),

                "Reviewer": review.get(
                    "reviewer",
                    "Not recorded"
                ),

                "Reviewed At": format_timestamp(
                    review.get("reviewed_at")
                ),

            })


        decisions_df = pd.DataFrame(table_rows)

        st.dataframe(
            decisions_df,
            use_container_width=True,
            hide_index=True
        )


        # -------------------------------------------------
        # DETAILED REVIEWER NOTES
        # -------------------------------------------------

        st.subheader("Reviewer Notes and Claim Details")

        for index, item in enumerate(integrated_claims):

            review = item.get("human_review", {})

            capability = item.get(
                "capability",
                "Unknown Capability"
            )

            claim = item.get(
                "claim",
                "No claim available"
            )

            decision = review.get(
                "status",
                "PENDING"
            )

            with st.expander(
                f"{capability} | {decision}"
            ):

                st.markdown("**AI-generated claim**")

                st.write(claim)

                st.markdown("**Claim ID**")

                st.code(
                    item.get("claim_id", "Not available")
                )

                st.markdown("**Automated grounding status**")

                st.write(
                    item.get(
                        "automated_grounding_status",
                        "Unknown"
                    )
                )

                st.markdown("**Human decision**")

                st.write(decision)

                st.markdown("**Reviewer**")

                st.write(
                    review.get(
                        "reviewer",
                        "Not recorded"
                    )
                )

                st.markdown("**Reviewer notes**")

                notes = review.get(
                    "reviewer_notes",
                    ""
                )

                if notes:
                    st.info(notes)
                else:
                    st.caption("No reviewer notes recorded.")

                st.markdown("**Reviewed at**")

                st.write(
                    format_timestamp(
                        review.get("reviewed_at")
                    )
                )


    else:

        st.info(
            "No human-reviewed claims are available in the integrated report."
        )


    # -----------------------------------------------------
    # HUMAN REVIEW LIMITATIONS
    # -----------------------------------------------------

    with st.expander("Human Review Integration Limitations"):

        limitations = integrated_report.get(
            "integration_limitations",
            []
        )

        for limitation in limitations:

            st.markdown(f"- {limitation}")


    # -----------------------------------------------------
    # DOWNLOAD INTEGRATED REPORT
    # -----------------------------------------------------

    st.divider()

    st.subheader("Download Integrated Evaluation Report")

    report_json = json.dumps(
        integrated_report,
        indent=4,
        ensure_ascii=False
    )

    st.download_button(
        label="⬇ Download Integrated JSON Report",
        data=report_json,
        file_name="proofpath_integrated_evaluation_report.json",
        mime="application/json",
        use_container_width=True
    )


st.divider()


# =========================================================
# 12. AUTOMATED REVIEW NOTES
# =========================================================

st.subheader("Automated Review Notes")

issues = overall_status.get("issues", [])

if issues:

    for issue in issues:
        st.warning(issue)

else:

    st.success("No configured automated review flags were raised.")


# =========================================================
# 13. EVALUATION LIMITATIONS
# =========================================================

with st.expander("Automated Evaluation Limitations"):

    limitations = master_report.get(
        "evaluation_limitations",
        []
    )

    for limitation in limitations:

        st.markdown(f"- {limitation}")


# =========================================================
# 14. REPORT METADATA
# =========================================================

st.divider()

st.caption(
    f"Project: {master_report.get('project', 'ProofPath AI')} "
    f"| Version: {master_report.get('pipeline_version', 'Unknown')} "
    f"| Generated: {master_report.get('generated_at', 'Unknown')}"
)

if integrated_report is not None:

    st.caption(
        f"Human Review Integrated: "
        f"{integrated_report.get('integrated_at', 'Unknown')}"
    )
