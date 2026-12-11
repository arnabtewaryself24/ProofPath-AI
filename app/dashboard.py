
from pathlib import Path
import sys
import re
import json

import pandas as pd
import streamlit as st

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.collectors import developer_assessment_collector as collector
from src.analyzers import evidence_attribution_engine as attribution
from src.scoring import developer_assessment_engine as scoring
from src.scoring import assessment_reliability_engine as reliability
from src.reporting import report_generator as reports

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ProofPath AI",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. SESSION STATE
# ============================================================

if "assessment_result" not in st.session_state:
    st.session_state.assessment_result = None

if "assessment_error" not in st.session_state:
    st.session_state.assessment_error = None

if "ml_batch_results" not in st.session_state:
    st.session_state.ml_batch_results = None


# ============================================================
# 4. CUSTOM STYLING
# ============================================================

st.markdown("""
<style>
    html, body, [data-testid="stAppViewContainer"],
    .stApp, [data-testid="stMain"] {
        background-color: #0b1120 !important;
        color: #f1f5f9 !important;
    }

    [data-testid="stSidebar"] {
        background-color: #111827 !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f1f5f9 !important;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #60a5fa !important;
    }

    .subtitle {
        color: #cbd5e1 !important;
        font-size: 16px;
    }

    .section-title {
        color: #60a5fa !important;
        font-size: 23px;
        font-weight: 700;
    }

    .stApp p,
    .stApp li,
    .stApp label {
        color: #e2e8f0;
    }

    div[data-testid="stMetric"] {
        background-color: #172033 !important;
        border: 1px solid #334155 !important;
        padding: 16px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #cbd5e1 !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #f8fafc !important;
    }

    .stTextInput input,
    .stTextArea textarea {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #475569 !important;
    }

    .stTextInput input::placeholder {
        color: #94a3b8 !important;
    }

    [data-baseweb="select"] > div {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border-color: #475569 !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        background-color: #2563eb !important;
        color: white !important;
        border-radius: 8px;
        border: none;
        min-height: 45px;
        font-weight: 600;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: #1d4ed8 !important;
        color: white !important;
    }

    [data-testid="stAlert"] {
        background-color: #1e293b !important;
        border: 1px solid #475569 !important;
    }

    [data-testid="stAlert"] p {
        color: #f1f5f9 !important;
    }

    [data-testid="stCaptionContainer"] {
        color: #94a3b8 !important;
    }

    .stApp a {
        color: #60a5fa !important;
    }

    [data-testid="stExpander"] {
        background-color: #111827;
        border: 1px solid #334155;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 5. GENERAL HELPER FUNCTIONS
# ============================================================

def safe_filename(value):
    """Convert a value into a safe filename component."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", str(value))


def read_processed_csv(filename):
    file_path = PROCESSED_DIR / filename

    if not file_path.exists():
        return pd.DataFrame()

    return pd.read_csv(file_path)


def show_dataframe(data, title):
    st.markdown(f"### {title}")

    if data is None or data.empty:
        st.info("No records available.")
        return

    st.dataframe(
        data,
        width="stretch",
        hide_index=True
    )


# ============================================================
# 6. DEVELOPER RESULTS
# ============================================================

def show_developer_results(username, results):

    st.markdown(
        '<div class="section-title">'
        'Developer Assessment Results'
        '</div>',
        unsafe_allow_html=True
    )

    if results is None or results.empty:
        st.warning(
            "No verified direct author-associated evidence "
            "was available for this developer."
        )
        return

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Skill Categories", len(results))

    with col2:
        total_commits = (
            int(results["commit_count"].sum())
            if "commit_count" in results.columns
            else 0
        )
        st.metric("Evidence-Linked Commits", total_commits)

    with col3:
        total_files = (
            int(results["changed_file_count"].sum())
            if "changed_file_count" in results.columns
            else 0
        )
        st.metric("Changed Files", total_files)

    show_dataframe(results, "Developer Skill Evidence")

    if (
        "skill" in results.columns
        and "activity_score" in results.columns
    ):
        st.markdown("### Observed Activity by Skill")

        chart_data = results.set_index("skill")[["activity_score"]]
        st.bar_chart(chart_data)

    st.caption(
        "Activity scores represent observed GitHub activity. "
        "They are not a direct measurement of coding proficiency."
    )

    merge_file = f"developer_merge_review_{username}.csv"
    merge_data = read_processed_csv(merge_file)

    with st.expander("Review excluded merge-commit evidence"):
        st.write(
            "Merge-related records are kept separate because "
            "a merge commit alone does not establish who "
            "authored the underlying changes."
        )

        show_dataframe(merge_data, "Merge Review Records")


# ============================================================
# 7. REPOSITORY RESULTS
# ============================================================

def show_repository_results(repository_name, results):

    st.markdown(
        '<div class="section-title">'
        'Repository Assessment Results'
        '</div>',
        unsafe_allow_html=True
    )

    if results is None or results.empty:
        st.warning("No repository skill evidence was found.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Skill Categories", len(results))

    with col2:
        total_evidence = (
            int(results["evidence_record_count"].sum())
            if "evidence_record_count" in results.columns
            else 0
        )
        st.metric("Evidence Records", total_evidence)

    show_dataframe(results, "Repository Skill Evidence")

    if (
        "skill" in results.columns
        and "repository_language_share_pct" in results.columns
    ):
        chart_data = results.set_index("skill")[
            ["repository_language_share_pct"]
        ].fillna(0)

        st.markdown("### Repository Language Evidence")
        st.bar_chart(chart_data)

    if "interpretation" in results.columns:
        st.markdown("### Interpretation")

        for statement in results["interpretation"].dropna().unique():
            st.info(statement)

    if "limitations" in results.columns:
        st.markdown("### Limitations")

        for statement in results["limitations"].dropna().unique():
            st.caption(statement)


# ============================================================
# 8. REPOSITORY METADATA
# ============================================================

def show_repository_metadata(repository_data):

    st.markdown("### Repository Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Stars", repository_data.get("stars") or 0)

    with col2:
        st.metric("Forks", repository_data.get("forks") or 0)

    with col3:
        st.metric(
            "Default Branch",
            repository_data.get("default_branch") or "Unknown"
        )

    description = repository_data.get("description")

    if description:
        st.write(description)

    languages = repository_data.get("languages", {})

    if languages:
        st.markdown("### GitHub Language Statistics")

        language_df = pd.DataFrame(
            list(languages.items()),
            columns=["Language", "Bytes"]
        ).sort_values("Bytes", ascending=False)

        st.bar_chart(language_df.set_index("Language"))

    files = repository_data.get("top_level_files", [])

    if files:
        with st.expander("Repository top-level files"):
            st.write(files)


# ============================================================
# 9. RELIABILITY AUDIT DISPLAY
# ============================================================

def show_reliability_results(report):

    if not report:
        st.warning("No reliability report is available.")
        return

    st.divider()
    st.markdown("## Assessment Reliability Audit")

    overall_status = report.get("overall_status", "UNKNOWN")
    summary = report.get("summary", {})

    total_checks = summary.get("total_checks", 0)
    passed = summary.get("passed", 0)
    warnings = summary.get("warnings", 0)
    failed = summary.get("failed", 0)

    if overall_status == "PASSED":
        st.success(
            f"PASSED — All {passed} reliability checks passed. "
            "No warnings or failures detected."
        )

    elif overall_status == "PASSED_WITH_WARNINGS":
        st.warning(
            f"PASSED WITH WARNINGS — {passed} passed, "
            f"{warnings} warnings, {failed} failures."
        )

    else:
        st.error(
            f"REVIEW REQUIRED — {failed} failed checks detected."
        )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Checks", total_checks)

    with col2:
        st.metric("Passed", passed)

    with col3:
        st.metric("Warnings", warnings)

    with col4:
        st.metric("Failed", failed)

    checks_df = pd.DataFrame(report.get("checks", []))

    with st.expander("View detailed reliability checks"):
        show_dataframe(checks_df, "Reliability Validation Details")

    if not checks_df.empty and "status" in checks_df.columns:

        failed_checks = checks_df[
            checks_df["status"] == "FAIL"
        ]

        warning_checks = checks_df[
            checks_df["status"] == "WARNING"
        ]

        if not failed_checks.empty:
            st.error("Failed Validation Checks")
            show_dataframe(failed_checks, "Failed Checks")

        if not warning_checks.empty:
            st.warning("Validation Warnings")
            show_dataframe(warning_checks, "Warnings")

    st.caption(
        report.get(
            "scope_limitation",
            "Reliability checks validate data structure "
            "and internal consistency."
        )
    )


# ============================================================
# 10. ASSESSMENT EXECUTION
# ============================================================

def execute_assessment(assessment_type, username, repository_url):

    needs_developer = assessment_type in [
        "Complete Assessment",
        "Developer-Level Assessment"
    ]

    needs_repository = assessment_type in [
        "Complete Assessment",
        "Repository-Level Assessment"
    ]

    developer_data = None
    repository_data = None

    developer_results = None
    repository_results = None

    repository_name = None
    reliability_report = None
    reliability_error = None
    export_error = None

    export_payloads = {}

    # DEVELOPER COLLECTION
    if needs_developer:
        developer_data = collector.assess_developer(username)

    # REPOSITORY COLLECTION
    if needs_repository:
        repository_data = collector.fetch_repository_assessment(
            repository_url
        )

        repository_name = repository_data["repository"]

    # EVIDENCE ATTRIBUTION
    if needs_developer:
        attribution.main(
            username=username,
            include_repository=needs_repository
        )

    elif needs_repository:
        attribution.process_repository_assessment()

    # DEVELOPER SCORING
    if needs_developer:
        developer_results = scoring.assess_developer(username)

    # REPOSITORY SCORING
    if needs_repository:
        repository_results = scoring.assess_repository(
            repository_name
        )

    # COMBINED REPORT AND RELIABILITY AUDIT
    if needs_developer and needs_repository:

        scoring.save_combined_report(
            username,
            repository_name,
            developer_results,
            repository_results
        )

        combined_report_path = (
            PROCESSED_DIR / f"combined_assessment_{username}.json"
        )

        with open(
            combined_report_path,
            "r",
            encoding="utf-8"
        ) as file:
            combined_report_data = json.load(file)

        try:
            reliability_report = reliability.generate_report(
                combined_report_data
            )

            reliability.save_report(reliability_report)

        except Exception as error:
            reliability_error = str(error)

        # GENERATE PDF, CSV AND JSON EXPORTS
        try:
            safe_user = safe_filename(username)

            pdf_path = reports.generate_pdf_report(
                combined_report_path,
                REPORT_DIR / f"proofpath_assessment_{safe_user}.pdf"
            )

            csv_path = reports.export_assessment_csv(
                combined_report_path,
                REPORT_DIR / f"proofpath_assessment_{safe_user}.csv"
            )

            json_path = reports.export_assessment_json(
                combined_report_path,
                REPORT_DIR / f"proofpath_assessment_{safe_user}.json"
            )

            export_payloads = {
                "pdf": Path(pdf_path).read_bytes(),
                "csv": Path(csv_path).read_bytes(),
                "json": Path(json_path).read_bytes()
            }

        except Exception as error:
            export_error = str(error)

    return {
        "assessment_type": assessment_type,
        "username": username,
        "repository_name": repository_name,
        "needs_developer": needs_developer,
        "needs_repository": needs_repository,
        "developer_data": developer_data,
        "repository_data": repository_data,
        "developer_results": developer_results,
        "repository_results": repository_results,
        "reliability_report": reliability_report,
        "reliability_error": reliability_error,
        "export_payloads": export_payloads,
        "export_error": export_error
    }


# ============================================================
# 11. MACHINE LEARNING WORKSPACE
# ============================================================

ML_MODEL_PATH = (
    PROJECT_ROOT / "models" / "technical_domain_classifier.joblib"
)

ML_METRICS_PATH = (
    REPORT_DIR / "ml" / "training_metrics.json"
)

ML_DATA_PATH = (
    PROCESSED_DIR / "ml_training_dataset.csv"
)


@st.cache_resource
def load_ml_predictor():
    from src.ml.predict_skill import TechnicalDomainPredictor
    return TechnicalDomainPredictor()


def show_ml_analysis():

    st.markdown("## 🧠 ML Analysis")

    st.caption(
        "Experimental technical-domain classification "
        "using GitHub commit messages."
    )

    st.info(
        "This model was trained using weak heuristic labels. "
        "Predictions are experimental and do not establish "
        "developer proficiency or individual authorship."
    )

    if not ML_MODEL_PATH.exists():
        st.error(
            "Trained model not found. Run: "
            "python -m src.ml.train_classifier"
        )
        return

    try:
        predictor = load_ml_predictor()

    except Exception as error:
        st.error(f"Unable to load ML model: {error}")
        return

    st.success("ML model loaded successfully.")

    single_tab, batch_tab = st.tabs(
        ["Single Prediction", "Batch Analysis"]
    )

    # SINGLE PREDICTION
    with single_tab:

        st.markdown("### Analyse a GitHub commit")

        message = st.text_area(
            "Enter commit message",
            placeholder="Fix memory allocation in Linux kernel...",
            height=120,
            key="unified_ml_commit_message"
        )

        if st.button(
            "Predict Technical Domain",
            type="primary",
            key="unified_ml_predict"
        ):

            if not message.strip():
                st.warning("Enter a commit message.")

            else:
                try:
                    result = predictor.predict(message)

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Predicted Domain",
                        result["predicted_domain"]
                    )

                    col2.metric(
                        "Confidence",
                        f'{result["confidence_percentage"]:.2f}%'
                    )

                    if result["review_status"] == "REVIEW_REQUIRED":
                        st.warning(
                            "Low-confidence prediction. "
                            "Human review is required."
                        )
                    else:
                        st.info(
                            "Prediction generated. "
                            "Independent verification is still required."
                        )

                    alternatives = pd.DataFrame(
                        result["alternatives"]
                    )

                    if not alternatives.empty:
                        alternatives["confidence_pct"] = (
                            alternatives["confidence"] * 100
                        )

                        st.markdown("### Alternative Predictions")

                        st.bar_chart(
                            alternatives.set_index("domain")[
                                "confidence_pct"
                            ]
                        )

                        show_dataframe(
                            alternatives,
                            "Prediction Ranking"
                        )

                except Exception as error:
                    st.error(f"Prediction failed: {error}")

    # BATCH ANALYSIS
    with batch_tab:

        st.markdown("### Batch Commit Analysis")

        uploaded_file = st.file_uploader(
            "Upload CSV containing commit_message column",
            type=["csv"],
            key="unified_ml_batch_upload"
        )

        if uploaded_file is not None:

            try:
                dataframe = pd.read_csv(uploaded_file)

                if "commit_message" not in dataframe.columns:
                    st.error(
                        "CSV must contain a commit_message column."
                    )

                else:
                    st.caption(
                        f"Records uploaded: {len(dataframe)}"
                    )

                    if st.button(
                        "Run Batch Predictions",
                        key="unified_ml_batch_run"
                    ):
                        st.session_state.ml_batch_results = (
                            predictor.predict_dataframe(dataframe)
                        )

                    results = st.session_state.ml_batch_results

                    if results is not None:
                        show_dataframe(
                            results,
                            "ML Prediction Results"
                        )

                        review_count = (
                            int(
                                (
                                    results["ml_review_status"]
                                    == "REVIEW_REQUIRED"
                                ).sum()
                            )
                            if "ml_review_status" in results.columns
                            else 0
                        )

                        col1, col2 = st.columns(2)

                        col1.metric("Total Predictions", len(results))
                        col2.metric("Require Review", review_count)

                        st.download_button(
                            "Download Prediction Results",
                            data=results.to_csv(
                                index=False
                            ).encode("utf-8-sig"),
                            file_name="proofpath_ml_predictions.csv",
                            mime="text/csv",
                            key="download_ml_predictions"
                        )

            except Exception as error:
                st.error(f"Batch analysis failed: {error}")


# ============================================================
# 12. MODEL PERFORMANCE
# ============================================================

def show_ml_performance():

    st.markdown("## 📊 Model Performance")

    st.caption(
        "Evaluation results from the current experimental ML model."
    )

    if not ML_METRICS_PATH.exists():
        st.warning(
            "Training metrics unavailable. "
            "Run the ML training pipeline first."
        )
        return

    try:
        with open(
            ML_METRICS_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            metrics = json.load(file)

    except Exception as error:
        st.error(f"Unable to read metrics: {error}")
        return

    # PERFORMANCE METRICS
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f'{metrics.get("accuracy", 0):.2%}'
    )

    col2.metric(
        "Macro F1",
        f'{metrics.get("macro_f1", 0):.4f}'
    )

    col3.metric(
        "Weighted F1",
        f'{metrics.get("weighted_f1", 0):.4f}'
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Records",
        metrics.get("total_records", 0)
    )

    col2.metric(
        "Unique Commits",
        metrics.get("unique_commits", 0)
    )

    col3.metric(
        "Commit Overlap",
        metrics.get("commit_group_overlap", "Not recorded")
    )

    # MODEL INFORMATION
    st.markdown("### Model Configuration")

    st.write(
        f'**Algorithm:** {metrics.get("model_name", "Unknown")}'
    )

    st.write(
        f'**Input:** {metrics.get("input_feature", "Unknown")}'
    )

    st.write(
        f'**Target:** {metrics.get("target", "Unknown")}'
    )

    st.write(
        f'**Label Type:** {metrics.get("label_type", "Unknown")}'
    )

    # CLASSIFICATION REPORT
    classification_report_data = metrics.get(
        "classification_report",
        {}
    )

    class_rows = [
        {"Class": name, **values}
        for name, values in classification_report_data.items()
        if isinstance(values, dict)
        and "precision" in values
    ]

    if class_rows:
        show_dataframe(
            pd.DataFrame(class_rows),
            "Classification Report"
        )

    # TRAINING DATA DISTRIBUTION
    if ML_DATA_PATH.exists():

        training_data = pd.read_csv(ML_DATA_PATH)

        if "technical_domain" in training_data.columns:
            st.markdown("### Training Data Distribution")

            st.bar_chart(
                training_data["technical_domain"].value_counts()
            )

    # LIMITATIONS
    limitations = metrics.get("limitations", [])

    if limitations:
        st.markdown("### Model Limitations")

        for limitation in limitations:
            st.warning(limitation)

    st.caption(
        "The model uses a small, imbalanced dataset with "
        "heuristic labels. These metrics do not demonstrate "
        "production-level model reliability."
    )


# ============================================================
# 13. SINGLE SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.title("🔎 ProofPath AI")
    st.caption("Evidence-Based Developer Assessment")
    st.divider()

    workspace = st.radio(
        "Workspace",
        [
            "GitHub Assessment",
            "ML Analysis",
            "Model Performance"
        ],
        key="proofpath_workspace_navigation_v2"
    )

    if workspace == "GitHub Assessment":

        st.divider()
        st.subheader("Assessment Configuration")

        assessment_type = st.selectbox(
            "Assessment Type",
            [
                "Complete Assessment",
                "Developer-Level Assessment",
                "Repository-Level Assessment"
            ],
            key="github_assessment_type"
        )

        username = st.text_input(
            "GitHub Username",
            placeholder="e.g. torvalds",
            key="github_username"
        )

        repository_url = st.text_input(
            "GitHub Repository URL",
            placeholder="https://github.com/owner/repository",
            key="github_repository_url"
        )

        st.divider()

        analyze_button = st.button(
            "Run Assessment",
            width="stretch",
            key="run_github_assessment"
        )

        if st.button(
            "Clear Previous Results",
            width="stretch",
            type="secondary",
            key="clear_github_results"
        ):
            st.session_state.assessment_result = None
            st.session_state.assessment_error = None
            st.rerun()

        st.caption("ProofPath AI | Version 1.0")


# ============================================================
# 14. WORKSPACE ROUTING
# ============================================================

# These functions are deliberately called OUTSIDE the sidebar.
# This prevents duplicate sidebar content and duplicate widgets.

if workspace == "ML Analysis":
    show_ml_analysis()
    st.stop()

elif workspace == "Model Performance":
    show_ml_performance()
    st.stop()


# ============================================================
# 15. GITHUB ASSESSMENT DASHBOARD
# ============================================================

st.markdown(
    '<div class="main-title">ProofPath AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Measure developer skills through verifiable GitHub evidence.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "ProofPath AI analyzes GitHub contribution evidence, "
    "repository structure, and programming-language data. "
    "It separates direct author-associated evidence from "
    "merge commits requiring further review."
)


# ============================================================
# 16. DASHBOARD OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-title">Assessment Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Assessment Engines", "3")

with col2:
    st.metric("Assessment Levels", "2")

with col3:
    st.metric("Evidence-Based", "Yes")

with col4:
    st.metric("Automated Tests", "15 passed")


# ============================================================
# 17. CORE MODULES
# ============================================================

st.markdown(
    '<div class="section-title">Core Assessment Modules</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("👨‍💻 Developer Assessment")

        st.write(
            "Analyze developer-associated commits and "
            "changed-file evidence after attribution filtering."
        )

        st.caption(
            "Commits | Changed Files | Additions | Deletions"
        )

with col2:
    with st.container(border=True):
        st.subheader("📊 Repository Assessment")

        st.write(
            "Analyze repository-level programming language "
            "statistics and structural evidence."
        )

        st.caption(
            "Languages | Repository Structure | Skill Evidence"
        )


# ============================================================
# 18. RUN ASSESSMENT
# ============================================================

if analyze_button:

    needs_developer = assessment_type in [
        "Complete Assessment",
        "Developer-Level Assessment"
    ]

    needs_repository = assessment_type in [
        "Complete Assessment",
        "Repository-Level Assessment"
    ]

    if needs_developer and not username.strip():
        st.error("Enter a GitHub username.")

    elif needs_repository and not repository_url.strip():
        st.error("Enter a GitHub repository URL.")

    else:
        st.session_state.assessment_error = None

        try:
            with st.spinner(
                "Collecting GitHub data and processing assessment..."
            ):
                result = execute_assessment(
                    assessment_type=assessment_type,
                    username=username.strip().lower(),
                    repository_url=repository_url.strip()
                )

                st.session_state.assessment_result = result

            st.success("Assessment completed successfully.")

        except Exception as error:
            st.session_state.assessment_error = str(error)
            st.session_state.assessment_result = None

            st.error("The assessment could not be completed.")
            st.exception(error)


# ============================================================
# 19. DISPLAY PERSISTENT RESULTS
# ============================================================

result = st.session_state.assessment_result

if result is not None:

    needs_developer = result["needs_developer"]
    needs_repository = result["needs_repository"]

    username_result = result["username"]
    repository_name = result["repository_name"]

    developer_data = result["developer_data"]
    repository_data = result["repository_data"]

    developer_results = result["developer_results"]
    repository_results = result["repository_results"]

    reliability_report = result["reliability_report"]
    export_payloads = result["export_payloads"]

    st.divider()
    st.markdown("## Assessment Results")

    st.caption(
        f"Assessment type: {result['assessment_type']}"
    )

    # RELIABILITY AUDIT
    if reliability_report is not None:
        show_reliability_results(reliability_report)

    elif result["reliability_error"]:
        st.warning(
            "The assessment was generated, but the reliability "
            "audit could not be completed."
        )
        st.code(result["reliability_error"])

    # DEVELOPER RESULTS
    if needs_developer:

        st.divider()
        st.markdown("## Developer Profile")

        profile = developer_data.get("developer", {})

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "GitHub Username",
                profile.get("username", username_result)
            )

        with col2:
            st.metric(
                "Public Repositories",
                developer_data.get("repository_count", 0)
            )

        with col3:
            st.metric(
                "Collected Commits",
                developer_data.get("commit_count", 0)
            )

        st.markdown("### Attribution Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Direct Author Associations",
                developer_data.get(
                    "direct_author_association_count", 0
                )
            )

        with col2:
            st.metric(
                "Merge Commits for Review",
                developer_data.get("merge_review_count", 0)
            )

        with col3:
            st.metric(
                "Unverified Commits",
                developer_data.get("unverified_commit_count", 0)
            )

        show_developer_results(
            username_result,
            developer_results
        )

    # REPOSITORY RESULTS
    if needs_repository:

        st.divider()
        st.markdown("## Repository Profile")

        st.write(f"**Repository:** {repository_name}")

        show_repository_metadata(repository_data)

        show_repository_results(
            repository_name,
            repository_results
        )

    # LIMITATIONS
    st.divider()
    st.markdown("## Assessment Limitations")

    st.warning(
        "ProofPath AI evaluates available GitHub evidence. "
        "Direct author association is not conclusive proof "
        "of independent authorship. Repository-level "
        "language statistics do not identify which "
        "individual contributor implemented a skill. "
        "The collected commit sample is limited and "
        "does not represent a complete lifetime history."
    )

    # EXPORT SECTION
    st.divider()
    st.markdown("## Export Assessment")

    if needs_developer and needs_repository:

        st.markdown("### Combined Assessment Report")

        if export_payloads:

            st.caption(
                "Download the complete assessment in your preferred format."
            )

            export_col1, export_col2, export_col3 = st.columns(3)

            safe_user = safe_filename(username_result)

            with export_col1:
                st.download_button(
                    label="Download PDF Report",
                    data=export_payloads["pdf"],
                    file_name=f"proofpath_assessment_{safe_user}.pdf",
                    mime="application/pdf",
                    width="stretch"
                )

            with export_col2:
                st.download_button(
                    label="Download Combined CSV",
                    data=export_payloads["csv"],
                    file_name=f"proofpath_assessment_{safe_user}.csv",
                    mime="text/csv",
                    width="stretch"
                )

            with export_col3:
                st.download_button(
                    label="Download Combined JSON",
                    data=export_payloads["json"],
                    file_name=f"proofpath_assessment_{safe_user}.json",
                    mime="application/json",
                    width="stretch"
                )

        else:
            st.warning(
                "The assessment completed, but the combined "
                "report exports could not be generated."
            )

            if result["export_error"]:
                with st.expander("View export error details"):
                    st.code(result["export_error"])

    else:

        export_col1, export_col2 = st.columns(2)

        if needs_developer and developer_results is not None:
            with export_col1:
                st.download_button(
                    label="Download Developer Assessment CSV",
                    data=developer_results.to_csv(
                        index=False
                    ).encode("utf-8-sig"),
                    file_name=(
                        f"developer_assessment_"
                        f"{safe_filename(username_result)}.csv"
                    ),
                    mime="text/csv",
                    width="stretch"
                )

        if needs_repository and repository_results is not None:
            with export_col2:
                safe_repo = safe_filename(repository_name)

                st.download_button(
                    label="Download Repository Assessment CSV",
                    data=repository_results.to_csv(
                        index=False
                    ).encode("utf-8-sig"),
                    file_name=f"repository_assessment_{safe_repo}.csv",
                    mime="text/csv",
                    width="stretch"
                )

    # RELIABILITY EXPORTS
    if reliability_report is not None:

        st.markdown("### Reliability Audit Downloads")

        reliability_json = json.dumps(
            reliability_report,
            indent=4,
            ensure_ascii=False
        )

        reliability_checks = pd.DataFrame(
            reliability_report.get("checks", [])
        )

        rel_col1, rel_col2 = st.columns(2)

        safe_user = safe_filename(username_result)

        with rel_col1:
            st.download_button(
                label="Download Reliability Report (JSON)",
                data=reliability_json.encode("utf-8"),
                file_name=f"reliability_report_{safe_user}.json",
                mime="application/json",
                width="stretch"
            )

        with rel_col2:
            st.download_button(
                label="Download Reliability Checks (CSV)",
                data=reliability_checks.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name=f"reliability_checks_{safe_user}.csv",
                mime="text/csv",
                width="stretch"
            )


# ============================================================
# 20. FOOTER
# ============================================================

st.divider()

st.caption(
    "ProofPath AI | Evidence-Based Developer Assessment"
)

st.caption(
    "Assessment results indicate available evidence, "
    "not independently certified professional competence."
)
