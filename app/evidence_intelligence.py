
from pathlib import Path
import re
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

from src.ml.diff_evidence_analyzer_v2 import analyze_diff
from src.ml.predict_skill import TechnicalDomainPredictor


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUEUE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "human_annotation_queue.csv"
)

st.set_page_config(
    page_title="ProofPath AI | Evidence Intelligence",
    page_icon="🧠",
    layout="wide"
)


# ============================================================
# 2. PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp,
    [data-testid="stAppViewContainer"] {
        background-color: #0b1120;
        color: #f1f5f9;
    }

    .main-title {
        color: #60a5fa;
        font-size: 36px;
        font-weight: 800;
    }

    .subtitle {
        color: #cbd5e1;
        font-size: 16px;
    }

    div[data-testid="stMetric"] {
        background: #172033;
        border: 1px solid #334155;
        padding: 16px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    .stCodeBlock {
        border: 1px solid #334155;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. LOAD EXISTING DATA
# ============================================================

@st.cache_data(ttl=5)
def load_annotation_queue():

    if not QUEUE_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(
        QUEUE_PATH,
        keep_default_na=False
    )


@st.cache_resource
def load_ml_predictor():

    return TechnicalDomainPredictor()


df = load_annotation_queue()

if df.empty:

    st.error("Human annotation queue not found or empty.")

    st.code(
        "python -m src.ml.prepare_annotation_queue"
    )

    st.stop()


# ============================================================
# 4. GITHUB PATCH RETRIEVAL
# ============================================================

def normalize_repository(value):

    value = str(value).strip()

    for prefix in [
        "https://github.com/",
        "http://github.com/",
        "github.com/"
    ]:
        value = value.replace(prefix, "")

    value = value.split("?")[0].split("#")[0].strip("/")

    parts = value.split("/")

    if len(parts) < 2:
        raise ValueError("Invalid GitHub repository.")

    owner, repository = parts[0], parts[1]

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", owner):
        raise ValueError("Invalid repository owner.")

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid repository name.")

    return f"{owner}/{repository}"


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_commit_patch(repository, commit_sha):

    try:

        repository = normalize_repository(repository)

        commit_sha = str(commit_sha).strip()

        if not re.fullmatch(r"[a-fA-F0-9]{7,64}", commit_sha):
            return {
                "success": False,
                "message": "Invalid or missing commit SHA."
            }

        url = (
            f"https://github.com/{repository}"
            f"/commit/{quote(commit_sha, safe='')}.patch"
        )

        response = requests.get(
            url,
            headers={
                "Accept": "application/vnd.github.v3.patch",
                "User-Agent": "ProofPath-AI"
            },
            timeout=25
        )

        if response.status_code != 200:

            return {
                "success": False,
                "message": (
                    f"GitHub returned HTTP {response.status_code}. "
                    "The repository may be private, unavailable, "
                    "or rate-limited."
                )
            }

        if not response.text.strip():

            return {
                "success": False,
                "message": "GitHub returned an empty patch."
            }

        return {
            "success": True,
            "patch": response.text,
            "commit_url": (
                f"https://github.com/{repository}"
                f"/commit/{commit_sha}"
            )
        }

    except Exception as error:

        return {
            "success": False,
            "message": str(error)
        }


# ============================================================
# 5. FILE-LEVEL PATCH EXTRACTION
# ============================================================

def normalize_filename(filename):

    return str(filename).replace("\\", "/").lstrip("./")


def extract_file_patches(patch_text):

    sections = re.split(
        r"(?=^diff --git )",
        patch_text,
        flags=re.MULTILINE
    )

    results = []

    for section in sections:

        if not section.startswith("diff --git "):
            continue

        match = re.search(
            r"^diff --git a/(.*?) b/(.*?)$",
            section,
            flags=re.MULTILINE
        )

        if match:

            results.append({
                "old_path": match.group(1),
                "new_path": match.group(2),
                "patch": section.strip()
            })

    return results


def find_matching_file(file_patches, filename):

    target = normalize_filename(filename)

    exact = []
    suffix = []

    for item in file_patches:

        old_path = normalize_filename(item["old_path"])
        new_path = normalize_filename(item["new_path"])

        if target in [old_path, new_path]:
            exact.append(item)

        elif (
            old_path.endswith("/" + target)
            or new_path.endswith("/" + target)
        ):
            suffix.append(item)

    if len(exact) == 1:
        return exact[0], "EXACT"

    if len(exact) > 1:
        return None, "AMBIGUOUS"

    if len(suffix) == 1:
        return suffix[0], "SUFFIX"

    if len(suffix) > 1:
        return None, "AMBIGUOUS"

    return None, "NOT_FOUND"


# ============================================================
# 6. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🧠 ProofPath AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Unified Evidence Intelligence and Technical Domain Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "ProofPath AI combines explainable code-diff analysis "
    "with experimental machine-learning predictions. "
    "Neither engine independently establishes developer "
    "proficiency or individual authorship."
)


# ============================================================
# 7. DATASET SUMMARY
# ============================================================

total_records = len(df)

reviewed_records = (
    df["annotation_status"]
    .astype(str)
    .str.upper()
    .isin(["VERIFIED", "UNCERTAIN", "NOT_RELEVANT"])
    .sum()
    if "annotation_status" in df.columns
    else 0
)

verified_records = (
    df["annotation_status"]
    .astype(str)
    .str.upper()
    .eq("VERIFIED")
    .sum()
    if "annotation_status" in df.columns
    else 0
)

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", total_records)
col2.metric("Reviewed Records", int(reviewed_records))
col3.metric("Human-Verified Records", int(verified_records))


# ============================================================
# 8. SELECT EVIDENCE RECORD
# ============================================================

st.divider()

st.markdown("## Select a GitHub Evidence Record")

df = df.copy().reset_index(drop=True)


def format_record(index):

    row = df.iloc[index]

    return (
        f"{row.get('annotation_id', index)} | "
        f"{row.get('filename', 'Unknown file')} | "
        f"{row.get('suggested_domain', 'Unknown domain')}"
    )


selected_index = st.selectbox(
    "Choose annotation record",
    options=list(range(len(df))),
    format_func=format_record
)

record = df.iloc[selected_index]

annotation_id = str(record.get("annotation_id", ""))


# Clear previously selected analysis when the record changes.

previous_id = st.session_state.get(
    "proofpath_previous_annotation_id"
)

if previous_id != annotation_id:

    st.session_state.pop(
        "proofpath_analysis",
        None
    )

    st.session_state["proofpath_previous_annotation_id"] = (
        annotation_id
    )


# ============================================================
# 9. RECORD DETAILS
# ============================================================

st.markdown("### Selected Record")

left, right = st.columns(2)

with left:

    st.write(
        "**Repository:**",
        record.get("repository", "")
    )

    st.write(
        "**Filename:**",
        record.get("filename", "")
    )

    st.write(
        "**Original Suggested Domain:**",
        record.get("suggested_domain", "")
    )

with right:

    st.write(
        "**Commit SHA:**",
        record.get("commit_sha", "")
    )

    st.write(
        "**Attribution Status:**",
        record.get("attribution_status", "")
    )

    st.write(
        "**Annotation Status:**",
        record.get("annotation_status", "")
    )


st.markdown("### Commit Message")

st.text_area(
    "Commit description",
    value=str(record.get("commit_message", "")),
    height=100,
    disabled=True,
    key="proofpath_selected_commit_message"
)


# ============================================================
# 10. RETRIEVE ACTUAL CODE EVIDENCE
# ============================================================

st.divider()

st.markdown("## GitHub Code Evidence")

st.caption(
    "Retrieve the actual commit patch and match the selected "
    "file before running the analysis engines."
)

if st.button(
    "Retrieve and Analyse GitHub Diff",
    type="primary",
    width="stretch"
):

    with st.spinner("Retrieving GitHub commit patch..."):

        patch_result = fetch_commit_patch(
            record.get("repository", ""),
            record.get("commit_sha", "")
        )

    if patch_result["success"]:

        file_patches = extract_file_patches(
            patch_result["patch"]
        )

        matched, match_type = find_matching_file(
            file_patches,
            record.get("filename", "")
        )

        if matched:

            st.session_state["proofpath_analysis"] = {
                "annotation_id": annotation_id,
                "patch": matched["patch"],
                "filename": matched["new_path"],
                "commit_url": patch_result["commit_url"],
                "match_type": match_type
            }

        else:

            st.session_state.pop(
                "proofpath_analysis",
                None
            )

            if match_type == "AMBIGUOUS":

                st.error(
                    "Multiple files matched the filename. "
                    "No automatic selection was made."
                )

            else:

                st.error(
                    "The selected file was not found in the commit patch."
                )

            st.write("Changed files:")

            for item in file_patches:
                st.write(f"- {item['new_path']}")

    else:

        st.error(patch_result["message"])


# ============================================================
# 11. LOAD SELECTED ANALYSIS
# ============================================================

analysis_data = st.session_state.get(
    "proofpath_analysis"
)

if not (
    analysis_data
    and analysis_data["annotation_id"] == annotation_id
):

    st.info(
        "Select a record and retrieve its GitHub diff "
        "to generate the unified assessment."
    )

    st.stop()


# ============================================================
# 12. DISPLAY ACTUAL PATCH
# ============================================================

st.success("GitHub patch retrieved successfully.")

st.markdown(
    f"[Open original GitHub commit]({analysis_data['commit_url']})"
)

if analysis_data["match_type"] == "SUFFIX":

    st.warning(
        "The file was matched by filename suffix. "
        "Confirm the file identity before relying on this analysis."
    )

st.markdown(
    f"### Actual Diff: `{analysis_data['filename']}`"
)

st.code(
    analysis_data["patch"],
    language="diff",
    line_numbers=True
)


# ============================================================
# 13. RUN V2 DIFF ANALYSER
# ============================================================

st.divider()

st.markdown("## 1. Explainable Code-Diff Analysis")

with st.spinner("Analysing changed lines using Evidence Intelligence V2..."):

    try:

        report = analyze_diff(
            analysis_data["patch"],
            filename=analysis_data["filename"]
        )

        st.session_state["proofpath_diff_report"] = report
        diff_error = None

    except Exception as error:

        report = None
        diff_error = str(error)


if diff_error:

    st.error(f"Diff analysis failed: {diff_error}")

    st.stop()


st.success(
    f"Evidence Intelligence V{report.get('analyzer_version', '2')} completed."
)

status = report["review_status"]

if status == "DOMAIN_SIGNALS_FOUND":

    st.success(status)

elif status in [
    "LIMITED_EVIDENCE",
    "AMBIGUOUS_DOMAIN"
]:

    st.warning(status)

else:

    st.error(status)


domain = report.get("primary_domain_suggestion")

if domain:

    st.markdown("### Leading Diff-Based Domain Suggestion")

    st.subheader(domain)

else:

    st.warning(
        "The diff analyser could not identify a leading technical domain."
    )


# ============================================================
# 14. CHANGE SUMMARY
# ============================================================

summary = report["changed_line_summary"]

st.markdown("### Changed-Line Summary")

a, b, c = st.columns(3)

a.metric("Added Lines", summary.get("added", 0))
b.metric("Removed Lines", summary.get("removed", 0))
c.metric("Total Changed Lines", summary.get("total", 0))


# ============================================================
# 15. WEIGHTED DOMAIN EVIDENCE
# ============================================================

st.markdown("### Weighted Domain Evidence")

scores = report.get("domain_evidence_counts", {})

if scores:

    scores_df = pd.DataFrame(
        [
            {
                "Technical Domain": domain_name,
                "Weighted Evidence Score": score
            }
            for domain_name, score in scores.items()
        ]
    ).sort_values(
        "Weighted Evidence Score",
        ascending=False
    )

    st.dataframe(
        scores_df,
        width="stretch",
        hide_index=True
    )

    st.bar_chart(
        scores_df.set_index("Technical Domain")
    )

else:

    st.info("No configured technical patterns were detected.")


# ============================================================
# 16. EXPLAINABLE EVIDENCE
# ============================================================


# ============================================================
# 16. EXPLAINABLE EVIDENCE — V2.1
# ============================================================

st.markdown("### Why Did the Diff Analyser Suggest This Domain?")

evidence_data = report.get("evidence", {})

if evidence_data:

    for domain_name, domain_details in evidence_data.items():

        weighted_score = domain_details.get("weighted_score", 0)
        evidence_items = domain_details.get("evidence", [])

        with st.expander(
            f"{domain_name} — {weighted_score} weighted points",
            expanded=True
        ):

            st.write(
                f"**Evidence patterns detected:** "
                f"{domain_details.get('evidence_count', len(evidence_items))}"
            )

            st.write(
                f"**Combined weighted score:** {weighted_score}"
            )

            if not evidence_items:
                st.info("No individual evidence patterns were recorded.")
                continue

            for index, item in enumerate(evidence_items, start=1):

                st.markdown(f"#### Evidence {index}")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Pattern Weight",
                    item.get("weight", 0)
                )

                col2.metric(
                    "Matched Lines",
                    item.get("matched_line_count", 0)
                )

                col3.metric(
                    "Evidence Score",
                    item.get("weighted_score", 0)
                )

                st.write(
                    f"**Detection rule:** "
                    f"{item.get('rule', 'Not specified')}"
                )

                st.write(
                    f"**Change type:** "
                    f"{item.get('change', 'Not specified')}"
                )

                line_number = item.get("line_number")

                if line_number is not None:
                    st.write(f"**Diff line number:** {line_number}")

                matched_text = item.get("text", "")

                if matched_text:
                    st.caption("Matched code or diff line")
                    st.code(str(matched_text), language="text")

                st.divider()

else:

    st.info(
        "No explainable technical patterns were recorded "
        "for this diff."
    )



# ============================================================
# 17. CHANGE TYPES AND EXPLANATIONS
# ============================================================

st.markdown("### Identified Change Types")

change_types = report.get("change_types", [])

if change_types:

    for change_type in change_types:
        st.write(f"- {change_type}")

else:

    st.write("No specific change type identified.")


st.markdown("### Evidence Explanation")

for explanation in report.get("explanation", []):

    st.info(explanation)


# ============================================================
# 18. ALTERNATIVE INTERPRETATIONS
# ============================================================

st.markdown("### Alternative Domain Signals")

alternatives = report.get("alternative_signals", [])

if alternatives:

    for alternative in alternatives:

        st.warning(
            f"**{alternative.get('domain', 'Unknown')}** — "
            f"Score: {alternative.get('score', 0)} | "
            f"Evidence count: {alternative.get('evidence_count', 0)}"
        )

else:

    st.write("No alternative domain signals were identified.")


# ============================================================
# 19. ML PREDICTION
# ============================================================

st.divider()

st.markdown("## 2. Machine-Learning Classification")

st.caption(
    "The existing TF-IDF + Logistic Regression model predicts "
    "a technical domain using the commit message."
)

st.warning(
    "The classifier was trained using weak heuristic labels. "
    "Its confidence is a model output, not a guarantee of correctness."
)

try:

    predictor = load_ml_predictor()

    ml_result = predictor.predict(
        str(record.get("commit_message", ""))
    )

    st.session_state["proofpath_ml_result"] = ml_result

    st.success("ML prediction generated successfully.")

    ml_col1, ml_col2 = st.columns(2)

    with ml_col1:

        st.metric(
            "ML Predicted Domain",
            ml_result["predicted_domain"]
        )

    with ml_col2:

        st.metric(
            "Model Confidence",
            f'{ml_result["confidence_percentage"]:.2f}%'
        )

    if ml_result["review_status"] == "REVIEW_REQUIRED":

        st.warning(
            "The model confidence is below its configured "
            "threshold. Human review is required."
        )

    else:

        st.info(
            "The model prediction passed its configured confidence "
            "threshold. Independent verification is still required."
        )

    st.markdown("### Alternative ML Predictions")

    alternatives_df = pd.DataFrame(
        ml_result.get("alternatives", [])
    )

    if not alternatives_df.empty:

        alternatives_df["Confidence (%)"] = (
            alternatives_df["confidence"] * 100
        ).round(2)

        st.dataframe(
            alternatives_df,
            width="stretch",
            hide_index=True
        )

        st.bar_chart(
            alternatives_df.set_index("domain")["Confidence (%)"]
        )

    st.markdown("### ML Model Limitations")

    for limitation in ml_result.get("limitations", []):

        st.write(f"- {limitation}")

except Exception as error:

    ml_result = None

    st.session_state.pop(
        "proofpath_ml_result",
        None
    )

    st.error(
        f"ML prediction could not be generated: {error}"
    )


# ============================================================
# 20. UNIFIED EVIDENCE DECISION PANEL
# ============================================================

st.divider()

st.markdown("## 3. Unified Technical-Domain Assessment")

st.caption(
    "A combined interpretation of explainable diff evidence "
    "and experimental machine-learning predictions."
)

# ------------------------------------------------------------
# 20.1 Retrieve results from both engines
# ------------------------------------------------------------

ml_result = st.session_state.get("proofpath_ml_result")

diff_domain = report.get("primary_domain_suggestion")

ml_domain = (
    ml_result.get("predicted_domain")
    if isinstance(ml_result, dict)
    else None
)

diff_status = str(
    report.get("review_status", "UNKNOWN")
).upper()

ml_review_status = (
    str(ml_result.get("review_status", "UNKNOWN")).upper()
    if isinstance(ml_result, dict)
    else "UNAVAILABLE"
)

annotation_status = str(
    record.get("annotation_status", "")
).strip().upper()

human_verified_domain = str(
    record.get("human_verified_domain", "")
).strip()

# ------------------------------------------------------------
# 20.2 Retrieve weighted domain evidence
# ------------------------------------------------------------

domain_scores = report.get("domain_evidence_counts", {})

if not isinstance(domain_scores, dict):
    domain_scores = {}

numeric_scores = {}

for domain_name, score in domain_scores.items():

    try:
        numeric_scores[str(domain_name)] = float(score)
    except (TypeError, ValueError):
        continue

highest_diff_score = (
    max(numeric_scores.values())
    if numeric_scores
    else None
)

top_diff_domains = (
    [
        name
        for name, score in numeric_scores.items()
        if score == highest_diff_score
    ]
    if highest_diff_score is not None
    else []
)

diff_score = (
    numeric_scores.get(str(diff_domain))
    if diff_domain
    else None
)

# ------------------------------------------------------------
# 20.3 Compare engine outputs
# ------------------------------------------------------------

engines_available = bool(diff_domain and ml_domain)

engines_agree = (
    engines_available
    and str(diff_domain).strip().casefold()
    == str(ml_domain).strip().casefold()
)

engines_disagree = (
    engines_available and not engines_agree
)

has_competing_diff_signals = len(top_diff_domains) > 1

strong_diff_status = diff_status == "DOMAIN_SIGNALS_FOUND"

# ------------------------------------------------------------
# 20.4 Display side-by-side engine results
# ------------------------------------------------------------

st.markdown("### Engine Comparison")

comparison_col1, comparison_col2 = st.columns(2)

with comparison_col1:

    st.markdown("#### 1. Explainable Diff Analyser")

    st.metric(
        "Suggested Domain",
        diff_domain or "Unavailable"
    )

    if diff_score is not None:

        st.metric(
            "Weighted Evidence Score",
            f"{diff_score:g}"
        )

    st.caption(
        f"Analysis status: {diff_status}"
    )

with comparison_col2:

    st.markdown("#### 2. Machine-Learning Classifier")

    st.metric(
        "Predicted Domain",
        ml_domain or "Unavailable"
    )

    if isinstance(ml_result, dict):

        try:
            confidence = float(
                ml_result.get("confidence_percentage", 0)
            )

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

        except (TypeError, ValueError):
            st.metric("Model Confidence", "Unavailable")

    st.caption(
        f"Model review status: {ml_review_status}"
    )

# ------------------------------------------------------------
# 20.5 Engine agreement assessment
# ------------------------------------------------------------

st.markdown("### Cross-Engine Agreement")

if engines_agree:

    st.success(
        f"Both engines suggest **{diff_domain}**."
    )

    st.write(
        "The rule-based analyser and machine-learning classifier "
        "have produced the same leading domain."
    )

elif engines_disagree:

    st.warning(
        f"Engine disagreement: Diff analyser suggests "
        f"**{diff_domain}**, while the ML classifier suggests "
        f"**{ml_domain}**."
    )

elif not diff_domain and not ml_domain:

    st.error(
        "Neither engine produced a usable domain suggestion."
    )

elif not diff_domain:

    st.warning(
        "The diff analyser did not produce a leading domain. "
        "Only the ML prediction is available."
    )

else:

    st.warning(
        "The ML prediction is unavailable. "
        "Only the diff-based suggestion is available."
    )

# ------------------------------------------------------------
# 20.6 Competing domain signals
# ------------------------------------------------------------

st.markdown("### Competing Diff-Based Domain Signals")

if numeric_scores:

    competing_df = pd.DataFrame(
        [
            {
                "Technical Domain": domain_name,
                "Weighted Evidence Score": score,
                "Leading Score": (
                    "Yes"
                    if score == highest_diff_score
                    else "No"
                )
            }
            for domain_name, score in numeric_scores.items()
        ]
    ).sort_values(
        "Weighted Evidence Score",
        ascending=False
    )

    st.dataframe(
        competing_df,
        width="stretch",
        hide_index=True
    )

    if has_competing_diff_signals:

        st.warning(
            "Multiple domains share the highest diff evidence score: "
            + ", ".join(top_diff_domains)
            + ". The diff analyser does not have a unique highest-scoring domain."
        )

    else:

        st.info(
            f"The highest diff evidence score belongs to "
            f"{top_diff_domains[0]}."
        )

else:

    st.info(
        "No weighted domain scores are available for comparison."
    )

# ------------------------------------------------------------
# 20.7 Generate a conservative assessment
# ------------------------------------------------------------

st.markdown("### Unified Assessment")

review_reasons = []

if not diff_domain:
    review_reasons.append(
        "The diff analyser did not identify a leading domain."
    )

if not ml_domain:
    review_reasons.append(
        "The machine-learning prediction is unavailable."
    )

if engines_disagree:
    review_reasons.append(
        "The two automated engines disagree."
    )

if has_competing_diff_signals:
    review_reasons.append(
        "Multiple technical domains share the highest diff evidence score."
    )

if diff_status in [
    "LIMITED_EVIDENCE",
    "AMBIGUOUS_DOMAIN",
    "INSUFFICIENT_TECHNICAL_EVIDENCE",
    "NO_CHANGED_LINES"
]:
    review_reasons.append(
        f"The diff analyser reported {diff_status}."
    )

if not strong_diff_status:
    review_reasons.append(
        "The diff analyser did not report DOMAIN_SIGNALS_FOUND."
    )

if ml_review_status == "REVIEW_REQUIRED":
    review_reasons.append(
        "The ML classifier marked its prediction for review."
    )

# Human verification is always required before treating an
# automated domain prediction as a verified annotation.

if annotation_status != "VERIFIED":
    review_reasons.append(
        "This record has not yet been marked as human VERIFIED."
    )

if engines_agree:
    st.markdown(
        f"**Combined automated suggestion: {diff_domain}**"
    )
else:
    st.markdown(
        "**No unified automated domain conclusion is available.**"
    )

if annotation_status == "VERIFIED":

    st.success(
        "This record already has a human-verified annotation. "
        "The existing human decision remains authoritative."
    )

    st.write(
        f"**Stored human-verified domain:** "
        f"{human_verified_domain or 'Not specified'}"
    )

else:

    st.warning(
        "Human review is required before this result can be "
        "treated as a verified technical-domain annotation."
    )

if review_reasons:

    st.markdown("#### Reasons for Review")

    for reason in dict.fromkeys(review_reasons):
        st.write(f"- {reason}")

else:

    st.info(
        "Both engines agree, the diff analyser reports technical "
        "domain signals, and no competing top diff score was detected. "
        "Human verification is still required."
    )

# ------------------------------------------------------------
# 20.8 Final interpretation
# ------------------------------------------------------------

st.markdown("### Interpretation")

st.write(
    "The diff analyser identifies technical patterns in changed code. "
    "The ML classifier predicts a domain from the commit message. "
    "Agreement between these engines is useful supporting information, "
    "but it does not establish correctness, developer proficiency, "
    "or individual authorship."
)

st.caption(
    "ProofPath AI recommendation: preserve the evidence, "
    "inspect competing signals, and retain human review "
    "as the final verification step."
)


# ============================================================
# 21. HUMAN REVIEW STATUS
# ============================================================

st.divider()

st.markdown("## 4. Human Review")

st.info(
    "Automated engines provide technical-domain suggestions. "
    "The human reviewer remains responsible for the final annotation."
)

st.write(
    "**Original suggested domain:**",
    record.get("suggested_domain", "") or "Not assigned"
)

st.write(
    "**Existing human-verified domain:**",
    record.get("human_verified_domain", "") or "Not assigned"
)

st.write(
    "**Current annotation status:**",
    record.get("annotation_status", "")
)

st.write(
    "**Attribution status:**",
    record.get("attribution_status", "")
)

if str(record.get("annotation_status", "")).upper() == "VERIFIED":

    st.success(
        "This record already has a human-verified annotation. "
        "The existing decision is displayed for reference."
    )

else:

    st.warning(
        "This record has not yet been marked VERIFIED. "
        "Open the Human Review workspace to make a final decision."
    )


st.markdown(
    "[Open Human Review workspace](Human_Review)"
)


# ============================================================
# 22. ANALYSIS LIMITATIONS
# ============================================================

st.divider()

st.markdown("## 5. Overall Assessment Limitations")

limitations = [
    "The ML model uses a small dataset with weak heuristic labels.",
    "ML confidence does not guarantee prediction correctness.",
    "Diff evidence scores are deterministic rule weights, not probabilities.",
    "The commit message may not fully describe the actual code changes.",
    "Multiple technical domains may legitimately occur in one commit.",
    "Direct author association is not conclusive proof of independent authorship.",
    "Neither automated engine establishes professional proficiency.",
    "Human verification is required before treating a domain label as ground truth."
]

for limitation in limitations:

    st.write(f"- {limitation}")


# ============================================================
# 23. FOOTER
# ============================================================

st.divider()

st.caption(
    "ProofPath AI | Unified Evidence Intelligence"
)

st.caption(
    "Combining GitHub evidence, explainable analysis, "
    "experimental machine learning and human review."
)
