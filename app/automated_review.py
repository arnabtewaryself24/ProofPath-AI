
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import quote
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd
import requests
import streamlit as st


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

DATASET_BUILDER = "src.ml.build_verified_dataset"

DOMAINS = [
    "C", "C++", "Python", "Rust", "Java",
    "JavaScript", "TypeScript", "Go",
    "Systems Programming", "Kernel Development",
    "Device Drivers", "Build Systems",
    "Configuration", "Documentation",
    "Testing", "Other",
]

STATUSES = [
    "VERIFIED",
    "UNCERTAIN",
    "NOT_RELEVANT",
]

ALL_STATUSES = ["UNREVIEWED"] + STATUSES

NEW_COLUMNS = [
    "reviewed_diff_text",
    "reviewed_diff_filename",
    "reviewed_diff_commit_sha",
    "reviewed_diff_match_type",
    "reviewed_diff_retrieved_at",
    "ai_suggested_domain",
    "ai_confidence",
    "ai_review_status",
    "ai_model_name",
    "human_decision",
]


st.set_page_config(
    page_title="ProofPath AI | Automated Review",
    page_icon="🤖",
    layout="wide",
)


# ============================================================
# 2. STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #f1f5f9;
    }

    [data-testid="stMetric"] {
        background-color: #172033;
        border: 1px solid #334155;
        padding: 14px;
        border-radius: 10px;
    }

    .stButton > button {
        min-height: 42px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. QUEUE MANAGEMENT
# ============================================================

def load_queue():
    if not QUEUE_PATH.exists():
        raise FileNotFoundError(
            f"Annotation queue not found: {QUEUE_PATH}"
        )

    dataframe = pd.read_csv(
        QUEUE_PATH,
        keep_default_na=False,
    )

    required_columns = [
        "annotation_id",
        "commit_sha",
        "repository",
        "commit_message",
        "filename",
        "extension",
        "suggested_domain",
        "attribution_status",
        "human_verified_domain",
        "annotation_status",
        "reviewer_notes",
        "reviewed_by",
        "reviewed_at",
    ] + NEW_COLUMNS

    for column in required_columns:
        if column not in dataframe.columns:
            dataframe[column] = ""

    dataframe["annotation_status"] = (
        dataframe["annotation_status"]
        .replace("", "UNREVIEWED")
        .astype(str)
        .str.upper()
    )

    return dataframe


def save_queue(dataframe):
    QUEUE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    backup_path = QUEUE_PATH.with_suffix(".csv.bak")

    # Preserve the original queue before its first automated save.
    if QUEUE_PATH.exists() and not backup_path.exists():
        shutil.copy2(QUEUE_PATH, backup_path)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            prefix="proofpath_review_",
            dir=QUEUE_PATH.parent,
            encoding="utf-8-sig",
            newline="",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(temporary_file.name)

            dataframe.to_csv(
                temporary_file,
                index=False,
            )

        os.replace(
            temporary_path,
            QUEUE_PATH,
        )

    except Exception:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()
        raise


def get_review_counts(dataframe):
    statuses = dataframe["annotation_status"]

    return {
        "total": len(dataframe),
        "pending": int((statuses == "UNREVIEWED").sum()),
        "verified": int((statuses == "VERIFIED").sum()),
        "uncertain": int((statuses == "UNCERTAIN").sum()),
        "not_relevant": int(
            (statuses == "NOT_RELEVANT").sum()
        ),
    }


# ============================================================
# 4. GITHUB PATCH RETRIEVAL
# ============================================================

def normalize_repository(value):
    value = str(value).strip()

    for prefix in (
        "https://github.com/",
        "http://github.com/",
        "github.com/",
    ):
        if value.startswith(prefix):
            value = value[len(prefix):]

    value = value.split("?")[0].split("#")[0].strip("/")
    parts = value.split("/")

    if len(parts) < 2:
        raise ValueError(
            "Repository must be in owner/repository format."
        )

    owner, repository = parts[0], parts[1]

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", owner):
        raise ValueError("Invalid GitHub owner.")

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid GitHub repository.")

    return f"{owner}/{repository}"


def normalize_filename(value):
    value = str(value).replace("\\", "/").strip()
    return value.lstrip("./")


def extract_file_patches(patch_text):
    sections = re.split(
        r"(?=^diff --git )",
        patch_text,
        flags=re.MULTILINE,
    )

    results = []

    for section in sections:
        if not section.startswith("diff --git "):
            continue

        match = re.search(
            r"^diff --git a/(.*?) b/(.*?)$",
            section,
            flags=re.MULTILINE,
        )

        if match:
            results.append({
                "old_path": match.group(1),
                "new_path": match.group(2),
                "patch": section.strip(),
            })

    return results


def match_file_patch(file_patches, filename):
    target = normalize_filename(filename)

    exact = []
    suffix = []

    for item in file_patches:
        old_path = normalize_filename(item["old_path"])
        new_path = normalize_filename(item["new_path"])

        if target in (old_path, new_path):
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


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_commit_patch(repository, commit_sha):
    repository = normalize_repository(repository)
    commit_sha = str(commit_sha).strip()

    if not re.fullmatch(r"[a-fA-F0-9]{7,64}", commit_sha):
        raise ValueError("Invalid commit SHA.")

    encoded_sha = quote(commit_sha, safe="")

    patch_url = (
        f"https://github.com/{repository}"
        f"/commit/{encoded_sha}.patch"
    )

    commit_url = (
        f"https://github.com/{repository}"
        f"/commit/{encoded_sha}"
    )

    try:
        response = requests.get(
            patch_url,
            headers={
                "Accept": "application/vnd.github.v3.patch",
                "User-Agent": "ProofPath-AI-Review",
            },
            timeout=25,
        )

        if response.status_code == 404:
            raise RuntimeError(
                "GitHub returned 404. The repository or commit "
                "may be private, unavailable, or incorrect."
            )

        if response.status_code == 403:
            raise RuntimeError(
                "GitHub denied the request. A rate limit may "
                "have been reached."
            )

        if response.status_code != 200:
            raise RuntimeError(
                f"GitHub returned HTTP {response.status_code}."
            )

        if not response.text.strip():
            raise RuntimeError("GitHub returned an empty patch.")

        return response.text, commit_url

    except requests.Timeout:
        raise RuntimeError("GitHub request timed out.")

    except requests.RequestException as error:
        raise RuntimeError(
            f"GitHub request failed: {error}"
        )


# ============================================================
# 5. ML RECOMMENDATION
# ============================================================

@st.cache_resource
def load_predictor():
    from src.ml.predict_skill import TechnicalDomainPredictor
    return TechnicalDomainPredictor()


def get_ml_recommendation(commit_message):
    """
    The existing model predicts from commit-message text.
    It does not directly understand the complete source diff.
    """

    predictor = load_predictor()
    result = predictor.predict(str(commit_message))

    return {
        "domain": result.get("predicted_domain", "Other"),
        "confidence": float(
            result.get("confidence_percentage", 0)
        ),
        "review_status": result.get(
            "review_status",
            "REVIEW_REQUIRED",
        ),
        "alternatives": result.get("alternatives", []),
        "model_name": (
            "Existing ProofPath commit-message classifier"
        ),
    }


# ============================================================
# 6. TRANSPARENT DIFF SUMMARY
# ============================================================

def inspect_diff(diff_text, filename):
    added_lines = []
    removed_lines = []

    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue

        if line.startswith("+"):
            added_lines.append(line[1:])

        elif line.startswith("-"):
            removed_lines.append(line[1:])

    changed_text = "\n".join(
        added_lines + removed_lines
    ).lower()

    path = str(filename).lower()

    signals = []

    if (
        "/drivers/" in path
        or "driver" in path
        or "device" in changed_text
        or "probe(" in changed_text
    ):
        signals.append(
            "Possible hardware or device-driver context"
        )

    if (
        "kernel" in path
        or "scheduler" in changed_text
        or "spin_lock" in changed_text
        or "mutex" in changed_text
    ):
        signals.append(
            "Possible operating-system or kernel context"
        )

    if (
        "pytest" in changed_text
        or "unittest" in changed_text
        or "assert " in changed_text
        or "/test" in path
    ):
        signals.append(
            "Testing-related code or test assertions detected"
        )

    if (
        "cmake" in path
        or "makefile" in path
        or path.endswith(".mk")
    ):
        signals.append(
            "Build-system file or configuration detected"
        )

    if (
        path.endswith((".yaml", ".yml", ".toml", ".ini"))
        or "config" in path
    ):
        signals.append(
            "Configuration-related file detected"
        )

    return {
        "additions": len(added_lines),
        "deletions": len(removed_lines),
        "signals": signals,
    }


# ============================================================
# 7. AUTOMATIC NEXT-RECORD SELECTION
# ============================================================

def choose_next_record(dataframe):
    pending = dataframe[
        dataframe["annotation_status"] == "UNREVIEWED"
    ].copy()

    if pending.empty:
        return None

    verified = dataframe[
        dataframe["annotation_status"] == "VERIFIED"
    ]

    verified_counts = (
        verified["extension"]
        .value_counts()
        .to_dict()
    )

    pending["_verified_count"] = (
        pending["extension"]
        .map(verified_counts)
        .fillna(0)
    )

    pending = pending.sort_values(
        by=["_verified_count", "filename"],
        ascending=[True, True],
    )

    return pending.index[0]


# ============================================================
# 8. HEADER AND QUEUE LOADING
# ============================================================

st.title("🤖 ProofPath AI")
st.subheader("Automated Human-in-the-Loop Review")

st.info(
    "ProofPath AI retrieves code evidence and can generate "
    "technical-domain suggestions. Human reviewers make the "
    "final annotation decision."
)

try:
    df = load_queue()

except Exception as error:
    st.error(f"Unable to load annotation queue: {error}")
    st.stop()

if df.empty:
    st.warning("The annotation queue is empty.")
    st.stop()


# ============================================================
# 9. REVIEW PROGRESS
# ============================================================

counts = get_review_counts(df)

st.markdown("## Review Progress")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Total Records", counts["total"])
c2.metric("Pending", counts["pending"])
c3.metric("Verified", counts["verified"])
c4.metric("Uncertain", counts["uncertain"])
c5.metric("Not Relevant", counts["not_relevant"])

completed = (
    counts["verified"]
    + counts["uncertain"]
    + counts["not_relevant"]
)

progress = (
    completed / counts["total"]
    if counts["total"]
    else 0
)

st.progress(
    progress,
    text=(
        f"{completed} of {counts['total']} records reviewed"
    ),
)


# ============================================================
# 10. RECORD SELECTION
# ============================================================

st.divider()
st.markdown("## 1. Select a record")

pending_indices = df.index[
    df["annotation_status"] == "UNREVIEWED"
].tolist()

next_index = choose_next_record(df)

if pending_indices:
    if st.button(
        "Select Next Recommended Record",
        type="primary",
    ):
        st.session_state["automated_review_index"] = int(
            next_index
        )

        st.session_state.pop(
            "automated_review_evidence",
            None,
        )

        st.session_state.pop(
            "automated_review_prediction",
            None,
        )

        st.rerun()

else:
    st.success("There are no unreviewed records remaining.")

# Allow reviewing any record, not just pending records.
record_options = df.index.tolist()

default_index = st.session_state.get(
    "automated_review_index",
    int(next_index) if next_index is not None else int(df.index[0]),
)

if default_index not in record_options:
    default_index = int(record_options[0])

selected_index = st.selectbox(
    "Choose a record",
    options=record_options,
    index=record_options.index(default_index),
    format_func=lambda index: (
        f"{df.at[index, 'annotation_id']} | "
        f"{df.at[index, 'annotation_status']} | "
        f"{df.at[index, 'filename']}"
    ),
)

if selected_index != st.session_state.get(
    "automated_review_index"
):
    st.session_state["automated_review_index"] = int(
        selected_index
    )

    st.session_state.pop(
        "automated_review_evidence",
        None,
    )

    st.session_state.pop(
        "automated_review_prediction",
        None,
    )

record = df.loc[selected_index]

st.write(f"**Annotation ID:** {record['annotation_id']}")
st.write(f"**Repository:** {record['repository']}")
st.write(f"**File:** `{record['filename']}`")
st.write(f"**Commit:** `{record['commit_sha']}`")
st.write(f"**Commit message:** {record['commit_message']}")
st.write(
    f"**Original suggested domain:** {record['suggested_domain']}"
)
st.write(
    f"**Attribution status:** {record['attribution_status']}"
)
st.write(
    f"**Current review status:** {record['annotation_status']}"
)

if str(record["attribution_status"]).upper() == (
    "MERGE_REQUIRES_REVIEW"
):
    st.warning(
        "This is a merge-review record. Technical-domain review "
        "does not establish who authored the underlying changes."
    )


# ============================================================
# 11. RETRIEVE GITHUB EVIDENCE
# ============================================================

st.divider()
st.markdown("## 2. Retrieve GitHub code evidence")

current_identity = (
    str(record["annotation_id"]),
    str(record["repository"]),
    str(record["commit_sha"]),
    str(record["filename"]),
)

if st.button(
    "Retrieve and Analyse This Record",
    type="primary",
    use_container_width=True,
):
    st.session_state.pop(
        "automated_review_evidence",
        None,
    )

    st.session_state.pop(
        "automated_review_prediction",
        None,
    )

    try:
        with st.spinner("Retrieving GitHub patch..."):
            patch_text, commit_url = fetch_commit_patch(
                record["repository"],
                record["commit_sha"],
            )

        file_patches = extract_file_patches(patch_text)

        matched_patch, match_type = match_file_patch(
            file_patches,
            record["filename"],
        )

        if not matched_patch:
            st.session_state["automated_review_match_error"] = (
                match_type
            )

        else:
            evidence = {
                "annotation_id": str(record["annotation_id"]),
                "repository": str(record["repository"]),
                "commit_sha": str(record["commit_sha"]),
                "filename": str(record["filename"]),
                "diff": matched_patch["patch"],
                "matched_filename": matched_patch["new_path"],
                "match_type": match_type,
                "retrieved_at": datetime.now(
                    timezone.utc
                ).isoformat(timespec="seconds"),
                "commit_url": commit_url,
            }

            st.session_state[
                "automated_review_evidence"
            ] = evidence

            st.session_state.pop(
                "automated_review_match_error",
                None,
            )

            st.rerun()

    except Exception as error:
        st.session_state["automated_review_match_error"] = (
            str(error)
        )


match_error = st.session_state.get(
    "automated_review_match_error"
)

if match_error:
    st.error(
        f"Evidence retrieval or matching failed: {match_error}"
    )

    st.warning(
        "The system will not guess which file was changed. "
        "You can still record an UNCERTAIN or NOT_RELEVANT "
        "decision below."
    )


evidence = st.session_state.get(
    "automated_review_evidence"
)

if evidence:
    evidence_identity = (
        evidence["annotation_id"],
        evidence["repository"],
        evidence["commit_sha"],
        evidence["filename"],
    )

    if evidence_identity != current_identity:
        evidence = None

        st.session_state.pop(
            "automated_review_evidence",
            None,
        )

if evidence:
    st.success("File-level diff retrieved successfully.")

    st.write(
        f"**Matched file:** `{evidence['matched_filename']}`"
    )

    st.write(f"**Match type:** {evidence['match_type']}")
    st.write(f"**Retrieved:** {evidence['retrieved_at']}")

    st.markdown(
        f"[Open original GitHub commit]({evidence['commit_url']})"
    )

    st.markdown("### Actual file-level diff")

    st.code(
        evidence["diff"],
        language="diff",
        line_numbers=True,
    )

    if evidence["match_type"] != "EXACT":
        st.warning(
            "This is not an exact match. It cannot be used "
            "to create a VERIFIED annotation."
        )

else:
    st.info(
        "No exact file-level diff is currently available "
        "for this record."
    )


# ============================================================
# 12. AI RECOMMENDATION AND DIFF ANALYSIS
# ============================================================

st.divider()
st.markdown("## 3. AI recommendation and evidence analysis")

exact_evidence_available = (
    evidence is not None
    and evidence["match_type"] == "EXACT"
)

if exact_evidence_available:
    if st.button(
        "Generate Domain Recommendation",
        use_container_width=True,
    ):
        try:
            with st.spinner("Running ProofPath analysis..."):
                prediction = get_ml_recommendation(
                    record["commit_message"]
                )

                diff_summary = inspect_diff(
                    evidence["diff"],
                    evidence["filename"],
                )

                st.session_state[
                    "automated_review_prediction"
                ] = {
                    "prediction": prediction,
                    "diff_summary": diff_summary,
                    "annotation_id": str(
                        record["annotation_id"]
                    ),
                    "identity": current_identity,
                }

        except Exception as error:
            st.error(
                "The ML model could not generate a recommendation. "
                f"Details: {error}"
            )

else:
    st.warning(
        "AI recommendations are disabled until an exact "
        "file-level diff is available."
    )


prediction_state = st.session_state.get(
    "automated_review_prediction"
)

if (
    prediction_state
    and prediction_state.get("identity") == current_identity
):
    prediction = prediction_state["prediction"]
    diff_summary = prediction_state["diff_summary"]

    st.markdown("### Model recommendation")

    col1, col2 = st.columns(2)

    col1.metric(
        "Suggested technical domain",
        prediction["domain"],
    )

    col2.metric(
        "Model confidence",
        f"{prediction['confidence']:.2f}%",
    )

    st.caption(f"Model: {prediction['model_name']}")

    st.info(
        "The model predicts from commit-message text, not "
        "directly from the complete code diff. Its confidence "
        "is not a probability of developer proficiency."
    )

    if prediction["review_status"] == "REVIEW_REQUIRED":
        st.warning(
            "The model itself flags this prediction for review."
        )

    st.markdown("### Alternative predictions")

    alternatives = prediction["alternatives"]

    if alternatives:
        alternatives_df = pd.DataFrame(alternatives)

        if "confidence" in alternatives_df.columns:
            alternatives_df["confidence_percent"] = (
                alternatives_df["confidence"] * 100
            )

        st.dataframe(
            alternatives_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No alternative predictions were returned.")

    st.markdown("### Diff inspection summary")

    c1, c2 = st.columns(2)

    c1.metric("Added lines", diff_summary["additions"])
    c2.metric("Removed lines", diff_summary["deletions"])

    if diff_summary["signals"]:
        for signal in diff_summary["signals"]:
            st.write(f"- {signal}")
    else:
        st.info(
            "No predefined contextual signals were detected. "
            "This does not mean the diff has no technical significance."
        )

    st.caption(
        "The ML model uses commit-message text. The diff summary "
        "uses transparent rules. Neither is a ground-truth label."
    )


# ============================================================
# 13. HUMAN REVIEW DECISION
# ============================================================

st.divider()
st.markdown("## 4. Your final review decision")

if exact_evidence_available:
    st.success(
        "Exact file-level evidence is available for this record."
    )
else:
    st.warning(
        "No exact file-level evidence is available. "
        "You may still save UNCERTAIN or NOT_RELEVANT, "
        "but VERIFIED is disabled."
    )

prediction_available = (
    prediction_state is not None
    and prediction_state.get("identity") == current_identity
)

if prediction_available:
    suggested_domain = prediction_state["prediction"]["domain"]
else:
    suggested_domain = str(record["suggested_domain"])

domain_options = list(DOMAINS)

if suggested_domain and suggested_domain not in domain_options:
    domain_options.append(suggested_domain)

existing_domain = str(
    record["human_verified_domain"]
).strip()

if existing_domain and existing_domain not in domain_options:
    domain_options.append(existing_domain)

default_domain = (
    existing_domain
    if existing_domain in domain_options
    else (
        suggested_domain
        if suggested_domain in domain_options
        else DOMAINS[0]
    )
)

default_domain_index = domain_options.index(default_domain)

current_status = str(
    record["annotation_status"]
).upper()

status_default_index = (
    STATUSES.index(current_status)
    if current_status in STATUSES
    else 0
)

st.write(
    f"AI recommendation: **{suggested_domain if prediction_available else 'Not generated'}**"
)

with st.form("automated_human_approval_form"):

    reviewer = st.text_input(
        "Reviewer name or identifier",
        value=str(record["reviewed_by"]),
        placeholder="Enter your reviewer ID",
    )

    decision = st.selectbox(
        "Your decision",
        STATUSES,
        index=status_default_index,
    )

    chosen_domain = st.selectbox(
        "Final technical domain",
        domain_options,
        index=default_domain_index,
    )

    notes = st.text_area(
        "Reviewer notes",
        value=str(record["reviewer_notes"]),
        placeholder=(
            "Explain what the code changes do, why the "
            "domain is appropriate, or why the record "
            "cannot be classified confidently."
        ),
        height=150,
    )

    confirm = st.checkbox(
        "I inspected the exact file-level diff and approve "
        "this VERIFIED decision."
    )

    submitted = st.form_submit_button(
        "Save Human Decision",
        type="primary",
        use_container_width=True,
    )


if submitted:
    try:
        if not reviewer.strip():
            raise ValueError(
                "Enter your reviewer name or identifier."
            )

        if decision == "VERIFIED":
            if not exact_evidence_available:
                raise ValueError(
                    "VERIFIED requires an exact file-level diff. "
                    "Retrieve the evidence first."
                )

            if not confirm:
                raise ValueError(
                    "Confirm that you inspected the exact diff."
                )

            if not notes.strip():
                raise ValueError(
                    "Reviewer notes are required for VERIFIED records."
                )

            if not chosen_domain:
                raise ValueError(
                    "Select a technical domain."
                )

        # Reload the latest queue to avoid overwriting other changes.
        latest_df = load_queue()

        matches = latest_df.index[
            latest_df["annotation_id"].astype(str)
            == str(record["annotation_id"])
        ].tolist()

        if len(matches) != 1:
            raise ValueError(
                "Could not uniquely identify this annotation."
            )

        save_index = matches[0]

        latest_df.at[
            save_index, "annotation_status"
        ] = decision

        latest_df.at[
            save_index, "human_verified_domain"
        ] = (
            chosen_domain
            if decision == "VERIFIED"
            else ""
        )

        latest_df.at[
            save_index, "reviewer_notes"
        ] = notes.strip()

        latest_df.at[
            save_index, "reviewed_by"
        ] = reviewer.strip()

        latest_df.at[
            save_index, "reviewed_at"
        ] = datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")

        latest_df.at[
            save_index, "human_decision"
        ] = decision

        # Save evidence only when an exact file-level match exists.
        if exact_evidence_available:
            latest_df.at[
                save_index, "reviewed_diff_text"
            ] = evidence["diff"]

            latest_df.at[
                save_index, "reviewed_diff_filename"
            ] = evidence["matched_filename"]

            latest_df.at[
                save_index, "reviewed_diff_commit_sha"
            ] = evidence["commit_sha"]

            latest_df.at[
                save_index, "reviewed_diff_match_type"
            ] = evidence["match_type"]

            latest_df.at[
                save_index, "reviewed_diff_retrieved_at"
            ] = evidence["retrieved_at"]

        # Save AI metadata only if a prediction was generated.
        if prediction_available:
            prediction = prediction_state["prediction"]

            latest_df.at[
                save_index, "ai_suggested_domain"
            ] = prediction["domain"]

            latest_df.at[
                save_index, "ai_confidence"
            ] = float(prediction["confidence"])

            latest_df.at[
                save_index, "ai_review_status"
            ] = prediction["review_status"]

            latest_df.at[
                save_index, "ai_model_name"
            ] = prediction["model_name"]

        save_queue(latest_df)

        st.success(
            f"{decision} decision saved successfully."
        )

        st.session_state.pop(
            "automated_review_evidence",
            None,
        )

        st.session_state.pop(
            "automated_review_prediction",
            None,
        )

        st.session_state.pop(
            "automated_review_match_error",
            None,
        )

        st.rerun()

    except Exception as error:
        st.error(
            f"Unable to save review: {error}"
        )


# ============================================================
# 14. REVIEW HISTORY
# ============================================================

st.divider()
st.markdown("## Review History")

history1, history2 = st.columns(2)

history1.write(
    f"**Status:** {record['annotation_status']}"
)

history1.write(
    "**Verified Domain:** "
    f"{record['human_verified_domain'] or 'Not assigned'}"
)

history2.write(
    f"**Reviewed By:** {record['reviewed_by'] or 'Not reviewed'}"
)

history2.write(
    f"**Reviewed At:** {record['reviewed_at'] or 'Not reviewed'}"
)

if str(record["reviewed_diff_text"]).strip():
    st.success("A reviewed file-level diff is stored in the queue.")

    with st.expander("View previously saved reviewed diff"):
        st.code(
            record["reviewed_diff_text"],
            language="diff",
        )
else:
    st.info("No reviewed file-level diff is stored for this record.")


# ============================================================
# 15. REBUILD VERIFIED DATASET
# ============================================================

st.divider()
st.markdown("## 5. Update the verified dataset")

st.write(
    "Rebuild the human-verified dataset after saving one or "
    "more review decisions. The audit determines which records "
    "are eligible for model training."
)

if st.button(
    "Rebuild and Audit Verified Dataset",
    use_container_width=True,
):
    try:
        with st.spinner("Running dataset audit..."):
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    DATASET_BUILDER,
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )

        if result.stdout:
            st.code(result.stdout)

        if result.returncode == 0:
            st.success(
                "Verified dataset audit completed."
            )
        else:
            st.error(
                "Dataset audit returned an error."
            )

            if result.stderr:
                st.code(result.stderr)

    except Exception as error:
        st.error(
            "Could not run the dataset builder. "
            "Run it manually in PowerShell if necessary. "
            f"Details: {error}"
        )


# ============================================================
# 16. ANNOTATION DATASET OVERVIEW
# ============================================================

st.divider()
st.markdown("## Annotation Dataset Overview")

latest_df = load_queue()
latest_counts = get_review_counts(latest_df)

st.write("### Review Status Distribution")

status_chart = (
    latest_df["annotation_status"]
    .value_counts()
    .reindex(ALL_STATUSES, fill_value=0)
)

st.bar_chart(status_chart)

verified_df = latest_df[
    latest_df["annotation_status"] == "VERIFIED"
].copy()

if not verified_df.empty:
    st.write("### Human-Verified Domain Distribution")

    st.bar_chart(
        verified_df["human_verified_domain"]
        .value_counts()
    )

else:
    st.info(
        "No human-verified labels have been created yet."
    )


# ============================================================
# 17. EXPORTS
# ============================================================

st.divider()
st.markdown("## Export Annotation Data")

col1, col2 = st.columns(2)

with col1:
    st.download_button(
        "Download Complete Annotation Queue",
        data=latest_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="human_annotation_queue.csv",
        mime="text/csv",
        use_container_width=True,
    )

with col2:
    st.download_button(
        "Download Verified Annotations",
        data=verified_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="human_verified_annotations.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ============================================================
# 18. FINAL AUDIT SUMMARY
# ============================================================

st.divider()
st.markdown("## Review Audit Summary")

audit_col1, audit_col2, audit_col3 = st.columns(3)

audit_col1.metric(
    "Total Records",
    latest_counts["total"],
)

audit_col2.metric(
    "Human Verified",
    latest_counts["verified"],
)

audit_col3.metric(
    "Still Pending",
    latest_counts["pending"],
)

st.caption(
    "ProofPath AI | AI-assisted recommendations with "
    "human-approved technical-domain labels."
)

st.caption(
    "A technical-domain label does not establish individual "
    "code authorship or developer proficiency."
)
    