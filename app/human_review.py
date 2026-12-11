
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import quote
import os
import re
import tempfile

import pandas as pd
import requests
import streamlit as st
from app.ui.ai_claim_review import render_ai_claim_review

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUEUE_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "human_annotation_queue.csv"
)

BACKUP_PATH = QUEUE_PATH.with_suffix(".csv.bak")

DOMAIN_OPTIONS = [
    "C",
    "C++",
    "Python",
    "Rust",
    "Java",
    "JavaScript",
    "TypeScript",
    "Go",
    "Systems Programming",
    "Kernel Development",
    "Device Drivers",
    "Build Systems",
    "Configuration",
    "Documentation",
    "Testing",
    "Other",
]

STATUSES = [
    "UNREVIEWED",
    "VERIFIED",
    "UNCERTAIN",
    "NOT_RELEVANT",
]

REVIEW_COLUMNS = [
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
]

EVIDENCE_COLUMNS = [
    "reviewed_diff_text",
    "reviewed_diff_filename",
    "reviewed_diff_commit_sha",
    "reviewed_diff_retrieved_at",
    "reviewed_diff_match_type",
]

st.set_page_config(
    page_title="ProofPath AI | Human Review",
    page_icon="🔎",
    layout="wide",
)


# ============================================================
# 2. STYLING
# ============================================================

st.markdown(
    """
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
    [data-testid="stSidebar"] label {
        color: #f1f5f9 !important;
    }

    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #60a5fa !important;
    }

    .subtitle {
        color: #cbd5e1 !important;
        font-size: 16px;
    }

    .stApp p, .stApp label, .stApp li {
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
        min-height: 42px;
        font-weight: 600;
    }

    [data-testid="stAlert"] {
        background-color: #1e293b !important;
        border: 1px solid #475569 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. QUEUE MANAGEMENT
# ============================================================

def load_queue():
    """Load the annotation queue and add any newer columns."""

    if not QUEUE_PATH.exists():
        raise FileNotFoundError(
            f"Annotation queue not found: {QUEUE_PATH}"
        )

    dataframe = pd.read_csv(
        QUEUE_PATH,
        keep_default_na=False,
    )

    for column in REVIEW_COLUMNS + EVIDENCE_COLUMNS:
        if column not in dataframe.columns:
            dataframe[column] = ""

    for column in dataframe.columns:
        dataframe[column] = dataframe[column].fillna("").astype(str)

    return dataframe


def save_queue(dataframe):
    """
    Save the queue atomically.
    Create one backup before the first modification.
    """

    QUEUE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if QUEUE_PATH.exists() and not BACKUP_PATH.exists():
        import shutil
        shutil.copy2(QUEUE_PATH, BACKUP_PATH)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            suffix=".tmp",
            delete=False,
            dir=QUEUE_PATH.parent,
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

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def review_counts(dataframe):
    statuses = dataframe["annotation_status"].str.upper()

    return {
        "total": len(dataframe),
        "pending": int((statuses == "UNREVIEWED").sum()),
        "verified": int((statuses == "VERIFIED").sum()),
        "uncertain": int((statuses == "UNCERTAIN").sum()),
        "irrelevant": int((statuses == "NOT_RELEVANT").sum()),
    }


# ============================================================
# 4. GITHUB PATCH RETRIEVAL
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_commit_patch(repository, commit_sha):
    """Retrieve a public GitHub commit patch."""

    repository = str(repository).strip().strip("/")
    commit_sha = str(commit_sha).strip()

    if not repository or "/" not in repository:
        return {
            "success": False,
            "message": "Repository must be in owner/repository format.",
            "patch": None,
            "commit_url": None,
        }

    if not commit_sha:
        return {
            "success": False,
            "message": "Commit SHA is missing.",
            "patch": None,
            "commit_url": None,
        }

    commit_url = (
        f"https://github.com/{repository}/commit/{commit_sha}"
    )

    patch_url = (
        f"https://github.com/{repository}/commit/{commit_sha}.patch"
    )

    headers = {
        "Accept": "application/vnd.github.v3.patch",
        "User-Agent": "ProofPath-AI-Human-Review",
    }

    try:
        response = requests.get(
            patch_url,
            headers=headers,
            timeout=30,
        )

        if response.status_code != 200:
            return {
                "success": False,
                "message": (
                    f"GitHub returned HTTP {response.status_code}. "
                    "The commit may be private, unavailable, or rate-limited."
                ),
                "patch": None,
                "commit_url": commit_url,
            }

        patch_text = response.text

        if not patch_text.strip():
            return {
                "success": False,
                "message": "GitHub returned an empty patch.",
                "patch": None,
                "commit_url": commit_url,
            }

        return {
            "success": True,
            "message": "Commit patch retrieved successfully.",
            "patch": patch_text,
            "commit_url": commit_url,
        }

    except requests.Timeout:
        return {
            "success": False,
            "message": "GitHub request timed out.",
            "patch": None,
            "commit_url": commit_url,
        }

    except requests.RequestException as error:
        return {
            "success": False,
            "message": f"GitHub request failed: {error}",
            "patch": None,
            "commit_url": commit_url,
        }


# ============================================================
# 5. FILE-LEVEL DIFF EXTRACTION
# ============================================================

def extract_file_patches(full_patch):
    """
    Split a GitHub commit patch into individual file patches.
    Each result contains the file path and its diff text.
    """

    if not full_patch:
        return []

    sections = re.split(
        r"(?=^diff --git a/)",
        full_patch,
        flags=re.MULTILINE,
    )

    results = []

    for section in sections:
        if not section.startswith("diff --git a/"):
            continue

        header_match = re.search(
            r"^diff --git a/(.*?) b/(.*?)$",
            section,
            flags=re.MULTILINE,
        )

        if not header_match:
            continue

        old_path = header_match.group(1).strip()
        new_path = header_match.group(2).strip()

        # For deleted files, use the old path.
        if new_path == "/dev/null":
            display_path = old_path
        else:
            display_path = new_path

        results.append({
            "old_path": old_path,
            "new_path": display_path,
            "patch": section.strip(),
        })

    return results


def normalize_filename(filename):
    return (
        str(filename)
        .replace("\\", "/")
        .strip()
        .lstrip("./")
    )


def match_file_patch(file_patches, requested_filename):
    """
    Match the selected file.
    Exact path is preferred.
    A suffix match is allowed only when unique.
    """

    requested = normalize_filename(requested_filename)

    if not requested:
        return None, "NOT_FOUND"

    exact_matches = []

    for item in file_patches:
        old_path = normalize_filename(item["old_path"])
        new_path = normalize_filename(item["new_path"])

        if requested in (old_path, new_path):
            exact_matches.append(item)

    if len(exact_matches) == 1:
        return exact_matches[0], "EXACT"

    if len(exact_matches) > 1:
        return None, "AMBIGUOUS"

    suffix_matches = []

    requested_name = requested.split("/")[-1]

    for item in file_patches:
        old_path = normalize_filename(item["old_path"])
        new_path = normalize_filename(item["new_path"])

        candidates = (old_path, new_path)

        if any(
            path == requested_name
            or path.endswith("/" + requested_name)
            for path in candidates
        ):
            suffix_matches.append(item)

    if len(suffix_matches) == 1:
        return suffix_matches[0], "SUFFIX"

    if len(suffix_matches) > 1:
        return None, "AMBIGUOUS"

    return None, "NOT_FOUND"


# ============================================================
# 6. SESSION-STATE EVIDENCE HELPERS
# ============================================================

def make_request_key(record):
    return (
        str(record["annotation_id"]),
        str(record["repository"]),
        str(record["commit_sha"]),
        str(record["filename"]),
    )


def clear_current_evidence():
    st.session_state.pop("proofpath_current_evidence", None)


def get_current_evidence(request_key):
    evidence = st.session_state.get(
        "proofpath_current_evidence"
    )

    if not evidence:
        return None

    if evidence.get("request_key") != request_key:
        return None

    return evidence


# ============================================================
# 7. PAGE HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🔎 ProofPath AI</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Human-Verified Technical Domain Annotation Workspace'
    '</div>',
    unsafe_allow_html=True,
)

st.write("")

st.info(
    "Inspect the actual code changes before assigning a technical "
    "domain. Suggested labels are heuristic hints, not verified facts."
)

st.markdown(
    """
    **Verification rule:** A record can be marked VERIFIED only when
    its selected file-level diff has been retrieved and matched, and
    the reviewer has entered supporting notes.
    """
)


# ============================================================
# 8. LOAD QUEUE
# ============================================================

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

counts = review_counts(df)

st.markdown("## Review Progress")

columns = st.columns(5)

columns[0].metric("Total Records", counts["total"])
columns[1].metric("Pending", counts["pending"])
columns[2].metric("Verified", counts["verified"])
columns[3].metric("Uncertain", counts["uncertain"])
columns[4].metric("Not Relevant", counts["irrelevant"])

completed = (
    counts["verified"]
    + counts["uncertain"]
    + counts["irrelevant"]
)

progress = (
    completed / counts["total"]
    if counts["total"]
    else 0
)

st.progress(
    progress,
    text=f"{completed} of {counts['total']} records reviewed",
)

st.caption(
    "Review completion includes VERIFIED, UNCERTAIN, "
    "and NOT_RELEVANT decisions."
)


# ============================================================
# 10. FILTER RECORDS
# ============================================================

st.divider()
st.markdown("## Find Records to Review")

filter1, filter2, filter3 = st.columns(3)

with filter1:
    status_filter = st.selectbox(
        "Review Status",
        ["UNREVIEWED", "VERIFIED", "UNCERTAIN", "NOT_RELEVANT", "ALL"],
        index=0,
    )

with filter2:
    domains = sorted(
        df["suggested_domain"]
        .replace("", "Unknown")
        .astype(str)
        .unique()
        .tolist()
    )

    domain_filter = st.selectbox(
        "Suggested Domain",
        ["ALL"] + domains,
    )

with filter3:
    search = st.text_input(
        "Search filename, repository or commit",
        placeholder="Search...",
    )

filtered = df.copy()

if status_filter != "ALL":
    filtered = filtered[
        filtered["annotation_status"].str.upper() == status_filter
    ]

if domain_filter != "ALL":
    filtered = filtered[
        filtered["suggested_domain"].replace("", "Unknown")
        == domain_filter
    ]

if search.strip():
    searchable = (
        filtered["filename"].astype(str)
        + " "
        + filtered["repository"].astype(str)
        + " "
        + filtered["commit_message"].astype(str)
        + " "
        + filtered["commit_sha"].astype(str)
    )

    filtered = filtered[
        searchable.str.contains(
            search.strip(),
            case=False,
            regex=False,
            na=False,
        )
    ]

st.caption(f"Records matching filters: {len(filtered)}")

if filtered.empty:
    st.warning("No records match these filters.")
    st.stop()


# ============================================================
# 11. SELECT RECORD
# ============================================================

filtered = filtered.copy()
filtered["_original_index"] = filtered.index
filtered = filtered.reset_index(drop=True)


def record_label(index):
    row = filtered.iloc[index]

    return (
        f"{row['annotation_id']} | "
        f"{row['filename']} | "
        f"{row['annotation_status']}"
    )


selected_index = st.selectbox(
    "Select annotation record",
    options=list(range(len(filtered))),
    format_func=record_label,
)

record = filtered.iloc[selected_index]
original_index = int(record["_original_index"])

request_key = make_request_key(record)


# ============================================================
# 12. RECORD DETAILS
# ============================================================

st.divider()
st.markdown("## Record Evidence")

left, right = st.columns(2)

with left:
    st.markdown("### File Information")
    st.write(f"**Annotation ID:** {record['annotation_id']}")
    st.write(f"**Repository:** {record['repository']}")
    st.write(f"**Filename:** {record['filename']}")
    st.write(f"**Extension:** {record['extension']}")

with right:
    st.markdown("### Commit Information")
    st.write(f"**Commit SHA:** `{record['commit_sha']}`")
    st.write(f"**Attribution:** {record['attribution_status']}")
    st.write(f"**Suggested Domain:** {record['suggested_domain']}")
    st.write(f"**Current Review:** {record['annotation_status']}")

st.markdown("### Commit Message")

st.text_area(
    "Commit message",
    value=str(record["commit_message"]),
    height=100,
    disabled=True,
    key=f"message_{record['annotation_id']}",
)


# ============================================================
# 13. ACTUAL CODE DIFF VIEWER
# ============================================================

st.divider()
st.markdown("## Actual Code Changes")

st.caption(
    "Retrieve the public GitHub commit patch and isolate the selected "
    "file's changes. Only a matched file-level diff can support a "
    "VERIFIED annotation."
)

if st.button(
    "Retrieve GitHub Code Evidence",
    type="primary",
    use_container_width=True,
):
    clear_current_evidence()

    with st.spinner("Retrieving commit patch from GitHub..."):
        patch_result = fetch_commit_patch(
            str(record["repository"]),
            str(record["commit_sha"]),
        )

    if patch_result["success"]:
        file_patches = extract_file_patches(
            patch_result["patch"]
        )

        matched_patch, match_type = match_file_patch(
            file_patches,
            str(record["filename"]),
        )

        if matched_patch:
            evidence = {
                "request_key": request_key,
                "patch": matched_patch["patch"],
                "matched_filename": matched_patch["new_path"],
                "match_type": match_type,
                "commit_sha": str(record["commit_sha"]),
                "retrieved_at": datetime.now(
                    timezone.utc
                ).isoformat(timespec="seconds"),
                "commit_url": patch_result["commit_url"],
            }

            st.session_state[
                "proofpath_current_evidence"
            ] = evidence

        else:
            st.session_state[
                "proofpath_patch_failure"
            ] = {
                "request_key": request_key,
                "message": match_type,
                "file_paths": [
                    item["new_path"] for item in file_patches
                ],
                "commit_url": patch_result["commit_url"],
            }

    else:
        st.session_state[
            "proofpath_patch_failure"
        ] = {
            "request_key": request_key,
            "message": patch_result["message"],
            "file_paths": [],
            "commit_url": patch_result.get("commit_url"),
        }

evidence = get_current_evidence(request_key)

failure = st.session_state.get("proofpath_patch_failure")

if failure and failure.get("request_key") == request_key:
    st.error(failure["message"])

    if failure.get("commit_url"):
        st.markdown(
            f"[Open commit on GitHub]({failure['commit_url']})"
        )

    if failure.get("file_paths"):
        with st.expander("Files changed in this commit"):
            for path in failure["file_paths"]:
                st.write(f"- `{path}`")

if evidence:
    st.success("A matching file-level diff is available.")

    st.markdown(
        f"[Open commit on GitHub]({evidence['commit_url']})"
    )

    st.write(
        f"**Matched file:** `{evidence['matched_filename']}`"
    )

    st.write(
        f"**Match type:** `{evidence['match_type']}`"
    )

    st.write(
        f"**Retrieved at:** {evidence['retrieved_at']}"
    )

    if evidence["match_type"] == "SUFFIX":
        st.warning(
            "This match used the filename only, not the complete path. "
            "You must explicitly confirm that this is the correct file "
            "before saving a VERIFIED annotation."
        )

    st.markdown("### File-level diff")

    st.code(
        evidence["patch"][:100000],
        language="diff",
        line_numbers=True,
    )

    if len(evidence["patch"]) > 100000:
        st.warning(
            "The displayed diff is truncated for viewing. "
            "The complete matched diff will be saved."
        )

else:
    st.info(
        "No matched file-level diff is currently available for this "
        "record. Retrieve the GitHub code evidence before attempting "
        "to mark it VERIFIED."
    )


# ============================================================
# 14. ATTRIBUTION WARNING
# ============================================================

if str(record["attribution_status"]).upper() == "MERGE_REQUIRES_REVIEW":
    st.warning(
        "This record belongs to a merge commit requiring attribution "
        "review. The diff can provide technical-domain context, but it "
        "does not establish who authored the underlying changes."
    )

elif str(record["attribution_status"]).upper() != "DIRECT_AUTHOR_ASSOCIATION":
    st.info(
        "The attribution status is not DIRECT_AUTHOR_ASSOCIATION. "
        "A technical-domain annotation does not establish individual "
        "authorship."
    )


# ============================================================
# 15. HUMAN REVIEW FORM
# ============================================================

st.divider()
st.markdown("## Human Review Decision")

current_status = str(
    record["annotation_status"]
).upper()

if current_status not in STATUSES:
    current_status = "UNREVIEWED"

current_domain = str(
    record["human_verified_domain"]
).strip()

current_notes = str(
    record["reviewer_notes"]
)

current_reviewer = str(
    record["reviewed_by"]
)

domain_index = (
    DOMAIN_OPTIONS.index(current_domain)
    if current_domain in DOMAIN_OPTIONS
    else 0
)

with st.form("human_review_form"):

    reviewer = st.text_input(
        "Reviewer Name or Identifier",
        value=current_reviewer,
        placeholder="Enter your name",
    )

    selected_status = st.selectbox(
        "Review Decision",
        STATUSES,
        index=STATUSES.index(current_status),
    )

    selected_domain = st.selectbox(
        "Human-Verified Technical Domain",
        DOMAIN_OPTIONS,
        index=domain_index,
    )

    notes = st.text_area(
        "Reviewer Notes",
        value=current_notes,
        placeholder=(
            "Explain what the code changes do and why they belong "
            "to the selected technical domain. Mention relevant "
            "functions, APIs, configuration, or uncertainty."
        ),
        height=140,
    )

    suffix_confirmed = st.checkbox(
        "I confirm that the suffix-matched file shown above is the "
        "correct file for this annotation.",
        value=False,
        disabled=not (
            evidence and evidence["match_type"] == "SUFFIX"
        ),
    )

    submitted = st.form_submit_button(
        "Save Human Review",
        type="primary",
        use_container_width=True,
    )


# ============================================================
# 16. SAVE REVIEW
# ============================================================

if submitted:

    try:
        if not reviewer.strip():
            raise ValueError(
                "Enter the reviewer name or identifier."
            )

        if selected_status == "VERIFIED":

            if not evidence:
                raise ValueError(
                    "Cannot mark this record VERIFIED. "
                    "Retrieve a matching file-level GitHub diff first."
                )

            if evidence["match_type"] == "SUFFIX" and not suffix_confirmed:
                raise ValueError(
                    "Confirm that the suffix-matched file is correct."
                )

            if selected_domain not in DOMAIN_OPTIONS:
                raise ValueError(
                    "Select a valid technical domain."
                )

            if not notes.strip():
                raise ValueError(
                    "Reviewer notes are required for VERIFIED records."
                )

            if not evidence["patch"].strip():
                raise ValueError(
                    "The matched file-level diff is empty."
                )

            df.at[
                original_index,
                "human_verified_domain",
            ] = selected_domain

            df.at[
                original_index,
                "reviewed_diff_text",
            ] = evidence["patch"]

            df.at[
                original_index,
                "reviewed_diff_filename",
            ] = evidence["matched_filename"]

            df.at[
                original_index,
                "reviewed_diff_commit_sha",
            ] = evidence["commit_sha"]

            df.at[
                original_index,
                "reviewed_diff_retrieved_at",
            ] = evidence["retrieved_at"]

            df.at[
                original_index,
                "reviewed_diff_match_type",
            ] = evidence["match_type"]

        else:
            # Non-verified records must not carry a verified label.
            df.at[
                original_index,
                "human_verified_domain",
            ] = ""

        df.at[
            original_index,
            "annotation_status",
        ] = selected_status

        df.at[
            original_index,
            "reviewer_notes",
        ] = notes.strip()

        df.at[
            original_index,
            "reviewed_by",
        ] = reviewer.strip()

        df.at[
            original_index,
            "reviewed_at",
        ] = datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")

        save_queue(df)

        st.success(
            "Human review saved successfully. "
            "The annotation queue now contains the review evidence."
        )

        st.rerun()

    except Exception as error:
        st.error(f"Unable to save review: {error}")


# ============================================================
# 17. REVIEW HISTORY
# ============================================================

st.divider()
st.markdown("## Review History")

history1, history2 = st.columns(2)

with history1:
    st.write(
        f"**Status:** {record['annotation_status']}"
    )

    st.write(
        "**Verified Domain:** "
        f"{record['human_verified_domain'] or 'Not assigned'}"
    )

    st.write(
        "**Reviewer Notes:** "
        f"{record['reviewer_notes'] or 'No notes recorded'}"
    )

with history2:
    st.write(
        f"**Reviewed By:** {record['reviewed_by'] or 'Not reviewed'}"
    )

    st.write(
        f"**Reviewed At:** {record['reviewed_at'] or 'Not reviewed'}"
    )

    saved_diff = str(record["reviewed_diff_text"])

    st.write(
        "**Saved file-level diff:** "
        + ("Available" if saved_diff.strip() else "Not saved")
    )

    if saved_diff.strip():
        st.write(
            f"**Saved diff filename:** "
            f"{record['reviewed_diff_filename']}"
        )

        st.write(
            f"**Diff match type:** "
            f"{record['reviewed_diff_match_type']}"
        )


# ============================================================
# 18. ANNOTATION DATASET OVERVIEW
# ============================================================

st.divider()
st.markdown("## Annotation Dataset Overview")

latest_df = load_queue()
latest_counts = review_counts(latest_df)

summary1, summary2, summary3 = st.columns(3)

summary1.metric(
    "Verified with saved diff",
    int(
        (
            (latest_df["annotation_status"] == "VERIFIED")
            & (latest_df["reviewed_diff_text"].str.strip() != "")
        ).sum()
    ),
)

summary2.metric(
    "Verified without saved diff",
    int(
        (
            (latest_df["annotation_status"] == "VERIFIED")
            & (latest_df["reviewed_diff_text"].str.strip() == "")
        ).sum()
    ),
)

summary3.metric(
    "Total reviewed",
    (
        latest_counts["verified"]
        + latest_counts["uncertain"]
        + latest_counts["irrelevant"]
    ),
)

st.markdown("### Review Status Distribution")

st.bar_chart(
    latest_df["annotation_status"].value_counts()
)

verified_df = latest_df[
    latest_df["annotation_status"] == "VERIFIED"
].copy()

if not verified_df.empty:
    st.markdown("### Human-Verified Domain Distribution")

    st.bar_chart(
        verified_df["human_verified_domain"].replace(
            "", "Missing domain"
        ).value_counts()
    )
else:
    st.info(
        "No human-verified labels have been created yet."
    )


# ============================================================
# 19. EXPORT ANNOTATION DATA
# ============================================================

st.divider()
st.markdown("## Export Annotation Data")

latest_df = load_queue()

verified_df = latest_df[
    latest_df["annotation_status"] == "VERIFIED"
].copy()

col1, col2 = st.columns(2)

with col1:
    st.download_button(
        "Download Complete Annotation Queue",
        data=latest_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="proofpath_human_annotation_queue.csv",
        mime="text/csv",
        use_container_width=True,
    )

with col2:
    st.download_button(
        "Download Verified Labels Only",
        data=verified_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="proofpath_human_verified_labels.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ============================================================
# 20. FOOTER
# ============================================================

st.divider()

st.caption(
    "ProofPath AI | Human-Verified Technical Domain Annotation"
)

st.caption(
    "Code evidence supports technical-domain review. It does not "
    "independently prove developer authorship or professional proficiency."
)

# ============================================================
# PROOFPATH AI - AI CLAIM REVIEW SECTION
# ============================================================

render_ai_claim_review()
