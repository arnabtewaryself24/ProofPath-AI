
"""
ProofPath AI - GitHub Evidence Loader

Collects evidence from public GitHub repositories:
- README and Markdown documentation
- Python source files
- Jupyter notebooks
- Project configuration files

Preserves source paths, GitHub links and evidence provenance.
Never executes repository code.
"""

import base64
import json
import os
import time
from urllib.parse import quote, urlparse

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------

load_dotenv()

GITHUB_API = "https://api.github.com"

MAX_FILES = 60

# Ordinary source/documentation files
MAX_FILE_SIZE = 2_000_000

# Notebooks can contain large stored outputs.
# Their outputs are excluded during evidence extraction.
MAX_NOTEBOOK_SIZE = 15_000_000

CHUNK_LINES = 60
CHUNK_OVERLAP = 10

SUPPORTED_EXTENSIONS = {
    ".py", ".ipynb", ".md", ".txt",
    ".toml", ".yaml", ".yml", ".json",
    ".ini", ".cfg"
}

IMPORTANT_FILENAMES = {
    "readme",
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "dockerfile",
    "makefile",
    ".gitignore",
}

IGNORED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "site-packages",
    "dist",
    "build",
    ".ipynb_checkpoints",
    ".mypy_cache",
    ".pytest_cache",
}


# ---------------------------------------------------------
# 2. HTTP SESSION AND RETRIES
# ---------------------------------------------------------

SESSION = requests.Session()

retry_strategy = Retry(
    total=4,
    connect=4,
    read=3,
    status=3,
    backoff_factor=1.5,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    respect_retry_after_header=True,
)

adapter = HTTPAdapter(
    max_retries=retry_strategy,
    pool_connections=10,
    pool_maxsize=10,
)

SESSION.mount("https://", adapter)
SESSION.mount("http://", adapter)


# ---------------------------------------------------------
# 3. GITHUB HEADERS
# ---------------------------------------------------------

def get_github_headers():
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ProofPath-AI",
    }

    token = os.getenv("GITHUB_TOKEN")

    if token:
        headers["Authorization"] = f"Bearer {token}"

    return headers


# ---------------------------------------------------------
# 4. REPOSITORY URL PARSING
# ---------------------------------------------------------

def parse_repository_url(repository_url):
    parsed = urlparse(repository_url.strip())

    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Please provide a valid HTTP or HTTPS GitHub URL.")

    if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        raise ValueError("Only GitHub repository URLs are supported.")

    parts = [
        part for part in parsed.path.strip("/").split("/") if part
    ]

    if len(parts) < 2:
        raise ValueError(
            "Invalid repository URL. Expected: "
            "https://github.com/owner/repository"
        )

    owner, repo = parts[0], parts[1]

    if repo.endswith(".git"):
        repo = repo[:-4]

    if owner in {".", ".."} or repo in {".", ".."}:
        raise ValueError("Invalid repository URL.")

    return owner, repo


# ---------------------------------------------------------
# 5. GITHUB API REQUEST
# ---------------------------------------------------------

def github_get(url):
    try:
        response = SESSION.get(
            url,
            headers=get_github_headers(),
            timeout=(15, 60),
        )

        if response.status_code == 404:
            raise ValueError("GitHub repository or resource was not found.")

        if response.status_code == 403:
            raise RuntimeError(
                "GitHub API rate limit or access restriction. "
                "Configure GITHUB_TOKEN in your .env file."
            )

        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            f"GitHub API connection failed: {error}"
        ) from error


# ---------------------------------------------------------
# 6. FILE FILTERING
# ---------------------------------------------------------

def should_collect_file(path, size):
    """Apply separate size limits for notebooks and other files."""

    if size is None or size < 0:
        return False

    parts = path.split("/")

    if any(
        part.lower() in IGNORED_DIRECTORIES
        for part in parts
    ):
        return False

    filename = parts[-1].lower()
    extension = os.path.splitext(filename)[1].lower()

    if extension == ".ipynb":
        return size <= MAX_NOTEBOOK_SIZE

    if filename in IMPORTANT_FILENAMES:
        return size <= MAX_FILE_SIZE

    return (
        extension in SUPPORTED_EXTENSIONS
        and size <= MAX_FILE_SIZE
    )


def file_priority(path):
    filename = path.split("/")[-1].lower()
    extension = os.path.splitext(filename)[1].lower()

    if filename.startswith("readme"):
        return 0

    if filename in IMPORTANT_FILENAMES:
        return 1

    if extension == ".ipynb":
        return 2

    if extension == ".py":
        return 3

    if extension == ".md":
        return 4

    return 5


# ---------------------------------------------------------
# 7. DOWNLOAD FILE CONTENT
# ---------------------------------------------------------

def download_raw_file(raw_url):
    response = SESSION.get(
        raw_url,
        headers={"User-Agent": "ProofPath-AI"},
        timeout=(15, 90),
    )

    response.raise_for_status()
    return response.text


def download_blob_content(owner, repo, blob_sha):
    url = (
        f"{GITHUB_API}/repos/{owner}/{repo}/git/blobs/"
        f"{blob_sha}"
    )

    data = github_get(url)

    if data.get("encoding") != "base64":
        raise ValueError("Unsupported GitHub blob encoding.")

    decoded = base64.b64decode(data["content"])

    return decoded.decode("utf-8", errors="replace")


def download_repository_file(owner, repo, branch, file_info):
    path = file_info["path"]

    encoded_branch = quote(branch, safe="")
    encoded_path = quote(path, safe="/")

    raw_url = (
        f"https://raw.githubusercontent.com/"
        f"{owner}/{repo}/{encoded_branch}/{encoded_path}"
    )

    try:
        content = download_raw_file(raw_url)
        return content, raw_url

    except requests.exceptions.RequestException as raw_error:
        print(f"  Raw download failed for {path}. Trying Blob API...")

        try:
            content = download_blob_content(
                owner,
                repo,
                file_info["sha"],
            )

            github_url = (
                f"https://github.com/{owner}/{repo}/blob/"
                f"{encoded_branch}/{encoded_path}"
            )

            return content, github_url

        except Exception as blob_error:
            raise RuntimeError(
                f"Raw download error: {raw_error}; "
                f"Blob API error: {blob_error}"
            ) from blob_error


# ---------------------------------------------------------
# 8. TEXT CHUNKING
# ---------------------------------------------------------

def split_into_chunks(text, chunk_lines=CHUNK_LINES):
    lines = text.splitlines()

    if not lines:
        return []

    chunks = []
    start = 0

    while start < len(lines):
        end = min(start + chunk_lines, len(lines))

        chunk_text = "\n".join(lines[start:end]).strip()

        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "line_start": start + 1,
                "line_end": end,
            })

        if end >= len(lines):
            break

        start = end - CHUNK_OVERLAP

    return chunks


# ---------------------------------------------------------
# 9. NOTEBOOK EXTRACTION
# ---------------------------------------------------------

def extract_notebook_cells(raw_content):
    """Extract notebook code and Markdown, never stored outputs."""

    try:
        notebook = json.loads(raw_content)
    except (json.JSONDecodeError, TypeError):
        print("  Warning: Notebook JSON could not be parsed.")
        return []

    extracted_cells = []

    for index, cell in enumerate(notebook.get("cells", [])):
        cell_type = cell.get("cell_type", "")

        if cell_type not in {"code", "markdown"}:
            continue

        source = cell.get("source", "")

        if isinstance(source, list):
            source = "".join(source)

        source = source.strip()

        if len(source) < 15:
            continue

        extracted_cells.append({
            "text": source,
            "cell_index": index,
            "evidence_type": (
                "Notebook code cell"
                if cell_type == "code"
                else "Notebook documentation"
            ),
        })

    return extracted_cells


# ---------------------------------------------------------
# 10. EVIDENCE RECORD CREATION
# ---------------------------------------------------------

def create_evidence_items(path, raw_content, source_url):
    extension = os.path.splitext(path)[1].lower()

    if extension == ".ipynb":
        cells = extract_notebook_cells(raw_content)

        return [
            {
                "text": cell["text"],
                "source_file": path,
                "source_url": source_url,
                "evidence_type": cell["evidence_type"],
                "cell_index": cell["cell_index"],
            }
            for cell in cells
        ]

    chunks = split_into_chunks(raw_content)

    evidence_type = {
        ".py": "Python source code",
        ".md": "Project documentation",
        ".txt": "Project text file",
        ".toml": "Project configuration",
        ".yaml": "Project configuration",
        ".yml": "Project configuration",
        ".json": "Project configuration",
        ".ini": "Project configuration",
        ".cfg": "Project configuration",
    }.get(extension, "Repository file")

    if path.lower().split("/")[-1].startswith("readme"):
        evidence_type = "Repository README"

    return [
        {
            "text": chunk["text"],
            "source_file": path,
            "source_url": source_url,
            "evidence_type": evidence_type,
            "line_start": chunk["line_start"],
            "line_end": chunk["line_end"],
        }
        for chunk in chunks
    ]


# ---------------------------------------------------------
# 11. MAIN REPOSITORY COLLECTION
# ---------------------------------------------------------

def collect_repository_evidence(repository_url):
    owner, repo = parse_repository_url(repository_url)

    print("\nConnecting to GitHub...")

    metadata_url = f"{GITHUB_API}/repos/{owner}/{repo}"
    metadata = github_get(metadata_url)

    default_branch = metadata["default_branch"]

    print(f"Connected to repository: {metadata.get('full_name')}")
    print(f"Default branch: {default_branch}")

    encoded_branch = quote(default_branch, safe="")

    tree_url = (
        f"{GITHUB_API}/repos/{owner}/{repo}/git/trees/"
        f"{encoded_branch}?recursive=1"
    )

    print("\nReading repository file structure...")

    tree_data = github_get(tree_url)
    tree = tree_data.get("tree", [])

    if tree_data.get("truncated"):
        print("Warning: GitHub returned a truncated file tree.")

    # Show oversized notebook diagnostics.
    for item in tree:
        path = item.get("path", "")

        if (
            item.get("type") == "blob"
            and path.lower().endswith(".ipynb")
            and not should_collect_file(path, item.get("size"))
        ):
            size_mb = (item.get("size") or 0) / 1_000_000
            print(
                f"  Excluded oversized notebook: {path} "
                f"({size_mb:.2f} MB)"
            )

    candidate_files = [
        item
        for item in tree
        if item.get("type") == "blob"
        and should_collect_file(
            item.get("path", ""),
            item.get("size"),
        )
    ]

    candidate_files.sort(
        key=lambda item: (
            file_priority(item["path"]),
            item["path"].count("/"),
            item["path"],
        )
    )

    total_candidates = len(candidate_files)

    print(f"\nSupported files discovered: {total_candidates}")

    notebook_count = sum(
        1 for item in candidate_files
        if item["path"].lower().endswith(".ipynb")
    )

    python_count = sum(
        1 for item in candidate_files
        if item["path"].lower().endswith(".py")
    )

    print(f"Jupyter notebooks found: {notebook_count}")
    print(f"Python files found: {python_count}")

    selected_files = candidate_files[:MAX_FILES]

    if total_candidates > MAX_FILES:
        print(f"Collection limited to {MAX_FILES} files.")

    evidence_items = []
    collected_files = []
    failed_files = []

    print("\nDownloading repository files...")

    for position, file_info in enumerate(selected_files, start=1):
        path = file_info["path"]

        print(
            f"[{position}/{len(selected_files)}] "
            f"Collecting: {path}"
        )

        try:
            raw_content, source_url = download_repository_file(
                owner=owner,
                repo=repo,
                branch=default_branch,
                file_info=file_info,
            )

            if not raw_content.strip():
                print("  Skipped: empty file.")
                continue

            file_evidence = create_evidence_items(
                path=path,
                raw_content=raw_content,
                source_url=source_url,
            )

            collected_files.append(path)
            evidence_items.extend(file_evidence)

            if file_evidence:
                print(
                    f"  Extracted {len(file_evidence)} "
                    "evidence item(s)."
                )
            else:
                print("  Retrieved, but no useful content extracted.")

        except Exception as error:
            print(f"  Failed: {error}")

            failed_files.append({
                "file": path,
                "error": str(error),
            })

        time.sleep(0.2)

    print("\nRepository collection finished.")

    return {
        "repository": {
            "name": metadata.get("full_name"),
            "description": metadata.get("description"),
            "default_branch": default_branch,
            "url": metadata.get("html_url"),
            "stars": metadata.get("stargazers_count", 0),
            "language": metadata.get("language"),
        },
        "discovered_files": total_candidates,
        "selected_files": len(selected_files),
        "collected_files": collected_files,
        "failed_files": failed_files,
        "evidence_items": evidence_items,
        "total_files": len(collected_files),
        "total_evidence_items": len(evidence_items),
        "notebooks_discovered": notebook_count,
        "python_files_discovered": python_count,
    }
