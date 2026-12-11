
"""
ProofPath AI — Evidence Intelligence Engine V2
Version: 2.1

Purpose:
    Analyse Git diff patches and identify technical-domain evidence
    using transparent, line-level, deterministic rules.

Important:
    - Scores are rule-based evidence weights, NOT probabilities.
    - File extensions provide context, not proof of a domain.
    - A domain suggestion does NOT establish developer skill,
      proficiency, or individual authorship.
    - Ambiguous and limited evidence should be reviewed by a human.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


VERSION = "2.1"


# ---------------------------------------------------------
# 1. FILE CONTEXT
# ---------------------------------------------------------

FILE_CONTEXT_RULES = [
    (r"(^|/|\\)drivers?(/|\\)", "DRIVER_DIRECTORY"),
    (r"(^|/|\\)kernel(/|\\)", "KERNEL_DIRECTORY"),
    (r"(^|/|\\)arch(/|\\)", "ARCHITECTURE_DIRECTORY"),
    (r"(^|/|\\)tests?(/|\\)", "TEST_DIRECTORY"),
    (r"(^|/|\\)test_[^/\\]+\.py$", "PYTHON_TEST_FILE"),
    (r"(^|/|\\)[^/\\]+_test\.py$", "PYTHON_TEST_FILE"),
    (r"\.py$", "PYTHON_SOURCE_FILE"),
    (r"\.rs$", "RUST_SOURCE_FILE"),
    (r"\.(c|h)$", "C_SOURCE_FILE"),
    (r"\.(cc|cpp|hpp|hh)$", "CPP_SOURCE_FILE"),
    (r"(^|/|\\)makefile$", "MAKEFILE"),
    (r"(^|/|\\)gnumakefile$", "MAKEFILE"),
    (r"\.mk$", "MAKEFILE"),
    (r"\.cmake$", "CMAKE_FILE"),
    (r"(^|/|\\)cmakelists\.txt$", "CMAKE_FILE"),
    (r"\.(yml|yaml|toml|ini|conf|cfg)$", "CONFIGURATION_FILE"),
    (r"\.(md|rst|txt)$", "DOCUMENTATION_FILE"),
]


def identify_file_context(filename: str) -> list[str]:
    """Identify contextual labels based on a filename."""

    filename = str(filename or "").strip().lower()
    contexts = []

    for pattern, context in FILE_CONTEXT_RULES:
        if re.search(pattern, filename, flags=re.IGNORECASE):
            contexts.append(context)

    return sorted(set(contexts))


# ---------------------------------------------------------
# 2. DIFF PARSING
# ---------------------------------------------------------

def extract_changed_lines(
    patch_text: str,
) -> dict[str, list[dict[str, Any]]]:
    """Extract added and removed lines from a unified diff."""

    added = []
    removed = []

    if not isinstance(patch_text, str):
        return {"added": added, "removed": removed}

    for line_number, line in enumerate(
        patch_text.splitlines(), start=1
    ):

        if line.startswith(("+++", "---")):
            continue

        if line.startswith("@@"):
            continue

        if line.startswith("\\ No newline"):
            continue

        if line.startswith("+"):
            text = line[1:].strip()

            if text:
                added.append({
                    "line_number": line_number,
                    "text": text,
                    "change": "ADDED",
                })

        elif line.startswith("-"):
            text = line[1:].strip()

            if text:
                removed.append({
                    "line_number": line_number,
                    "text": text,
                    "change": "REMOVED",
                })

    return {
        "added": added,
        "removed": removed,
    }


# ---------------------------------------------------------
# 3. DOMAIN EVIDENCE RULES
# ---------------------------------------------------------

DOMAIN_RULES = {

    "Device Drivers": [
        ("Driver registration",
         r"\b(?:platform_driver_register|pci_register_driver|"
         r"usb_register|i2c_add_driver|spi_register_driver)\b", 6),

        ("Device probing",
         r"\b(?:[A-Za-z0-9_]*_probe|probe|remove|"
         r"device_probe|driver_probe_device)\s*\(", 4),

        ("Device identifiers",
         r"\b(?:USB_DEVICE|PCI_DEVICE|OF_DEVICE_ID|"
         r"MODULE_DEVICE_TABLE)\b", 3),

        ("Hardware access",
         r"\b(?:ioremap|iounmap|readl|writel|"
         r"request_irq|free_irq)\b", 3),

        ("Device management",
         r"\b(?:struct\s+device|struct\s+device_driver|"
         r"devm_[a-zA-Z0-9_]+)\b", 2),
    ],

    "Kernel Development": [
        ("Kernel memory allocation",
         r"\b(?:kmalloc|kzalloc|kcalloc|krealloc|"
         r"kfree|vmalloc|vfree)\b", 4),

        ("Kernel synchronization",
         r"\b(?:spin_lock|spin_unlock|mutex_lock|"
         r"mutex_unlock|rwlock|atomic_t)\b", 3),

        ("Kernel scheduling",
         r"\b(?:schedule|schedule_work|queue_work|"
         r"wait_event|wake_up)\b", 3),

        ("Kernel interfaces",
         r"\b(?:copy_to_user|copy_from_user|"
         r"EXPORT_SYMBOL|MODULE_LICENSE)\b", 3),

        ("Kernel structures",
         r"\b(?:struct\s+task_struct|struct\s+inode|"
         r"struct\s+file_operations|struct\s+list_head)\b", 2),

        ("Kernel error handling",
         r"\b(?:ERR_PTR|IS_ERR|PTR_ERR|"
         r"GFP_KERNEL|GFP_ATOMIC)\b", 2),
    ],

    "Systems Programming": [
        ("System calls",
         r"\b(?:syscall|fork|execve|waitpid|"
         r"mmap|munmap)\s*\(", 3),

        ("Process management",
         r"\b(?:pthread_create|pthread_join|"
         r"pthread_mutex_lock|pthread_mutex_unlock)\b", 3),

        ("Low-level memory operations",
         r"\b(?:malloc|calloc|realloc|free|"
         r"memcpy|memmove|memset)\s*\(", 2),

        ("File descriptors",
         r"\b(?:open|close|read|write|"
         r"fcntl|ioctl)\s*\(", 2),
    ],

    "Build Systems": [
        ("Makefile targets",
         r"(?m)^\s*[A-Za-z0-9_.-]+\s*:", 3),

        ("Make variables",
         r"(?m)^\s*[A-Za-z_][A-Za-z0-9_]*\s*[:?+]?=", 2),

        ("Compiler and linker flags",
         r"\b(?:CFLAGS|CXXFLAGS|LDFLAGS|"
         r"CPPFLAGS|CC|CXX|AR)\b", 3),

        ("Build commands",
         r"\b(?:make|cmake|ninja|"
         r"configure|meson)\b", 2),

        ("Build metadata",
         r"\b(?:install|clean|all|release|"
         r"debug|build|target)\b", 1),
    ],

    "Configuration": [
        ("Configuration assignments",
         r"(?m)^\s*[A-Za-z_][A-Za-z0-9_.-]*\s*[:=]", 2),

        ("Environment variables",
         r"\b(?:PATH|HOME|LD_LIBRARY_PATH|"
         r"PYTHONPATH|DEBUG|CONFIG_[A-Z0-9_]+)\b", 2),

        ("Configuration options",
         r"\b(?:enabled|disabled|true|false|"
         r"option|default|setting)\b", 1),

        ("YAML or TOML structures",
         r"(?m)^\s*[A-Za-z_][A-Za-z0-9_-]*\s*:\s*"
         r"(?:true|false|null|[0-9]+|['\"])", 2),
    ],

    "Testing": [
        ("Python test assertions",
         r"\b(?:assertEqual|assertTrue|assertFalse|"
         r"assertRaises|assertIn|assertNotEqual)\b", 3),

        ("Pytest assertions",
         r"\bpytest\b|\bassert\s+", 2),

        ("Test functions",
         r"\b(?:def\s+test_[A-Za-z0-9_]+|"
         r"TEST(?:_F|_P)?\s*\()", 3),

        ("Test fixtures",
         r"\b(?:fixture|mock|patch|"
         r"setUp|tearDown|testcase)\b", 2),

        ("Test execution",
         r"\b(?:unittest|pytest|"
         r"doctest|test_suite)\b", 2),
    ],

    "Documentation": [
        ("Documentation headings",
         r"(?m)^\s{0,3}#{1,6}\s+\S", 2),

        ("Documentation sections",
         r"(?i)\b(?:installation|usage|"
         r"examples|contributing|changelog)\b", 1),

        ("Documentation markup",
         r"(?m)^\s*(?:[-*]\s+|\d+\.\s+)", 1),

        ("API documentation",
         r"\b(?:documentation|docstring|"
         r"API reference|description)\b", 2),
    ],

    "Python": [
        ("Python function definitions",
         r"\bdef\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", 2),

        ("Python classes",
         r"\bclass\s+[A-Za-z_][A-Za-z0-9_]*", 2),

        ("Python imports",
         r"(?m)^\s*(?:from\s+\S+\s+import|import\s+\S+)", 1),

        ("Python exception handling",
         r"\b(?:try|except|finally|raise)\b", 1),

        ("Python language constructs",
         r"\b(?:self|__init__|async\s+def|"
         r"await|lambda)\b", 1),
    ],

    "Rust": [
        ("Rust function definitions",
         r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", 2),

        ("Rust ownership",
         r"\b(mut\s+|&mut\s+|Option\s*<|"
         r"Result\s*<|Some\s*\()", 2),

        ("Rust implementation blocks",
         r"\bimpl(?:\s*<[^>]+>)?\s+[A-Za-z_]", 3),

        ("Rust traits",
         r"\b(?:trait|dyn|unsafe\s+fn)\b", 2),

        ("Rust macros",
         r"\b(?:println!|format!|vec!|"
         r"assert!|panic!)", 2),
    ],

    "C": [
        ("C function definitions",
         r"\b(?:int|void|char|long|short|"
         r"unsigned|static)\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", 2),

        ("C pointers",
         r"\b(?:void\s*\*|char\s*\*|"
         r"int\s*\*|NULL)\b", 2),

        ("C preprocessor directives",
         r"(?m)^\s*#\s*(?:include|define|"
         r"ifdef|ifndef|endif|if|else)", 2),

        ("C structures",
         r"\b(?:struct|typedef|enum)\s+[A-Za-z_]", 2),

        ("C memory operations",
         r"\b(?:malloc|calloc|realloc|free|"
         r"memcpy|memset)\s*\(", 2),
    ],
}


# ---------------------------------------------------------
# 4. EVIDENCE EXTRACTION
# ---------------------------------------------------------

def collect_domain_evidence(
    changed_lines: dict[str, list[dict[str, Any]]]
) -> dict[str, list[dict[str, Any]]]:

    evidence_by_domain = defaultdict(list)

    all_lines = changed_lines["added"] + changed_lines["removed"]

    for domain, rules in DOMAIN_RULES.items():

        for rule_name, pattern, weight in rules:

            for line in all_lines:

                if re.search(
                    pattern,
                    line["text"],
                    flags=re.IGNORECASE,
                ):

                    evidence_by_domain[domain].append({
                        "rule": rule_name,
                        "weight": weight,
                        "matched_line_count": 1,
                        "weighted_score": weight,
                        "change": line["change"],
                        "line_number": line["line_number"],
                        "text": line["text"],
                    })

    return dict(evidence_by_domain)


# ---------------------------------------------------------
# 5. CHANGE TYPE SUMMARY
# ---------------------------------------------------------

def identify_change_types(
    changed_lines: dict[str, list[dict[str, Any]]]
) -> list[str]:

    all_text = " ".join(
        item["text"]
        for item in changed_lines["added"] + changed_lines["removed"]
    ).lower()

    change_types = []

    patterns = {
        "MEMORY_MANAGEMENT": r"\b(?:malloc|free|kmalloc|kfree|kzalloc)\b",
        "ERROR_HANDLING": r"\b(?:error|errno|return\s+-[A-Z]+|ERR_PTR)\b",
        "TESTING": r"\b(?:assert|pytest|unittest|test_)\b",
        "BUILD_CONFIGURATION": r"\b(?:makefile|cmake|cflags|ldflags)\b",
        "DEVICE_MANAGEMENT": r"\b(?:driver|device|probe|remove)\b",
        "SYNCHRONIZATION": r"\b(?:mutex|spin_lock|atomic|pthread)\b",
        "DOCUMENTATION": r"\b(?:documentation|installation|usage|example)\b",
    }

    for change_type, pattern in patterns.items():

        if re.search(pattern, all_text, flags=re.IGNORECASE):
            change_types.append(change_type)

    if not change_types:
        change_types.append("GENERAL_CODE_CHANGE")

    return change_types


# ---------------------------------------------------------
# 6. REVIEW STATUS
# ---------------------------------------------------------

def determine_review_status(
    total_changed_lines: int,
    ranked_domains: list[dict[str, Any]],
) -> str:

    if total_changed_lines == 0:
        return "NO_CHANGED_LINES"

    if not ranked_domains:
        return "INSUFFICIENT_TECHNICAL_EVIDENCE"

    top_score = ranked_domains[0]["score"]

    second_score = (
        ranked_domains[1]["score"]
        if len(ranked_domains) > 1
        else 0
    )

    if top_score < 3:
        return "INSUFFICIENT_TECHNICAL_EVIDENCE"

    if second_score > 0 and top_score - second_score <= 1:
        return "AMBIGUOUS_DOMAIN"

    if total_changed_lines < 5 or top_score < 6:
        return "LIMITED_EVIDENCE"

    return "DOMAIN_SIGNALS_FOUND"


# ---------------------------------------------------------
# 7. MAIN ANALYSIS FUNCTION
# ---------------------------------------------------------

def analyze_diff(
    patch_text: str,
    filename: str = "",
) -> dict[str, Any]:

    changed_lines = extract_changed_lines(patch_text)

    added = changed_lines["added"]
    removed = changed_lines["removed"]

    total_changed_lines = len(added) + len(removed)

    file_context = identify_file_context(filename)

    evidence_by_domain = collect_domain_evidence(changed_lines)

    domain_scores = {}

    for domain, evidence_items in evidence_by_domain.items():

        domain_scores[domain] = sum(
            item["weighted_score"]
            for item in evidence_items
        )

    ranked_domains = sorted(
        [
            {
                "domain": domain,
                "score": score,
                "evidence_count": len(evidence_by_domain[domain]),
            }
            for domain, score in domain_scores.items()
        ],
        key=lambda item: (-item["score"], item["domain"]),
    )

    primary_domain = (
        ranked_domains[0]["domain"]
        if ranked_domains
        else None
    )

    review_status = determine_review_status(
        total_changed_lines,
        ranked_domains,
    )

    alternative_signals = ranked_domains[1:]

    explanation = []

    if primary_domain:

        explanation.append(
            f"The strongest rule-based evidence suggests {primary_domain}."
        )

        explanation.append(
            f"The highest domain evidence score is "
            f"{ranked_domains[0]['score']}."
        )

    else:

        explanation.append(
            "No sufficiently strong technical-domain pattern was detected."
        )

    if file_context:

        explanation.append(
            "File context: " + ", ".join(file_context)
            + ". File context is supporting information only."
        )

    explanation.append(
        f"The patch contains {len(added)} added and "
        f"{len(removed)} removed non-empty changed lines."
    )

    if review_status in {
        "AMBIGUOUS_DOMAIN",
        "LIMITED_EVIDENCE",
        "INSUFFICIENT_TECHNICAL_EVIDENCE",
    }:

        explanation.append(
            "The evidence is limited or ambiguous and should be reviewed by a human."
        )

    limitations = [
        "Evidence scores are deterministic rule weights, not probabilities.",
        "A domain suggestion does not establish developer skill or proficiency.",
        "A commit diff does not independently prove individual authorship.",
        "Filename and directory context are not proof of technical domain.",
        "Small patches may not contain enough evidence for reliable classification.",
        "Multiple technical domains may legitimately occur in one patch.",
        "Human verification is required before treating a domain label as ground truth.",
    ]

    evidence_output = {}

    for domain, evidence_items in evidence_by_domain.items():

        evidence_output[domain] = {
            "evidence_count": len(evidence_items),
            "weighted_score": sum(
                item["weighted_score"]
                for item in evidence_items
            ),
            "evidence": evidence_items,
        }

    domain_evidence_counts = {
        domain: details["weighted_score"]
        for domain, details in evidence_output.items()
    }

    return {
        "analyzer_version": VERSION,
        "filename": filename,
        "file_context": file_context,
        "analysis_type": "LINE_LEVEL_RULE_BASED_DIFF_ANALYSIS",
        "review_status": review_status,
        "primary_domain_suggestion": primary_domain,
        "domain_evidence_counts": domain_evidence_counts,
        "ranked_domains": ranked_domains,
        "evidence": evidence_output,
        "alternative_signals": alternative_signals,
        "change_types": identify_change_types(changed_lines),
        "changed_line_summary": {
            "added": len(added),
            "removed": len(removed),
            "total": total_changed_lines,
        },
        "explanation": explanation,
        "limitations": limitations,
    }


# ---------------------------------------------------------
# 8. SELF-TESTS
# ---------------------------------------------------------

def run_self_tests():

    test_cases = [

        {
            "name": "Kernel memory allocation",
            "filename": "mm/memory.c",
            "patch": """
@@ -1,1 +1,3 @@
-old = kmalloc(size, GFP_KERNEL);
+new = kzalloc(size, GFP_KERNEL);
+if (!new)
+    return -ENOMEM;
""",
            "expected": "Kernel Development",
        },

        {
            "name": "Device driver registration",
            "filename": "drivers/example.c",
            "patch": """
@@ -1,1 +1,3 @@
-static int old_probe(void)
+static int new_probe(void)
+{
+    return platform_driver_register(&example_driver);
+}
""",
            "expected": "Device Drivers",
        },

        {
            "name": "Makefile compiler flags",
            "filename": "Makefile",
            "patch": """
@@ -1,1 +1,3 @@
-CFLAGS = -O0
+CFLAGS = -O2 -Wall
+LDFLAGS += -pthread
""",
            "expected": "Build Systems",
        },

        {
            "name": "Python unit test",
            "filename": "tests/test_parser.py",
            "patch": """
@@ -1,1 +1,4 @@
-def test_old():
+def test_parser():
+    result = parse_input("hello")
+    assert result == "hello"
""",
            "expected": "Testing",
        },
    ]

    print("\n" + "=" * 65)
    print("PROOFPATH AI — EVIDENCE INTELLIGENCE V2 SELF-TEST")
    print("=" * 65)

    passed = 0

    for test in test_cases:

        result = analyze_diff(
            test["patch"],
            test["filename"],
        )

        actual = result["primary_domain_suggestion"]

        success = actual == test["expected"]

        if success:
            passed += 1

        print(f"\nTest: {test['name']}")
        print(f"Expected: {test['expected']}")
        print(f"Actual: {actual}")
        print(f"Review status: {result['review_status']}")
        print(f"Ranked domains: {result['ranked_domains']}")
        print("Result:", "PASS" if success else "CHECK")

    print("\n" + "-" * 65)
    print(f"SELF-TEST SUMMARY: {passed}/{len(test_cases)} passed")
    print("-" * 65)

    return passed == len(test_cases)


# ---------------------------------------------------------
# 9. MANUAL EXECUTION
# ---------------------------------------------------------

if __name__ == "__main__":

    run_self_tests()

    print("\nEvidence Intelligence V2 is ready.")
