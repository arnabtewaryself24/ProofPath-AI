
"""
ProofPath AI - Explainable Diff Evidence Analyzer
Version 3

A deterministic, explainable technical-domain evidence engine.

Scores are weighted pattern signals, NOT probabilities,
model confidence, developer skill scores, or proof of authorship.
"""

import re
from collections import defaultdict
from pathlib import PurePosixPath


# ============================================================
# 1. DOMAIN RULES
# ============================================================

# Each rule has:
# description, regex pattern, evidence weight
#
# Specialised technical patterns: weight 3
# General language patterns: weight 1

DOMAIN_RULES = {
    "Device Drivers": [
        ("Linux driver registration",
         r"\b(platform_driver|pci_driver|usb_driver|i2c_driver|spi_driver)\b", 3),

        ("Device probe or removal callback",
         r"\b(probe|remove|shutdown)\s*[:=(]", 3),

        ("Device-managed resource allocation",
         r"\bdevm_[A-Za-z0-9_]+\s*\(", 3),

        ("Hardware interrupt handling",
         r"\b(request_irq|free_irq|irqreturn_t|irq_handler_t)\b", 3),

        ("Direct memory access",
         r"\b(dma_alloc_coherent|dma_map_single|dma_unmap_single)\b", 3),

        ("GPIO hardware interface",
         r"\b(gpio_get_value|gpio_set_value|gpiod_get|gpiod_set_value)\b", 3),

        ("Device register access",
         r"\b(readl|writel|ioremap|iounmap)\s*\(", 3),

        ("Hardware device identification",
         r"\b(of_device_id|MODULE_DEVICE_TABLE|usb_device_id|pci_device_id)\b", 3),
    ],

    "Kernel Development": [
        ("Kernel memory allocation",
         r"\b(kmalloc|kzalloc|kcalloc|kfree|vmalloc|vfree)\s*\(", 3),

        ("Kernel page allocation",
         r"\b(alloc_pages|__get_free_pages|free_pages|page_address)\s*\(", 3),

        ("Kernel module lifecycle",
         r"\b(module_init|module_exit|MODULE_LICENSE|MODULE_AUTHOR)\b", 3),

        ("Kernel task structures",
         r"\b(task_struct|current->|schedule\(\)|wake_up_process)\b", 3),

        ("Kernel synchronization",
         r"\b(spin_lock|spin_unlock|mutex_lock|mutex_unlock|down_read|up_read)\b", 3),

        ("Kernel logging",
         r"\b(pr_info|pr_err|pr_warn|pr_debug|printk)\s*\(", 3),

        ("Kernel work queues",
         r"\b(work_struct|schedule_work|queue_work|INIT_WORK)\b", 3),

        ("Kernel list structures",
         r"\b(list_head|list_add|list_del|list_for_each_entry)\b", 3),
    ],

    "Systems Programming": [
        ("Process operations",
         r"\b(fork|execve|waitpid|kill|getpid)\s*\(", 3),

        ("Memory mapping",
         r"\b(mmap|munmap|mprotect|brk)\s*\(", 3),

        ("Low-level file operations",
         r"\b(open|read|write|close|lseek|fcntl)\s*\(", 3),

        ("Threading operations",
         r"\b(pthread_create|pthread_join|pthread_mutex_lock|pthread_cond_wait)\s*\(", 3),

        ("Network socket operations",
         r"\b(socket|bind|listen|accept|connect|sendto|recvfrom)\s*\(", 3),

        ("System call implementation",
         r"\b(syscall|SYSCALL_DEFINE[0-9]*)\b", 3),

        ("Atomic operations",
         r"\b(atomic_inc|atomic_dec|atomic_add|atomic_read|compare_exchange)\b", 3),
    ],

    "Build Systems": [
        ("Make build target",
         r"(?m)^\s*[\w./$(){}+-]+\s*:", 3),

        ("Make variable assignment",
         r"(?m)^\s*[A-Z][A-Z0-9_]*\s*[:?+]?=", 2),

        ("Compiler or linker flags",
         r"\b(CFLAGS|CXXFLAGS|LDFLAGS|CPPFLAGS|KBUILD_CFLAGS)\b", 3),

        ("CMake build configuration",
         r"\b(add_executable|add_library|target_link_libraries|project)\s*\(", 3),

        ("Build system files",
         r"\b(CMakeLists\.txt|Kbuild|Kconfig|meson\.build|ninja)\b", 3),

        ("Compiler invocation",
         r"\b(gcc|g\+\+|clang|clang\+\+)\s+", 2),

        ("Build release metadata",
         r"(?m)^\s*(EXTRAVERSION|VERSION|PATCHLEVEL|SUBLEVEL)\s*=", 3),
    ],

    "Configuration": [
        ("Kernel configuration option",
         r"\b(CONFIG_[A-Z0-9_]+)\b", 3),

        ("Configuration section",
         r"(?m)^\s*\[[A-Za-z0-9_.-]+\]\s*$", 2),

        ("Environment variable configuration",
         r"\b(export|ENV)\s+[A-Z_][A-Z0-9_]*=", 2),

        ("YAML configuration structure",
         r"(?m)^\s*[A-Za-z_][A-Za-z0-9_-]*:\s*", 2),

        ("Generic configuration key assignment",
         r"(?m)^\s*[A-Za-z_][A-Za-z0-9_.-]*\s*=\s*", 1),
    ],

    "Documentation": [
        ("Documentation heading",
         r"(?m)^\s*#{1,6}\s+\w+", 2),

        ("Documentation section marker",
         r"\b(DOCUMENTATION|README|CHANGELOG|release notes)\b", 2),

        ("Documentation checklist",
         r"(?m)^\s*[-*]\s+\[[ xX]\]\s+", 2),
    ],

    "Testing": [
        ("Unit test assertion",
         r"\b(assert|assertEqual|assertTrue|assertFalse|EXPECT_EQ|ASSERT_EQ)\s*\(", 3),

        ("Test function or suite",
         r"\b(test_[A-Za-z0-9_]+|Test[A-Z][A-Za-z0-9_]*)\b", 3),

        ("Kernel unit testing",
         r"\b(KUNIT_CASE|kunit_test_suite|KUNIT_EXPECT|KUNIT_ASSERT)\b", 3),

        ("Test framework reference",
         r"\b(pytest|unittest|mock|fixture)\b", 2),
    ],

    "Python": [
        ("Python function definition",
         r"(?m)^\s*def\s+[A-Za-z_]\w*\s*\(", 1),

        ("Python class definition",
         r"(?m)^\s*class\s+[A-Za-z_]\w*", 1),

        ("Python import statement",
         r"(?m)^\s*(import\s+\w+|from\s+\w+\s+import)\b", 1),

        ("Python exception handling",
         r"\b(try:|except\s+\w*|raise\s+\w+)\b", 1),
    ],

    "Rust": [
        ("Rust function definition",
         r"\bfn\s+[A-Za-z_]\w*\s*[<(]", 1),

        ("Rust implementation block",
         r"\bimpl(?:<[^>]+>)?\s+[A-Za-z_]", 1),

        ("Rust ownership and borrowing",
         r"\b(mut\s+|&mut\s+|Option<|Result<|Some\(|None\b)", 1),

        ("Rust module or crate",
         r"\b(mod|pub|use|crate)::?\s+[A-Za-z_]", 1),
    ],

    "C": [
        ("C function declaration or definition",
         r"(?m)^\s*(?:static\s+)?(?:inline\s+)?(?:unsigned\s+|signed\s+)?(?:void|int|char|long|short|float|double|struct\s+\w+)\s+\w+\s*\(", 1),

        ("C pointer or type operation",
         r"\b(NULL|sizeof|typedef|uintptr_t|intptr_t)\b", 1),

        ("C preprocessor directive",
         r"(?m)^\s*#\s*(include|define|ifdef|ifndef|endif|undef)\b", 1),

        ("C structure declaration",
         r"\bstruct\s+[A-Za-z_]\w*\s*\{", 1),
    ],
}


# ============================================================
# 2. FILE CONTEXT
# ============================================================

BUILD_FILENAMES = {
    "makefile",
    "gnumakefile",
    "kbuild",
    "cmakelists.txt",
    "meson.build",
    "build.ninja",
}

CONFIG_FILENAMES = {
    ".config",
    "config",
    "config.ini",
    "settings.ini",
    "config.yaml",
    "config.yml",
}


def get_file_context(filename):

    name = PurePosixPath(
        str(filename).replace("\\", "/")
    ).name.lower()

    if name in BUILD_FILENAMES:
        return "BUILD_FILE"

    if name in CONFIG_FILENAMES:
        return "CONFIGURATION_FILE"

    if name.endswith(".py"):
        return "PYTHON_FILE"

    if name.endswith(".rs"):
        return "RUST_FILE"

    if name.endswith((".c", ".h")):
        return "C_SOURCE_FILE"

    if name.endswith((".md", ".rst", ".txt")):
        return "DOCUMENTATION_FILE"

    return "UNKNOWN_FILE"


# ============================================================
# 3. EXTRACT CHANGED LINES
# ============================================================

def extract_changed_lines(patch_text):

    added = []
    removed = []

    for line in str(patch_text).splitlines():

        if line.startswith(("+++ ", "--- ")):
            continue

        if line.startswith(
            ("diff --git ", "index ", "@@")
        ):
            continue

        if line.startswith("+"):
            content = line[1:].strip()

            if content:
                added.append(content)

        elif line.startswith("-"):
            content = line[1:].strip()

            if content:
                removed.append(content)

    return {
        "added": added,
        "removed": removed,
    }


# ============================================================
# 4. DOMAIN EVIDENCE EXTRACTION
# ============================================================

def find_domain_evidence(changed_lines, file_context):

    evidence = defaultdict(list)

    combined_text = "\n".join(
        changed_lines["added"]
        + changed_lines["removed"]
    )

    for domain, rules in DOMAIN_RULES.items():

        for description, pattern, weight in rules:

            # Build patterns are only relevant in build files.
            if (
                domain == "Build Systems"
                and file_context != "BUILD_FILE"
            ):
                continue

            # Generic configuration assignments are not useful
            # in ordinary source-code files.
            if (
                domain == "Configuration"
                and description == "Generic configuration key assignment"
                and file_context not in [
                    "CONFIGURATION_FILE",
                    "UNKNOWN_FILE"
                ]
            ):
                continue

            matches = list(
                re.finditer(
                    pattern,
                    combined_text,
                    flags=re.IGNORECASE
                )
            )

            if matches:

                examples = []

                for match in matches[:3]:

                    snippet = match.group(0).strip()

                    if snippet not in examples:
                        examples.append(snippet)

                evidence[domain].append({
                    "description": description,
                    "match_count": len(matches),
                    "weight": weight,
                    "weighted_score": weight,
                    "examples": examples,
                })

    return dict(evidence)


# ============================================================
# 5. CHANGE TYPE ANALYSIS
# ============================================================

def identify_change_types(changed_lines):

    added = changed_lines["added"]
    removed = changed_lines["removed"]

    all_lines = added + removed

    types = []

    if added and removed:
        types.append("MODIFICATION")
    elif added:
        types.append("ADDITION")
    elif removed:
        types.append("DELETION")

    if any(
        re.search(
            r"\b(import|include|use)\b",
            line
        )
        for line in added
    ):
        types.append("DEPENDENCY_OR_IMPORT_CHANGE")

    if any(
        re.search(
            r"\b(test|assert|expect)\b",
            line,
            re.IGNORECASE
        )
        for line in added
    ):
        types.append("POSSIBLE_TEST_CHANGE")

    if any(
        re.search(
            r"\b(version|release|patchlevel|sublevel|extraversion)\b",
            line,
            re.IGNORECASE
        )
        for line in all_lines
    ):
        types.append("VERSION_OR_RELEASE_CHANGE")

    if any(
        re.search(
            r"\b(config|CONFIG_|setting|option)\b",
            line,
            re.IGNORECASE
        )
        for line in all_lines
    ):
        types.append("POSSIBLE_CONFIGURATION_CHANGE")

    return sorted(set(types))


# ============================================================
# 6. ALTERNATIVE DOMAIN SIGNALS
# ============================================================

ALTERNATIVE_RULES = {
    "Device Drivers": [
        r"\b(platform_driver|pci_driver|usb_driver|i2c_driver)\b",
        r"\b(request_irq|dma_alloc_coherent|gpiod_get)\b",
    ],

    "Kernel Development": [
        r"\b(kmalloc|kzalloc|alloc_pages|module_init)\b",
        r"\b(task_struct|spin_lock|pr_info)\b",
    ],

    "Build Systems": [
        r"\b(CFLAGS|LDFLAGS|KBUILD_CFLAGS|CMakeLists\.txt)\b",
        r"(?m)^\s*[\w./$(){}+-]+\s*:",
    ],

    "Documentation": [
        r"\b(README|CHANGELOG|release notes|DOCUMENTATION)\b",
    ],

    "Testing": [
        r"\b(KUNIT_CASE|KUNIT_EXPECT|assertEqual|pytest)\b",
    ],
}


def find_alternative_signals(changed_lines, primary_domain):

    combined_text = "\n".join(
        changed_lines["added"]
        + changed_lines["removed"]
    )

    alternatives = []

    for domain, patterns in ALTERNATIVE_RULES.items():

        if domain == primary_domain:
            continue

        matches = sum(
            bool(
                re.search(
                    pattern,
                    combined_text,
                    re.IGNORECASE
                )
            )
            for pattern in patterns
        )

        if matches:

            alternatives.append({
                "domain": domain,
                "matched_pattern_count": matches,
                "interpretation": (
                    f"Additional patterns are associated with {domain}. "
                    "This is an alternative signal, not proof."
                )
            })

    return alternatives


# ============================================================
# 7. MAIN ANALYSIS FUNCTION
# ============================================================

def analyze_diff(patch_text, filename=""):

    changed_lines = extract_changed_lines(patch_text)

    file_context = get_file_context(filename)

    evidence = find_domain_evidence(
        changed_lines,
        file_context
    )

    # Weighted score is the sum of distinct matched rule weights.
    domain_scores = {}

    for domain, matches in evidence.items():

        domain_scores[domain] = sum(
            item["weight"]
            for item in matches
        )

    ranked_domains = sorted(
        domain_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    primary_domain = None

    if ranked_domains:

        highest_score = ranked_domains[0][1]

        winners = [
            domain
            for domain, score in ranked_domains
            if score == highest_score
        ]

        if len(winners) == 1:
            primary_domain = winners[0]

    total_changed = (
        len(changed_lines["added"])
        + len(changed_lines["removed"])
    )

    change_types = identify_change_types(changed_lines)

    alternatives = find_alternative_signals(
        changed_lines,
        primary_domain
    )

    if total_changed == 0:
        review_status = "NO_CHANGED_LINES"

    elif not evidence:
        review_status = "INSUFFICIENT_TECHNICAL_EVIDENCE"

    elif primary_domain is None:
        review_status = "AMBIGUOUS_DOMAIN"

    elif total_changed <= 4:
        review_status = "LIMITED_EVIDENCE"

    else:
        review_status = "DOMAIN_SIGNALS_FOUND"

    explanation = []

    if primary_domain:

        explanation.append(
            f"{primary_domain} has the highest weighted "
            "technical-pattern evidence."
        )

    elif ranked_domains:

        explanation.append(
            "Multiple domains have equal weighted evidence. "
            "No primary domain has been selected."
        )

    else:

        explanation.append(
            "No configured technical patterns were detected."
        )

    if file_context == "BUILD_FILE":

        explanation.append(
            "The file is recognised as a build-system file. "
            "Its filename is contextual evidence, not proof."
        )

    if "VERSION_OR_RELEASE_CHANGE" in change_types:

        explanation.append(
            "The changed lines contain version or release metadata."
        )

    if total_changed <= 4:

        explanation.append(
            "Very few lines changed. The evidence is limited "
            "and requires human review."
        )

    if alternatives:

        explanation.append(
            "Other technical interpretations are also possible."
        )

    return {
        "filename": filename,
        "file_context": file_context,
        "analysis_type": "WEIGHTED_RULE_BASED_DIFF_ANALYSIS",
        "review_status": review_status,
        "primary_domain_suggestion": primary_domain,
        "domain_evidence_counts": domain_scores,
        "ranked_domains": [
            {
                "domain": domain,
                "weighted_score": score
            }
            for domain, score in ranked_domains
        ],
        "evidence": evidence,
        "alternative_signals": alternatives,
        "change_types": change_types,
        "changed_line_summary": {
            "added_lines": len(changed_lines["added"]),
            "removed_lines": len(changed_lines["removed"]),
            "total_changed_lines": total_changed
        },
        "explanation": explanation,
        "limitations": [
            "Weighted evidence scores are not probabilities.",
            "Pattern matches do not prove technical proficiency.",
            "A file can contain evidence of multiple domains.",
            "Filename context does not prove technical expertise.",
            "A small diff may not provide enough context.",
            "The analysis does not establish individual authorship.",
        ]
    }


# ============================================================
# 8. SAMPLE TESTS
# ============================================================

def run_sample_tests():

    samples = [
        {
            "name": "Kernel Makefile release change",
            "filename": "Makefile",
            "patch": """
diff --git a/Makefile b/Makefile
--- a/Makefile
+++ b/Makefile
@@ -2,7 +2,7 @@
 VERSION = 6
 PATCHLEVEL = 18
 SUBLEVEL = 0
-EXTRAVERSION = -rc1
+EXTRAVERSION = -rc2
 NAME = Baby Opossum Posse
"""
        },

        {
            "name": "Kernel memory allocation",
            "filename": "memory.c",
            "patch": """
diff --git a/memory.c b/memory.c
--- a/memory.c
+++ b/memory.c
@@ -10,3 +10,4 @@
-    old_page = kmalloc(size, GFP_KERNEL);
+    new_page = kzalloc(size, GFP_KERNEL);
+    if (!new_page)
+        return -ENOMEM;
"""
        },

        {
            "name": "Device driver registration",
            "filename": "driver.c",
            "patch": """
diff --git a/driver.c b/driver.c
--- a/driver.c
+++ b/driver.c
@@ -10,2 +10,5 @@
+static int device_probe(struct platform_device *pdev)
+{
+    return devm_request_threaded_irq(&pdev->dev, 0, NULL, NULL, 0, "device", NULL);
+}
"""
        }
    ]

    print("=" * 72)
    print("PROOFPATH AI - WEIGHTED EVIDENCE ENGINE TESTS")
    print("=" * 72)

    for sample in samples:

        report = analyze_diff(
            sample["patch"],
            filename=sample["filename"]
        )

        print("\nTEST:", sample["name"])
        print("FILE CONTEXT:", report["file_context"])
        print("STATUS:", report["review_status"])

        print(
            "SUGGESTED DOMAIN:",
            report["primary_domain_suggestion"]
        )

        print(
            "WEIGHTED SCORES:",
            report["domain_evidence_counts"]
        )

        print(
            "CHANGES:",
            report["changed_line_summary"]
        )

        print("CHANGE TYPES:", report["change_types"])

        for explanation in report["explanation"]:
            print("EXPLANATION:", explanation)

    print("\n" + "=" * 72)


if __name__ == "__main__":
    run_sample_tests()
