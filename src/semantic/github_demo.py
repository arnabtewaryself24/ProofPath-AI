
"""
ProofPath AI - Integrated GitHub Assessment Pipeline

Pipeline:
1. GitHub repository collection
2. Notebook and source-code evidence extraction
3. Hybrid semantic and deterministic assessment
4. Evidence-grounded explanations
5. Technical observations and learning recommendations
6. JSON report generation
"""

import json
from pathlib import Path

from src.semantic.github_evidence_loader import (
    collect_repository_evidence,
)

from src.semantic.capability_assessor import (
    assess_capabilities,
)

from src.semantic.ai_explanation_engine import (
    generate_explanations,
    print_explanation_report,
)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_JSON = OUTPUT_DIR / "proofpath_assessment_report.json"


# ---------------------------------------------------------
# DISPLAY HELPERS
# ---------------------------------------------------------

def print_repository_information(repository):

    print("\n" + "=" * 65)
    print("REPOSITORY INFORMATION")
    print("=" * 65)

    print(f"Name: {repository['name']}")
    print(f"Description: {repository['description']}")
    print(f"Primary language: {repository['language']}")
    print(f"Stars: {repository['stars']}")
    print(f"Default branch: {repository['default_branch']}")


def print_collection_summary(collection):

    print("\n" + "=" * 65)
    print("EVIDENCE COLLECTION SUMMARY")
    print("=" * 65)

    print(
        f"Supported files discovered: "
        f"{collection['discovered_files']}"
    )

    print(
        f"Jupyter notebooks discovered: "
        f"{collection['notebooks_discovered']}"
    )

    print(
        f"Python files discovered: "
        f"{collection['python_files_discovered']}"
    )

    print(
        f"Files successfully collected: "
        f"{collection['total_files']}"
    )

    print(
        f"Evidence chunks extracted: "
        f"{collection['total_evidence_items']}"
    )

    print("\nSuccessfully collected files:")

    for path in collection["collected_files"]:
        print(f"  + {path}")

    print("\nFailed files:")

    if collection["failed_files"]:
        for item in collection["failed_files"]:
            print(
                f"  - {item['file']}: {item['error']}"
            )
    else:
        print("  None")


def print_capability_report(result):

    print("\n" + "=" * 65)
    print("PROOFPATH AI - HYBRID CAPABILITY REPORT")
    print("=" * 65)

    for item in result["assessments"]:

        print(f"\nCAPABILITY: {item['capability']}")
        print(f"Status: {item['status']}")

        print(
            f"Best similarity: "
            f"{item['best_similarity']:.4f}"
        )

        print(
            f"Implementation signals: "
            f"{item['total_signals_found']}"
        )

        print(
            f"Stronger signals: "
            f"{item['stronger_signals_found']}"
        )

        print(f"Explanation: {item['explanation']}")

        print("\nDetected signals:")

        if item["detected_signals"]:
            for signal in item["detected_signals"]:
                print(f"  + {signal['label']}")

                if signal.get("matched_terms"):
                    print(
                        "    Matched terms:",
                        ", ".join(signal["matched_terms"]),
                    )
        else:
            print("  No configured signals detected.")


# ---------------------------------------------------------
# REPORT SAVING
# ---------------------------------------------------------

def save_report(
    repository,
    collection,
    assessment,
    explanations,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "product": "ProofPath AI",
        "report_type": "INTEGRATED_REPOSITORY_ASSESSMENT",
        "repository": repository,
        "collection_summary": {
            "discovered_files": collection["discovered_files"],
            "notebooks_discovered": collection["notebooks_discovered"],
            "python_files_discovered": collection["python_files_discovered"],
            "total_files": collection["total_files"],
            "total_evidence_items": collection["total_evidence_items"],
            "collected_files": collection["collected_files"],
            "failed_files": collection["failed_files"],
        },
        "capability_assessment": assessment,
        "explanations": explanations,
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return OUTPUT_JSON


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("PROOFPATH AI")
    print("INTEGRATED DEVELOPER EVIDENCE INTELLIGENCE")
    print("=" * 65)

    repository_url = input(
        "\nEnter a public GitHub repository URL: "
    ).strip()

    if not repository_url:
        print("\nRepository URL cannot be empty.")
        return

    # -----------------------------------------------------
    # STAGE 1: COLLECT REPOSITORY EVIDENCE
    # -----------------------------------------------------

    print("\n[STAGE 1/4] Collecting GitHub repository evidence...")

    try:
        collection = collect_repository_evidence(
            repository_url
        )

    except Exception as error:
        print(f"\nRepository collection failed: {error}")
        return

    repository = collection["repository"]
    evidence_items = collection["evidence_items"]

    print_repository_information(repository)
    print_collection_summary(collection)

    if not evidence_items:
        print("\nNo usable repository evidence was extracted.")
        return

    # -----------------------------------------------------
    # STAGE 2: HYBRID CAPABILITY ASSESSMENT
    # -----------------------------------------------------

    print("\n[STAGE 2/4] Running hybrid capability assessment...")

    try:
        assessment = assess_capabilities(
            evidence_items=evidence_items,
            claimed_skills=[
                "Python Programming",
                "Data Analysis",
                "Machine Learning",
                "Software Engineering",
                "AI Development",
            ],
            top_k=5,
        )

    except Exception as error:
        print(f"\nCapability assessment failed: {error}")
        return

    print_capability_report(assessment)

    # -----------------------------------------------------
    # STAGE 3: EVIDENCE-GROUNDED EXPLANATIONS
    # -----------------------------------------------------

    print(
        "\n[STAGE 3/4] Generating evidence-grounded "
        "explanations..."
    )

    try:
        explanations = generate_explanations(
            assessment
        )

    except Exception as error:
        print(f"\nExplanation generation failed: {error}")
        return

    print_explanation_report(explanations)

    # -----------------------------------------------------
    # STAGE 4: SAVE INTEGRATED REPORT
    # -----------------------------------------------------

    print("\n[STAGE 4/4] Saving integrated assessment report...")

    try:
        output_path = save_report(
            repository=repository,
            collection=collection,
            assessment=assessment,
            explanations=explanations,
        )

    except Exception as error:
        print(f"\nReport saving failed: {error}")
        return

    print("\n" + "=" * 65)
    print("PROOFPATH AI - ASSESSMENT COMPLETED")
    print("=" * 65)

    print("\nRepository:", repository["name"])

    print(
        "Capabilities assessed:",
        len(assessment["assessments"]),
    )

    print(
        "Evidence items analysed:",
        collection["total_evidence_items"],
    )

    print("\nIntegrated JSON report saved at:")
    print(output_path)

    print("\nProofPath AI pipeline completed successfully!")


if __name__ == "__main__":
    main()
