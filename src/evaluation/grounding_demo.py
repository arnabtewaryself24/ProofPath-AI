
import json
from pathlib import Path

from src.evaluation.grounding_validator import validate_grounding


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

ASSESSMENT_FILE = DATA_DIR / "proofpath_assessment_report.json"
AI_FILE = DATA_DIR / "proofpath_ai_intelligence_report.json"

OUTPUT_FILE = DATA_DIR / "proofpath_grounding_report.json"


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    print("=" * 65)
    print("PROOFPATH AI - GROUNDING VALIDATOR V2")
    print("=" * 65)

    assessment = load_json(ASSESSMENT_FILE)
    ai_report = load_json(AI_FILE)

    print("\nRunning concept-based grounding validation...")

    result = validate_grounding(
        assessment,
        ai_report
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("GROUNDING VALIDATION SUMMARY")
    print("=" * 65)

    for key, value in result["summary"].items():
        print(f"{key}: {value}")

    print("\nCLAIM-LEVEL RESULTS")

    for capability in result["capability_results"]:

        print("\nCapability:", capability["capability"])

        for claim in capability.get("claims", []):

            print("\nClaim:", claim["claim"])
            print("Status:", claim["grounding_status"])

            print(
                "Concept coverage:",
                claim.get("concept_coverage")
            )

            print(
                "Concept results:",
                claim.get("concept_results")
            )

            print(
                "Supporting sources:",
                claim.get("supporting_sources")
            )

    print("\n" + "=" * 65)
    print("GROUNDING VALIDATION COMPLETED")
    print("=" * 65)

    print("\nReport saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
