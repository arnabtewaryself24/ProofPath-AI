
import json
from pathlib import Path

from src.evaluation.evidence_validator import validate_evidence


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

ASSESSMENT_FILE = DATA_DIR / "proofpath_assessment_report.json"

AI_FILE = DATA_DIR / "proofpath_ai_intelligence_report.json"

OUTPUT_FILE = DATA_DIR / "proofpath_evaluation_report.json"


def load_json(path: Path) -> dict:
    """Load a JSON report."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    print("=" * 65)
    print("PROOFPATH AI - EVALUATION ENGINE")
    print("=" * 65)

    print("\nLoading deterministic assessment...")
    assessment_report = load_json(ASSESSMENT_FILE)

    print("Loading Gemini intelligence report...")
    ai_report = load_json(AI_FILE)

    print("\nRunning evidence validation...")

    evaluation = validate_evidence(
        assessment_report,
        ai_report
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            evaluation,
            file,
            indent=4,
            ensure_ascii=False
        )

    summary = evaluation["summary"]

    print("\n" + "=" * 65)
    print("EVIDENCE VALIDATION SUMMARY")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nCAPABILITY VALIDATION RESULTS")

    for item in evaluation["capability_results"]:
        print("\nCapability:", item["capability"])
        print("Validation:", item["validation_status"])
        print("Signals:", item["detected_signal_count"])
        print("Evidence items:", item["evidence_item_count"])
        print("Traceable items:", item["traceable_evidence_count"])
        print("AI claims:", item["ai_claim_count"])
        print("Message:", item["message"])

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)

    print("\nReport saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
