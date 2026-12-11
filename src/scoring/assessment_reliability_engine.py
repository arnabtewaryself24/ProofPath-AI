
import json
import csv

from pathlib import Path
from datetime import datetime, timezone

# PROOFPATH AI - ASSESSMENT RELIABILITY ENGINE

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "combined_assessment_torvalds.json"
)

OUTPUT_JSON = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "assessment_reliability_report.json"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "assessment_reliability_checks.csv"
)


DEVELOPER_REQUIRED_FIELDS = [
    "developer",
    "skill",
    "repository_count",
    "commit_count",
    "changed_file_count",
    "verified_evidence_records",
    "verified_commits",
    "evidence_repositories",
    "evidence_source_count",
    "activity_score",
    "classification",
    "limitations"
]

REPOSITORY_REQUIRED_FIELDS = [
    "repository",
    "skill",
    "evidence_record_count",
    "evidence_source_count",
    "evidence_sources",
    "language_bytes",
    "evidence_strength",
    "repository_language_share_pct",
    "limitations"
]


checks = []


def add_check(scope, item, check_name, status, details):

    checks.append({
        "scope": scope,
        "item": item,
        "check": check_name,
        "status": status,
        "details": details
    })


def is_valid_number(value):

    if isinstance(value, bool):
        return False

    try:
        number = float(value)

        return number >= 0 and number < float("inf")

    except (TypeError, ValueError, OverflowError):
        return False


def check_required_fields(record, required_fields, scope, item):

    missing = [
        field
        for field in required_fields
        if field not in record or record[field] is None
    ]

    if missing:

        add_check(
            scope,
            item,
            "Required fields",
            "FAIL",
            f"Missing or null fields: {missing}"
        )

    else:

        add_check(
            scope,
            item,
            "Required fields",
            "PASS",
            "All required fields are present."
        )


def check_numeric_fields(record, fields, scope, item):

    for field in fields:

        value = record.get(field)

        status = (
            "PASS"
            if is_valid_number(value)
            else "FAIL"
        )

        add_check(
            scope,
            item,
            f"Numeric validation: {field}",
            status,
            f"Observed value: {value}"
        )


def check_developer_assessment(records):

    for record in records:

        skill = str(record.get("skill", "Unknown"))

        check_required_fields(
            record,
            DEVELOPER_REQUIRED_FIELDS,
            "Developer",
            skill
        )

        numeric_fields = [
            "repository_count",
            "commit_count",
            "changed_file_count",
            "verified_evidence_records",
            "verified_commits",
            "evidence_repositories",
            "evidence_source_count",
            "activity_score"
        ]

        check_numeric_fields(
            record,
            numeric_fields,
            "Developer",
            skill
        )

        # Validate relationships between metrics.

        if all(
            is_valid_number(record.get(field))
            for field in [
                "commit_count",
                "verified_commits"
            ]
        ):

            valid = (
                record["verified_commits"]
                <= record["commit_count"]
            )

            add_check(
                "Developer",
                skill,
                "Verified commits consistency",
                "PASS" if valid else "FAIL",
                "Verified commits must not exceed total commits."
            )

        if all(
            is_valid_number(record.get(field))
            for field in [
                "repository_count",
                "evidence_repositories"
            ]
        ):

            valid = (
                record["evidence_repositories"]
                <= record["repository_count"]
            )

            add_check(
                "Developer",
                skill,
                "Repository count consistency",
                "PASS" if valid else "FAIL",
                "Evidence repositories must not exceed associated repositories."
            )

        if all(
            is_valid_number(record.get(field))
            for field in [
                "changed_file_count",
                "verified_evidence_records"
            ]
        ):

            valid = (
                record["verified_evidence_records"]
                <= record["changed_file_count"]
            )

            add_check(
                "Developer",
                skill,
                "Evidence record consistency",
                "PASS" if valid else "FAIL",
                "Verified evidence records must not exceed changed files."
            )

        score = record.get("activity_score")

        if is_valid_number(score):

            valid = 0 <= float(score) <= 100

            add_check(
                "Developer",
                skill,
                "Activity score range",
                "PASS" if valid else "FAIL",
                f"Activity score: {score}"
            )

        if not record.get("limitations"):

            add_check(
                "Developer",
                skill,
                "Assessment limitations",
                "WARNING",
                "No limitations were documented."
            )

        else:

            add_check(
                "Developer",
                skill,
                "Assessment limitations",
                "PASS",
                "Limitations are documented."
            )


def check_repository_assessment(records):

    for record in records:

        skill = str(record.get("skill", "Unknown"))

        check_required_fields(
            record,
            REPOSITORY_REQUIRED_FIELDS,
            "Repository",
            skill
        )

        numeric_fields = [
            "evidence_record_count",
            "evidence_source_count",
            "language_bytes",
            "repository_language_share_pct"
        ]

        check_numeric_fields(
            record,
            numeric_fields,
            "Repository",
            skill
        )

        share = record.get("repository_language_share_pct")

        if is_valid_number(share):

            valid = 0 <= float(share) <= 100

            add_check(
                "Repository",
                skill,
                "Language share range",
                "PASS" if valid else "FAIL",
                f"Language share: {share}%"
            )

        evidence_count = record.get("evidence_record_count")
        source_count = record.get("evidence_source_count")

        if (
            is_valid_number(evidence_count)
            and is_valid_number(source_count)
        ):

            valid = (
                evidence_count > 0
                and source_count > 0
            )

            add_check(
                "Repository",
                skill,
                "Evidence availability",
                "PASS" if valid else "WARNING",
                f"Evidence records: {evidence_count}; sources: {source_count}"
            )

        if not record.get("limitations"):

            add_check(
                "Repository",
                skill,
                "Assessment limitations",
                "WARNING",
                "No limitations were documented."
            )

        else:

            add_check(
                "Repository",
                skill,
                "Assessment limitations",
                "PASS",
                "Limitations are documented."
            )


def check_report_structure(data):

    required_sections = [
        "project",
        "assessment_version",
        "developer",
        "repository",
        "assessment_scope",
        "developer_skill_count",
        "repository_skill_count",
        "developer_assessment",
        "repository_assessment",
        "global_limitation"
    ]

    missing = [
        key for key in required_sections
        if key not in data
    ]

    add_check(
        "Report",
        "Combined assessment",
        "Top-level structure",
        "FAIL" if missing else "PASS",
        f"Missing sections: {missing}" if missing
        else "All expected sections are present."
    )

    for key in [
        "developer_assessment",
        "repository_assessment"
    ]:

        if not isinstance(data.get(key), list):

            add_check(
                "Report",
                key,
                "Section data type",
                "FAIL",
                "Expected a list of assessment records."
            )

    if isinstance(data.get("developer_assessment"), list):

        expected = data.get("developer_skill_count")

        if isinstance(expected, int):

            actual = len(data["developer_assessment"])

            add_check(
                "Report",
                "Developer assessment",
                "Record count consistency",
                "PASS" if expected == actual else "FAIL",
                f"Expected: {expected}; actual: {actual}"
            )

    if isinstance(data.get("repository_assessment"), list):

        expected = data.get("repository_skill_count")

        if isinstance(expected, int):

            actual = len(data["repository_assessment"])

            add_check(
                "Report",
                "Repository assessment",
                "Record count consistency",
                "PASS" if expected == actual else "FAIL",
                f"Expected: {expected}; actual: {actual}"
            )

    if not data.get("global_limitation"):

        add_check(
            "Report",
            "Combined assessment",
            "Global limitation",
            "WARNING",
            "No global limitation was documented."
        )

    else:

        add_check(
            "Report",
            "Combined assessment",
            "Global limitation",
            "PASS",
            "Global limitation is documented."
        )


def check_duplicate_records(records, scope):

    seen = set()

    for record in records:

        identity = (
            record.get("skill"),
            record.get("repository")
            if scope == "Repository"
            else record.get("developer")
        )

        if identity in seen:

            add_check(
                scope,
                str(identity),
                "Duplicate record detection",
                "WARNING",
                "Duplicate assessment identity detected."
            )

        else:

            seen.add(identity)


def generate_report(data):

    global checks

    checks = []

    check_report_structure(data)

    developer_records = data.get(
        "developer_assessment", []
    )

    repository_records = data.get(
        "repository_assessment", []
    )

    if isinstance(developer_records, list):

        check_developer_assessment(developer_records)

        check_duplicate_records(
            developer_records,
            "Developer"
        )

    if isinstance(repository_records, list):

        check_repository_assessment(repository_records)

        check_duplicate_records(
            repository_records,
            "Repository"
        )

    summary = {
        "total_checks": len(checks),
        "passed": sum(
            c["status"] == "PASS" for c in checks
        ),
        "warnings": sum(
            c["status"] == "WARNING" for c in checks
        ),
        "failed": sum(
            c["status"] == "FAIL" for c in checks
        )
    }

    if summary["failed"] > 0:
        overall_status = "REVIEW_REQUIRED"

    elif summary["warnings"] > 0:
        overall_status = "PASSED_WITH_WARNINGS"

    else:
        overall_status = "PASSED"

    return {
        "project": data.get("project"),
        "developer": data.get("developer"),
        "repository": data.get("repository"),
        "assessment_version": data.get("assessment_version"),
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "overall_status": overall_status,
        "summary": summary,
        "checks": checks,
        "scope_limitation": (
            "This engine validates data structure and "
            "internal consistency. It does not independently "
            "verify GitHub identity, authorship, coding "
            "proficiency, or professional competence."
        )
    }


def save_report(report):

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "scope",
                "item",
                "check",
                "status",
                "details"
            ]
        )

        writer.writeheader()
        writer.writerows(report["checks"])

    print("\nRELIABILITY REPORT SAVED")
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)


def main():

    print("=" * 55)
    print("       PROOFPATH AI")
    print("  ASSESSMENT RELIABILITY ENGINE")
    print("=" * 55)

    if not INPUT_FILE.exists():

        print("\nERROR: Combined assessment file not found.")
        return

    try:

        with open(
            INPUT_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if not isinstance(data, dict):

            raise ValueError(
                "Expected a JSON object at the top level."
            )

        report = generate_report(data)

        print("\nRELIABILITY SUMMARY")

        print(
            json.dumps(
                report["summary"],
                indent=4
            )
        )

        print(
            "\nOVERALL STATUS:",
            report["overall_status"]
        )

        print("\nFAILED CHECKS:")

        failed_checks = [
            check for check in report["checks"]
            if check["status"] == "FAIL"
        ]

        if failed_checks:

            for check in failed_checks:

                print(
                    f"- [{check['scope']}] "
                    f"{check['item']}: "
                    f"{check['check']} - "
                    f"{check['details']}"
                )

        else:

            print("No failed checks.")

        save_report(report)

        print("\nPROOFPATH AI RELIABILITY AUDIT COMPLETED!")

    except Exception as error:

        print("\nERROR:", error)


if __name__ == "__main__":

    main()
