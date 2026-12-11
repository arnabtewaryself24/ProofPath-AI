
import sys
import unittest

from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.scoring.assessment_reliability_engine import (
    generate_report
)


class TestAssessmentReliability(unittest.TestCase):

    def setUp(self):

        self.valid_data = {
            "project": "ProofPath AI",
            "assessment_version": "Day 6",
            "developer": "test_user",
            "repository": "test_user/test_repo",
            "assessment_scope": [
                "Developer-level assessment",
                "Repository-level assessment"
            ],
            "developer_skill_count": 1,
            "repository_skill_count": 1,

            "developer_assessment": [
                {
                    "developer": "test_user",
                    "skill": "Python",
                    "repository_count": 1,
                    "commit_count": 10,
                    "changed_file_count": 20,
                    "total_additions": 100,
                    "total_deletions": 10,
                    "verified_evidence_records": 15,
                    "verified_commits": 8,
                    "evidence_repositories": 1,
                    "evidence_source_count": 2,
                    "activity_score": 75,
                    "classification": "Moderate activity",
                    "limitations": "Authorship requires verification."
                }
            ],

            "repository_assessment": [
                {
                    "repository": "test_user/test_repo",
                    "skill": "Python",
                    "evidence_record_count": 5,
                    "evidence_source_count": 2,
                    "evidence_sources": "GitHub language statistics",
                    "language_bytes": 5000,
                    "evidence_strength": "Repository-level evidence",
                    "repository_language_share_pct": 75,
                    "limitations": "Does not establish individual authorship."
                }
            ],

            "global_limitation": (
                "Activity metrics do not independently "
                "prove professional competence."
            )
        }

    # TEST 1: Valid data should pass

    def test_valid_assessment(self):

        report = generate_report(self.valid_data)

        self.assertEqual(
            report["overall_status"],
            "PASSED"
        )

        self.assertEqual(
            report["summary"]["failed"],
            0
        )

    # TEST 2: Invalid activity score should fail

    def test_invalid_activity_score(self):

        self.valid_data["developer_assessment"][0][
            "activity_score"
        ] = 150

        report = generate_report(self.valid_data)

        failed_checks = [
            check for check in report["checks"]
            if check["check"] == "Activity score range"
            and check["status"] == "FAIL"
        ]

        self.assertGreater(
            len(failed_checks),
            0
        )

        self.assertEqual(
            report["overall_status"],
            "REVIEW_REQUIRED"
        )

    # TEST 3: Missing required field should fail

    def test_missing_required_field(self):

        del self.valid_data["developer_assessment"][0][
            "skill"
        ]

        report = generate_report(self.valid_data)

        failed_checks = [
            check for check in report["checks"]
            if check["check"] == "Required fields"
            and check["status"] == "FAIL"
        ]

        self.assertGreater(
            len(failed_checks),
            0
        )

    # TEST 4: Incorrect record count should fail

    def test_incorrect_record_count(self):

        self.valid_data["developer_skill_count"] = 5

        report = generate_report(self.valid_data)

        failed_checks = [
            check for check in report["checks"]
            if check["check"] == "Record count consistency"
            and check["status"] == "FAIL"
        ]

        self.assertGreater(
            len(failed_checks),
            0
        )

    # TEST 5: Negative repository count should fail

    def test_negative_repository_count(self):

        self.valid_data["developer_assessment"][0][
            "repository_count"
        ] = -5

        report = generate_report(self.valid_data)

        failed_checks = [
            check for check in report["checks"]
            if check["check"] == "Numeric validation: repository_count"
            and check["status"] == "FAIL"
        ]

        self.assertGreater(len(failed_checks), 0)

    # TEST 6: Verified commits cannot exceed total commits

    def test_verified_commits_exceed_total(self):

        self.valid_data["developer_assessment"][0][
            "verified_commits"
        ] = 15

        report = generate_report(self.valid_data)

        failed_checks = [
            check for check in report["checks"]
            if check["check"] == "Verified commits consistency"
            and check["status"] == "FAIL"
        ]

        self.assertGreater(len(failed_checks), 0)

    # TEST 7: Repository language share cannot exceed 100%

    def test_invalid_language_share(self):

        self.valid_data["repository_assessment"][0][
            "repository_language_share_pct"
        ] = 150

        report = generate_report(self.valid_data)

        failed_checks = [
            check for check in report["checks"]
            if check["check"] == "Language share range"
            and check["status"] == "FAIL"
        ]

        self.assertGreater(len(failed_checks), 0)

if __name__ == "__main__":

    unittest.main(verbosity=2)

