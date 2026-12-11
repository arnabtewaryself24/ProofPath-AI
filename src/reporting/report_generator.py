
import json
from pathlib import Path
from datetime import datetime, timezone
from xml.sax.saxutils import escape

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def safe_value(value, default="Not available"):
    if value is None or value == "":
        return default
    return str(value)


def safe_filename(value):
    import re
    return re.sub(r"[^a-zA-Z0-9_-]", "_", str(value))


def paragraph_text(value):
    """Escape dynamic text before adding it to a ReportLab Paragraph."""
    return escape(safe_value(value))


def load_combined_report(report_path):
    report_path = Path(report_path)

    if not report_path.exists():
        raise FileNotFoundError(
            f"Combined assessment not found: {report_path}"
        )

    with open(report_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_reliability_report():
    path = PROCESSED_DIR / "assessment_reliability_report.json"

    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_attribution_summary(username):
    path = (
        PROCESSED_DIR /
        f"developer_attribution_summary_{username}.json"
    )

    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data if isinstance(data, list) else []


# ============================================================
# 3. PDF TABLE GENERATOR
# ============================================================

def make_table(data, widths=None):

    table = Table(
        data,
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT"
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#172554")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("LEADING", (0, 0), (-1, -1), 11),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))

    return table


# ============================================================
# 4. PDF STYLES
# ============================================================

def build_styles():

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="CoverTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=25,
        leading=31,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#172554"),
        spaceAfter=12
    ))

    styles.add(ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=12,
        spaceAfter=8
    ))

    styles.add(ParagraphStyle(
        name="BodyCustom",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        textColor=colors.HexColor("#334155"),
        spaceAfter=7
    ))

    styles.add(ParagraphStyle(
        name="SmallCustom",
        parent=styles["BodyText"],
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#475569")
    ))

    return styles


# ============================================================
# 5. PDF PAGE FOOTER
# ============================================================

def add_page_number(canvas, document):

    canvas.saveState()

    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))

    canvas.line(
        18 * mm,
        15 * mm,
        192 * mm,
        15 * mm
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))

    canvas.drawString(
        18 * mm,
        10 * mm,
        "ProofPath AI | Evidence-Based Developer Assessment"
    )

    canvas.drawRightString(
        192 * mm,
        10 * mm,
        f"Page {document.page}"
    )

    canvas.restoreState()


# ============================================================
# 6. PDF REPORT GENERATOR
# ============================================================

def generate_pdf_report(report_path, output_path=None):

    report = load_combined_report(report_path)

    reliability = load_reliability_report()

    username = safe_filename(
        report.get("developer", "unknown")
    )

    repository = safe_value(report.get("repository"))

    if output_path is None:
        output_path = (
            REPORT_DIR /
            f"proofpath_assessment_{username}.pdf"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = build_styles()
    story = []

    developer_records = report.get(
        "developer_assessment", []
    )

    repository_records = report.get(
        "repository_assessment", []
    )

    # --------------------------------------------------------
    # COVER PAGE
    # --------------------------------------------------------

    story.append(Spacer(1, 35 * mm))

    story.append(Paragraph(
        "PROOFPATH AI",
        styles["CoverTitle"]
    ))

    story.append(Paragraph(
        "Developer Skill & Repository Assessment",
        styles["Heading2"]
    ))

    story.append(Spacer(1, 15 * mm))

    cover_data = [
        ["Assessment Detail", "Value"],
        ["Developer", paragraph_text(username)],
        ["Repository", paragraph_text(repository)],
        [
            "Assessment Version",
            paragraph_text(report.get("assessment_version"))
        ],
        [
            "Generated On",
            datetime.now(timezone.utc).strftime(
                "%d %B %Y, %H:%M UTC"
            )
        ],
    ]

    story.append(make_table(
        cover_data,
        widths=[55 * mm, 115 * mm]
    ))

    story.append(Spacer(1, 20 * mm))

    story.append(Paragraph(
        "This report evaluates available public GitHub evidence "
        "to produce transparent developer activity observations "
        "and repository-level technology insights.",
        styles["BodyCustom"]
    ))

    story.append(PageBreak())

    # --------------------------------------------------------
    # 1. EXECUTIVE SUMMARY
    # --------------------------------------------------------

    story.append(Paragraph(
        "1. Executive Summary",
        styles["SectionHeading"]
    ))

    developer_evidence_count = sum(
        int(row.get("verified_evidence_records", 0) or 0)
        for row in developer_records
    )

    repository_evidence_count = sum(
        int(row.get("evidence_record_count", 0) or 0)
        for row in repository_records
    )

    summary_data = [
        ["Metric", "Result"],
        [
            "Developer skill categories",
            str(report.get(
                "developer_skill_count",
                len(developer_records)
            ))
        ],
        [
            "Repository skill categories",
            str(report.get(
                "repository_skill_count",
                len(repository_records)
            ))
        ],
        [
            "Developer evidence records",
            str(developer_evidence_count)
        ],
        [
            "Repository evidence records",
            str(repository_evidence_count)
        ],
    ]

    story.append(make_table(
        summary_data,
        widths=[90 * mm, 80 * mm]
    ))

    # --------------------------------------------------------
    # 2. DEVELOPER-LEVEL ASSESSMENT
    # --------------------------------------------------------

    story.append(Paragraph(
        "2. Developer-Level Assessment",
        styles["SectionHeading"]
    ))

    if developer_records:

        developer_table = [[
            "Skill",
            "Commits",
            "Files",
            "Activity Score",
            "Classification"
        ]]

        for row in developer_records:

            developer_table.append([
                paragraph_text(row.get("skill")),
                safe_value(row.get("commit_count"), "0"),
                safe_value(row.get("changed_file_count"), "0"),
                safe_value(row.get("activity_score"), "0"),
                paragraph_text(row.get("classification"))
            ])

        story.append(make_table(
            developer_table,
            widths=[
                39 * mm,
                23 * mm,
                23 * mm,
                28 * mm,
                57 * mm
            ]
        ))

        for row in developer_records:

            interpretation = row.get("interpretation")
            limitations = row.get("limitations")

            if interpretation:

                story.append(Spacer(1, 6))

                story.append(Paragraph(
                    f"<b>Interpretation:</b> "
                    f"{paragraph_text(interpretation)}",
                    styles["BodyCustom"]
                ))

            if limitations:

                story.append(Paragraph(
                    f"<b>Limitations:</b> "
                    f"{paragraph_text(limitations)}",
                    styles["SmallCustom"]
                ))

    else:

        story.append(Paragraph(
            "No developer-level evidence records were available.",
            styles["BodyCustom"]
        ))

    # --------------------------------------------------------
    # 3. REPOSITORY-LEVEL ASSESSMENT
    # --------------------------------------------------------

    story.append(Paragraph(
        "3. Repository-Level Assessment",
        styles["SectionHeading"]
    ))

    if repository_records:

        repository_table = [[
            "Skill Category",
            "Evidence Records",
            "Assessment Type"
        ]]

        for row in repository_records:

            # Correct field: evidence_record_count
            evidence_count = row.get(
                "evidence_record_count",
                row.get(
                    "evidence_records",
                    row.get("record_count")
                )
            )

            repository_table.append([
                paragraph_text(row.get("skill")),
                safe_value(evidence_count, "Not specified"),
                paragraph_text(row.get("assessment_type"))
            ])

        story.append(make_table(
            repository_table,
            widths=[65 * mm, 45 * mm, 60 * mm]
        ))

    else:

        story.append(Paragraph(
            "No repository-level evidence records were available.",
            styles["BodyCustom"]
        ))

    story.append(Paragraph(
        "Repository-level findings describe technologies and "
        "structural evidence observed in the repository. They do "
        "not establish that the assessed developer personally "
        "possesses every listed skill.",
        styles["SmallCustom"]
    ))

    # --------------------------------------------------------
    # 4. EVIDENCE ATTRIBUTION AND REVIEW
    # --------------------------------------------------------

    story.append(Paragraph(
        "4. Evidence Attribution and Review",
        styles["SectionHeading"]
    ))

    attribution_records = load_attribution_summary(username)

    attribution_counts = {}

    for record in attribution_records:

        if not isinstance(record, dict):
            continue

        status = record.get(
            "attribution_status",
            "UNKNOWN"
        )

        count = record.get("record_count", 0)

        try:
            count = int(count or 0)
        except (ValueError, TypeError):
            count = 0

        attribution_counts[status] = (
            attribution_counts.get(status, 0) + count
        )

    direct_commits = sum(
        int(row.get("verified_commits", 0) or 0)
        for row in developer_records
    )

    merge_review_records = attribution_counts.get(
        "MERGE_REQUIRES_REVIEW",
        0
    )

    attribution_table = [
        ["Attribution Metric", "Observed Records"],
        [
            "Direct author-associated commits",
            str(direct_commits)
        ],
        [
            "Merge records requiring review",
            str(merge_review_records)
        ]
    ]

    for status, count in attribution_counts.items():

        if status != "MERGE_REQUIRES_REVIEW":

            attribution_table.append([
                status.replace("_", " ").title(),
                str(count)
            ])

    story.append(make_table(
        attribution_table,
        widths=[105 * mm, 65 * mm]
    ))

    story.append(Spacer(1, 8))

    story.append(Paragraph(
        "Direct author association indicates that GitHub metadata "
        "associates a commit with the developer. It does not prove "
        "line-level authorship. Merge-related records are kept "
        "separate for further review and are not counted as "
        "verified direct evidence.",
        styles["BodyCustom"]
    ))

    # --------------------------------------------------------
    # 5. ASSESSMENT RELIABILITY AUDIT
    # --------------------------------------------------------

    story.append(Paragraph(
        "5. Assessment Reliability Audit",
        styles["SectionHeading"]
    ))

    if reliability:

        audit_summary = reliability.get("summary", {})

        audit_data = [
            ["Audit Metric", "Result"],
            [
                "Overall Status",
                safe_value(reliability.get("overall_status"))
            ],
            [
                "Total Checks",
                str(audit_summary.get("total_checks", 0))
            ],
            [
                "Passed",
                str(audit_summary.get("passed", 0))
            ],
            [
                "Warnings",
                str(audit_summary.get("warnings", 0))
            ],
            [
                "Failed",
                str(audit_summary.get("failed", 0))
            ],
        ]

        story.append(make_table(
            audit_data,
            widths=[85 * mm, 85 * mm]
        ))

        story.append(Spacer(1, 6))

        story.append(Paragraph(
            "The reliability engine checks data structure and "
            "internal consistency. It does not independently "
            "verify GitHub identity, authorship, coding proficiency "
            "or professional competence.",
            styles["SmallCustom"]
        ))

    else:

        story.append(Paragraph(
            "No reliability audit report was available when this "
            "PDF was generated.",
            styles["BodyCustom"]
        ))

    # --------------------------------------------------------
    # 6. METHODOLOGY AND LIMITATIONS
    # --------------------------------------------------------

    story.append(Paragraph(
        "6. Methodology and Limitations",
        styles["SectionHeading"]
    ))

    limitations = report.get("global_limitation")

    if limitations:

        story.append(Paragraph(
            paragraph_text(limitations),
            styles["BodyCustom"]
        ))

    scope_limitation = report.get("scope_limitation")

    if scope_limitation:

        story.append(Paragraph(
            paragraph_text(scope_limitation),
            styles["BodyCustom"]
        ))

    story.append(Paragraph(
        "Developer activity metrics are observations of available "
        "GitHub evidence, not direct measurements of programming "
        "ability. Commit attribution may be incomplete or ambiguous. "
        "Merge commits requiring review are not treated as verified "
        "direct author evidence.",
        styles["BodyCustom"]
    ))

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "End of Report",
        ParagraphStyle(
            "EndReport",
            parent=styles["BodyCustom"],
            alignment=TA_CENTER,
            fontName="Helvetica-Bold"
        )
    ))

    # --------------------------------------------------------
    # BUILD PDF
    # --------------------------------------------------------

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=22 * mm,
        title=f"ProofPath AI Assessment - {username}",
        author="ProofPath AI"
    )

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number
    )

    return output_path


# ============================================================
# 7. CSV EXPORT
# ============================================================

def export_assessment_csv(report_path, output_path=None):

    report = load_combined_report(report_path)

    username = safe_filename(
        report.get("developer", "unknown")
    )

    if output_path is None:
        output_path = (
            REPORT_DIR /
            f"proofpath_assessment_{username}.csv"
        )

    rows = []

    for record in report.get("developer_assessment", []):

        rows.append({
            "assessment_scope": "Developer",
            **record
        })

    for record in report.get("repository_assessment", []):

        rows.append({
            "assessment_scope": "Repository",
            **record
        })

    if not rows:
        raise ValueError(
            "No assessment records available for CSV export."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(
        output_path,
        index=False
    )

    return output_path


# ============================================================
# 8. JSON EXPORT
# ============================================================

def export_assessment_json(report_path, output_path=None):

    report = load_combined_report(report_path)

    username = safe_filename(
        report.get("developer", "unknown")
    )

    if output_path is None:
        output_path = (
            REPORT_DIR /
            f"proofpath_assessment_{username}.json"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    return output_path


# ============================================================
# 9. STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    username = input(
        "Enter the assessed GitHub username: "
    ).strip()

    if not username:
        raise ValueError(
            "GitHub username cannot be empty."
        )

    username = safe_filename(username)

    combined_path = (
        PROCESSED_DIR /
        f"combined_assessment_{username}.json"
    )

    pdf_path = generate_pdf_report(combined_path)

    csv_path = export_assessment_csv(combined_path)

    json_path = export_assessment_json(combined_path)

    print("\nPROOFPATH AI REPORTS GENERATED")
    print("--------------------------------")

    print(f"PDF:  {pdf_path}")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
