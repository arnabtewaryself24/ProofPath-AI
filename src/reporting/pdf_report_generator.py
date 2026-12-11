
from pathlib import Path
import json
import argparse
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle,
)
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether,
    HRFlowable,
)


# ============================================================
# 1. PROJECT PATHS AND DESIGN SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_JSON = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "proofpath_ai_intelligence_report.json"
)

OUTPUT_DIR = PROJECT_ROOT / "reports"

OUTPUT_PDF = (
    OUTPUT_DIR
    / "ProofPath_AI_Assessment_Report.pdf"
)

NAVY = colors.HexColor("#0B1120")
BLUE = colors.HexColor("#2563EB")
LIGHT_BLUE = colors.HexColor("#DBEAFE")
GREEN = colors.HexColor("#DCFCE7")
AMBER = colors.HexColor("#FEF3C7")
RED = colors.HexColor("#FEE2E2")
LIGHT_GREY = colors.HexColor("#F1F5F9")
DARK_GREY = colors.HexColor("#334155")
MID_GREY = colors.HexColor("#64748B")
WHITE = colors.white


# ============================================================
# 2. TEXT AND DATA HELPERS
# ============================================================

def safe_text(value):
    """Convert values into PDF-safe text."""
    if value is None:
        return "Not available"

    return escape(str(value))


def get_list(data, key):
    """Return a list safely from a dictionary."""
    value = data.get(key, [])

    if isinstance(value, list):
        return value

    return []


def make_bullet(text, style):
    return Paragraph(
        f"&bull; {safe_text(text)}",
        style
    )


def get_assessment_data(report):
    """
    Support the current ProofPath AI JSON structure.
    """

    intelligence = report.get("intelligence", {})

    if not isinstance(intelligence, dict):
        intelligence = {}

    repository = report.get("repository", {})

    if not isinstance(repository, dict):
        repository = {}

    return repository, intelligence


# ============================================================
# 3. PDF STYLES
# ============================================================

def create_styles():
    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=28,
            leading=34,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=12,
        )
    )

    styles.add(
        ParagraphStyle(
            name="CoverSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=18,
            textColor=MID_GREY,
            spaceAfter=12,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=22,
            textColor=BLUE,
            spaceBefore=12,
            spaceAfter=10,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SubHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=NAVY,
            spaceBefore=9,
            spaceAfter=6,
        )
    )

    styles.add(
        ParagraphStyle(
            name="BodyCustom",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=14,
            textColor=DARK_GREY,
            spaceAfter=7,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SmallCustom",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            textColor=MID_GREY,
        )
    )

    styles.add(
        ParagraphStyle(
            name="BulletCustom",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            leftIndent=12,
            firstLineIndent=-8,
            textColor=DARK_GREY,
            spaceAfter=5,
        )
    )

    styles.add(
        ParagraphStyle(
            name="CardTitle",
            parent=styles["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=NAVY,
        )
    )

    styles.add(
        ParagraphStyle(
            name="CardBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=DARK_GREY,
        )
    )

    return styles


# ============================================================
# 4. HEADER AND FOOTER
# ============================================================

def draw_page(canvas, document):
    canvas.saveState()

    page_width, page_height = A4

    if document.page > 1:
        canvas.setFillColor(NAVY)
        canvas.rect(
            0,
            page_height - 13 * mm,
            page_width,
            13 * mm,
            fill=1,
            stroke=0,
        )

        canvas.setFillColor(WHITE)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(
            18 * mm,
            page_height - 8.5 * mm,
            "PROOFPATH AI | DEVELOPER INTELLIGENCE"
        )

    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.line(
        18 * mm,
        15 * mm,
        page_width - 18 * mm,
        15 * mm,
    )

    canvas.setFillColor(MID_GREY)
    canvas.setFont("Helvetica", 8)

    canvas.drawString(
        18 * mm,
        9 * mm,
        "ProofPath AI | Evidence-Based Developer Assessment"
    )

    canvas.drawRightString(
        page_width - 18 * mm,
        9 * mm,
        f"Page {document.page}"
    )

    canvas.restoreState()


# ============================================================
# 5. REUSABLE PDF COMPONENTS
# ============================================================

def add_section(story, title, styles):
    story.append(
        Paragraph(title, styles["SectionHeading"])
    )

    story.append(
        HRFlowable(
            width="100%",
            thickness=0.8,
            color=LIGHT_BLUE,
            spaceAfter=10,
        )
    )


def add_bullet_list(story, items, styles):
    if not items:
        story.append(
            Paragraph(
                "No information available.",
                styles["SmallCustom"]
            )
        )
        return

    for item in items:
        story.append(
            make_bullet(item, styles["BulletCustom"])
        )


def add_info_table(rows, widths=None):
    table = Table(
        rows,
        colWidths=widths,
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("LEADING", (0, 0), (-1, -1), 11),
            ("BACKGROUND", (0, 1), (-1, -1), LIGHT_GREY),
            ("TEXTCOLOR", (0, 1), (-1, -1), DARK_GREY),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.white),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ])
    )

    return table


def add_callout(text, background, styles):
    table = Table(
        [[Paragraph(
            safe_text(text),
            styles["BodyCustom"]
        )]],
        colWidths=[174 * mm],
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), background),
            ("BOX", (0, 0), (-1, -1), 0.5, background),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )

    return table


# ============================================================
# 6. COVER PAGE
# ============================================================

def build_cover(story, repository, intelligence, styles):
    story.append(Spacer(1, 35 * mm))

    story.append(
        Paragraph(
            "PROOFPATH AI",
            styles["CoverTitle"]
        )
    )

    story.append(
        Paragraph(
            "Developer Intelligence &amp; Evidence Assessment",
            styles["CoverSubtitle"]
        )
    )

    story.append(
        HRFlowable(
            width="100%",
            thickness=3,
            color=BLUE,
            spaceBefore=8,
            spaceAfter=22,
        )
    )

    story.append(
        Paragraph(
            "GITHUB REPOSITORY ASSESSMENT",
            styles["SubHeading"]
        )
    )

    repository_name = repository.get(
        "name",
        "Unknown repository"
    )

    repository_url = repository.get(
        "url",
        "Not available"
    )

    cover_rows = [
        [
            Paragraph("<b>Repository</b>", styles["CardBody"]),
            Paragraph(safe_text(repository_name), styles["CardBody"]),
        ],
        [
            Paragraph("<b>Primary Language</b>", styles["CardBody"]),
            Paragraph(
                safe_text(repository.get("primary_language")),
                styles["CardBody"]
            ),
        ],
        [
            Paragraph("<b>AI Provider</b>", styles["CardBody"]),
            Paragraph(
                safe_text(intelligence.get("provider")),
                styles["CardBody"]
            ),
        ],
        [
            Paragraph("<b>Model</b>", styles["CardBody"]),
            Paragraph(
                safe_text(intelligence.get("model")),
                styles["CardBody"]
            ),
        ],
        [
            Paragraph("<b>Generation Status</b>", styles["CardBody"]),
            Paragraph(
                safe_text(intelligence.get("status")),
                styles["CardBody"]
            ),
        ],
        [
            Paragraph("<b>Report Date</b>", styles["CardBody"]),
            Paragraph(
                datetime.now().strftime("%d %B %Y"),
                styles["CardBody"]
            ),
        ],
    ]

    table = Table(
        cover_rows,
        colWidths=[48 * mm, 126 * mm],
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GREY),
            ("GRID", (0, 0), (-1, -1), 0.5, WHITE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ])
    )

    story.append(table)
    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            f"<b>Repository URL:</b> {safe_text(repository_url)}",
            styles["SmallCustom"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        add_callout(
            "Purpose: This report evaluates observable evidence "
            "in a public GitHub repository. It identifies "
            "demonstrated implementation patterns, evidence gaps, "
            "and opportunities for further development.",
            LIGHT_BLUE,
            styles,
        )
    )

    story.append(Spacer(1, 25))

    story.append(
        Paragraph(
            "CONFIDENTIALITY NOTE",
            styles["SubHeading"]
        )
    )

    story.append(
        Paragraph(
            "This report is an automated repository-level analysis. "
            "It is not a formal certification, employment decision, "
            "or independently verified measure of professional skill.",
            styles["SmallCustom"]
        )
    )

    story.append(PageBreak())


# ============================================================
# 7. EXECUTIVE SUMMARY
# ============================================================

def build_executive_summary(story, intelligence, styles):
    add_section(
        story,
        "1. Executive Summary",
        styles
    )

    summary = intelligence.get(
        "overall_summary",
        "No overall summary was provided."
    )

    story.append(
        Paragraph(
            safe_text(summary),
            styles["BodyCustom"]
        )
    )

    strengths = get_list(
        intelligence,
        "demonstrated_strengths"
    )

    gaps = get_list(
        intelligence,
        "important_gaps"
    )

    story.append(
        Paragraph(
            "Demonstrated Strengths",
            styles["SubHeading"]
        )
    )

    add_bullet_list(story, strengths, styles)

    story.append(
        Paragraph(
            "Important Gaps",
            styles["SubHeading"]
        )
    )

    add_bullet_list(story, gaps, styles)

    story.append(Spacer(1, 8))


# ============================================================
# 8. CAPABILITY INSIGHTS
# ============================================================

def build_capability_insights(story, intelligence, styles):
    add_section(
        story,
        "2. Detailed Capability Assessment",
        styles
    )

    capabilities = get_list(
        intelligence,
        "capability_insights"
    )

    if not capabilities:
        story.append(
            Paragraph(
                "No capability-level assessment was found.",
                styles["BodyCustom"]
            )
        )
        return

    for capability in capabilities:
        name = capability.get(
            "capability",
            "Unnamed capability"
        )

        assessment = capability.get(
            "assessment",
            "No assessment available."
        )

        story.append(
            Paragraph(
                safe_text(name),
                styles["SubHeading"]
            )
        )

        story.append(
            Paragraph(
                safe_text(assessment),
                styles["BodyCustom"]
            )
        )

        evidence = get_list(
            capability,
            "what_the_evidence_shows"
        )

        limitations = get_list(
            capability,
            "what_cannot_be_concluded"
        )

        recommendations = get_list(
            capability,
            "next_steps"
        )

        story.append(
            Paragraph(
                "<b>What the evidence shows</b>",
                styles["BodyCustom"]
            )
        )

        add_bullet_list(story, evidence, styles)

        story.append(
            Paragraph(
                "<b>What cannot be concluded</b>",
                styles["BodyCustom"]
            )
        )

        add_bullet_list(story, limitations, styles)

        story.append(
            Paragraph(
                "<b>Recommended next steps</b>",
                styles["BodyCustom"]
            )
        )

        add_bullet_list(story, recommendations, styles)

        suggested_project = capability.get(
            "suggested_project"
        )

        if suggested_project:
            story.append(
                add_callout(
                    f"Suggested project: {suggested_project}",
                    LIGHT_BLUE,
                    styles,
                )
            )

        story.append(Spacer(1, 10))


# ============================================================
# 9. TECHNICAL CODE REVIEW
# ============================================================

def build_technical_review(story, intelligence, styles):
    add_section(
        story,
        "3. Technical Code Review",
        styles
    )

    observations = get_list(
        intelligence,
        "technical_review"
    )

    if not observations:
        story.append(
            Paragraph(
                "No specific technical observations were reported.",
                styles["BodyCustom"]
            )
        )
        return

    for index, item in enumerate(observations, start=1):
        observation = item.get(
            "observation",
            "No observation provided."
        )

        reason = item.get(
            "reason",
            "No explanation provided."
        )

        recommendation = item.get(
            "recommendation",
            "No recommendation provided."
        )

        source_file = item.get(
            "source_file",
            "Not specified"
        )

        story.append(
            Paragraph(
                f"Technical Finding {index}",
                styles["SubHeading"]
            )
        )

        story.append(
            Paragraph(
                f"<b>Observation:</b> {safe_text(observation)}",
                styles["BodyCustom"]
            )
        )

        story.append(
            Paragraph(
                f"<b>Why it matters:</b> {safe_text(reason)}",
                styles["BodyCustom"]
            )
        )

        story.append(
            add_callout(
                f"Recommendation: {recommendation}",
                AMBER,
                styles,
            )
        )

        story.append(Spacer(1, 5))

        story.append(
            Paragraph(
                f"Source file: {safe_text(source_file)}",
                styles["SmallCustom"]
            )
        )

        story.append(Spacer(1, 10))


# ============================================================
# 10. FINAL ASSESSMENT AND METHODOLOGY
# ============================================================

def build_final_assessment(story, intelligence, styles):
    add_section(
        story,
        "4. Final Assessment",
        styles
    )

    final_assessment = intelligence.get(
        "final_assessment",
        "No final assessment was provided."
    )

    story.append(
        add_callout(
            final_assessment,
            LIGHT_BLUE,
            styles,
        )
    )

    story.append(Spacer(1, 15))

    add_section(
        story,
        "5. Assessment Methodology and Limitations",
        styles
    )

    methodology = (
        "ProofPath AI collects accessible repository evidence, "
        "extracts implementation signals, maps those signals to "
        "defined developer capabilities, and uses an AI explanation "
        "layer to summarize findings and technical observations."
    )

    story.append(
        Paragraph(
            methodology,
            styles["BodyCustom"]
        )
    )

    limitations = get_list(
        intelligence,
        "limitations"
    )

    if limitations:
        story.append(
            Paragraph(
                "System Limitations",
                styles["SubHeading"]
            )
        )

        add_bullet_list(story, limitations, styles)

    story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            "Interpretation Guidelines",
            styles["SubHeading"]
        )
    )

    guidelines = [
        "Findings describe evidence observed in the inspected repository.",
        "A missing signal does not prove the developer lacks a capability.",
        "A single repository may not represent the developer's complete experience.",
        "AI-generated explanations should be reviewed when used for consequential decisions.",
        "The quality of the assessment depends on accessible and relevant repository content.",
    ]

    add_bullet_list(story, guidelines, styles)


# ============================================================
# 11. GENERATE PDF
# ============================================================

def generate_pdf(input_path=INPUT_JSON, output_path=OUTPUT_PDF):
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Assessment JSON not found: {input_path}"
        )

    with input_path.open(
        "r",
        encoding="utf-8"
    ) as file:
        report = json.load(file)

    repository, intelligence = get_assessment_data(report)

    if not intelligence:
        raise ValueError(
            "The JSON file does not contain an intelligence report."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    styles = create_styles()

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=22 * mm,
        bottomMargin=22 * mm,
        title="ProofPath AI Developer Assessment",
        author="ProofPath AI",
        subject="Evidence-Based Developer Intelligence Report",
    )

    story = []

    build_cover(
        story,
        repository,
        intelligence,
        styles
    )

    build_executive_summary(
        story,
        intelligence,
        styles
    )

    build_capability_insights(
        story,
        intelligence,
        styles
    )

    build_technical_review(
        story,
        intelligence,
        styles
    )

    build_final_assessment(
        story,
        intelligence,
        styles
    )

    document.build(
        story,
        onFirstPage=draw_page,
        onLaterPages=draw_page,
    )

    return output_path


# ============================================================
# 12. COMMAND LINE ENTRY POINT
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate a ProofPath AI PDF assessment report."
    )

    parser.add_argument(
        "--input",
        default=str(INPUT_JSON),
        help="Path to the ProofPath AI intelligence JSON report."
    )

    parser.add_argument(
        "--output",
        default=str(OUTPUT_PDF),
        help="Path where the generated PDF should be saved."
    )

    args = parser.parse_args()

    try:
        result = generate_pdf(
            input_path=args.input,
            output_path=args.output,
        )

        print("\n" + "=" * 60)
        print("PROOFPATH AI PDF REPORT GENERATED")
        print("=" * 60)

        print(f"\nInput JSON: {args.input}")
        print(f"PDF saved:  {result}")
        print("\nStatus: SUCCESS")

    except Exception as error:
        print("\nPDF generation failed.")
        print(f"Reason: {error}")
        raise


if __name__ == "__main__":
    main()
