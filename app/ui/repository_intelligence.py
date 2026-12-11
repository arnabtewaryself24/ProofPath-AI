
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

import streamlit as st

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
    KeepTogether,
)

from src.semantic.github_evidence_loader import collect_repository_evidence
from src.semantic.capability_assessor import assess_capabilities
from src.semantic.ai_explanation_engine import generate_explanations
from src.semantic.llm_intelligence_engine import generate_intelligence_report

from app.ui.components.capability_visuals import render_capability_visuals


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ASSESSMENT_PATH = PROCESSED_DIR / "proofpath_assessment_report.json"

INTELLIGENCE_PATH = (
    PROCESSED_DIR / "proofpath_ai_intelligence_report.json"
)

CAPABILITIES = [
    "Python Programming",
    "Data Analysis",
    "Machine Learning",
    "Software Engineering",
    "AI Development",
]


# ============================================================
# PAGE STYLING
# ============================================================

def apply_page_styles():
    st.markdown(
        """
        <style>
        .ri-title {
            font-size: 38px;
            font-weight: 850;
            color: #60a5fa;
            margin-bottom: 5px;
        }

        .ri-subtitle {
            color: #94a3b8;
            font-size: 15px;
            margin-bottom: 25px;
        }

        .ri-section {
            color: #60a5fa;
            font-size: 23px;
            font-weight: 750;
            margin-top: 32px;
            margin-bottom: 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# REPOSITORY ANALYSIS PIPELINE
# ============================================================

def run_repository_analysis(repository_url):

    collection = collect_repository_evidence(repository_url)

    repository = collection["repository"]
    evidence_items = collection["evidence_items"]

    if not evidence_items:
        raise ValueError(
            "No usable evidence was extracted from this repository."
        )

    assessment = assess_capabilities(
        evidence_items=evidence_items,
        claimed_skills=CAPABILITIES,
        top_k=5,
    )

    explanations = generate_explanations(assessment)

    assessment_report = {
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

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    with open(ASSESSMENT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            assessment_report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    generate_intelligence_report()

    if not INTELLIGENCE_PATH.exists():
        raise FileNotFoundError(
            "AI intelligence report was not generated."
        )

    with open(INTELLIGENCE_PATH, "r", encoding="utf-8") as file:
        intelligence_report = json.load(file)

    return {
        "assessment": assessment_report,
        "intelligence": intelligence_report,
    }


# ============================================================
# PDF REPORT GENERATOR
# ============================================================

def safe_pdf_text(value):
    """Convert values into safe text for ReportLab paragraphs."""
    if value is None:
        return "Not available"

    return escape(str(value)).replace("\n", "<br/>")


def generate_pdf_report(assessment_report, intelligence_report):
    """
    Generate a downloadable PDF from the current assessment.
    The PDF is created in memory and does not require a separate
    terminal command.
    """

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="ProofPath AI Assessment Report",
        author="ProofPath AI",
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontSize=25,
            leading=30,
            textColor=colors.HexColor("#1D4ED8"),
            alignment=TA_CENTER,
            spaceAfter=8,
        )
    )

    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["Normal"],
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#475569"),
            alignment=TA_CENTER,
            spaceAfter=18,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#1D4ED8"),
            spaceBefore=15,
            spaceAfter=8,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SmallBody",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=12,
            spaceAfter=5,
            wordWrap="CJK",
        )
    )

    styles.add(
        ParagraphStyle(
            name="SmallMuted",
            parent=styles["BodyText"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#64748B"),
        )
    )

    story = []

    repository = assessment_report.get("repository", {})
    summary = assessment_report.get("collection_summary", {})
    assessment = assessment_report.get("capability_assessment", {})

    intelligence = intelligence_report.get("intelligence", {})

    # --------------------------------------------------------
    # COVER / HEADER
    # --------------------------------------------------------

    story.append(Spacer(1, 15 * mm))
    story.append(Paragraph("PROOFPATH AI", styles["ReportTitle"]))

    story.append(
        Paragraph(
            "Developer Intelligence &amp; Evidence Assessment",
            styles["ReportSubtitle"],
        )
    )

    story.append(
        Paragraph(
            "GITHUB REPOSITORY ASSESSMENT",
            styles["SectionHeading"],
        )
    )

    repository_name = repository.get("name", "Unknown Repository")

    repository_data = [
        ["Repository", repository_name],
        ["Repository URL", repository.get("url", "Not available")],
        ["Primary Language", repository.get("language") or "Unknown"],
        ["Stars", str(repository.get("stars", 0))],
        ["Default Branch", repository.get("default_branch", "Unknown")],
        ["Visibility", "Public"],
        ["AI Provider", intelligence.get("provider", "Unknown")],
        ["AI Generation Status", intelligence.get("status", "Unknown")],
    ]

    profile_table = Table(
        [
            [
                Paragraph(
                    f"<b>{safe_pdf_text(row[0])}</b>",
                    styles["SmallBody"],
                ),
                Paragraph(
                    safe_pdf_text(row[1]),
                    styles["SmallBody"],
                ),
            ]
            for row in repository_data
        ],
        colWidths=[48 * mm, 125 * mm],
    )

    profile_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF1FB")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )

    story.append(profile_table)

    # --------------------------------------------------------
    # EVIDENCE COLLECTION
    # --------------------------------------------------------

    story.append(
        Paragraph("EVIDENCE COLLECTION SUMMARY", styles["SectionHeading"])
    )

    collection_data = [
        ["Metric", "Result"],
        ["Files Discovered", str(summary.get("discovered_files", 0))],
        ["Files Collected", str(summary.get("total_files", 0))],
        ["Evidence Chunks", str(summary.get("total_evidence_items", 0))],
        ["Notebooks", str(summary.get("notebooks_discovered", 0))],
        ["Python Files", str(summary.get("python_files_discovered", 0))],
    ]

    collection_table = Table(
        collection_data,
        colWidths=[85 * mm, 88 * mm],
    )

    collection_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    colors.white,
                    colors.HexColor("#F1F5F9"),
                ]),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )

    story.append(collection_table)

    collected_files = summary.get("collected_files", [])

    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("<b>Collected Files</b>", styles["SmallBody"]))

    if collected_files:
        for filename in collected_files:
            story.append(
                Paragraph(
                    f"- {safe_pdf_text(filename)}",
                    styles["SmallBody"],
                )
            )
    else:
        story.append(
            Paragraph("No file names available.", styles["SmallBody"])
        )

    failed_files = summary.get("failed_files", [])

    if failed_files:
        story.append(
            Paragraph(
                "<b>Files that could not be collected</b>",
                styles["SmallBody"],
            )
        )

        for failed in failed_files:
            story.append(
                Paragraph(
                    safe_pdf_text(failed),
                    styles["SmallBody"],
                )
            )

    # --------------------------------------------------------
    # CAPABILITY ASSESSMENT
    # --------------------------------------------------------

    story.append(
        Paragraph("DEVELOPER CAPABILITY ASSESSMENT", styles["SectionHeading"])
    )

    capability_items = assessment.get("assessments", [])

    capability_rows = [
        ["Capability", "Status", "Signals", "Stronger"]
    ]

    for item in capability_items:
        capability_rows.append(
            [
                item.get("capability", "Unknown"),
                item.get("status", "Unknown"),
                str(item.get("total_signals_found", 0)),
                str(item.get("stronger_signals_found", 0)),
            ]
        )

    capability_table = Table(
        capability_rows,
        colWidths=[65 * mm, 48 * mm, 30 * mm, 30 * mm],
        repeatRows=1,
    )

    capability_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    colors.white,
                    colors.HexColor("#F1F5F9"),
                ]),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )

    story.append(capability_table)

    for item in capability_items:
        capability_name = item.get("capability", "Unknown")

        story.append(
            Paragraph(
                safe_pdf_text(capability_name),
                styles["Heading3"],
            )
        )

        story.append(
            Paragraph(
                f"<b>Status:</b> {safe_pdf_text(item.get('status'))}",
                styles["SmallBody"],
            )
        )

        story.append(
            Paragraph(
                safe_pdf_text(item.get("explanation", "")),
                styles["SmallBody"],
            )
        )

        detected_signals = item.get("detected_signals", [])

        if detected_signals:
            story.append(
                Paragraph("<b>Detected Implementation Signals</b>",
                          styles["SmallBody"])
            )

            for signal in detected_signals:
                signal_name = signal.get("name", "Unnamed signal")

                story.append(
                    Paragraph(
                        f"- {safe_pdf_text(signal_name)}",
                        styles["SmallBody"],
                    )
                )

        evidence_items = item.get("supporting_evidence", [])

        if evidence_items:
            story.append(
                Paragraph("<b>Supporting Evidence</b>", styles["SmallBody"])
            )

            for evidence in evidence_items[:3]:
                source_file = evidence.get("source_file", "Unknown")
                source_url = evidence.get("source_url", "")
                evidence_text = str(evidence.get("text", ""))[:700]

                story.append(
                    Paragraph(
                        f"<b>Source:</b> {safe_pdf_text(source_file)}",
                        styles["SmallBody"],
                    )
                )

                if source_url:
                    story.append(
                        Paragraph(
                            f"<b>Source URL:</b> {safe_pdf_text(source_url)}",
                            styles["SmallMuted"],
                        )
                    )

                story.append(
                    Paragraph(
                        safe_pdf_text(evidence_text),
                        styles["SmallBody"],
                    )
                )

    # --------------------------------------------------------
    # AI DEVELOPER INTELLIGENCE
    # --------------------------------------------------------

    story.append(
        Paragraph("AI DEVELOPER INTELLIGENCE", styles["SectionHeading"])
    )

    story.append(
        Paragraph("<b>Overall Developer Summary</b>", styles["SmallBody"])
    )

    story.append(
        Paragraph(
            safe_pdf_text(
                intelligence.get(
                    "overall_summary",
                    "No summary available.",
                )
            ),
            styles["SmallBody"],
        )
    )

    story.append(Spacer(1, 3 * mm))

    story.append(
        Paragraph("<b>Demonstrated Strengths</b>", styles["SmallBody"])
    )

    strengths = intelligence.get("demonstrated_strengths", [])

    if strengths:
        for strength in strengths:
            story.append(
                Paragraph(
                    f"- {safe_pdf_text(strength)}",
                    styles["SmallBody"],
                )
            )
    else:
        story.append(
            Paragraph("No strengths listed.", styles["SmallBody"])
        )

    story.append(
        Paragraph("<b>Important Gaps</b>", styles["SmallBody"])
    )

    gaps = intelligence.get("important_gaps", [])

    if gaps:
        for gap in gaps:
            story.append(
                Paragraph(
                    f"- {safe_pdf_text(gap)}",
                    styles["SmallBody"],
                )
            )
    else:
        story.append(
            Paragraph("No gaps listed.", styles["SmallBody"])
        )

    # --------------------------------------------------------
    # DETAILED CAPABILITY INSIGHTS
    # --------------------------------------------------------

    story.append(
        Paragraph("DETAILED CAPABILITY INSIGHTS", styles["SectionHeading"])
    )

    for item in intelligence.get("capability_insights", []):

        section = [
            Paragraph(
                safe_pdf_text(item.get("capability", "Capability")),
                styles["Heading3"],
            ),
            Paragraph(
                safe_pdf_text(item.get("assessment", "")),
                styles["SmallBody"],
            ),
        ]

        for title, key in [
            ("What the evidence shows", "what_the_evidence_shows"),
            ("What cannot be concluded", "what_cannot_be_concluded"),
            ("Recommended next steps", "next_steps"),
        ]:
            section.append(
                Paragraph(f"<b>{title}</b>", styles["SmallBody"])
            )

            for point in item.get(key, []):
                section.append(
                    Paragraph(
                        f"- {safe_pdf_text(point)}",
                        styles["SmallBody"],
                    )
                )

        section.append(
            Paragraph(
                "<b>Suggested Project</b>",
                styles["SmallBody"],
            )
        )

        section.append(
            Paragraph(
                safe_pdf_text(item.get("suggested_project", "Not available")),
                styles["SmallBody"],
            )
        )

        story.append(KeepTogether(section))

    # --------------------------------------------------------
    # TECHNICAL CODE REVIEW
    # --------------------------------------------------------

    story.append(
        Paragraph("TECHNICAL CODE REVIEW", styles["SectionHeading"])
    )

    technical_review = intelligence.get("technical_review", [])

    if technical_review:

        for item in technical_review:

            story.append(
                Paragraph(
                    safe_pdf_text(
                        item.get("observation", "Technical observation")
                    ),
                    styles["Heading3"],
                )
            )

            story.append(
                Paragraph(
                    f"<b>Why it matters:</b> "
                    f"{safe_pdf_text(item.get('reason', ''))}",
                    styles["SmallBody"],
                )
            )

            story.append(
                Paragraph(
                    f"<b>Recommendation:</b> "
                    f"{safe_pdf_text(item.get('recommendation', ''))}",
                    styles["SmallBody"],
                )
            )

            story.append(
                Paragraph(
                    f"<b>Source:</b> "
                    f"{safe_pdf_text(item.get('source_file', 'Unknown'))}",
                    styles["SmallMuted"],
                )
            )

            story.append(Spacer(1, 3 * mm))

    else:
        story.append(
            Paragraph(
                "No technical observations were generated.",
                styles["SmallBody"],
            )
        )

    # --------------------------------------------------------
    # FINAL ASSESSMENT AND LIMITATIONS
    # --------------------------------------------------------

    story.append(
        Paragraph("FINAL ASSESSMENT", styles["SectionHeading"])
    )

    story.append(
        Paragraph(
            safe_pdf_text(
                intelligence.get(
                    "final_assessment",
                    "No final assessment available.",
                )
            ),
            styles["SmallBody"],
        )
    )

    story.append(Spacer(1, 5 * mm))

    story.append(
        Paragraph(
            "<b>Assessment Limitation:</b> ProofPath AI evaluates "
            "observable repository evidence. Detected signals indicate "
            "evidence found in the inspected repository and do not "
            "independently certify professional competence. "
            "Insufficient evidence does not mean a developer lacks "
            "a particular skill.",
            styles["SmallBody"],
        )
    )

    # --------------------------------------------------------
    # PAGE NUMBER
    # --------------------------------------------------------

    def add_page_number(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))

        canvas.drawString(
            18 * mm,
            10 * mm,
            "ProofPath AI | Evidence-Based Developer Intelligence",
        )

        canvas.drawRightString(
            A4[0] - 18 * mm,
            10 * mm,
            f"Page {doc.page}",
        )

        canvas.restoreState()

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number,
    )

    pdf_bytes = buffer.getvalue()
    buffer.close()

    return pdf_bytes


# ============================================================
# REPOSITORY PROFILE
# ============================================================

def show_repository_header(repository):

    st.markdown(
        '<div class="ri-section">Repository Profile</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"### {repository.get('name', 'Unknown Repository')}"
    )

    if repository.get("url"):
        st.markdown(
            f"[Open GitHub Repository]({repository['url']})"
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Primary Language",
        repository.get("language") or "Unknown",
    )

    col2.metric("Stars", repository.get("stars", 0))

    col3.metric(
        "Default Branch",
        repository.get("default_branch", "Unknown"),
    )

    col4.metric("Repository Visibility", "Public")

    if repository.get("description"):
        st.caption(repository["description"])


# ============================================================
# EVIDENCE COLLECTION SUMMARY
# ============================================================

def show_collection_summary(summary):

    st.markdown(
        '<div class="ri-section">Evidence Collection</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Files Discovered",
        summary.get("discovered_files", 0),
    )

    col2.metric(
        "Files Collected",
        summary.get("total_files", 0),
    )

    col3.metric(
        "Evidence Chunks",
        summary.get("total_evidence_items", 0),
    )

    col4.metric(
        "Notebooks",
        summary.get("notebooks_discovered", 0),
    )

    with st.expander("View collected repository files"):

        for filename in summary.get("collected_files", []):
            st.write(f"✓ {filename}")

        failed = summary.get("failed_files", [])

        if failed:
            st.warning("Some files could not be collected.")
            st.json(failed)


# ============================================================
# CAPABILITY ASSESSMENT CARDS
# ============================================================

def show_capability_assessment(assessment):

    st.markdown(
        '<div class="ri-section">Developer Capability Assessment</div>',
        unsafe_allow_html=True,
    )

    items = assessment.get("assessments", [])

    if not items:
        st.warning("No capability assessments are available.")
        return

    columns = st.columns(2)

    for index, item in enumerate(items):

        with columns[index % 2]:

            with st.container(border=True):

                name = item.get("capability", "Unknown")
                status = item.get("status", "Unknown")

                if status == "Evidence found":
                    st.success(status)

                elif status == "Partial evidence":
                    st.warning(status)

                else:
                    st.info(status)

                st.markdown(f"### {name}")

                st.write(item.get("explanation", ""))

                st.metric(
                    "Implementation Signals",
                    item.get("total_signals_found", 0),
                )

                st.caption(
                    f"Stronger signals: "
                    f"{item.get('stronger_signals_found', 0)}"
                )

                detected = item.get("detected_signals", [])

                if detected:

                    with st.expander("View detected signals"):

                        for signal in detected:
                            st.write(
                                "• " + signal.get(
                                    "name",
                                    "Unnamed signal",
                                )
                            )

    limitations = assessment.get("limitations", [])

    if limitations:

        with st.expander("Assessment limitations"):

            for limitation in limitations:
                st.write(f"• {limitation}")


# ============================================================
# EVIDENCE EXPLORER
# ============================================================

def show_evidence_explorer(assessment):

    st.markdown(
        '<div class="ri-section">Evidence Explorer</div>',
        unsafe_allow_html=True,
    )

    assessments = assessment.get("assessments", [])

    for item in assessments:

        capability = item.get("capability", "Unknown")
        evidence = item.get("supporting_evidence", [])

        with st.expander(
            f"{capability} — {len(evidence)} evidence item(s)"
        ):

            if not evidence:
                st.info("No supporting evidence was identified.")
                continue

            for index, evidence_item in enumerate(evidence, start=1):

                st.markdown(
                    f"**Evidence {index}: "
                    f"{evidence_item.get('source_file', 'Unknown')}**"
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Hybrid Score",
                    evidence_item.get("hybrid_score", 0),
                )

                col2.metric(
                    "Similarity",
                    evidence_item.get("similarity", 0),
                )

                source_url = evidence_item.get("source_url")

                if source_url:
                    st.markdown(
                        f"[View source on GitHub]({source_url})"
                    )

                st.code(
                    str(evidence_item.get("text", ""))[:2500],
                    language="text",
                )

                signals = evidence_item.get("matched_signals", [])

                if signals:
                    st.caption(
                        "Matched signals: "
                        + ", ".join(map(str, signals))
                    )

                st.divider()


# ============================================================
# GEMINI INTELLIGENCE REPORT
# ============================================================

def show_ai_intelligence(intelligence_report):

    st.markdown(
        '<div class="ri-section">AI Developer Intelligence</div>',
        unsafe_allow_html=True,
    )

    intelligence = intelligence_report.get("intelligence", {})

    provider = intelligence.get("provider", "Unknown")
    status = intelligence.get("status", "Unknown")

    col1, col2 = st.columns(2)

    col1.metric("AI Provider", provider)
    col2.metric("Generation Status", status)

    if status == "Fallback":
        st.warning(
            "Gemini was unavailable. "
            "This report uses the rule-based fallback."
        )

    elif status == "Success":
        st.success("AI intelligence successfully generated.")

    st.markdown("### Overall Developer Summary")

    st.write(
        intelligence.get(
            "overall_summary",
            "No summary available.",
        )
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Demonstrated Strengths")

        for strength in intelligence.get("demonstrated_strengths", []):
            st.success(strength)

    with col2:

        st.markdown("### Important Gaps")

        for gap in intelligence.get("important_gaps", []):
            st.warning(gap)

    st.markdown("### Detailed Capability Insights")

    for item in intelligence.get("capability_insights", []):

        with st.expander(
            item.get("capability", "Capability")
        ):

            st.write(item.get("assessment", ""))

            st.markdown("**What the evidence shows**")

            for point in item.get("what_the_evidence_shows", []):
                st.write(f"✓ {point}")

            st.markdown("**What cannot be concluded**")

            for point in item.get("what_cannot_be_concluded", []):
                st.write(f"• {point}")

            st.markdown("**Recommended next steps**")

            for point in item.get("next_steps", []):
                st.write(f"→ {point}")

            st.markdown("**Suggested project**")

            st.info(
                item.get(
                    "suggested_project",
                    "Not available",
                )
            )

    st.markdown("### Technical Code Review")

    technical_review = intelligence.get("technical_review", [])

    if not technical_review:
        st.info("No technical observations were generated.")

    for item in technical_review:

        with st.container(border=True):

            st.markdown(
                f"**{item.get('observation', 'Observation')}**"
            )

            st.write(
                "**Why it matters:** "
                + item.get("reason", "")
            )

            st.write(
                "**Recommendation:** "
                + item.get("recommendation", "")
            )

            st.caption(
                "Source: "
                + item.get("source_file", "Unknown")
            )

    st.markdown("### Final Assessment")

    st.info(
        intelligence.get(
            "final_assessment",
            "No final assessment available.",
        )
    )


# ============================================================
# MAIN REPOSITORY INTELLIGENCE PAGE
# ============================================================

def render_repository_intelligence():

    apply_page_styles()

    st.markdown(
        '<div class="ri-title">Repository Intelligence</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="ri-subtitle">
        Analyse GitHub repositories, identify implementation
        evidence and generate AI-powered developer insights.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "ProofPath AI evaluates observable repository evidence. "
        "Insufficient evidence does not mean a developer lacks "
        "a particular skill."
    )

    # --------------------------------------------------------
    # INPUT FORM
    # --------------------------------------------------------

    with st.form("repository_intelligence_form"):

        repository_url = st.text_input(
            "GitHub Repository URL",
            placeholder="https://github.com/owner/repository",
        )

        submitted = st.form_submit_button(
            "Analyse Repository",
            type="primary",
            use_container_width=True,
        )

    if submitted:

        if not repository_url.strip():

            st.warning("Please enter a GitHub repository URL.")

        else:

            try:

                with st.spinner(
                    "Collecting evidence, assessing capabilities "
                    "and generating AI intelligence..."
                ):

                    result = run_repository_analysis(
                        repository_url.strip()
                    )

                    st.session_state[
                        "repository_intelligence_result"
                    ] = result

                st.success(
                    "Repository intelligence analysis completed."
                )

            except Exception as error:

                st.error(
                    "Repository analysis could not be completed."
                )

                st.exception(error)

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    result = st.session_state.get(
        "repository_intelligence_result"
    )

    if result is None:

        st.markdown("---")
        st.markdown("### How it works")

        col1, col2, col3 = st.columns(3)

        col1.markdown(
            "**01 — Collect**\n\n"
            "Retrieve repository metadata, notebooks, "
            "documentation and source code."
        )

        col2.markdown(
            "**02 — Assess**\n\n"
            "Identify implementation signals and map "
            "evidence to developer capabilities."
        )

        col3.markdown(
            "**03 — Explain**\n\n"
            "Generate grounded AI insights, technical "
            "observations and learning recommendations."
        )

        return

    assessment_report = result["assessment"]
    intelligence_report = result["intelligence"]

    repository = assessment_report["repository"]
    summary = assessment_report["collection_summary"]
    assessment = assessment_report["capability_assessment"]

    # --------------------------------------------------------
    # RENDER ALL DASHBOARD SECTIONS
    # --------------------------------------------------------

    show_repository_header(repository)

    show_collection_summary(summary)

    show_capability_assessment(assessment)

    render_capability_visuals(assessment)

    show_evidence_explorer(assessment)

    show_ai_intelligence(intelligence_report)

    # --------------------------------------------------------
    # DOWNLOAD REPORTS
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Download Assessment Reports")

    try:

        pdf_data = generate_pdf_report(
            assessment_report,
            intelligence_report,
        )

        st.success("PDF assessment report is ready to download.")

        pdf_col, json_col1, json_col2 = st.columns(3)

        with pdf_col:

            st.download_button(
                label="Download PDF Report",
                data=pdf_data,
                file_name="ProofPath_AI_Assessment_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        with json_col1:

            st.download_button(
                label="Download Evidence Assessment JSON",
                data=json.dumps(
                    assessment_report,
                    indent=4,
                    ensure_ascii=False,
                ),
                file_name="proofpath_assessment_report.json",
                mime="application/json",
                use_container_width=True,
            )

        with json_col2:

            st.download_button(
                label="Download AI Intelligence JSON",
                data=json.dumps(
                    intelligence_report,
                    indent=4,
                    ensure_ascii=False,
                ),
                file_name="proofpath_ai_intelligence_report.json",
                mime="application/json",
                use_container_width=True,
            )

    except Exception as error:

        st.error("PDF report generation failed.")
        st.exception(error)

        st.download_button(
            label="Download Evidence Assessment JSON",
            data=json.dumps(
                assessment_report,
                indent=4,
                ensure_ascii=False,
            ),
            file_name="proofpath_assessment_report.json",
            mime="application/json",
            use_container_width=True,
        )

    st.caption(
        "ProofPath AI | Evidence-Based Developer Intelligence"
    )
