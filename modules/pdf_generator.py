"""
Enterprise PDF Evaluation Report Generator.
Generates an official, beautifully formatted corporate PDF report for candidate evaluations.
Built with ReportLab with crisp vector styling, executive branding, and complete multimodal analytics.
"""

import io
from datetime import datetime
from typing import Dict, Any, Optional

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
    HRFlowable,
    PageBreak
)
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas to dynamically compute and stamp 'Page X of Y' and footer metadata on each page.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))

        # Running Top Header on pages > 1
        if self._pageNumber > 1:
            self.drawString(40, 760, "AI Multimodal Interview Evaluator — Confidential Candidate Dossier")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(40, 752, letter[0] - 40, 752)

        # Running Bottom Footer on all pages
        self.setStrokeColor(colors.HexColor("#e2e8f0"))
        self.setLineWidth(0.5)
        self.line(40, 42, letter[0] - 40, 42)

        footer_text = "Enterprise AI Evaluation System | Confidential & Proprietary"
        self.drawString(40, 30, footer_text)

        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(letter[0] - 40, 30, page_str)

        self.restoreState()


def get_pdf_styles():
    """Builds a curated palette of typographic styles for corporate reports."""
    base_styles = getSampleStyleSheet()

    styles = {
        "DocTitle": ParagraphStyle(
            "DocTitle",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0f172a")
        ),
        "DocSubtitle": ParagraphStyle(
            "DocSubtitle",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#6366f1")
        ),
        "SectionHeading": ParagraphStyle(
            "SectionHeading",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#1e1b4b"),
            spaceBefore=10,
            spaceAfter=6
        ),
        "SubHeading": ParagraphStyle(
            "SubHeading",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=colors.HexColor("#334155")
        ),
        "BodyDark": ParagraphStyle(
            "BodyDark",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#1e293b")
        ),
        "BodyMuted": ParagraphStyle(
            "BodyMuted",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor("#64748b")
        ),
        "BodyBold": ParagraphStyle(
            "BodyBold",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#0f172a")
        ),
        "ScoreBig": ParagraphStyle(
            "ScoreBig",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=26,
            leading=28,
            alignment=1, # Center
            textColor=colors.HexColor("#4f46e5")
        ),
        "ScoreSub": ParagraphStyle(
            "ScoreSub",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=12,
            alignment=1, # Center
            textColor=colors.HexColor("#10b981")
        ),
        "VerdictTitle": ParagraphStyle(
            "VerdictTitle",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#0f172a")
        ),
        "TranscriptBox": ParagraphStyle(
            "TranscriptBox",
            parent=base_styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#334155")
        ),
        "BulletStrength": ParagraphStyle(
            "BulletStrength",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#065f46")
        ),
        "BulletImprovement": ParagraphStyle(
            "BulletImprovement",
            parent=base_styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#991b1b")
        ),
        "BadgeText": ParagraphStyle(
            "BadgeText",
            parent=base_styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=colors.white
        )
    }
    return styles


def generate_interview_pdf(
    candidate_id: str,
    candidate_name: str,
    target_role: str,
    final_eval: Dict[str, Any],
    evaluator_notes: Optional[str] = None
) -> bytes:
    """
    Builds and returns an official PDF evaluation dossier as bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=46,
        bottomMargin=50
    )

    styles = get_pdf_styles()
    story = []
    content_width = letter[0] - 80  # 612 - 80 = 532 pt

    total_score = final_eval.get("total_score", 0.0)
    total_rating = final_eval.get("total_rating", 1.0)
    tier = final_eval.get("tier", "Evaluated")
    tier_color_hex = final_eval.get("tier_color", "#4F46E5")
    hiring_rec = final_eval.get("hiring_recommendation", "Evaluation Complete")
    questions = final_eval.get("questions_results", [])
    now_str = datetime.now().strftime("%B %d, %Y | %I:%M %p")

    # ----------------------------------------------------
    # 1. HEADER & DOSSIER METADATA
    # ----------------------------------------------------
    title_cell = [
        Paragraph("AI MULTIMODAL INTERVIEW EVALUATION REPORT", styles["DocTitle"]),
        Spacer(1, 2),
        Paragraph("OFFICIAL CANDIDATE COMPETENCY DOSSIER | AUTOMATED AUDIT", styles["DocSubtitle"])
    ]
    meta_p = Paragraph(
        f"<b>Candidate:</b> {candidate_name}<br/>"
        f"<b>ID:</b> {candidate_id}<br/>"
        f"<b>Role:</b> {target_role}<br/>"
        f"<b>Date:</b> {now_str}",
        styles["BodyMuted"]
    )

    header_table = Table(
        [[title_cell, meta_p]],
        colWidths=[content_width * 0.65, content_width * 0.35]
    )
    header_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#4f46e5"), spaceBefore=2, spaceAfter=10))

    # ----------------------------------------------------
    # 2. EXECUTIVE VERDICT & SCORE BANNER
    # ----------------------------------------------------
    score_content = [
        Paragraph(f"{total_score:.1f}", styles["ScoreBig"]),
        Paragraph("OUT OF 100", styles["BodyMuted"]),
        Spacer(1, 2),
        Paragraph(f"Rating: {total_rating} / 5.0", styles["ScoreSub"])
    ]

    verdict_content = [
        Paragraph("EXECUTIVE VERDICT & HIRING RECOMMENDATION", styles["SubHeading"]),
        Spacer(1, 3),
        Paragraph(f"<b>Classification:</b> <font color='{tier_color_hex}'><b>{tier}</b></font>", styles["VerdictTitle"]),
        Spacer(1, 3),
        Paragraph(f"<b>Recommendation:</b> {hiring_rec}", styles["BodyDark"]),
        Spacer(1, 3),
        Paragraph(
            f"Candidate completed all <b>{len(questions)}</b> scheduled interview questions. "
            f"Evaluation integrates multimodal signals: semantic content depth, speech prosody & fluency, "
            f"camera gaze alignment, postural composure, and emotional presence.",
            styles["BodyMuted"]
        )
    ]

    if evaluator_notes and evaluator_notes.strip():
        verdict_content.append(Spacer(1, 4))
        verdict_content.append(Paragraph(f"<b>Evaluator Remarks:</b> <i>{evaluator_notes.strip()}</i>", styles["BodyDark"]))

    verdict_table = Table(
        [[score_content, verdict_content]],
        colWidths=[content_width * 0.28, content_width * 0.72]
    )
    verdict_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, 0), colors.HexColor("#f8fafc")),
        ('BACKGROUND', (1, 0), (1, 0), colors.HexColor("#f1f5f9")),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ('INNERGRID', (0, 0), (-1, -1), 1, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
        ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ('RIGHTPADDING', (0, 0), (-1, -1), 12),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(verdict_table)
    story.append(Spacer(1, 14))

    # ----------------------------------------------------
    # 3. CORE MULTIMODAL PERFORMANCE PILLARS (SCORECARD)
    # ----------------------------------------------------
    story.append(Paragraph("CORE MULTIMODAL PERFORMANCE PILLARS", styles["SectionHeading"]))

    avg_content = final_eval.get("avg_content", 0.0)
    avg_comm = final_eval.get("avg_communication", 0.0)
    avg_eye = final_eval.get("avg_eye_contact", 0.0)
    avg_posture = final_eval.get("avg_posture", 0.0)
    avg_conf = final_eval.get("avg_confidence", 0.0)
    total_fillers = final_eval.get("total_filler_words", 0)
    avg_wpm = final_eval.get("avg_wpm", 0.0)

    scorecard_data = [
        [
            Paragraph("<b>Evaluation Dimension</b>", styles["BodyBold"]),
            Paragraph("<b>Pillar Score</b>", styles["BodyBold"]),
            Paragraph("<b>Benchmark & Operational Metrics</b>", styles["BodyBold"]),
            Paragraph("<b>Status</b>", styles["BodyBold"])
        ],
        [
            Paragraph("<b>1. Technical Content & Knowledge Depth</b><br/><font color='#64748b'>Semantic similarity & domain keywords</font>", styles["BodyDark"]),
            Paragraph(f"<b>{avg_content:.1f}</b> / 100", styles["BodyDark"]),
            Paragraph("Evaluates accuracy, technical precision, and structured explanations.", styles["BodyMuted"]),
            Paragraph("<font color='#059669'><b>High Depth</b></font>" if avg_content >= 75 else "<font color='#d97706'>Moderate</font>", styles["BodyDark"])
        ],
        [
            Paragraph("<b>2. Speech Fluency & Vocal Delivery</b><br/><font color='#64748b'>Speaking tempo & filler word frequency</font>", styles["BodyDark"]),
            Paragraph(f"<b>{avg_comm:.1f}</b> / 100", styles["BodyDark"]),
            Paragraph(f"Avg Pace: <b>{avg_wpm:.0f} WPM</b> (120-160 ideal) | Fillers: <b>{total_fillers}</b> detected", styles["BodyMuted"]),
            Paragraph("<font color='#059669'><b>Articulate</b></font>" if total_fillers <= 5 else "<font color='#dc2626'><b>High Fillers</b></font>", styles["BodyDark"])
        ],
        [
            Paragraph("<b>3. Camera Eye Contact & Gaze</b><br/><font color='#64748b'>MediaPipe facial iris / gaze vector</font>", styles["BodyDark"]),
            Paragraph(f"<b>{avg_eye:.1f}</b> / 100", styles["BodyDark"]),
            Paragraph(f"Camera engagement ratio: <b>{avg_eye:.0f}%</b> of total speaking duration", styles["BodyMuted"]),
            Paragraph("<font color='#059669'><b>Strong Focus</b></font>" if avg_eye >= 80 else "<font color='#d97706'>Distracted</font>", styles["BodyDark"])
        ],
        [
            Paragraph("<b>4. Posture & Physical Composure</b><br/><font color='#64748b'>Shoulder level, slouch ratio, head stability</font>", styles["BodyDark"]),
            Paragraph(f"<b>{avg_posture:.1f}</b> / 100", styles["BodyDark"]),
            Paragraph("Tracks upright seating posture and neutral head orientation.", styles["BodyMuted"]),
            Paragraph("<font color='#059669'><b>Professional</b></font>" if avg_posture >= 80 else "<font color='#d97706'>Needs Adjustment</font>", styles["BodyDark"])
        ],
        [
            Paragraph("<b>5. Emotional Composure & Confidence</b><br/><font color='#64748b'>Facial sentiment CNN probability</font>", styles["BodyDark"]),
            Paragraph(f"<b>{avg_conf:.1f}</b> / 100", styles["BodyDark"]),
            Paragraph("Assesses composure under interview questioning.", styles["BodyMuted"]),
            Paragraph("<font color='#059669'><b>Poised</b></font>" if avg_conf >= 75 else "<font color='#64748b'>Acceptable</font>", styles["BodyDark"])
        ]
    ]

    pillar_table = Table(
        scorecard_data,
        colWidths=[content_width * 0.38, content_width * 0.16, content_width * 0.32, content_width * 0.14]
    )
    pillar_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(pillar_table)
    story.append(Spacer(1, 14))

    # ----------------------------------------------------
    # 4. AI EXECUTIVE COACHING (STRENGTHS & IMPROVEMENTS)
    # ----------------------------------------------------
    story.append(Paragraph("AI COACHING SYNTHESIS: STRENGTHS & ACTIONABLE GROWTH", styles["SectionHeading"]))

    strengths = final_eval.get("strengths", ["Consistent participation across all questions."])
    improvements = final_eval.get("improvements", ["Continue practicing technical answer framing."])

    str_paragraphs = [Paragraph("<b>Demonstrated Strengths</b>", styles["SubHeading"]), Spacer(1, 4)]
    for s in strengths:
        str_paragraphs.append(Paragraph(f"&bull; {s}", styles["BulletStrength"]))
        str_paragraphs.append(Spacer(1, 2))

    imp_paragraphs = [Paragraph("<b>Targeted Improvement Areas</b>", styles["SubHeading"]), Spacer(1, 4)]
    for imp in improvements:
        imp_paragraphs.append(Paragraph(f"&bull; {imp}", styles["BulletImprovement"]))
        imp_paragraphs.append(Spacer(1, 2))

    coaching_table = Table(
        [[str_paragraphs, imp_paragraphs]],
        colWidths=[content_width * 0.5, content_width * 0.5]
    )
    coaching_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, 0), colors.HexColor("#ecfdf5")),
        ('BACKGROUND', (1, 0), (1, 0), colors.HexColor("#fef2f2")),
        ('BOX', (0, 0), (0, 0), 1, colors.HexColor("#a7f3d0")),
        ('BOX', (1, 0), (1, 0), 1, colors.HexColor("#fecaca")),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(coaching_table)
    story.append(Spacer(1, 16))

    # ----------------------------------------------------
    # 5. DETAILED QUESTION-BY-QUESTION BREAKDOWN (PAGE 2+)
    # ----------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("DETAILED BREAKDOWN FOR ALL 5 INTERVIEW QUESTIONS", styles["SectionHeading"]))
    story.append(Spacer(1, 4))

    for idx, item in enumerate(questions):
        q_info = item.get("question_data", {})
        ev = item.get("evaluation", {})
        pres = ev.get("presence", {})
        comm = ev.get("communication", {})
        content_ev = ev.get("content", {})

        q_num = idx + 1
        q_text = q_info.get("question", f"Question {q_num}")
        category = q_info.get("category", "General")
        difficulty = q_info.get("difficulty", "Standard")
        overall_q_score = ev.get("overall_score", 0.0)
        overall_q_rating = ev.get("overall_rating", 1.0)
        transcript = item.get("transcript", "").strip() or "[No spoken transcript recorded]"

        wpm = comm.get("wpm", 0.0)
        filler_count = comm.get("filler_count", 0)
        c_score = content_ev.get("score", 0.0)
        eye_score = pres.get("eye_contact_score", 0.0)
        eye_ratio = pres.get("eye_contact_ratio", 0.0) * 100
        post_score = pres.get("posture_score", 0.0)

        # Question Card Header
        q_header_text = (
            f"<b>Question {q_num} of 5:</b> {category} "
            f"(<font color='#6366f1'>{difficulty}</font>) - "
            f"<b>Score: {overall_q_score:.1f}/100</b> ({overall_q_rating} / 5.0)"
        )
        q_banner = Table(
            [[Paragraph(q_header_text, styles["BodyBold"])]],
            colWidths=[content_width]
        )
        q_banner.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#1e1b4b")),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.white),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ]))

        # Question Prompt & Transcript
        prompt_para = Paragraph(f"<b>Prompt:</b> \"{q_text}\"", styles["BodyDark"])
        transcript_para = Paragraph(f"<b>Candidate Response:</b> \"{transcript}\"", styles["TranscriptBox"])

        # Metrics mini-row
        metrics_summary = Paragraph(
            f"<b>Metrics:</b> Content Depth: <b>{c_score:.0f}/100</b> | "
            f"Pace: <b>{wpm:.0f} WPM</b> | "
            f"Fillers: <b>{filler_count}</b> | "
            f"Eye Contact: <b>{eye_score:.0f}/100</b> ({eye_ratio:.0f}%) | "
            f"Posture: <b>{post_score:.0f}/100</b>",
            styles["BodyMuted"]
        )

        q_body_table = Table(
            [[prompt_para], [transcript_para], [metrics_summary]],
            colWidths=[content_width]
        )
        q_body_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f8fafc")),
            ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor("#ffffff")),
            ('BACKGROUND', (0, 2), (-1, 2), colors.HexColor("#f8fafc")),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#f1f5f9")),
        ]))

        q_flow = KeepTogether([q_banner, q_body_table, Spacer(1, 8)])
        story.append(q_flow)

    # Build the document with custom numbered canvas
    doc.build(story, canvasmaker=NumberedCanvas)
    return buffer.getvalue()
