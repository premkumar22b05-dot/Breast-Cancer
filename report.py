"""Phase 11: Automatic hospital-style PDF report generation.

Section order: report header -> patient identity -> medical profile ->
AI prediction result -> Grad-CAM explainability -> model info / performance ->
plain-language explanation of how the AI reached this result -> disclaimer.

Hardening notes (vs. the previous version):
  * All user-supplied text is XML-escaped before going into Paragraph(), so
    characters like <, > and & in names/addresses/symptoms no longer crash
    the PDF build (a common cause of HTTP 500 on the report route).
  * Table cells use Paragraph objects, so long values (address, etc.) wrap
    instead of overflowing the page.
  * date / datetime / Decimal / numpy values are formatted safely.
    A value of 0 is shown as "0", only None / "" / "nan" become "—".
  * Missing/unreadable images show a placeholder instead of crashing.
  * Images keep their aspect ratio instead of being squashed to 7x7 cm.
  * prediction / confidence / probabilities may be None or odd types.
  * The output filename is sanitised (no "/", ":", "—" etc. in file names).
  * model_info and performance_summary (previously accepted but ignored)
    are now rendered, and the disclaimer section is included.
"""
from __future__ import annotations

import datetime
import re
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Absolute path next to this file, so it matches app.py no matter which folder
# the server is started from.
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

NAVY = colors.HexColor("#0B3D66")
LIGHT_BLUE = colors.HexColor("#EAF2F8")
RED = colors.HexColor("#B00020")
GREEN = colors.HexColor("#1B5E20")
DASH = "\u2014"  # em dash, supported by the built-in Helvetica font


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def generate_patient_id() -> str:
    """Generates a short pseudo case/report ID, e.g. BC-20260929-A1B2."""
    today = datetime.date.today().strftime("%Y%m%d")
    return f"BC-{today}-{uuid.uuid4().hex[:4].upper()}"


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() in ("", "nan", "None", "NaN"):
        return True
    if isinstance(value, float) and value != value:  # NaN
        return True
    return False


def _fmt(value: Any) -> str:
    """Converts any value to a clean display string ('—' if empty)."""
    if _is_empty(value):
        return DASH
    if isinstance(value, datetime.datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, datetime.date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, (float, Decimal)):
        # 47.60 -> "47.6", 5.0 -> "5"
        return f"{float(value):.2f}".rstrip("0").rstrip(".")
    try:  # numpy scalars etc.
        if hasattr(value, "item"):
            return _fmt(value.item())
    except Exception:
        pass
    return str(value).strip()


def _safe(value: Any) -> str:
    """Display string that is safe to embed inside Paragraph markup."""
    return escape(_fmt(value))


def _to_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        result = float(value)
        return None if result != result else result
    except (TypeError, ValueError):
        return None


def _safe_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._")
    return cleaned or "report"


def _row(label: str, value: Any, cell_style: ParagraphStyle,
         label_style: ParagraphStyle) -> list:
    """(label, value) row using Paragraphs so text wraps and is escaped."""
    return [Paragraph(escape(label), label_style), Paragraph(_safe(value), cell_style)]


def _kv_table(rows: list, col_widths: list) -> Table:
    table = Table(rows, colWidths=col_widths)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def _image_or_placeholder(path: Optional[str], max_w: float, max_h: float,
                          placeholder_style: ParagraphStyle):
    """Aspect-ratio-preserving image, or a text placeholder if unreadable."""
    try:
        if not path or not Path(path).is_file():
            raise FileNotFoundError(path)
        iw, ih = ImageReader(str(path)).getSize()
        scale = min(max_w / iw, max_h / ih)
        return RLImage(str(path), width=iw * scale, height=ih * scale)
    except Exception:
        return Paragraph("Image not available", placeholder_style)


def _build_ai_explanation(prediction: Any, confidence: Optional[float]) -> str:
    """Plain-language explanation of how the model reached this result.

    Describes the architecture's reasoning pathway in general terms, tied to
    this specific prediction's class and confidence, without claiming the
    Grad-CAM heatmap itself proves any clinical finding.
    """
    pred = escape(_fmt(prediction))
    conf = f"{confidence:.2f}%" if confidence is not None else DASH
    return (
        "This result was produced by a four-stage image analysis pipeline. First, an "
        "EfficientNet-B3 network \u2014 pretrained on a large image dataset and fine-tuned on "
        "histopathology slides \u2014 extracted visual features from the uploaded image "
        "(textures, shapes, and cell-level patterns). Second, an attention module (CBAM) "
        "re-weighted these features to emphasize the regions and feature types most "
        "relevant to tissue classification. Third, a multi-scale context module (ASPP) "
        "combined information from several spatial scales at once, capturing both fine "
        "cellular detail and broader tissue-level structure. Fourth, a Vision Transformer "
        "used self-attention across the combined feature map to weigh how different "
        "regions of the image relate to one another before producing a final "
        "classification. Based on patterns learned from its training data, the network "
        f"classified this image as <b>{pred}</b> with a confidence of "
        f"<b>{conf}</b>. The Grad-CAM visualization shown above reflects this decision "
        "pathway: it highlights the regions of the image that most strongly "
        "influenced the score for the predicted class. A higher confidence value indicates "
        "the model's internal probability was more heavily weighted toward this class "
        "relative to the alternative; it does not by itself indicate diagnostic certainty. "
        "This process is a statistical pattern-match against previously seen histopathology "
        "images, not a clinical examination, and its output should be reviewed alongside "
        "proper pathological evaluation rather than relied upon independently."
    )


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def generate_pdf_report(
    original_image_path: str,
    gradcam_image_path: str,
    prediction: str,
    confidence: float,
    patient_id: Optional[str] = None,
    report_id: Optional[str] = None,
    probabilities: Optional[dict] = None,
    patient_info: Optional[dict] = None,
    model_info: Optional[dict] = None,
    performance_summary: Optional[dict] = None,
) -> str:
    """Builds the hospital-style PDF report and returns the output file path.

    patient_info may include any of: name, age, dob, gender, contact_number,
    email, address, blood_group, height_cm, weight_kg, bmi, bmi_category,
    family_history, current_symptoms, vaccination_history, clinical_notes,
    patient_id. Only keys that are present and non-empty are shown — nothing
    is invented or inferred if a field is missing.

    model_info / performance_summary: optional dicts of {label: value}
    (e.g. {"Architecture": "EfficientNet-B3 + CBAM + ASPP + ViT"},
    {"Accuracy": "98.2%", "AUC": 0.991}). Rendered as simple tables.
    """
    patient_info = dict(patient_info or {})
    report_id = report_id or generate_patient_id()
    patient_id = patient_id or patient_info.get("patient_id") or DASH
    now = datetime.datetime.now()

    confidence_val = _to_float(confidence)
    prediction_text = _fmt(prediction)

    # One file per report (patient + report ID) so a new analysis never
    # overwrites an older report, and each record points at its own PDF.
    output_path = REPORTS_DIR / f"{_safe_filename(patient_id)}_{_safe_filename(report_id)}_report.pdf"

    # ---------------------------- styles --------------------------------- #
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleStyle", parent=styles["Title"], textColor=NAVY)
    header_style = ParagraphStyle("HeaderStyle", parent=styles["Heading2"], textColor=NAVY)
    normal = styles["Normal"]
    body_style = ParagraphStyle("BodyStyle", parent=normal, fontSize=9.5, leading=13)
    cell_style = ParagraphStyle("CellStyle", parent=normal, fontSize=9, leading=12)
    label_style = ParagraphStyle("LabelStyle", parent=cell_style, fontName="Helvetica-Bold")
    caption_style = ParagraphStyle("CaptionStyle", parent=normal, fontSize=9, alignment=1)
    disclaimer_style = ParagraphStyle(
        "DisclaimerStyle", parent=normal, fontSize=8.5, leading=11.5,
        textColor=colors.HexColor("#444444"),
    )

    doc = SimpleDocTemplate(
        str(output_path), pagesize=A4,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
        title="BreastCancerAI Diagnostic Report", author="BreastCancerAI",
    )
    story: list = []
    row = lambda label, value: _row(label, value, cell_style, label_style)  # noqa: E731

    # 1. Header ------------------------------------------------------------
    story.append(Paragraph("BreastCancerAI Diagnostic Report", title_style))
    story.append(Paragraph("Explainable AI-Assisted Histopathology Analysis", styles["Italic"]))
    story.append(Spacer(1, 0.5 * cm))
    story.append(_kv_table(
        [
            row("Report ID", report_id),
            row("Case / Patient ID", patient_id),
            row("Date", now.strftime("%Y-%m-%d")),
            row("Time", now.strftime("%H:%M:%S")),
        ],
        [6 * cm, 9 * cm],
    ))
    story.append(Spacer(1, 0.7 * cm))

    # 2. Patient identity --------------------------------------------------
    story.append(Paragraph("Patient Information", header_style))
    story.append(_kv_table(
        [
            row("Patient Name", patient_info.get("name")),
            row("Patient ID", patient_id),
            row("Date of Birth", patient_info.get("dob")),
            row("Age", patient_info.get("age")),
            row("Gender", patient_info.get("gender")),
            row("Contact Number", patient_info.get("contact_number")),
            row("Email", patient_info.get("email")),
            row("Address", patient_info.get("address")),
        ],
        [5.5 * cm, 9.5 * cm],
    ))
    story.append(Spacer(1, 0.6 * cm))

    # 3. Medical profile ---------------------------------------------------
    bmi = patient_info.get("bmi")
    bmi_category = patient_info.get("bmi_category")
    if not _is_empty(bmi) and not _is_empty(bmi_category):
        bmi_display = f"{_fmt(bmi)} ({_fmt(bmi_category)})"
    else:
        bmi_display = bmi

    story.append(Paragraph("Medical Profile", header_style))
    story.append(_kv_table(
        [
            row("Blood Group", patient_info.get("blood_group")),
            row("Height (cm)", patient_info.get("height_cm")),
            row("Weight (kg)", patient_info.get("weight_kg")),
            row("BMI", bmi_display),
        ],
        [5.5 * cm, 9.5 * cm],
    ))
    story.append(Spacer(1, 0.4 * cm))

    for label, key in [
        ("Family Medical History", "family_history"),
        ("Current Symptoms", "current_symptoms"),
        ("Vaccination History", "vaccination_history"),
        ("Clinical Notes", "clinical_notes"),
    ]:
        value = patient_info.get(key)
        if not _is_empty(value):
            story.append(Paragraph(f"<b>{escape(label)}:</b> {_safe(value)}", body_style))
            story.append(Spacer(1, 0.15 * cm))
    story.append(Spacer(1, 0.4 * cm))

    # 4. AI prediction result ----------------------------------------------
    story.append(Paragraph("AI Prediction Result", header_style))
    color = RED if prediction_text.lower() == "malignant" else GREEN
    result_style = ParagraphStyle("ResultStyle", parent=normal, textColor=color,
                                  fontSize=16, leading=20, spaceAfter=6)
    story.append(Paragraph(f"<b>{escape(prediction_text)}</b>", result_style))
    conf_text = f"{confidence_val:.2f}%" if confidence_val is not None else DASH
    story.append(Paragraph(f"Confidence: <b>{conf_text}</b>", normal))
    story.append(Spacer(1, 0.3 * cm))

    if probabilities:
        header_cell = ParagraphStyle("ProbHead", parent=cell_style,
                                     fontName="Helvetica-Bold", textColor=colors.white)
        prob_rows = [[Paragraph("Class", header_cell), Paragraph("Probability", header_cell)]]
        for cls, val in dict(probabilities).items():
            num = _to_float(val)
            prob_rows.append([
                Paragraph(escape(str(cls)), cell_style),
                Paragraph(f"{num:.2f}%" if num is not None else DASH, cell_style),
            ])
        prob_table = Table(prob_rows, colWidths=[7 * cm, 8 * cm])
        prob_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(prob_table)
    story.append(Spacer(1, 0.7 * cm))

    # 5. Explainable AI - Grad-CAM -----------------------------------------
    story.append(Paragraph("Explainable AI Analysis (Grad-CAM)", header_style))
    images_table = Table(
        [
            [
                _image_or_placeholder(original_image_path, 7 * cm, 7 * cm, caption_style),
                _image_or_placeholder(gradcam_image_path, 7 * cm, 7 * cm, caption_style),
            ],
            [
                Paragraph("Original Image", caption_style),
                Paragraph("Grad-CAM Overlay (activated regions)", caption_style),
            ],
        ],
        colWidths=[7.5 * cm, 7.5 * cm],
    )
    images_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                      ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    story.append(KeepTogether([images_table]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        "Legend: red/yellow indicates higher activation, green indicates moderate "
        "activation, and blue indicates lower activation. Grad-CAM highlights image "
        "regions that contributed more strongly to the model's prediction; it represents "
        "model attention, not a clinical finding on its own.",
        body_style,
    ))
    story.append(Spacer(1, 0.7 * cm))

    # 6. Model info / performance -------------------------------------------
    if model_info:
        story.append(Paragraph("Model Information", header_style))
        story.append(_kv_table([row(str(k), v) for k, v in dict(model_info).items()],
                               [5.5 * cm, 9.5 * cm]))
        story.append(Spacer(1, 0.5 * cm))
    if performance_summary:
        story.append(Paragraph("Model Performance Summary", header_style))
        story.append(_kv_table([row(str(k), v) for k, v in dict(performance_summary).items()],
                               [5.5 * cm, 9.5 * cm]))
        story.append(Spacer(1, 0.5 * cm))

    # 7. How the AI reached this result -------------------------------------
    story.append(Paragraph("How the AI Reached This Result", header_style))
    story.append(Paragraph(_build_ai_explanation(prediction, confidence_val), body_style))
    story.append(Spacer(1, 0.6 * cm))
    # 8. Disclaimer ---------------------------------------------------------
    story.append(Paragraph("Disclaimer", header_style))
    story.append(Paragraph(
        "This report is generated by an AI-assisted decision-support tool for research "
        "and educational purposes. It is not a medical diagnosis and must not replace "
        "examination, interpretation, or sign-off by a qualified pathologist or "
        "physician. Any clinical decision should be based on a complete professional "
        "evaluation of the patient.",
        disclaimer_style,
    ))

    doc.build(story)
    return str(output_path)


if __name__ == "__main__":
    print("Run this module from app.py or predict.py after generating Grad-CAM images.")