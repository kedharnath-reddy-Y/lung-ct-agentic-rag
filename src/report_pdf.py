"""Printable research result from the same state shown in Streamlit."""
from io import BytesIO
from src.rag.presentation import interpret_result, source_name
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = "#162E43"
TEAL = "#086E72"


def make_pdf(result, image_bytes):
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, leftMargin=40, rightMargin=40,
                            topMargin=40, bottomMargin=46, title="Lung CT research review")
    story = []
    prediction = result["prediction"]

    def line(text, size=10, color=INK, bold=False):
        style = ParagraphStyle("text", fontName="Helvetica-Bold" if bold else "Helvetica",
                               fontSize=size, leading=size * 1.35, textColor=colors.HexColor(color),
                               spaceAfter=6, keepWithNext=bold)
        story.append(Paragraph(text, style))

    line("LUNG CT   /   RESEARCH REVIEW", 11, TEAL, True)
    line("Inconclusive result" if result["needs_escalation"] else "Model output", 24, INK, True)
    line(escape(interpret_result(result)))
    if result["needs_escalation"]:
        line(escape(result["escalation_reason"]), 11, "#9A480B", True)

    pictures = [Image(BytesIO(image_bytes), width=237, height=165, kind="proportional")]
    captions = ["Input slice"]
    if "Grad-CAM" in result["views"]:
        pictures.append(Image(BytesIO(result["views"]["Grad-CAM"]), width=237, height=165, kind="proportional"))
        captions.append("Grad-CAM · model attention")
    table = Table([pictures, captions], colWidths=[502 / len(pictures)] * len(pictures))
    table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#101D29")),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.extend([table, Spacer(1, 10)])
    if result.get("dicom_input"):
        line("Experimental DICOM conversion. Only PNG and JPEG exports were used for training.")
    if prediction["has_heat"]:
        line("Grad-CAM shows what influenced the model score. It cannot outline a tumor.")
    line("Class scores", 14, INK, True)
    scores = sorted(prediction["probabilities"].items(), key=lambda pair: -pair[1])
    rows = [[name, f"{score:.2%}"] for name, score in scores]
    table = Table(rows, colWidths=[395, 107], rowHeights=21)
    table.setStyle(TableStyle([("ALIGN", (1, 0), (1, -1), "RIGHT"),
                               ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor("#EDF5F5"), colors.white]),
                               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
    story.extend([table, Spacer(1, 12)])
    line("Explanation and evidence", 14, INK, True)
    line("References give general background and cannot confirm an image classification.")
    line(escape(result.get("clinical_reasoning") or "No reference available.").replace("\n", "<br/>"))
    line(escape(result.get("verification_notes") or ""), 9, TEAL)
    sources = {}
    for i, source in enumerate(result.get("retrieved_evidence", []), 1):
        if result.get("classification") and not any(f["citation"] == i for f in result.get("reference_facts", [])):
            continue
        sources.setdefault((source_name(source), source["url"]), []).append(str(i))
    for (title, url), numbers in sources.items():
        refs = ", ".join(numbers)
        line(f'<link href="{escape(url)}">{escape(title)} · Open source for passages {refs}</link>', 10, TEAL)


    def footer(canvas, document):
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(colors.HexColor(INK))
        canvas.drawString(40, 24, "Research use only  ·  Single image  ·  Requires expert review")
        canvas.drawRightString(555, 24, str(document.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()
