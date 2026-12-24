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
        line("Expert review required. The model is uncertain about this image.", 11, "#9A480B", True)

    pictures = [Image(source, width=237, height=165, kind="proportional")
                for source in (BytesIO(image_bytes), BytesIO(result["views"]["Grad-CAM"]) if "views" in result else result["grad_cam_path"])]
    table = Table([pictures, ["Input slice", "Grad-CAM · model attention"]], colWidths=[251, 251])
    table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#101D29")),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.extend([table, Spacer(1, 10)])
    if result.get("dicom_input"):
        line("Experimental DICOM conversion. Only PNG and JPEG exports were used for training.")
    if prediction.get("has_heat") is False:
        line("No positive Grad-CAM signal. The original image is repeated.")
    line("Class scores", 14, INK, True)
    scores = sorted(prediction["probabilities"].items(), key=lambda pair: -pair[1])
    rows = [[name, f"{score:.2%}"] for name, score in scores]
    table = Table(rows, colWidths=[395, 107], rowHeights=21)
    table.setStyle(TableStyle([("ALIGN", (1, 0), (1, -1), "RIGHT"),
                               ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor("#EDF5F5"), colors.white]),
                               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
    story.extend([table, Spacer(1, 12)])
    line("Understanding the label", 14, INK, True)
    line("These sources describe the model’s top class. They cannot confirm the image classification.")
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


def make_slice_pdf(result):
    """Printable V5 report. Use only rendered pixels, never DICOM metadata."""
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, leftMargin=36, rightMargin=36,
                            topMargin=34, bottomMargin=36, title="V5 | CT slice review")
    p = result["prediction"]
    story = []

    def line(text, size=11, bold=False, color=INK):
        style = ParagraphStyle("slice", fontName="Helvetica-Bold" if bold else "Helvetica",
                               textColor=colors.HexColor(color), fontSize=size, leading=size * 1.27,
                               spaceAfter=7)
        story.append(Paragraph(escape(text), style))

    line("THORACIC IMAGING    /    V5     +     SINGLE SLICE", 10, True, TEAL)
    line("Slice flagged for review" if p["flagged"] else "Slice below cutoff", 23, True)
    line(f"Model score {p['score']:.3f}     /     Cutoff {p['cutoff']:.2f}     /     "
         f"Five-view range {p['low']:.3f} to {p['high']:.3f}", 12, True, TEAL)
    line(result["interpretation"])
    pictures = [Image(BytesIO(result["views"][name]), width=241, height=241)
                for name in ("Original", "Combined")]
    table = Table([pictures, ["Original slice", "Combined localization"]], colWidths=[253,253])
    table.setStyle(TableStyle([("ALIGN", (0,0), (-1,-1), "CENTER"),
                               ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#061720"))]))
    story.extend([table, Spacer(1, 8)])
    line("Warm colors show shift-averaged Grad-CAM. Cyan outlines the predicted region. "
         "The yellow dot marks the interior of its largest component.", 10)
    if p["marker"] is None:
        line("No predicted region exceeded the mask threshold. No marker was drawn.", 10)
    if p["peak"] is None:
        line("No positive Grad-CAM activation.", 10)
    if result["needs_escalation"]:
        line(result["escalation_reason"], 11, True, "#A34918")
    line("Screening background", 14, True)
    line(result["clinical_reasoning"])
    for fact in result["reference_facts"]:
        source = result["retrieved_evidence"][fact["citation"]-1]
        story.append(Paragraph(f'<link href="{escape(source["url"])}">[{fact["citation"]}] '
                               f'{escape(source_name(source))}</link>',
                               ParagraphStyle("url", textColor=colors.HexColor(TEAL), spaceAfter=8)))
    line("These sources describe general screening and cannot confirm a finding on this image.", 10)
    line("Research use only. A specialist must review the complete scan.", 11, True)
    doc.build(story)
    return output.getvalue()
