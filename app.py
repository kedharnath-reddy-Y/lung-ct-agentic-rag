import base64
import json
import os
from threading import Lock

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import cv2
import numpy as np

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    import sys
    from streamlit.web import cli

    sys.argv = ["streamlit", "run", __file__, "--server.address=127.0.0.1", *sys.argv[1:]]
    sys.exit(cli.main())

from src.agents.supervisor_graph import reference_pipeline
from src.agents.slice_workflow import EXPORT_WARNING, build_slice_graph, png
from src.locator_v5 import ASSETS

from src.report_pdf import make_slice_pdf
from src.rag.build import CORPUS
from src.rag.presentation import show_explanation

st.set_page_config(page_title="Lung CT review", layout="wide")
from src.rag.models import install
from src.rag.search import build_index

def configure_groq():
    # Streamlit exports root secrets as environment variables. Also support
    # a named [groq] section. Never display the secret mapping or put it in state.
    try:
        nested = st.secrets.get("groq", {})
        key = st.secrets.get("GROQ_API_KEY") or nested.get("GROQ_API_KEY") or nested.get("api_key")
        model = st.secrets.get("RAG_MODEL") or nested.get("RAG_MODEL") or nested.get("model")
    except FileNotFoundError:
        key = model = None
    key = str(key or os.getenv("GROQ_API_KEY", "")).strip()
    if key:
        os.environ["GROQ_API_KEY"] = key
        os.environ["RAG_MODEL"] = str(model or os.getenv("RAG_MODEL") or "openai/gpt-oss-20b").strip()


configure_groq()
assets = Path(__file__).resolve().parent / "src" / "frontend"
icon = base64.b64encode((assets / "lungs.svg").read_bytes()).decode()

with st.container(horizontal=True, vertical_alignment="center", key="masthead"):
    with st.container():
        st.html(f"""
        <div class="brand">
          <img alt="" src="data:image/svg+xml;base64,{icon}">
          <div><small>THORACIC IMAGING　 /　 V5</small><h1>Lung CT review</h1></div>
        </div>""")
    dark = st.toggle("Dark mode", value=True, key="dark_mode")

theme = "dark" if dark else "light"
st.html(f'<style>{(assets / "spectrum.css").read_text()}</style><span id="ct-{theme}" hidden></span>')


@st.cache_resource
def workflow_lock():
    # Limit concurrent CPU inference on the laptop.
    return Lock()


@st.cache_resource(show_spinner="Preparing reference models…")
def prepare_references():
    # Streamlit caches successful calls. Let a failed download retry on the next search.
    with workflow_lock():
        install()
        build_index.cache_clear()


scan, library = st.tabs([":material/radiology: Image review", ":material/menu_book: References"])


with library:
    st.subheader("Reference library")
    st.caption("Search general topics only. Configured AI providers may receive your search text.")
    if CORPUS.exists():
        try:
            documents = json.loads(CORPUS.read_text())
        except (ValueError, OSError):
            documents = []
            st.warning("The local reference library could not be read.")
        pages = {doc["url"].split("#")[0] for doc in documents}
        st.caption(f"{len(documents)} passages · {len(pages)} source pages · NCI and USPSTF")
    with st.form("references"):
        query = st.text_input("Search NCI and USPSTF references", placeholder="Try squamous cell carcinoma")
        submitted = st.form_submit_button("Search")
    if submitted:
        st.session_state.pop("reference_answer", None)
    if submitted and query.strip():
        try:
            prepare_references()
        except OSError:
            st.warning("Some reference models are unavailable. Search may use keyword matching and direct quotes.")
        answer = reference_pipeline.invoke({"topic": query.strip(), "agent_trace": []})
        st.session_state.reference_answer = answer
    if "reference_answer" in st.session_state:
        answer = st.session_state.reference_answer
        with st.expander("Reference workflow"):
            for step in answer["agent_trace"]:
                mode = step.get("mode") or step.get("reason") or ""
                st.write(f"**{step['agent'].title()}** · {step['status']} {mode}")
        if answer["retrieved_evidence"]:
            show_explanation(answer)
        elif answer["agent_trace"][0]["status"] == "INDEX_ERROR":
            st.error("Reference index unavailable.")
        else:
            st.info("No matching passages found.")


EXAMPLES = ["LUNG1-137  /  Slice 1", "LUNG1-137  /  Slice 2",
            "LUNG1-004  /  Slice 1", "LUNG1-004  /  Slice 2",
            "LUNG1-004  /  Slice 3", "LUNG1-004  /  Slice 4"]


@st.cache_resource(show_spinner=False)
def supervised_pipeline():
    workflow = build_slice_graph()
    edges = {(edge.source, edge.target) for edge in workflow.get_graph().edges}
    workers = ("preprocessing", "classifier", "uncertainty_gate", "retrieval",
               "reasoning", "verifier", "report")
    if not all((name, "supervisor") in edges and ("supervisor", name) in edges
               for name in workers):
        raise RuntimeError("The V5 global supervisor graph is incomplete.")
    print("V5 global supervisor loaded. Verified all seven worker routes.", flush=True)
    return workflow


def clear_review():
    st.session_state.pop("slice_result", None)


def analyze(example=None, **upload):
    with workflow_lock():
        state = supervised_pipeline().invoke({"example": example, **upload})
        if state.get("prediction"):
            state["pdf"] = make_slice_pdf(state)
        return state


def image_tag(data, title):
    encoded = base64.b64encode(data).decode("ascii")
    return f'<img alt="{title}" src="data:image/png;base64,{encoded}">'


def demo_reference(result, index):
    # Display only after prediction. The reference never enters the graph.
    with np.load(ASSETS / "examples.npz", allow_pickle=False) as archive:
        target = archive["reference"][index].astype("uint8")
    canvas = cv2.cvtColor(result["image"], cv2.COLOR_GRAY2RGB)
    contours, _ = cv2.findContours(target, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (70, 248, 144), 1, cv2.LINE_AA)
    left, right = st.columns([1, 2])
    left.image(png(canvas), width="stretch")
    right.markdown("**Expert annotation · LUNG1**")
    if target.any():
        right.write("Green shows the expert’s primary tumor contour.")
        for label, key in [("Mask marker", "marker"), ("Grad-CAM peak", "peak")]:
            point = result["prediction"][key]
            status = "Absent" if point is None else ("Inside" if target[point] else "Outside")
            right.write(f"{label} · {status}")
    else:
        right.write("The expert primary tumor annotation was empty on this slice.")
    right.caption("This reference was withheld from prediction. The public CT slices and contours "
                  "were windowed or resized to 320 × 320 for this noncommercial demonstration.")
    st.caption("Aerts HJWL, Wee L, Rios Velazquez E, Leijenaar RTH, Parmar C, Grossmann P, "
               "Carvalho S, Bussink J, Monshouwer R, Haibe-Kains B, Rietveld D, Hoebers F, "
               "Rietbergen MM, Leemans CR, Dekker A, Quackenbush J, Gillies RJ, Lambin P (2014). "
               "[Data From NSCLC-Radiomics, version 4](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI). "
               "The Cancer Imaging Archive · [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/).")


def show_review(result):
    p = result["prediction"]
    label = "Flagged for review" if p["flagged"] else "Below cutoff"
    status = "Review required" if result["needs_escalation"] else "Stable across shifts"
    marker = "Present" if p["marker"] is not None else "Absent"
    st.html(f"""
    <section class="v5-summary">
      <div><small>SLICE DECISION</small><strong>{label}</strong></div>
      <div><small>MODEL SCORE</small><strong>{p['score']:.3f} <em>/ 1</em></strong></div>
      <div><small>CUTOFF</small><strong>{p['cutoff']:.2f}</strong></div>
      <div><small>FIVE VIEWS</small><strong>{p['low']:.3f} – {p['high']:.3f}</strong></div>
    </section>""")
    if result["needs_escalation"]:
        st.warning(result["escalation_reason"])
    views = result["views"]
    title, controls = st.columns([1, 1], vertical_alignment="center")
    title.subheader("Slice localization", anchor=False)
    mode = controls.segmented_control("Overlay", ["Combined", "Grad-CAM", "Mask"],
                                      default="Combined", label_visibility="collapsed",
                                      width="stretch", key="layers") or "Combined"
    input_label = "Unverified export" if result.get("is_export") else "Axial"
    st.html(f"""
    <div class="v5-pair">
      <figure><figcaption>01　 INPUT CT <span>{input_label}</span></figcaption>
        {image_tag(views['Original'], 'Original CT')}</figure>
      <figure><figcaption>02　 LOCALIZATION <span>{mode}</span></figcaption>
        {image_tag(views[mode], mode)}</figure>
    </div>
    <div class="v5-legend"><span><i class="hot"></i>Shift-averaged Grad-CAM</span>
      <span><i class="rim"></i>Predicted outline</span><span><i class="dot"></i>Mask marker</span></div>""")
    if p["marker"] is None:
        st.caption("No predicted region reached the mask cutoff. No marker is shown.")
    if p["peak"] is None:
        st.caption("Grad-CAM found no positive activation on this slice.")
    st.write(result["interpretation"])
    with st.expander("How to read the prediction"):
        st.write(f"{status} · Mask marker {marker.lower()} · Mask cutoff {p['mask_cutoff']:.2f}")
        st.write("The original slice determines the score. Four small shifts test whether the "
                 "decision changes. Warm colors show average positive evidence across the five views.")
        st.write("The separate segmentation model output supplies the cyan outline. The yellow dot "
                 "marks the deepest interior point of its largest region. Neither overlay confirms a tumor.")
        if result.get("is_export"):
            st.caption("V5 performance on PNG/JPG uploads has not been validated.")
        else:
            st.caption("V5 · ResNet18 + ResNet34 · LUNG1 and NSCLC Radiogenomics. "
                       "The selected internal test slices scored 86.0% accuracy. "
                       "On 31 external RIDER patients the slice accuracy was 75.8%.")
    if result.get("example") is not None:
        with st.expander("Compare with expert annotation"):
            demo_reference(result, result["example"])
    st.subheader("Reference evidence", anchor=False)
    show_explanation(result)
    with st.expander("Agent trace"):
        st.caption(f"Global supervisor · {len(result['attempts'])} agents · "
                   f"{sum(n - 1 for n in result['attempts'].values())} repeated steps")
        for step in result["agent_trace"]:
            st.markdown(f"**{step['agent'].replace('_',' ').title()}** · {step['status']}")
            if step.get("reason") or step.get("mode"):
                st.caption(step.get("reason") or step["mode"])
    for col, (title, data, filename, mime) in zip(st.columns(3), [
        ("Download PDF", result["pdf"], "V5-review.pdf", "application/pdf"),
        ("Combined overlay", views["Combined"], "V5-overlay.png", "image/png"),
        ("Text report", result["final_report"], "V5-review.txt", "text/plain")
    ]):
        col.download_button(title, data, filename, mime, width="stretch", on_click="ignore")


with scan:
    # After a hot reload, discard a result produced by the previous graph.
    if "slice_result" in st.session_state and "decisions" not in st.session_state.slice_result:
        clear_review()
    st.caption("Research only · One slice cannot establish a diagnosis. A specialist must review the full scan.")
    source, entry = st.columns([2, 3], vertical_alignment="top")
    mode = source.segmented_control("Image source", ["Examples", "Upload CT"],
                                    default="Examples", on_change=clear_review, width="stretch")
    demo = mode != "Upload CT"
    if demo:
        index = entry.selectbox("Held-out CT slice", range(len(EXAMPLES)), format_func=EXAMPLES.__getitem__,
                                on_change=clear_review)
        start = "slice_result" not in st.session_state
    else:
        upload = entry.file_uploader("Single axial CT slice · DICOM preferred",
                                     type=["dcm", "dicom", "png", "jpg", "jpeg"], on_change=clear_review)
        source.caption("Remove identifiers and labels. For PNG/JPG use a full lung-window CT slice "
                       "without overlays. Image type cannot be verified.")
        exported = upload is not None and upload.name.lower().endswith((".png", ".jpg", ".jpeg"))
        start = source.button("Analyze slice", type="primary", disabled=upload is None, width="stretch")
    if start:
        clear_review()
        try:
            with st.spinner("Running V5, checking the overlays and verifying sources…"):
                if demo:
                    st.session_state.slice_result = analyze(index)
                else:
                    key = "export_bytes" if exported else "dicom"
                    st.session_state.slice_result = analyze(**{key: upload.getvalue()})
        except (OSError, RuntimeError, ValueError) as exc:
            st.error("V5 analysis could not finish. Check the saved checkpoint and local reference files.")
            st.caption(type(exc).__name__)
    if not demo and exported and not st.session_state.get("slice_result", {}).get("prediction"):
        entry.warning(EXPORT_WARNING)
    if "slice_result" in st.session_state:
        result = st.session_state.slice_result
        if result.get("prediction"):
            show_review(result)
        else:
            st.error(result["error"])
