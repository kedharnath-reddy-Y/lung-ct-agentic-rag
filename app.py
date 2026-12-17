import base64
import json
import os
from threading import Lock

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    import sys
    from streamlit.web import cli

    sys.argv = ["streamlit", "run", __file__, "--server.address=127.0.0.1", *sys.argv[1:]]
    sys.exit(cli.main())

from src.agents.supervisor_graph import reference_pipeline, run_diagnostic_pipeline

from src.report_pdf import make_pdf
from src.rag.build import CORPUS

st.set_page_config(page_title="Lung CT research", layout="wide")
from src.rag.models import install

assets = Path(__file__).with_name("frontend")
icon = base64.b64encode((assets / "lungs.svg").read_bytes()).decode()

with st.container(horizontal=True, vertical_alignment="center", key="masthead"):
    with st.container():
        st.html(f"""
        <div class="brand">
          <img alt="" src="data:image/svg+xml;base64,{icon}">
          <div><small>THORACIC IMAGING</small><h1>Lung CT research</h1></div>
        </div>""")
    dark = st.toggle("Dark mode", value=True, key="dark_mode")

theme = "dark" if dark else "light"
st.html(f'<style>{(assets / "spectrum.css").read_text()}</style><span id="ct-{theme}" hidden></span>')


@st.cache_resource
def workflow_lock():
    # Grad-CAM registers hooks on the shared classifier.
    return Lock()


@st.cache_resource(show_spinner="Preparing reference models…")
def prepare_references():
    try:
        install()
        return True
    except OSError:
        return False


def analyze(upload):
    with workflow_lock(), NamedTemporaryFile(suffix=Path(upload.name).suffix) as image:
        image.write(upload.getvalue())
        image.flush()
        result = run_diagnostic_pipeline(image.name)
        if result.get("prediction"):
            overlay = Path(result["grad_cam_path"])
            try:
                result["overlay"] = overlay.read_bytes()
                result["pdf"] = make_pdf(result, upload.getvalue())
            finally:
                overlay.unlink(missing_ok=True)
                for step in result["agent_trace"]:
                    if step.get("report_saved_to"):
                        Path(step["report_saved_to"]).unlink(missing_ok=True)
        return result



scan, library = st.tabs([":material/radiology: Image review", ":material/menu_book: References"])


def reasoning_mode(result):
    return next((step["mode"] for step in reversed(result["agent_trace"])
                 if step["agent"] == "reasoning"), "No explanation")


def show_sources(documents):
    pages = {doc["url"].split("#")[0] for doc in documents}
    st.caption(f"{len(documents)} retrieved passages · {len(pages)} distinct source page(s)")
    for number, doc in enumerate(documents, 1):
        with st.expander(f"[{number}] {doc['source']} · {doc['text'][:48]}…"):
            st.write(doc["text"])
            st.link_button("Open original source", doc["url"])


with library:
    st.subheader("Reference library")
    st.caption("Search general topics only. Configured AI providers may receive your search text.")
    if CORPUS.exists():
        documents = json.loads(CORPUS.read_text())
        pages = {doc["url"].split("#")[0] for doc in documents}
        st.caption(f"{len(documents)} passages · {len(pages)} source pages · NCI and USPSTF")
    with st.form("references"):
        query = st.text_input("Search NCI and USPSTF references", placeholder="Try squamous cell carcinoma")
        submitted = st.form_submit_button("Search")
    if submitted:
        st.session_state.pop("reference_answer", None)
    if submitted and query.strip():
        if not prepare_references():
            st.warning("Some reference models are unavailable. Search may use keyword matching and direct quotes.")
        answer = reference_pipeline.invoke({"topic": query.strip(), "agent_trace": []})
        st.session_state.reference_answer = answer
    if "reference_answer" in st.session_state:
        answer = st.session_state.reference_answer
        if answer["retrieved_evidence"]:
            st.text(answer["clinical_reasoning"])
            st.caption(answer["verification_notes"] + " · " + reasoning_mode(answer))
            show_sources(answer["retrieved_evidence"])
        elif answer["agent_trace"][0]["status"] == "INDEX_ERROR":
            st.error("Reference index unavailable.")
        else:
            st.info("No matching passages found.")


with scan:
    reviewing = bool(st.session_state.get("result", {}).get("prediction"))
    with st.expander("Change image" if reviewing else "New analysis", expanded=not reviewing):
        entry, guide = st.columns([3, 2], gap="medium")
        with entry.container():
            st.subheader("Upload a chest CT", anchor=False)
            st.caption("Use one de-identified axial slice. Remove names, IDs and embedded labels.")
            upload = st.file_uploader("Choose a CT image", type=["png", "jpg", "jpeg"],
                                      on_change=lambda: st.session_state.pop("result", None))
            start = st.button("Analyze image", type="primary", icon=":material/radiology:",
                              width="stretch", disabled=upload is None)
        with guide.container(key="guide"):
            st.subheader("How it works", anchor=False)
            st.markdown("**01　Check the slice**  \nScreen image quality and CT appearance.")
            st.markdown("**02　Compare four classes**  \nResNet-50 scores the slice and flags uncertainty.")
            st.markdown("**03　Review the evidence**  \nLangGraph agents retrieve and check sources for your report.")
    st.caption("Research use only · Single CT image · All results require expert review")
    if start:
        if not prepare_references():
            st.warning("Some reference models are unavailable. Results may use direct quotes.")
        with st.spinner("Checking the image, running ResNet-50 and verifying references…"):
            st.session_state.result = analyze(upload)
        st.rerun()
    if upload and "result" in st.session_state:
        result = st.session_state.result
        prediction = result.get("prediction")
        if not prediction:
            st.error(result.get("error") or result["preprocessing_notes"])
        else:
            st.subheader("Side-by-side review", anchor=False)
            if result["needs_escalation"]:
                st.warning("**Inconclusive result · Expert review required**  \n" + result["escalation_reason"])
            original, overlay = st.columns(2)
            with original.container(key="original"):
                st.html('<div class="scan-title">AXIAL CT <b>Original</b></div>')
                st.image(upload.getvalue(), width="stretch")
            with overlay.container(key="overlay"):
                st.html('<div class="scan-title">MODEL ATTENTION <b>Grad-CAM</b></div>')
                st.image(result["overlay"], width="stretch")
            st.caption("Grad-CAM highlights regions that influenced the model score.")
            with st.container(key="scores"):
                summary, bars = st.columns(2, gap="medium")
                with summary:
                    st.html(f'<div class="score"><small>RESNET-50 · TOP SCORE</small>'
                            f'<strong>{prediction["confidence"]:.1%}</strong></div>')
                    st.subheader(prediction["predicted_label"], anchor=False)
                    st.write("Model uncertainty · " + result["risk_level"].title())
                with bars:
                    for label, score in sorted(prediction["probabilities"].items(), key=lambda pair: -pair[1]):
                        st.progress(float(score), text=f"{label} · {score:.2%}")
                    st.caption(f"Top two separated by {prediction['margin'] * 100:.1f} percentage points")
            st.caption("Scores describe model output. They do not estimate a patient’s cancer risk.")
            if result.get("clinical_reasoning"):
                st.subheader("Reference background")
                st.caption("Background on the top class only. These sources cannot confirm the classification.")
                st.info(result["clinical_reasoning"])
                mode = reasoning_mode(result)
                st.caption(result["verification_notes"] + " · " + mode)
                show_sources(result["retrieved_evidence"])

            with st.expander("Agent trace"):
                for step in result["agent_trace"]:
                    st.write(f"**{step['agent'].replace('_', ' ').title()}** · {step['status']}")
                    if step.get("reason"):
                        st.caption(step["reason"])
            pdf, report = st.columns(2)
            pdf.download_button("Download PDF", result["pdf"],
                               "lung-ct-review.pdf", "application/pdf", on_click="ignore")
            report.download_button("Download report", result["final_report"], "report.txt",
                               on_click="ignore")
