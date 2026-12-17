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

icon = base64.b64encode(Path(__file__).with_name("frontend").joinpath("lungs.svg").read_bytes()).decode()
st.html("""
<style>
.block-container {max-width:1160px;padding-top:4rem}
.ct-hero {background:radial-gradient(circle at 93% 50%,#167776,#10374a 44%,#0b253a);
 color:white;padding:30px 34px;border-radius:22px;position:relative;overflow:hidden}
.ct-hero small {font:bold 12px monospace;letter-spacing:2px;color:#88edda}
.ct-hero h1 {font-size:clamp(30px,4vw,46px);color:white;margin:0!important;padding:12px 0!important;letter-spacing:-1.5px}
.ct-hero img {position:absolute;right:4%;top:0;height:100%;width:200px}
@media(max-width:800px){.ct-hero img{display:none}.ct-hero{padding:22px}}
[data-testid="stVerticalBlockBorderWrapper"] {background:white}
</style>
<div class="ct-hero">
<small>THORACIC IMAGING &nbsp; / &nbsp; RESEARCH PROTOTYPE</small>
<h1>Lung CT research</h1>
Compare model scores, inspect Grad-CAM and explore cited evidence.
<img alt="" src="data:image/svg+xml;base64,LUNG_ICON"></div>
""".replace("LUNG_ICON", icon))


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



scan, library = st.tabs(["Analyze image", "Search references"])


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
    if submitted and query.strip():
        if not prepare_references():
            st.warning("Some reference models are unavailable. Search may use keyword matching and direct quotes.")
        answer = reference_pipeline.invoke({"topic": query.strip(), "agent_trace": []})
        if answer["retrieved_evidence"]:
            st.text(answer["clinical_reasoning"])
            st.caption(answer["verification_notes"] + " · " + reasoning_mode(answer))
            show_sources(answer["retrieved_evidence"])
        elif answer["agent_trace"][0]["status"] == "INDEX_ERROR":
            st.error("Reference index unavailable.")
        else:
            st.info("No matching passages found.")


with scan:
    entry, guide = st.columns([3, 2], gap="medium")
    with entry.container(border=True):
        st.subheader("Upload a chest CT", anchor=False)
        st.caption("Use one de-identified axial slice. Remove names, IDs and embedded labels.")
        upload = st.file_uploader("Choose a CT image", type=["png", "jpg", "jpeg"],
                                  on_change=lambda: st.session_state.pop("result", None))
        start = st.button("Analyze image", type="primary", icon=":material/radiology:",
                          width="stretch", disabled=upload is None)
    with guide.container(border=True):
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
    if upload and "result" in st.session_state:
        result = st.session_state.result
        prediction = result.get("prediction")
        if not prediction:
            st.error(result.get("error") or result["preprocessing_notes"])
        else:
            st.divider()
            st.subheader("Image review")
            label, score, uncertainty = st.columns([2, 1, 1])
            label.metric("Highest scoring class", prediction["predicted_label"], border=True)
            score.metric("Model score", f"{prediction['confidence']:.1%}", border=True)
            uncertainty.metric("Model uncertainty", result["risk_level"].title(), border=True)
            st.caption("Scores describe the model output. They do not estimate a patient’s cancer risk.")
            if result["needs_escalation"]:
                st.warning("**Inconclusive result · Expert review required**  \n" + result["escalation_reason"])
            left, right = st.columns([3, 2], gap="large")
            with left:
                original, overlay = st.columns(2)
                original.image(upload, caption="Input slice", width="stretch")
                overlay.image(result["overlay"], caption="Grad-CAM", width="stretch")
                st.caption("Color shows which image regions influenced the model score.")
            with right:
                st.subheader("Class scores")
                for label, score in sorted(prediction["probabilities"].items(), key=lambda pair: -pair[1]):
                    st.progress(float(score), text=f"{label} · {score:.2%}")
                st.caption(f"Top two separated by {prediction['margin'] * 100:.1f} percentage points")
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
