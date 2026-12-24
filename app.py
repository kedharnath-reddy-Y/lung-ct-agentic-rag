import base64
from html import escape
import os
from threading import Lock

os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    import sys
    from streamlit.web import cli

    sys.argv = ["streamlit", "run", __file__, "--server.address=127.0.0.1", *sys.argv[1:]]
    sys.exit(cli.main())

from src.agents.classification import build_graph
from src.config import DATA_DIR
from src.report_pdf import make_pdf
from src.rag.presentation import source_name

st.set_page_config(page_title="Spectrum · Lung CT classification", layout="wide")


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

st.html(f"""
<style>{(assets / "spectrum.css").read_text()}</style>
<div class="brand">
  <img alt="" src="data:image/svg+xml;base64,{icon}">
  <div><h1>Lung CT classification</h1>
  <p>Upload one chest CT slice to compare four image classes.</p></div>
</div>""")


@st.cache_resource
def workflow_lock():
    # Limit concurrent CPU inference on the laptop.
    return Lock()


@st.cache_resource(show_spinner=False)
def pipeline():
    return build_graph()


def clear_review():
    for key in ("class_result", "slice_result", "reference_answer"):
        st.session_state.pop(key, None)


def analyze(data, dicom):
    with workflow_lock():
        result = pipeline().invoke({"upload": data, "dicom_input": dicom})
        if result.get("prediction"):
            result["pdf"] = make_pdf(result, result["views"]["Original"])
        result.pop("image", None)
        return result


def show_result(result):
    p = result["prediction"]
    scores = sorted(p["probabilities"].items(), key=lambda item: -item[1])
    status = "Inconclusive" if result["needs_escalation"] else "Top match"
    st.html(f"""
    <section class="summary">
      <div><small>{status} · model label</small><strong>{escape(p['predicted_label'])}</strong></div>
      <div><small>Model score</small><strong>{p['confidence']:.1%}</strong></div>
      <div><small>Next closest</small><strong>{escape(scores[1][0])} · {scores[1][1]:.1%}</strong></div>
    </section>""")
    if result["needs_escalation"]:
        st.warning(result["escalation_reason"])
    if result.get("dicom_input"):
        st.warning("Experimental DICOM conversion. This model was evaluated on exported CT images only.")
    if p["predicted_class"] == "normal":
        st.info("This slice most closely resembles the Normal examples. One slice cannot rule out cancer.")
    st.caption("Scores compare these four labels. They do not measure your chance of having cancer.")

    figures = []
    for key, title in [("Original", "Input CT"), ("Grad-CAM", "Grad-CAM · model attention")]:
        data = base64.b64encode(result["views"][key]).decode("ascii")
        figures.append(f'<figure><figcaption>{title}</figcaption>'
                       f'<img alt="{title}" src="data:image/png;base64,{data}"></figure>')
    st.html('<div class="scan-pair">' + ''.join(figures) + '</div>')
    st.caption("Grad-CAM highlights what influenced the score, sometimes including image borders. It cannot outline a tumor."
               if p["has_heat"] else "No positive Grad-CAM signal. Both panels show the original image.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Class scores", anchor=False)
        bars = []
        for label, value in scores:
            bars.append(f'<div class="score"><span>{escape(label)}</span><b>{value:.2%}</b>'
                        f'<div><i style="width:{value:.4%}"></i></div></div>')
        st.html("".join(bars))
    with right:
        facts = result.get("reference_facts", [])
        if facts and result.get("verification_result"):
            fact = facts[0]
            source = result["retrieved_evidence"][fact["citation"] - 1]
            st.subheader(fact["title"], anchor=False)
            if fact["text"] != fact["quote"]:
                st.write(fact["text"])
            st.html(f'<blockquote>“{escape(fact["quote"])}”</blockquote>')
            st.caption(f'[{source_name(source)}]({source["url"]}) · General background only')
        else:
            st.info("No matching passage could be verified.")
    with st.expander("How the result was checked"):
        st.write("The supervisor routes each step. The reference explains the label after scoring.")
        names = {"preprocessing": "Image check", "classifier": "ResNet50",
                 "uncertainty_gate": "Uncertainty", "retrieval": "NCI search",
                 "reasoning": "Explanation", "verifier": "Evidence check", "report": "Report"}
        for step in result["agent_trace"]:
            if step["agent"] in names:
                st.write(f"**{names[step['agent']]}** · {step.get('mode') or step['status']}")
        st.caption("Supervisor decisions")
        for d in result["decisions"]:
            st.caption(f"{d['event']} → {d['action'].replace('_',' ')} · {d['mode']}")
    for col, (title, data, filename, mime) in zip(st.columns(3), [
        ("Download PDF", result["pdf"], "classification.pdf", "application/pdf"),
        ("Save Grad-CAM", result["views"]["Grad-CAM"], "grad-cam.png", "image/png"),
        ("Save text report", result["final_report"], "classification.txt", "text/plain")
    ]):
        col.download_button(title, data, filename, mime, width="stretch", on_click="ignore")


st.caption("Educational model only. It cannot diagnose or exclude cancer. A specialist must review the full scan.")
upload = st.file_uploader("Upload a de-identified chest CT slice", type=["png","jpg","jpeg","dcm","dicom"],
                          on_change=clear_review, label_visibility="collapsed", key="ct_upload")
st.caption("Use PNG or JPEG like the training images. DICOM is experimental. Remove names and identifying text.")
examples = sorted((DATA_DIR.parent / "Classification examples").glob("*.png"))
example = None
if upload is None and examples:
    example = st.selectbox("Or try a local example", range(len(examples)), index=None,
                           format_func=lambda n: f"Test image {n+1}", on_change=clear_review,
                           placeholder="Choose a test image")
if upload is not None or example is not None:
    if "class_result" not in st.session_state:
        try:
            with st.spinner("Comparing classes and checking the reference…"):
                if upload is not None:
                    result = analyze(upload.getvalue(), upload.name.lower().endswith((".dcm",".dicom")))
                else:
                    result = analyze(examples[example].read_bytes(), False)
            st.session_state.class_result = result
        except (OSError, RuntimeError, ValueError):
            st.error("Unable to finish the review. Check the image and model files.")
    result = st.session_state.get("class_result")
    if result and result.get("prediction"):
        show_result(result)
        if example is not None:
            st.caption("Example dataset label · " + examples[example].stem.replace(".", " ").title())
    elif result:
        st.error(result.get("error") or "No result available.")
else:
    with st.expander("About the four classes"):
        st.write("Adenocarcinoma · Large cell carcinoma · Normal · Squamous cell carcinoma")
        st.write("ResNet50 matched 247 of 288 Kaggle test images (85.76%). The split was by image. "
                 "Performance on new patients is unknown. Changing the image borders affected 41 of 288 predictions.")
