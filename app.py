import json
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
st.title("Lung CT research")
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
    if CORPUS.exists():
        documents = json.loads(CORPUS.read_text())
        pages = {doc["url"].split("#")[0] for doc in documents}
        st.caption(f"{len(documents)} passages · {len(pages)} source pages · NCI and USPSTF")
    with st.form("references"):
        query = st.text_input("Search NCI and USPSTF references", placeholder="Try squamous cell carcinoma")
        submitted = st.form_submit_button("Search")
    if submitted and query.strip():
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
    st.caption("Research prototype · Single CT image · Results require expert review")
    upload = st.file_uploader("Choose a CT image", type=["png", "jpg", "jpeg"],
                              on_change=lambda: st.session_state.pop("result", None))
    if upload and st.button("Analyze", type="primary"):

        with st.spinner("Analyzing image…"):
            with NamedTemporaryFile(suffix=Path(upload.name).suffix) as image:
                image.write(upload.getvalue())
                image.flush()
                st.session_state.result = run_diagnostic_pipeline(image.name)
    if upload and "result" in st.session_state:
        result = st.session_state.result
        prediction = result.get("prediction")
        if not prediction:
            st.error(result.get("error") or result["preprocessing_notes"])
        else:
            if result["needs_escalation"]:
                st.warning("**Inconclusive result · Expert review required**  \n" + result["escalation_reason"])
            left, right = st.columns([3, 2], gap="large")
            with left:
                original, overlay = st.columns(2)
                original.image(upload, caption="Input slice", width="stretch")
                overlay.image(result["grad_cam_path"], caption="Grad-CAM", width="stretch")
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
            st.download_button("Download PDF", make_pdf(result, upload.getvalue()),
                               "lung-ct-review.pdf", "application/pdf", on_click="ignore")
            st.download_button("Download report", result["final_report"], "report.txt",
                               on_click="ignore")
