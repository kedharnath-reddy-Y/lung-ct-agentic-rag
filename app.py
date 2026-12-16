from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    import sys
    from streamlit.web import cli

    sys.argv = ["streamlit", "run", __file__, "--server.address=127.0.0.1", *sys.argv[1:]]
    sys.exit(cli.main())

from src.agents.agent_5_reasoning import reasoning_agent
from src.agents.agent_6_verifier import verifier_agent
from src.rag.search import search

st.set_page_config(page_title="Lung CT research", layout="wide")
st.title("Lung CT research")
scan, library = st.tabs(["Analyze image", "Search references"])


def show_sources(documents):
    for number, doc in enumerate(documents, 1):
        st.markdown(f"{number}. [{doc['source']}]({doc['url']})")
        st.write(doc["text"])


with library:
    with st.form("references"):
        query = st.text_input("Search NCI passages", placeholder="Try squamous cell carcinoma")
        submitted = st.form_submit_button("Search")
    if submitted and query.strip():
        results = search(query)
        if results:
            state = {"retrieved_evidence": results, "topic": query}
            state.update(reasoning_agent(state))
            answer = verifier_agent(state)
            st.text(answer["clinical_reasoning"])
            st.caption(answer["verification_notes"] + " · " + state["agent_trace"][0]["mode"])
            show_sources(results)
        else:
            st.info("No matching passages found.")


with scan:
    st.caption("Research prototype · Single CT image · Results require expert review")
    upload = st.file_uploader("Choose a CT image", type=["png", "jpg", "jpeg"],
                              on_change=lambda: st.session_state.pop("result", None))
    if upload and st.button("Analyze", type="primary"):
        from src.agents.supervisor_graph import run_diagnostic_pipeline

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
            st.subheader(f"{prediction['predicted_label']} · {prediction['confidence']:.1%}")
            if result["needs_escalation"]:
                st.warning("Expert review required. " + result["escalation_reason"])
            left, right = st.columns(2)
            left.image(upload, caption="Input image", width=320)
            right.image(result["grad_cam_path"], caption="Grad-CAM", width=320)
            probabilities = prediction["probabilities"]
            st.bar_chart({"Class": list(probabilities), "Probability": list(probabilities.values())},
                         x="Class", y="Probability", horizontal=True)
            if result.get("clinical_reasoning"):
                st.subheader("Reference background")
                st.text(result["clinical_reasoning"])
                mode = next(step["mode"] for step in result["agent_trace"] if step["agent"] == "reasoning")
                st.caption(result["verification_notes"] + " · " + mode)
                show_sources(result["retrieved_evidence"])

            with st.expander("Agent trace"):
                st.json(result["agent_trace"])
            st.download_button("Download report", result["final_report"], "report.txt",
                               on_click="ignore")
