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
from src.agents.agent_1_prep import screenshot_hint
from src.report_pdf import make_pdf
from src.rag.presentation import source_name
from src.rag.conversation import respond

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
  <p>Compare one chest CT slice across four classes with ResNet50.</p></div>
</div>""")


@st.cache_resource
def workflow_lock():
    # Limit concurrent CPU inference on the laptop.
    return Lock()


@st.cache_resource(show_spinner=False)
def pipeline():
    return build_graph()


def clear_review():
    st.session_state.pop("class_result", None)
    st.session_state.pop("questions", None)
    st.session_state.pop("question_input", None)


def analyze(data, dicom, filename=""):
    with workflow_lock():
        result = pipeline().invoke({"upload": data, "dicom_input": dicom,
                                    "screenshot_name": screenshot_hint(filename)})
        if result.get("prediction"):
            try:
                result["pdf"] = make_pdf(result, result["views"]["Original"])
            except Exception:
                # The on-screen results remain usable if rendering fails.
                result["pdf"] = None
        result.pop("image", None)
        return result


def show_workflow(result):
    names = {"preprocessing": "Image check", "classifier": "Four-class model",
             "uncertainty_gate": "Uncertainty", "retrieval": "Reference search",
             "reasoning": "Explanation", "verifier": "Evidence check", "report": "Text report"}
    routes = {"class_context": "Class background", "screening_context": "Screening limits only",
              "abstain": "Class explanation skipped"}
    route = routes.get(result.get("route"), "Review stopped")
    attempts = result.get("attempts", {})
    retries = sum(n - 1 for n in attempts.values())
    if result.get("error"):
        route = "Review stopped"
    with st.expander(f"Agent workflow · {route}"):
        for key, name in names.items():
            steps = [step for step in result["agent_trace"] if step["agent"] == key]
            status = "Skipped"
            if steps:
                step = steps[-1]
                status = step.get("mode") or step["status"].replace("_", " ").capitalize()
                if key == "retrieval" and step.get("matches"):
                    status = f'{step["matches"]} passages found'
                if key == "uncertainty_gate" and result.get("route"):
                    status = route
                if len(steps) > 1:
                    status += f" ({len(steps)} attempts)"
            st.markdown(f"**{name}** · {status}")
        decisions = result.get("decisions", [])
        modes = {d["mode"] for d in decisions}
        routing = "Groq assisted" if "Groq" in modes else "Local rules"
        issues = dict.fromkeys(d["issue"] for d in decisions if d.get("issue"))
        if issues:
            routing += " · " + ", ".join(issues)
        st.caption(f"LangGraph supervisor · {routing} · Retries {retries}")
        for decision in decisions:
            if decision["action"] in {"retry_agent", "retrieve_again", "withhold", "quote", "stop"}:
                st.caption(f'{decision["event"].capitalize()} → {decision["action"].replace("_", " ")}')


def show_answer(question, answer):
    if question:
        st.html(f"<strong>{escape(question)}</strong>")
    sources = answer["sources"]
    if answer.get("intro"):
        st.write(answer["intro"])
    if answer.get("message"):
        st.info(answer["message"])
    for part in answer.get("paragraphs", []):
        links = " ".join(
            f'<a href="{escape(sources[n]["url"])}" target="_blank" rel="noopener">[{n}]</a>'
            for n in dict.fromkeys(part["sources"])
        )
        st.html(f'<p>{escape(part["text"])} {links}</p>')
    if sources:
        if answer.get("paragraphs"):
            st.caption("Generated by Groq with an automated evidence check. Check the sources before relying on the answer.")
        with st.expander("Read the evidence", expanded=bool(answer.get("message"))):
            for n, doc in sources.items():
                label = {"paper": "Study summary", "education_note": "Education summary",
                         "guidance_note": "Guideline summary", "guideline": "Guideline excerpt"}.get(
                             doc["kind"], "Source excerpt")
                st.markdown(f'**[{n}] {label}** · [{doc["source"]}]({doc["url"]}) · {doc["source_date"]}')
                st.html(f'<blockquote>{escape(doc["text"])}</blockquote>')
                if doc.get("plain"):
                    st.write(doc["plain"])


def questions():
    st.subheader("Ask about lung cancer", anchor=False)
    current = st.session_state.get("class_result")
    if current and current.get("prediction"):
        st.write("Ask what this result means or explore cancer types, symptoms and tests.")
    else:
        st.write("Explore cancer types, symptoms, diagnostic tests and CT screening research.")
    with st.form("ask_sources", clear_on_submit=True):
        question = st.text_area("Your question", key="question_input", max_chars=500, height=90,
                                placeholder="What can a biopsy reveal that a CT scan cannot?")
        st.caption("Ask in general terms. Groq may receive your question and public passages. "
                   "Your scan, scores and previous questions stay local. Leave out personal details.")
        submit = st.form_submit_button("Ask Groq", type="primary")
    history = st.session_state.setdefault("questions", [])
    if submit and question.strip():
        with st.spinner("Searching the library and checking the answer against its sources…"):
            text = question.strip()
            if history and history[0][0] == text and history[0][1].get("paragraphs"):
                answer = history.pop(0)[1]
            else:
                answer = respond(text, current, history)
            history.insert(0, (text, answer))
            del history[5:]
    if history:
        show_answer(*history[0])
        for earlier, answer in history[1:]:
            with st.expander("Earlier question · " + earlier[:70]):
                show_answer(earlier, answer)
        if st.button("Clear questions"):
            st.session_state.pop("questions", None)
            st.rerun()


def show_result(result):
    p = result["prediction"]
    scores = sorted(p["probabilities"].items(), key=lambda item: -item[1])
    uncertain = result["needs_escalation"]
    status = "Review needed" if uncertain else "Top match"
    label = ("No class selected" if result["route"] == "abstain" else
             "Inconclusive" if uncertain else p["predicted_label"])
    st.html(f"""
    <section class="summary">
      <div><small>{status}</small><strong>{escape(label)}</strong></div>
      <div><small>Highest score</small><strong>{p['confidence']:.1%}</strong></div>
    </section>""")
    if result["needs_escalation"]:
        st.warning(result["escalation_reason"])
    if result.get("dicom_input"):
        st.warning("Experimental DICOM conversion. This model was evaluated on exported CT images only.")
    st.caption(result["interpretation"])

    figures = []
    for key, title in [("Original", "Input CT"), ("Grad-CAM", "Grad-CAM · model attention")]:
        if key not in result["views"]:
            continue
        data = base64.b64encode(result["views"][key]).decode("ascii")
        figures.append(f'<figure><figcaption>{title}</figcaption>'
                       f'<img alt="{title}" src="data:image/png;base64,{data}"></figure>')
    st.html('<div class="scan-pair">' + ''.join(figures) + '</div>')
    if p["has_heat"]:
        st.caption("Grad-CAM highlights what influenced the score, sometimes including image borders. It cannot outline a tumor.")

    show_workflow(result)
    st.subheader("Class scores", anchor=False)
    bars = []
    for label, value in scores:
        bars.append(f'<div class="score"><span>{escape(label)}</span><b>{value:.2%}</b>'
                    f'<div><i style="width:{value:.4%}"></i></div></div>')
    st.html("".join(bars))
    facts = result.get("reference_facts", [])
    if facts and result.get("verification_result"):
        heading = f"Understanding {p['predicted_label'].lower()}"
        if uncertain:
            heading = "Screening limits"
        elif p["predicted_class"] == "normal":
            heading = "What Normal means"
        st.subheader(heading, anchor=False)
        guide = result["explanation"].get("guide")
        if guide:
            show_answer("", {"paragraphs": guide, "sources": dict(enumerate(result["retrieved_evidence"], 1))})
        else:
            if not uncertain:
                st.caption("Groq explanation unavailable. Showing reviewed background.")
            for fact in facts:
                source = result["retrieved_evidence"][fact["citation"] - 1]
                st.markdown(f"{fact['text']} [{source['organization']} {fact['citation']} ↗]({source['url']})")
        st.caption("These sources give general background. They cannot confirm the model’s result.")
        if result["route"] == "class_context" and not any(
            result["retrieved_evidence"][fact["citation"] - 1]["kind"] == "guideline" for fact in facts
        ):
            st.info(result["verification_notes"])
        if not guide:
            with st.expander("Read the source passages"):
                for fact in facts:
                    source = result["retrieved_evidence"][fact["citation"] - 1]
                    st.html(f'<blockquote>“{escape(fact["quote"])}”</blockquote>')
                    st.caption(f'[{source_name(source)}]({source["url"]}) · {source["source_date"]}')
    else:
        st.info(result["clinical_reasoning"])
    if result.get("pdf"):
        st.download_button("Download PDF", result["pdf"], "classification.pdf", "application/pdf",
                           width="stretch", on_click="ignore")
    else:
        st.warning("PDF unavailable. You can still review the results above.")


st.caption("Educational use only. This model cannot diagnose or exclude cancer.")
upload = st.file_uploader("Upload a de-identified chest CT slice", type=["png","jpg","jpeg","dcm","dicom"],
                          on_change=clear_review, label_visibility="collapsed", key="ct_upload")
st.caption("Use an original grayscale CT slice (PNG or JPEG). Avoid screenshots. DICOM support is experimental.")
if upload is not None:
    if "class_result" not in st.session_state:
        try:
            with st.spinner("Comparing classes and checking the reference…"):
                result = analyze(upload.getvalue(), upload.name.lower().endswith((".dcm", ".dicom")), upload.name)
            st.session_state.class_result = result
        except (OSError, RuntimeError, ValueError):
            st.error("Unable to finish the review. Check the image and model files.")
    result = st.session_state.get("class_result")
    if result and result.get("prediction"):
        show_result(result)
    elif result:
        st.error(result.get("error") or "No result available.")
        show_workflow(result)
else:
    with st.expander("About the four classes"):
        st.write("Adenocarcinoma · Large cell carcinoma · Normal · Squamous cell carcinoma")
        st.write("ResNet50 matched 247 of 288 Kaggle test images (85.76%). The split was by image. "
                 "Performance on new patients is unknown. Changing the image borders affected 41 of 288 predictions.")

questions()
