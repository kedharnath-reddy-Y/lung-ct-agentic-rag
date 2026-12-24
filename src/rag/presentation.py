"""Shared wording for Streamlit and downloadable reports."""


def interpret_result(state):
    prediction = state["prediction"]
    if state.get("route") == "abstain":
        return "No class selected. The scores and heatmap are shown for comparison only."
    if state.get("verification_result") and (state.get("explanation") or {}).get("score_note"):
        note = state["explanation"]["score_note"]
        if state.get("route") == "class_context" and prediction["predicted_class"] == "normal":
            note += " Normal means this image looks most like the examples labeled Normal. One slice cannot rule out cancer."
        return note
    if state.get("route") == "screening_context":
        return "The model could not clearly distinguish one class. The references explain screening limits only."
    label = prediction["predicted_label"]
    score = prediction["confidence"]
    lead = f'The model gave “{label}” the highest score ({score:.1%}) among four labels.'
    if state.get("needs_escalation"):
        lead += " The model was uncertain, so treat this result as inconclusive."
    if prediction["predicted_class"] == "normal":
        lead += " A normal label on one slice cannot rule out lung cancer."
    else:
        lead += " This score is not the chance that someone has cancer."
    return lead + " This experimental model can be wrong even with a high score."


def source_name(doc):
    if "/patient/" in doc["url"]:
        topic = "Lung cancer screening" if "screening" in doc["url"] else "Types of lung cancer and diagnosis"
        return "National Cancer Institute · " + topic
    return doc["source"]


def show_explanation(result):
    from html import escape

    import streamlit as st

    facts = result.get("reference_facts", [])
    if not facts:
        st.info("No verified explanation is available for this topic.")
        return
    with st.container(border=True):
        for fact in facts:
            st.markdown(f"**{fact['title']}**　[{fact['citation']}]")
            st.html(f"<p>{escape(fact['text'])}</p>")
        if (result.get("prediction") or {}).get("model") == "V5":
            st.caption("General screening information. The source does not assess this image or V5.")
        elif result.get("prediction"):
            st.caption("These references explain the label. They cannot confirm what is in this image.")
    with st.expander("Check the sources and wording"):
        for fact in facts:
            number = fact["citation"]
            doc = result["retrieved_evidence"][number - 1]
            st.markdown(f"**[{number}] {source_name(doc)}**")
            st.html(f"<p>“{escape(fact['quote'])}”</p>")
            st.markdown(f"[Read the original section]({doc['url']})")
        mode = next((step["mode"] for step in reversed(result["agent_trace"])
                     if step["agent"] == "reasoning"), "Source excerpt")
        st.caption(mode + " · " + result["verification_notes"])
