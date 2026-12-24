"""Prepare public reference summaries independently of CT inference."""
import json

from src.agents.agent_4_retrieval import retrieval_agent
from src.agents.agent_5_reasoning import SUMMARIES, generate
from src.agents.agent_6_verifier import verifier_agent
from src.config import CLASSES


def build():
    summaries = {}
    for label in CLASSES:
        state = retrieval_agent({"prediction": {"predicted_class": label}})
        docs = state["retrieved_evidence"]
        if not docs:
            raise ValueError(f"Missing NCI passages for {label}")
        for attempt in range(2):
            answer = generate(label.replace(".", " "), docs[:1])
            state["explanation"] = answer
            if verifier_agent(state)["verification_result"]:
                break
        else:
            raise ValueError(f"Unmatched quote for {label}")
        passage = docs[answer.pop("citation") - 1]["text"]
        summaries[passage] = answer
        print(label, "verified")

    temporary = SUMMARIES.with_suffix(".tmp")
    temporary.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(SUMMARIES)


if __name__ == "__main__":
    build()
