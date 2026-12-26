"""Loads the facts and holds the fixed messages and prompt used everywhere."""
from pathlib import Path

import yaml

DATA = Path(__file__).parent / "data"

NO_ANSWER = "I don't have that in my sources. Please ask the officer at your procurement centre."
OUT_OF_SCOPE = "I can only help with paddy quality testing. Please ask the officer at your procurement centre about this."
SYSTEM = (
    "You explain paddy quality testing to farmers in short, simple English. "
    "Use only the sources. If they do not answer the question, reply exactly: "
    f"{NO_ANSWER} If the question is not about paddy testing, reply exactly: {OUT_OF_SCOPE}"
)


def load_facts():
    return yaml.safe_load((DATA / "facts.yaml").read_text())


def load_out_of_scope():
    return yaml.safe_load((DATA / "out_of_scope.yaml").read_text())


def build_messages(question, facts):
    """The same prompt is used for training, evaluation and the live app."""
    sources = "\n".join(f"[{i}] {f['title']}: {f['answer']}" for i, f in enumerate(facts, 1))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"},
    ]
