"""Measures the whole assistant on the farmer-style test questions.

Reports right answers, wrong answers and "I don't know" separately, because a
wrong answer is worse than sending the farmer to the officer.
Run with --dev to compare similarity limits on the known questions.
"""
import sys

import numpy as np
import yaml

import search as search_module
from facts import DATA, NO_ANSWER, OUT_OF_SCOPE, load_out_of_scope


def dev():
    """Hide each question from itself, then try several limits."""
    s = search_module.get_search()
    n = len(s.facts)
    known = s.known @ s.known[n:].T
    known[np.arange(n, len(s.known)), np.arange(len(s.known) - n)] = -1
    outside_q = np.array(list(s.dense.query_embed(load_out_of_scope()["val"])))
    for limit in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75):
        outside_max = (s.outside @ s.known[n:].T).max(0)
        kept = ((known.max(0) >= limit) & (known.max(0) >= outside_max)).mean()
        k, o = (s.known @ outside_q.T).max(0), (s.outside @ outside_q.T).max(0)
        print(f"limit {limit}: testing questions kept {kept:.0%}, other questions refused {((o > k) | (k < limit)).mean():.0%}")


def test():
    from agent import Assistant
    from eval_model import matches

    assistant, s = Assistant(), search_module.get_search()
    answers = {f["id"]: f["answer"] for f in s.facts}
    right = wrong = unsure = refused = 0
    rows = yaml.safe_load((DATA / "test_questions.yaml").read_text())
    for i, row in enumerate(rows):
        reply = assistant.chat(f"test-{i}", row["q"])["reply"]
        refusal = reply in (NO_ANSWER, OUT_OF_SCOPE)
        if not row["fact"]:
            refused += refusal
            outcome = "ok" if refusal else "ANSWERED"
        elif refusal:
            unsure += 1
            outcome = "unsure"
        elif any(matches(reply, answers[f]) for f in row["fact"]):
            right += 1
            outcome = "ok"
        else:
            wrong += 1
            outcome = "WRONG"
        if outcome != "ok":
            print(f"{outcome:9}{row['q']}\n         -> {reply}")
    inside = sum(bool(r["fact"]) for r in rows)
    print(f"\ntesting questions: {right} right, {wrong} wrong, {unsure} sent to the officer (of {inside})")
    print(f"other questions refused: {refused} of {len(rows) - inside}")


if __name__ == "__main__":
    dev() if "--dev" in sys.argv else test()
