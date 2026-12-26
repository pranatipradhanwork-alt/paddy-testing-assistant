"""Writes data/test.jsonl: each test question with the 3 facts search really found.

The fine-tuned model is then judged on what it will see in the live app,
including the times when search missed the right fact.
"""
import json

import yaml

from facts import DATA, build_messages
from search import get_search

if __name__ == "__main__":
    search = get_search()
    answers = {f["id"]: f["answer"] for f in search.facts}
    with (DATA / "test.jsonl").open("w") as out:
        for row in yaml.safe_load((DATA / "test_questions.yaml").read_text()):
            found = [f for f, _ in search.search(row["q"])]
            out.write(json.dumps({
                "kind": "answer" if row["fact"] else "out_of_scope",
                "question": row["q"],
                "accepted": [answers[i] for i in row["fact"]],
                "first": found[0]["answer"],
                "messages": build_messages(row["q"], found),
            }, ensure_ascii=False) + "\n")
