"""Compares the search methods.

dev : every known question, hidden from the index while it is searched
      (used to choose the method and the "do I know this?" limit)
test: farmer-style questions written separately (only reported)
"""
import sys

import yaml

from facts import DATA
from search import DENSE, Search


def score(cases):
    top1 = sum(ids[:1] != [] and ids[0] in ok for ids, ok in cases)
    top3 = sum(any(i in ok for i in ids) for ids, ok in cases)
    return f"{top1 / len(cases):4.0%} {top3 / len(cases):4.0%}"


if __name__ == "__main__":
    search = Search(sys.argv[1] if len(sys.argv) > 1 else DENSE)
    known = [(n, text, search.facts[i]["id"]) for n, (text, i) in enumerate(search.entries) if n >= len(search.facts)]
    test = [t for t in yaml.safe_load((DATA / "test_questions.yaml").read_text()) if t["fact"]]
    print(f"right fact first / in top 3    dev ({len(known)})   test ({len(test)})")
    for mode in ("dense", "words", "hybrid", "rerank"):
        dev = [([f["id"] for f, _ in search.search(q, 3, mode, skip=n)], [i]) for n, q, i in known]
        tst = [([f["id"] for f, _ in search.search(t["q"], 3, mode)], t["fact"]) for t in test]
        print(f"{mode:28}  {score(dev)}   {score(tst)}")
