"""Builds the fine-tuning data from data/facts.yaml.

Each example is: sources + question -> answer. Three kinds are mixed:
1. the right fact is among the sources  -> the fact's answer
2. the right fact is missing            -> "I don't have that in my sources"
3. the question is not about testing    -> "I can only help with testing"

The last question of every fact goes to validation, not training. Facts marked
`holdout` are never trained on at all.
"""
import json
import random

from facts import DATA, NO_ANSWER, OUT_OF_SCOPE, build_messages, load_facts, load_out_of_scope

# Facts that could also answer each other's questions. They must not be used
# as "wrong" sources, or we would teach the model to ignore a correct answer.
RELATED = [
    {"moisture_limit", "inorganic_limit", "organic_limit", "damaged_limit", "damaged_four_rule",
     "immature_limit", "admixture_limit", "poisonous_seeds", "all_limits", "faq_meaning", "one_fail"},
    {"inorganic_limit", "inorganic_items", "organic_limit", "organic_items"},
    {"damaged_limit", "damaged_four_rule", "damaged_items"},
    {"immature_limit", "immature_items"},
    {"sampling", "sample_size", "sorting", "percentage", "inorganic_items", "organic_items", "damaged_items", "immature_items"},
    {"pressure", "no_touch", "meter_code", "open_check", "closed_check", "meter_working",
     "read_moisture", "moisture_steps"},
    {"one_fail", "faq_meaning", "after_failure"},
    {"season", "all_limits"},
]


def related(fact_id):
    ids = {fact_id}
    for group in RELATED:
        if fact_id in group:
            ids |= group
    return ids


def example(kind, question, sources, answer, fact_id, rng):
    sources = list(sources)
    rng.shuffle(sources)
    messages = build_messages(question, sources) + [{"role": "assistant", "content": answer}]
    return {"kind": kind, "fact": fact_id, "messages": messages}


def rows_for(fact, questions, pool, rng, copies):
    others = [f for f in pool if f["id"] not in related(fact["id"])]
    near = [f for f in pool if f["id"] in related(fact["id"]) and f["id"] != fact["id"]]
    rows = []
    for n, question in enumerate(questions):
        for copy in range(copies):
            # Mix in a similar fact as well, so the model must pick the right one.
            wrong = rng.sample(others, 2) if copy == 0 or not near else [rng.choice(near), rng.choice(others)]
            rows.append(example("answer", question, [fact, *wrong], fact["answer"], fact["id"], rng))
        if n % 2 == 0:
            rows.append(example("no_answer", question, rng.sample(others, 3), NO_ANSWER, fact["id"], rng))
    return rows


def build(seed=7):
    rng = random.Random(seed)
    # Facts added later are left out, so this stays the data the model was trained
    # on. Remove the mark in facts.yaml before training again.
    facts = [f for f in load_facts() if not f.get("added_after_training")]
    trainable = [f for f in facts if not f.get("holdout")]
    scope = load_out_of_scope()
    train, val, unseen = [], [], []
    for fact in trainable:
        train += rows_for(fact, fact["questions"][:-1], trainable, rng, copies=2)
        val += rows_for(fact, fact["questions"][-1:], trainable, rng, copies=1)
    for fact in facts:
        if fact.get("holdout"):
            unseen += rows_for(fact, fact["questions"], facts, rng, copies=1)
    for split, questions, copies in ((train, scope["train"], 3), (val, scope["val"], 1)):
        for question in questions * copies:
            split.append(example("out_of_scope", question, rng.sample(trainable, 3), OUT_OF_SCOPE, None, rng))
    for split in (train, val, unseen):
        rng.shuffle(split)
    return {"train": train, "val": val, "unseen": unseen}


if __name__ == "__main__":
    for name, rows in build().items():
        path = DATA / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        kinds = {k: sum(r["kind"] == k for r in rows) for k in ("answer", "no_answer", "out_of_scope")}
        print(f"{name:7}{len(rows):5}  {kinds}")
