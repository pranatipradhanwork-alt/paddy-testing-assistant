import yaml

from build_dataset import build
from facts import DATA, NO_ANSWER, load_facts


def question(row):
    return row["messages"][1]["content"].split("Question: ")[-1]


def test_no_test_or_validation_question_is_trained_on():
    data = build()
    train = {question(r).lower() for r in data["train"]}
    held = {question(r).lower() for r in data["val"] + data["unseen"]}
    held |= {t["q"].lower() for t in yaml.safe_load((DATA / "test_questions.yaml").read_text())}
    assert not train & held


def test_holdout_facts_never_appear_in_training():
    text = str(build()["train"])
    for fact in load_facts():
        if fact.get("holdout"):
            assert fact["title"] not in text


def test_the_answer_is_present_or_the_reply_says_it_is_not():
    for row in build()["train"]:
        prompt, answer = row["messages"][1]["content"], row["messages"][2]["content"]
        assert (answer in prompt) == (row["kind"] == "answer")
        assert (answer == NO_ANSWER) == (row["kind"] == "no_answer")
