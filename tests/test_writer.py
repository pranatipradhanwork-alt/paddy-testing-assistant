import writer
from facts import NO_ANSWER

FACTS = [{"title": "Moisture limit", "answer": "The highest moisture allowed is 17%."}]


def test_model_answer_with_an_invented_number_is_not_shown(monkeypatch):
    monkeypatch.setenv("PADDY_MODEL", "x")
    monkeypatch.setattr(writer, "generate", lambda *_: "You may have up to 19%.")
    assert writer.write_answer("limit?", FACTS) == (FACTS[0]["answer"], "source text")


def test_good_model_answers_are_used(monkeypatch):
    monkeypatch.setenv("PADDY_MODEL", "x")
    for text in ("Up to 17% is allowed.", NO_ANSWER):
        monkeypatch.setattr(writer, "generate", lambda *_: text)
        assert writer.write_answer("limit?", FACTS) == (text, "fine-tuned model")


def test_source_is_the_fact_the_answer_came_from():
    facts = FACTS + [{"title": "Organic limit", "answer": "Organic matter can be at most 1%."}]
    assert writer.source_of("At most 1% organic matter is allowed.", facts)["title"] == "Organic limit"
