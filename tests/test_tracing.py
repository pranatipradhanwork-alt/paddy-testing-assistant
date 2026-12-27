from concurrent.futures import ThreadPoolExecutor

import writer
from agent import Assistant
from facts import load_facts
from tracing import step, trace


def names(answer):
    return [s["step"] for s in answer["steps"]]


def test_a_question_shows_its_steps():
    answer = Assistant().chat("a", "tell me how much moisture my paddy can have")
    assert names(answer) == ["Plan", "Topic check", "Search", "Write the answer"]
    assert "Moisture limit" in answer["steps"][2]["detail"]
    assert all(s["ms"] >= 0 for s in answer["steps"])


def test_a_known_question_skips_the_model(monkeypatch):
    monkeypatch.setenv("PADDY_MODEL", "x")
    monkeypatch.setattr(writer, "generate", lambda *_: 1 / 0)  # must not be called
    answer = Assistant().chat("a", "What is the highest moisture allowed in paddy?")
    assert names(answer)[-1] == "Use the stored answer" and "17%" in answer["reply"]


def test_readings_pause_then_check():
    assistant = Assistant()
    assert names(assistant.chat("a", "moisture 19")) == ["Plan", "Pause"]
    assert names(assistant.chat("a", "yes")) == ["Confirm", "Check the limits"]


def test_a_refusal_stops_after_the_topic_check():
    assert names(Assistant().chat("a", "What price will I get for my paddy?")) == ["Plan", "Topic check"]


def test_a_rejected_number_is_visible(monkeypatch):
    monkeypatch.setenv("PADDY_MODEL", "x")
    monkeypatch.setattr(writer, "generate", lambda *_: "Up to 19% is fine.")
    answer = Assistant().chat("a", "tell me how much moisture my paddy can have")
    assert "19%" not in answer["reply"] and answer["reply"] in {f["answer"] for f in load_facts()}
    assert answer["steps"][-1]["step"] == "Number check"
    assert "not in the facts" in answer["steps"][-1]["detail"]


def test_two_people_do_not_mix_steps():
    def one(name):
        with trace() as steps:
            for _ in range(50):
                with step(name):
                    pass
        return {s["step"] for s in steps}
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(one, "abcdefgh")) == [{c} for c in "abcdefgh"]


def test_the_log_never_holds_what_was_typed(caplog):
    with caplog.at_level("INFO", logger="paddy"):
        Assistant().chat("a", "What is the highest moisture allowed for Ramesh?")
    assert "trace" in caplog.text and "Ramesh" not in caplog.text and "moisture" not in caplog.text.lower()
