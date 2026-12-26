from uuid import uuid4

import pytest

from agent import ASK_SAMPLE, Assistant
from facts import NO_ANSWER, OUT_OF_SCOPE


@pytest.fixture(scope="module")
def ask():
    assistant = Assistant()

    def start(grade="A"):
        thread = uuid4().hex
        return lambda text: assistant.chat(thread, text, grade)
    return start


def test_question_gets_the_fact_and_its_source(ask):
    answer = ask()("What is the highest moisture allowed in paddy?")
    assert "17%" in answer["reply"]
    assert answer["sources"] == [{"title": "Moisture limit", "status": "official"}]


def test_readings_wait_for_yes_before_a_result(ask):
    say = ask()
    first = say("moisture 19")
    assert first["waiting"] and "19%" in first["reply"] and "Result" not in first["reply"]
    second = say("yes")
    assert "non-FAQ" in second["reply"] and "2% above" in second["reply"]


def test_no_throws_the_readings_away(ask):
    say = ask()
    say("moisture 19")
    assert "did not use" in say("no")["reply"]
    say("organic 0.5")
    assert "non-FAQ" not in say("yes")["reply"]


def test_corrected_reading_replaces_the_waiting_one(ask):
    say = ask()
    say("moisture 19")
    assert "16%" in say("moisture 16")["reply"]
    assert "non-FAQ" not in say("yes")["reply"]


def test_readings_are_remembered_and_can_be_reset(ask):
    say = ask()
    say("moisture 16"); say("yes")
    say("organic 1.5")
    reply = say("yes")["reply"]
    assert "Organic is 0.5% above" in reply and "moisture" not in reply.split("Not tested yet")[1]
    say("new sample")
    say("inorganic 0.5")
    assert "moisture" in say("yes")["reply"]


def test_people_do_not_share_readings(ask):
    one, two = ask(), ask()
    one("moisture 19"); one("yes")
    two("organic 0.5")
    assert "non-FAQ" not in two("yes")["reply"]


def test_grams_ask_for_the_sample_weight(ask):
    assert ask()("organic 0.3 g")["reply"] == ASK_SAMPLE


def test_impossible_percentage(ask):
    answer = ask()("moisture 180")
    assert not answer["waiting"] and "between 0 and 100" in answer["reply"]


@pytest.mark.parametrize("question", [
    "What price will I get for my paddy?", "How many kilos will the miller deduct?", "Which fertiliser should I use?"])
def test_other_topics_are_refused(ask, question):
    assert ask()(question)["reply"] in (NO_ANSWER, OUT_OF_SCOPE)
