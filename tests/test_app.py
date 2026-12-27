import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_page_health_and_limits(client):
    assert "Paddy testing assistant" in client.get("/").text
    assert client.get("/health").json() == {"status": "ok"}
    assert {"id": "moisture", "label": "Moisture", "limit": 17.0, "items": [], "optional": False} in client.get("/limits").json()["limits"]
    inorganic = client.get("/limits").json()["limits"][1]
    assert inorganic["items"] == ["sand", "soil", "grit", "stones", "dust"]


def test_chat_keeps_its_thread(client):
    first = client.post("/chat", json={"message": "moisture 19"}).json()
    assert first["waiting"]
    second = client.post("/chat", json={"message": "yes", "thread": first["thread"]}).json()
    assert "non-FAQ" in second["reply"]


def test_check(client):
    good = client.post("/check", json={"readings": {"moisture": 17, "inorganic": 1, "organic": 1, "damaged_total": 5,
        "immature": 3, "admixture": 6}}).json()
    assert good["status"] == "FAQ"
    assert client.post("/check", json={"readings": {"moisture": 101}}).status_code == 422
    assert client.post("/check", json={"readings": {"price": 1}}).status_code == 422
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_photos(client):
    photo = client.get("/photos/sacks.jpg")
    assert photo.status_code == 200 and photo.headers["content-type"] == "image/jpeg"
    assert client.get("/photos/other.jpg").status_code == 422


@pytest.mark.parametrize("question", ["What is FAQ?", "what is non faq", "how will you know if this is faq or non faq"])
def test_explains_faq(client, question):
    reply = client.post("/chat", json={"message": question}).json()["reply"]
    assert "Fair Average Quality" in reply and "every check is within its limit" in reply


@pytest.mark.parametrize("question", ["how to make pizza", "how do i test a car battery", "how to lose weight",
                                      "how many bags can i sell", "when will i get my payment"])
def test_refuses_what_is_not_testing(client, question):
    answer = client.post("/chat", json={"message": question}).json()
    assert answer["sources"] == [] and "officer" in answer["reply"]


@pytest.mark.parametrize("question", ["how do you check the quality of grains", "how will you test my paddy",
                                      "tell me the full process of testing"])
def test_explains_the_whole_process(client, question):
    reply = client.post("/chat", json={"message": question}).json()["reply"]
    assert "government has set limits" in reply and "sort a 20 g sample by hand" in reply


@pytest.mark.parametrize("question", ["i feel this analysis is wrong", "do you have a digital machine", "i want retest"])
def test_a_farmer_who_disagrees(client, question):
    assert "main office" in client.post("/chat", json={"message": question}).json()["reply"]


@pytest.mark.parametrize("question", ["why should farmer trust you", "are you always right", "how can i believe this app"])
def test_why_trust_it(client, question):
    assert "trained paddy quality assistant" in client.post(
        "/chat", json={"message": question}).json()["reply"]


@pytest.mark.parametrize("question", ["I think your machine is broken", "how many bags can one farmer sell"])
def test_new_facts_do_not_take_over_other_questions(client, question):
    steps = [s["step"] for s in client.post("/chat", json={"message": question}).json()["steps"]]
    assert "Use the stored answer" not in steps
