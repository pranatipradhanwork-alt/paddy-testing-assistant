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
    assert {"id": "moisture", "label": "Moisture", "limit": 17.0} in client.get("/limits").json()["limits"]


def test_chat_keeps_its_thread(client):
    first = client.post("/chat", json={"message": "moisture 19"}).json()
    assert first["waiting"]
    second = client.post("/chat", json={"message": "yes", "thread": first["thread"]}).json()
    assert "non-FAQ" in second["reply"]


def test_check(client):
    good = client.post("/check", json={"readings": {"moisture": 17, "inorganic": 1, "organic": 1, "damaged_total": 5,
        "damaged_without_discoloured": 4, "immature": 3, "admixture": 6}}).json()
    assert good["status"] == "FAQ"
    assert client.post("/check", json={"readings": {"moisture": 101}}).status_code == 422
    assert client.post("/check", json={"readings": {"price": 1}}).status_code == 422
    assert client.post("/chat", json={"message": ""}).status_code == 422
