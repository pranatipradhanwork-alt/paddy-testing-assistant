import sqlite3
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

import app as app_module
import monitor
import writer


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "WRONG_TRIES", [])
    with TestClient(app_module.app) as c:
        yield c


def ask(client, message, thread=None):
    return client.post("/chat", json={"message": message, "thread": thread}).json()


def test_counts_each_outcome(client, monkeypatch):
    ask(client, "What is the moisture limit?")
    ask(client, "how many bags can i sell")
    monkeypatch.setenv("PADDY_MODEL", "x")
    monkeypatch.setattr(writer, "generate", lambda *_: writer.NO_ANSWER)
    ask(client, "tell me how much moisture my paddy can have")
    monkeypatch.setattr(writer, "generate", lambda *_: "Up to 19% is fine.")
    ask(client, "tell me how much moisture my paddy can have")
    s = monitor.summary()
    assert s["questions"] == {"total": 4, "answered": 2, "officer": 1, "refused": 1}
    assert s["blocked"] == 1 and len(s["gaps"]) == 1 and len(s["days"]) == 7
    assert s["days"][-1]["answered"] == 2 and s["ms"]["slowest"] >= s["ms"]["typical"]


def test_counts_samples_once(client):
    client.post("/check", json={"readings": {"moisture": 18}})
    first = ask(client, "moisture 19")
    assert monitor.summary()["samples"]["non-FAQ"] == 1  # waiting for yes, so not counted yet
    ask(client, "yes", first["thread"])
    s = monitor.summary()
    assert s["samples"] == {"FAQ": 0, "non-FAQ": 2, "incomplete": 0} and s["questions"]["total"] == 0


def test_never_saves_what_was_typed(client, tmp_path):
    ask(client, "I am Ramesh, phone 9876543210, what is the moisture limit?")
    ask(client, "Ramesh wants a pizza")
    db = sqlite3.connect(tmp_path / "usage.db")
    saved = str(db.execute("SELECT * FROM events").fetchall())
    assert len(db.execute("SELECT * FROM events").fetchall()) == 2
    assert "Ramesh" not in saved and "98765" not in saved and "pizza" not in saved


def test_a_broken_file_does_not_stop_an_answer(client, monkeypatch):
    monkeypatch.setenv("PADDY_DB", "/no/such/folder/usage.db")
    assert "17%" in ask(client, "What is the moisture limit?")["reply"]


def test_admin_is_off_without_a_password(client):
    assert client.get("/admin").status_code == client.get("/admin/data").status_code == 404


def test_admin_needs_the_right_password(client, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "ଧାନ test")
    get = lambda p: client.get("/admin/data", headers={"X-Admin-Password": quote(p)}).status_code
    assert client.get("/admin").status_code == 200 and client.get("/admin/data").status_code == 401
    assert get("wrong") == 401 and get("ଧାନ test") == 200
    assert client.get("/admin/data?days=9999", headers={"X-Admin-Password": quote("ଧାନ test")}).status_code == 422


def test_stops_guessing(client, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "right")
    codes = [client.get("/admin/data", headers={"X-Admin-Password": "wrong"}).status_code for _ in range(11)]
    assert codes == [401] * 10 + [429]
