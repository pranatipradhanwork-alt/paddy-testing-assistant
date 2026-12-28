"""Counts how the assistant is used, for the admin page.

Only the outcome, the topic and the times are saved. What a person typed is
never saved, because it may hold a name or a phone number.
"""
import json
import logging
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median

from facts import NO_ANSWER, OUT_OF_SCOPE

INDIA = timezone(timedelta(hours=5, minutes=30))
TABLE = """CREATE TABLE IF NOT EXISTS NAME (
    at TEXT NOT NULL,       -- time in India
    kind TEXT NOT NULL,     -- question or sample
    outcome TEXT NOT NULL,  -- answered, officer, refused / FAQ, non-FAQ, incomplete
    topic TEXT,             -- title of the fact used, never the question itself
    steps TEXT NOT NULL,    -- {"Search": 5, ...} in ms
    blocked INTEGER NOT NULL DEFAULT 0  -- 1 if the number check stopped the model's answer
)"""
log = logging.getLogger("paddy")


def _connect():
    db = sqlite3.connect(os.getenv("PADDY_DB", Path(__file__).parent / "data" / "usage.db"), timeout=5)
    db.execute(TABLE.replace("NAME", "events"))  # this run
    db.execute(TABLE.replace("NAME", "past"))  # earlier runs, see history.py
    return db


def _save(kind, outcome, topic=None, steps=None, blocked=False):
    try:
        with closing(_connect()) as db, db:
            db.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)", (
                datetime.now(INDIA).isoformat(timespec="seconds"), kind, outcome, topic, json.dumps(steps or {}), blocked))
    except (sqlite3.Error, OSError) as error:  # counting must never stop an answer
        log.warning("usage not saved: %s", type(error).__name__)


def record_chat(answer):
    """Save one line for a question and one for a checked sample; a message can hold both."""
    details = {s["step"]: s["detail"] for s in answer["steps"]}
    if "Topic check" in details:
        reply = answer["reply"]
        outcome = "refused" if OUT_OF_SCOPE in reply else "officer" if NO_ANSWER in reply else "answered"
        topic = answer["sources"][0]["title"] if answer["sources"] else None
        if outcome == "officer" and "Search" in details:  # the closest fact shows where the gap is
            topic = details["Search"].removeprefix("Best facts: ").split("; ")[0]
        _save("question", outcome, topic, {s["step"]: s["ms"] for s in answer["steps"]},
              "not in the facts" in details.get("Number check", ""))
    if "Check the limits" in details:
        reply = answer["reply"]
        record_sample("non-FAQ" if "Result: non-FAQ" in reply else "FAQ" if "Result: FAQ" in reply else "incomplete")


def record_sample(status):
    _save("sample", status)


def run_name():
    """One name for as long as the usage file lives, so its rows are never counted twice."""
    with closing(_connect()) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK (id = 1), name TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO run VALUES (1, ?)", (f"{datetime.now(INDIA):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}",))
        return db.execute("SELECT name FROM run").fetchone()[0]


def own_rows():
    with closing(_connect()) as db:
        return db.execute("SELECT * FROM events ORDER BY rowid").fetchall()


def set_past(rows):
    with closing(_connect()) as db, db:
        db.execute("DELETE FROM past")
        db.executemany("INSERT INTO past VALUES (?, ?, ?, ?, ?, ?)", rows)


def _count(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _top(topics, n=8):
    return sorted(_count(t for t in topics if t).items(), key=lambda x: (-x[1], x[0]))[:n]


def summary(days=7):
    """Everything the admin page shows, for the last `days` days including today."""
    today = datetime.now(INDIA).date()
    dates = [(today - timedelta(days=i)).isoformat() for i in reversed(range(days))]
    with closing(_connect()) as db:
        rows = db.execute("SELECT * FROM (SELECT * FROM past UNION ALL SELECT * FROM events) WHERE at >= ? ORDER BY at", (dates[0],)).fetchall()
    questions = [(at[:10], outcome, topic, json.loads(steps), blocked) for at, kind, outcome, topic, steps, blocked in rows if kind == "question"]
    totals = sorted(sum(q[3].values()) for q in questions)
    times = {}
    for q in questions:
        for name, ms in q[3].items():
            times.setdefault(name, []).append(ms)
    by_day = {d: {"day": d, "answered": 0, "officer": 0, "refused": 0} for d in dates}
    for day, outcome, *_ in questions:
        if day in by_day:
            by_day[day][outcome] += 1
    return {
        "questions": {"total": len(questions), **{k: sum(q[1] == k for q in questions) for k in ("answered", "officer", "refused")}},
        "samples": {k: sum(r[1] == "sample" and r[2] == k for r in rows) for k in ("FAQ", "non-FAQ", "incomplete")},
        "ms": {"typical": round(median(totals)), "slowest": totals[-1]} if totals else None,
        "blocked": sum(q[4] for q in questions),
        "days": list(by_day.values()),
        "topics": _top(q[2] for q in questions if q[1] == "answered"),
        "gaps": _top(q[2] for q in questions if q[1] == "officer"),
        "steps": [(name, round(mean(ms))) for name, ms in times.items()],
    }
