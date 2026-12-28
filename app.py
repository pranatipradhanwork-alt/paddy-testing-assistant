"""Web app: a chat with the agent and a form that checks a full sample.

Conversations live in memory until the app restarts. Only counts and times are
saved, for the admin page (see monitor.py). That page is off unless the server
has an ADMIN_PASSWORD.
"""
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import unquote
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import history
import monitor
from agent import Assistant
from categories import CATEGORIES
from checker import LIMITS, OPTIONAL, SEASON, check_paddy
from readings import LABELS, explain
from search import get_search


@asynccontextmanager
async def lifespan(app):
    get_search()  # load the models once, before the first question
    app.state.assistant = Assistant()
    yield


app = FastAPI(title="Paddy testing assistant", lifespan=lifespan)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    thread: str | None = Field(default=None, max_length=64)
    grade: str = Field(default="A", pattern="^(A|Common)$")


class CheckIn(BaseModel):
    readings: dict[str, float]
    grade: str = Field(default="A", pattern="^(A|Common)$")


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/photos/{name}")
def photo(name: Literal["sacks.jpg", "kit.jpg"]):
    return FileResponse(Path(__file__).parent / "static" / "photos" / name)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/limits")
def limits():
    return {"season": SEASON, "limits": [
        {"id": name, "label": LABELS[name], "limit": float(limit),
         "items": CATEGORIES.get(name, []), "optional": name in OPTIONAL} for name, limit in LIMITS.items()]}


@app.post("/chat")
def chat(body: ChatIn):
    thread = body.thread or uuid4().hex
    answer = app.state.assistant.chat(thread, body.message, body.grade)
    monitor.record_chat(answer)
    return {"thread": thread, **answer}


@app.post("/check")
def check(body: CheckIn):
    try:
        result = check_paddy(body.readings, body.grade)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    monitor.record_sample(result["status"])
    return {**result, "text": explain(result)}


@app.get("/admin")
def admin():
    if not os.getenv("ADMIN_PASSWORD"):
        raise HTTPException(404)
    return FileResponse(Path(__file__).parent / "static" / "admin.html")


WRONG_TRIES = []  # times of recent wrong passwords


@app.get("/admin/data")
def admin_data(days: int = Query(7, ge=1, le=90), x_admin_password: str = Header("", max_length=600)):
    password = os.getenv("ADMIN_PASSWORD")
    if not password:
        raise HTTPException(404)
    now = time.monotonic()
    WRONG_TRIES[:] = [t for t in WRONG_TRIES if now - t < 600]
    if len(WRONG_TRIES) >= 10:
        raise HTTPException(429, "Too many wrong passwords. Try again in 10 minutes.")
    if not secrets.compare_digest(unquote(x_admin_password).encode(), password.encode()):
        WRONG_TRIES.append(now)
        raise HTTPException(401, "Wrong password.")
    return monitor.summary(days) | {"history": history.STATE}
