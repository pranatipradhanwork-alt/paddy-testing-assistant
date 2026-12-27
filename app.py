"""Web app: a chat with the agent and a form that checks a full sample.

Nothing is saved to disk. Conversations live in memory until the app restarts.
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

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
    return {"thread": thread, **app.state.assistant.chat(thread, body.message, body.grade)}


@app.post("/check")
def check(body: CheckIn):
    try:
        result = check_paddy(body.readings, body.grade)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return {**result, "text": explain(result)}
