"""Starts the same app on a free Hugging Face Space.

Free Spaces must use Gradio and declare a GPU function. The page and the API are
our own FastAPI app; the model runs on the CPU, so visitors need no GPU quota.
"""
import os

os.environ.setdefault("PADDY_MODEL", "paddy-qlora")
os.environ.setdefault("PADDY_DEVICE", "cpu")

import spaces  # must come before torch
from gradio import Server

import writer
from agent import Assistant
from app import app
from search import get_search


@spaces.GPU
def _unused():
    """Free Spaces refuse to start without a GPU function."""


get_search()
app.state.assistant = Assistant()
writer.load_model(os.environ["PADDY_MODEL"])

server = Server(title="Paddy testing assistant", docs_url=None, redoc_url=None)
server.include_router(app.router)

if __name__ == "__main__":
    server.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
