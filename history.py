"""Keeps the usage counts when free hosting restarts and loses its disk.

Each run of the app writes its own file in a private Hugging Face dataset, so a
new run can never overwrite an older one. At the start the older files are read back.
It is off unless HISTORY_TOKEN is set.
"""
import json
import logging
import os
import threading
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi

import monitor

EVERY = 120  # seconds between saves; a sudden restart can lose this much
STATE = {"on": False, "loaded": False, "saved": None, "failed": False}  # shown on the admin page
log = logging.getLogger("paddy")


class History:
    def __init__(self, api, repo):
        self.api, self.repo, self.sent = api, repo, 0

    def load(self):
        rows = []
        for name in self.api.list_repo_files(self.repo, repo_type="dataset"):
            if name.startswith("runs/") and name != self.file():
                path = self.api.hf_hub_download(self.repo, name, repo_type="dataset")
                rows += [json.loads(line) for line in Path(path).read_text().splitlines()]
        monitor.set_past(rows)
        STATE["loaded"] = True

    def save(self):
        rows = monitor.own_rows()
        if len(rows) == self.sent:
            return
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        self.api.upload_file(path_or_fileobj=text.encode(), path_in_repo=self.file(), repo_id=self.repo,
                             repo_type="dataset", commit_message="Usage counts")
        self.sent = len(rows)
        STATE["saved"] = datetime.now(monitor.INDIA).isoformat(timespec="seconds")

    def file(self):
        return f"runs/{monitor.run_name()}.jsonl"

    def sync(self):
        """Saving works even if loading failed, because each run has its own file."""
        failed = False
        for step in ([] if STATE["loaded"] else [self.load]) + [self.save]:
            try:
                step()
            except Exception as error:  # history must never stop the app
                failed = True
                log.warning("history %s failed: %s", step.__name__, type(error).__name__)
        STATE["failed"] = failed


def start():
    token, repo = os.getenv("HISTORY_TOKEN"), os.getenv("HISTORY_REPO")
    if not token or not repo:
        return
    STATE["on"] = True
    history = History(HfApi(token=token.strip()), repo)

    def loop():
        while True:
            history.sync()
            threading.Event().wait(EVERY)
    threading.Thread(target=loop, daemon=True, name="history").start()
