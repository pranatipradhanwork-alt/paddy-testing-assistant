import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.pop("GROQ_API_KEY", None)  # tests must not use the network or anyone's quota
os.environ.pop("PADDY_MODEL", None)


@pytest.fixture(autouse=True)
def own_usage_file(tmp_path, monkeypatch):
    """Tests must not add to the real counts."""
    monkeypatch.setenv("PADDY_DB", str(tmp_path / "usage.db"))
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
