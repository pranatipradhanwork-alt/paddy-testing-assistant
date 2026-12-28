from pathlib import Path

import pytest

import history
import monitor


class Hub:
    """A stand-in for the private dataset, kept in a folder."""
    def __init__(self, folder):
        self.folder, self.down, self.uploads = folder, False, 0

    def _check(self):
        if self.down:
            raise ConnectionError

    def list_repo_files(self, repo, repo_type):
        self._check()
        return [".gitattributes"] + [str(p.relative_to(self.folder)) for p in self.folder.rglob("*.jsonl")]

    def hf_hub_download(self, repo, name, repo_type):
        self._check()
        return str(self.folder / name)

    def upload_file(self, path_or_fileobj, path_in_repo, **_):
        self._check()
        self.uploads += 1
        path = Path(self.folder, path_in_repo)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path_or_fileobj)


@pytest.fixture
def hub(tmp_path):
    folder = tmp_path / "hub"
    folder.mkdir()
    return Hub(folder)


@pytest.fixture
def run(tmp_path, monkeypatch, hub):
    """Starts a new run; a different name means the old disk was lost."""
    def new(name):
        monkeypatch.setattr(history, "STATE", {"on": True, "loaded": False, "saved": None, "failed": False})
        monkeypatch.setenv("PADDY_DB", str(tmp_path / f"{name}.db"))
        return history.History(hub, "me/usage")
    return new


def total():
    return monitor.summary()["samples"]["FAQ"]


def test_counts_survive_restarts(run):
    for day in range(1, 4):
        h = run(f"disk{day}")
        h.sync()
        monitor.record_sample("FAQ")
        h.sync()
        assert total() == day


def test_same_disk_is_not_counted_twice(run):
    h = run("a")
    monitor.record_sample("FAQ")
    h.sync()
    run("a").sync()
    assert total() == 1


def test_a_failed_load_never_loses_old_counts(run, hub):
    h = run("a")
    monitor.record_sample("FAQ")
    h.sync()
    h, hub.down = run("b"), True
    monitor.record_sample("FAQ")
    h.sync()
    assert history.STATE["failed"] and total() == 1
    hub.down = False
    h.sync()
    assert not history.STATE["failed"] and total() == 2
    run("c").sync()
    assert total() == 2


def test_saves_only_when_something_changed(run, hub):
    h = run("a")
    h.sync()
    assert hub.uploads == 0
    monitor.record_sample("FAQ")
    h.sync()
    h.sync()
    assert hub.uploads == 1


def test_off_without_a_token(monkeypatch):
    monkeypatch.delenv("HISTORY_TOKEN", raising=False)
    monkeypatch.setattr(history, "HfApi", lambda **_: pytest.fail("used the network"))
    history.start()
    assert not history.STATE["on"]
