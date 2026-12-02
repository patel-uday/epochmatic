import pytest

from epochmatic import config


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("EPOCHMATIC_HOME", str(tmp_path / "state"))
    cfg = config.defaults()
    cfg["poll_seconds"] = 0.1
    config.save(cfg)
    return tmp_path
