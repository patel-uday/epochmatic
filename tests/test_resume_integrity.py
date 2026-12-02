"""Private regression checks for the claims made in the user recovery guide."""
import json
import time
from pathlib import Path

import psutil
import pytest

from epochmatic import config
from epochmatic.db import Store
from epochmatic.sdk import Session
from epochmatic.providers import Local
from epochmatic.service import Controller, status, submit
from epochmatic.util import atomic_json, read_json


@pytest.mark.parametrize("failure", ["corrupt", "code_mismatch"])
def test_sdk_rejects_latest_checkpoint_without_fallback(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("EM_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    monkeypatch.setenv("EM_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("EM_CODE_ID", "original-code")
    session = Session()
    session.commit({"value": 1}, 10)
    session.commit({"value": 2}, 20)
    latest = session.latest()
    if failure == "corrupt":
        (latest / "state.json").write_text("changed")
        message = "integrity"
    else:
        monkeypatch.setenv("EM_CODE_ID", "changed-code")
        message = "different code"
    with pytest.raises(ValueError, match=message):
        session.restore()
    assert json.loads((session.checkpoint_dir / "latest.json").read_text())["version"] == latest.name


def test_real_worker_kill_recovers_retained_checkpoint():
    source = Path(__file__).resolve().parents[1] / "examples/counter.py"
    jid = submit(str(source), provider="local", gpu="cpu", segment_seconds=60)
    controller = Controller()
    controller.tick()
    first = Store().segments(jid)[0]
    root = config.job_dir(jid) / "segments" / first["id"]
    deadline = time.monotonic() + 30
    while status(jid)["detail"].get("checkpoint_step", 0) < 5:
        assert time.monotonic() < deadline, status(jid)
        controller.tick()
        time.sleep(0.05)
    retained = status(jid)["detail"]["checkpoint_step"]
    worker = psutil.Process(first["handle"]["pid"])
    children = worker.children(recursive=True)
    for child in children:
        child.kill()
    worker.kill()
    psutil.wait_procs([worker, *children], timeout=5)
    assert not (root / "result.json").exists()
    controller = Controller()
    while status(jid)["state"] != "complete":
        assert time.monotonic() < deadline, status(jid)
        assert status(jid)["state"] not in {"failed", "needs_attention"}, status(jid)
        controller.tick()
        time.sleep(0.05)
    segments = Store().segments(jid)
    assert len(segments) == 2
    resumed_root = config.job_dir(jid) / "segments" / segments[-1]["id"]
    assert read_json(resumed_root / "resume.json")["step"] == retained
    assert (config.job_dir(jid) / "outputs/result.txt").read_text() == "3240"


def test_simulated_provider_chain_resumes_at_segment_boundaries(monkeypatch):
    """Real CPU workers behind fake cloud adapters; no cloud account or torch needed."""
    cfg = config.load()
    cfg["providers"]["local"]["enabled"] = False
    cfg["providers"]["kaggle"]["enabled"] = True
    cfg["providers"]["modal"].update(
        enabled=True, free_spend_limit_verified=True, hourly_upper_bound={"T4": 1}
    )
    config.save(cfg)

    class FakeProvider(Local):
        def submit(self, root, config, gpu):
            spec = read_json(root / "spec.json")
            spec["require_gpu"] = False
            atomic_json(root / "spec.json", spec)
            return super().submit(root, config, gpu)

    monkeypatch.setattr("epochmatic.service.adapter", lambda name: FakeProvider())
    monkeypatch.setattr("epochmatic.service.snapshots", lambda cfg, store: [
        {"provider": "kaggle", "remaining": 30}, {"provider": "modal", "remaining": 30}
    ])
    source = Path(__file__).resolve().parents[1] / "examples/counter.py"
    jid = submit(str(source), chain=["kaggle", "modal"], gpu="T4", segment_seconds=1)
    controller = Controller()
    deadline = time.monotonic() + 45
    while status(jid)["state"] != "complete":
        assert time.monotonic() < deadline, status(jid)
        assert status(jid)["state"] not in {"failed", "needs_attention"}, status(jid)
        controller.tick()
        time.sleep(0.05)
    segments = Store().segments(jid)
    assert [s["provider"] for s in segments[:2]] == ["kaggle", "modal"]
    acknowledgements = [read_json(config.job_dir(jid) / "segments" / s["id"] / "resume.json")
                        for s in segments[1:]]
    assert acknowledgements and all(item["step"] > 0 for item in acknowledgements)
    assert (config.job_dir(jid) / "outputs/result.txt").read_text() == "3240"
