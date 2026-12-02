from __future__ import annotations

import os
from pathlib import Path

from platformdirs import user_data_path

from .util import atomic_json, read_json


def home() -> Path:
    path = Path(os.environ.get("EPOCHMATIC_HOME", user_data_path("epochmatic", appauthor=False)))
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path.resolve()


def defaults() -> dict:
    return {
        "schema": 1,
        "providers": {
            "local": {"enabled": True, "slots": 1, "max_segment_seconds": 39600},
            "kaggle": {"enabled": False, "slots": 2, "username": "", "max_segment_seconds": 39600},
            "colab": {
                "enabled": False,
                "slots": 1,
                "cli_enabled": False,
                "max_segment_seconds": 10800,
                "cooldown_seconds": 3600,
            },
            "modal": {
                "enabled": False,
                "slots": 1,
                "credit_allowance": 30.0,
                "reserve_usd": 2.0,
                "free_spend_limit_verified": False,
                "max_segment_seconds": 39600,
                "cpu": 1.0,
                "memory_mb": 4096,
            },
        },
        "storage": {"kind": "local", "rclone_remote": "", "retain": 3},
        "poll_seconds": 30,
        "max_failures": 3,
    }


def load() -> dict:
    config = defaults()
    saved = read_json(home() / "config.json", {})
    for key in ("poll_seconds", "max_failures"):
        config[key] = saved.get(key, config[key])
    config["storage"].update(saved.get("storage", {}))
    for name, values in saved.get("providers", {}).items():
        if name in config["providers"]:
            config["providers"][name].update(values)
    return config


def save(config: dict) -> None:
    atomic_json(home() / "config.json", config)


def job_dir(job_id: str) -> Path:
    if not job_id or any(c not in "0123456789abcdef" for c in job_id):
        raise ValueError("Invalid job ID")
    return home() / "jobs" / job_id
