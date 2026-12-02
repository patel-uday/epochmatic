from __future__ import annotations

import csv
import io
import json
import math
import shutil
import subprocess
from datetime import datetime, timezone

from .util import command, now


def finite(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("Invalid provider quota value")
    return result


def parse_kaggle(raw: str) -> dict:
    rows = list(csv.DictReader(io.StringIO(raw.strip())))
    row = next((r for r in rows if r.get("resource", "").upper() == "GPU"), None)
    if row is None:
        raise ValueError("Provider returned no GPU quota")
    return {
        "provider": "kaggle",
        "period": "weekly",
        "unit": "hours",
        "source": "provider",
        "used": finite(row["used"].removesuffix("h")),
        "total": finite(row["total"].removesuffix("h")),
        "remaining": finite(row["remaining"].removesuffix("h")),
        "reset_at": row.get("refreshAt"),
        "observed_at": now(),
    }


def snapshots(config: dict, store=None) -> list[dict]:
    result = []
    for name in ("kaggle", "colab", "modal", "local"):
        cfg = config["providers"][name]
        item = {
            "provider": name,
            "enabled": cfg["enabled"],
            "remaining": None,
            "used": None,
            "total": None,
            "source": "unknown",
            "observed_at": now(),
        }
        try:
            if not cfg["enabled"]:
                item["note"] = "Not configured; run epochmatic init"
            elif name == "kaggle":
                item.update(parse_kaggle(command(["kaggle", "quota", "--csv"])))
            elif name == "modal":
                summary = json.loads(command(["modal", "billing", "summary", "--json"]))
                used, total = finite(summary["metered_cost"]), finite(cfg["credit_allowance"])
                today = datetime.now(timezone.utc)
                reset = today.replace(
                    year=today.year + (today.month == 12),
                    month=today.month % 12 + 1,
                    day=1,
                    hour=0,
                    minute=0,
                    second=0,
                    microsecond=0,
                )
                item.update(
                    period="monthly",
                    unit="USD",
                    source="provider_usage_configured_allowance",
                    used=used,
                    total=total,
                    remaining=max(0, total - used),
                    reset_at=reset.isoformat(),
                    note="Allowance is user-configured; usage may lag. Includes other workspace jobs.",
                )
                item["estimated_device_hours"] = {
                    gpu: max(0, total - used - cfg["reserve_usd"]) / finite(rate)
                    for gpu, rate in cfg.get("hourly_upper_bound", {}).items()
                    if finite(rate) > 0
                }
            elif name == "colab":
                item.update(
                    period="dynamic",
                    unit="hours",
                    note=(
                        "Free capacity and reset are unpublished. This is NOT a daily allowance or reset countdown."
                    ),
                )
                if store:
                    timestamp = datetime.now(timezone.utc).timestamp()
                    cutoff = timestamp - 86400
                    recorded = 0.0
                    for segment in store.segments():
                        detail = segment["detail"]
                        if segment["provider"] != name or not detail.get("finished_at"):
                            continue
                        end = detail["finished_at"]
                        start = end - detail.get("elapsed", 0)
                        recorded += max(0, min(end, timestamp) - max(start, cutoff)) / 3600
                    item["observed_24h_hours"] = recorded
                    item["usage_note"] = (
                        "Recorded completed-worker time; excludes active sessions and unobserved usage."
                    )
                item["cli_ready"] = bool(shutil.which("colab") and cfg["cli_enabled"])
            else:
                item.update(
                    period="unmetered",
                    unit="hours",
                    note="Your own CPU/GPU; electricity and hosting may cost.",
                )
        except (RuntimeError, ValueError, OSError, KeyError, StopIteration, subprocess.TimeoutExpired):
            item["note"] = (
                "Quota unavailable: check provider login, CLI version, and account access. Launch blocked."
            )
        item["reserved"] = (
            sum(s["reservation"] for s in store.segments(active=True) if s["provider"] == name)
            if store
            else 0
        )
        result.append(item)
    return result
