from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone


def forecast(events: list[dict], wait_seconds=0.0) -> dict:
    """Estimate from optimizer steps; discard warmup, rollbacks and device changes."""
    clean = []
    for event in events:
        step, elapsed, total = event.get("step"), event.get("elapsed"), event.get("total")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (step, elapsed, total)):
            continue
        if step < 0 or elapsed < 0 or total <= 0 or step > total:
            continue
        if clean and (event.get("segment") != clean[-1].get("segment") or step < clean[-1]["step"]):
            clean = []
        if not clean or (step > clean[-1]["step"] and elapsed > clean[-1]["elapsed"]):
            clean.append(event)
    if len(clean) < 4:
        return {"state": "measuring", "samples": len(clean)}
    # Skip the first interval (startup/compilation) and use recent valid samples.
    pairs = list(zip(clean[1:], clean[2:], strict=False))[-30:]
    rates = [(b["elapsed"] - a["elapsed"]) / (b["step"] - a["step"]) for a, b in pairs]
    if not rates:
        return {"state": "measuring", "samples": len(clean)}
    smoothed = rates[0]
    for rate in rates[1:]:
        smoothed = 0.25 * rate + 0.75 * smoothed
    remaining = max(0, clean[-1]["total"] - clean[-1]["step"]) * smoothed
    spread = max(0.1, (max(rates) - min(rates)) / max(smoothed, 1e-9))
    return {
        "state": "estimated",
        "seconds_per_step": smoothed,
        "remaining_compute_seconds": remaining,
        "range_seconds": [max(0, remaining * (1 - min(spread, 0.8))), remaining * (1 + spread)],
        "finish_at": (datetime.now(timezone.utc) + timedelta(seconds=remaining + wait_seconds)).isoformat(),
        "confidence": "medium" if len(rates) >= 10 and spread < 0.3 else "low",
        "samples": len(rates),
        "conditional": "Excludes unmeasured evaluation, transfers and provider queues.",
    }
