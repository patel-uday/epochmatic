from __future__ import annotations

import math
import shutil
from datetime import datetime, timezone

from .quota import finite
from .scheduling import completion_schedule, compute_budget, validate_options


def plan(spec: dict, config: dict, quotas: list[dict], segments=()) -> dict:
    if not 1 <= spec.get("segment_seconds", 3600) <= 39600:
        raise ValueError("Segment duration must be between 1 and 39600 seconds")
    spec = {"min_segment_seconds": min(5, spec.get("segment_seconds", 3600)), **spec}
    validate_options(
        spec.get("provider", "auto"),
        spec.get("chain", ()),
        spec.get("estimated_seconds"),
        spec.get("provider_estimates"),
    )
    requested = spec.get("provider", "auto")
    gpu = spec.get("gpu", "auto")
    gpu = gpu.lower() if gpu.lower() in {"auto", "cpu", "cuda"} else gpu.upper()
    choices, rejected = [], []
    quotas = {q["provider"]: q for q in quotas}
    order = ["kaggle", "colab", "modal", "local"]
    if spec.get("chain"):
        order = list(spec["chain"])
        previous = [s for s in segments if s.get("job_id") == spec.get("job_id") and s["state"] == "finished"]
        if previous and previous[-1]["provider"] in order:
            cursor = (order.index(previous[-1]["provider"]) + 1) % len(order)
            order = order[cursor:] + order[:cursor]
    if requested != "auto":
        if requested not in order:
            raise ValueError("Unknown provider")
        order = [requested]
    for index, name in enumerate(order):
        cfg = config["providers"][name]
        q = quotas.get(name, {})
        reason = None
        selected_gpu = (
            gpu
            if gpu != "auto"
            else ("T4" if name != "local" else "cuda" if shutil.which("nvidia-smi") else "cpu")
        )
        seconds = min(spec.get("segment_seconds", 3600), cfg.get("max_segment_seconds", 3600))
        slots = int(cfg["slots"])
        active = [
            s
            for s in segments
            if s["provider"] == name and s["state"] in {"launching", "running", "uncertain", "collecting"}
        ]
        reserved = sum(s["reservation"] for s in active)
        capacity, reservation = 1e12, 0.0
        available_compute = 1e12 if name == "local" else None
        segment_limit = seconds
        if not cfg["enabled"]:
            reason = "Not enabled"
        elif len(active) >= slots:
            reason = "All managed slots are reserved"
        elif name == "kaggle":
            if selected_gpu not in {"T4", "L4"}:
                reason = "Kaggle adapter requires T4 or L4"
            elif q.get("remaining") is None:
                reason = "Provider quota unavailable"
            else:
                capacity = finite(q["remaining"])
                available_compute = compute_budget(max(0, capacity - reserved) * 3600, segment_limit)
                seconds = min(seconds, math.floor((capacity - reserved) * 3600) - 600)
                reservation = (max(0, seconds) + 600) / 3600
        elif name == "modal":
            rates = cfg.get("hourly_upper_bound", {})
            rate = rates.get(selected_gpu)
            if not cfg["free_spend_limit_verified"]:
                reason = "Verify provider out-of-pocket spend limit before enabling free-only Modal"
            elif not rate or not math.isfinite(float(rate)) or rate <= 0:
                reason = "Set a conservative all-resource hourly bound for this GPU during init"
            elif q.get("remaining") is None:
                reason = "Billing unavailable"
            else:
                # Count unbilled managed allocations conservatively for this UTC month.
                month = datetime.now(timezone.utc).strftime("%Y-%m")
                ledger = sum(
                    s["reservation"]
                    for s in segments
                    if s["provider"] == name and s["created"].startswith(month)
                )
                capacity = max(0, min(q["remaining"], cfg["credit_allowance"] - ledger) - cfg["reserve_usd"])
                available_compute = compute_budget(max(0, capacity - reserved) / rate * 3600, segment_limit)
                seconds = min(seconds, math.floor(max(0, capacity - reserved) / rate * 3600) - 600)
                reservation = (max(0, seconds) + 600) / 3600 * rate
        elif name == "colab":
            if selected_gpu not in {"T4", "L4", "A100", "H100"}:
                reason = "Use local CPU execution; Colab adapter is for eligible GPU runtimes"
            elif not cfg["cli_enabled"] or not shutil.which("colab"):
                reason = "Official CLI integration not enabled/installed"
            else:
                previous = [
                    s for s in segments if s["provider"] == name and s["state"] in {"uncertain", "lost"}
                ]
                if previous:
                    reason = "Reconcile prior Colab allocation before another launch"
        elif name == "local":
            if selected_gpu not in {"cpu", "cuda"}:
                reason = "Local device must be cpu or cuda"
            elif selected_gpu == "cpu" and gpu == "auto" and requested == "auto":
                reason = (
                    "Automatic GPU jobs wait for a GPU; choose --provider local --gpu cpu for CPU execution"
                )
        if seconds < spec.get("min_segment_seconds", 5):
            reason = "Not enough free allocation for a useful segment and safety margin"
        if reason:
            rejected.append({"provider": name, "reason": reason})
        else:
            estimated = spec.get("provider_estimates", {}).get(name, spec.get("estimated_seconds"))
            if estimated:
                # Avoid reserving an eleven-hour slot budget for an estimated one-hour job.
                # A low estimate ends at a checkpoint and replans; it never grants extra quota.
                seconds = min(
                    seconds,
                    max(spec.get("min_segment_seconds", 5), math.ceil(min(seconds, estimated * 1.2 + 30))),
                )
                if name == "kaggle":
                    reservation = (seconds + 600) / 3600
                elif name == "modal":
                    reservation = (
                        (seconds + 600) / 3600 * config["providers"][name]["hourly_upper_bound"][selected_gpu]
                    )
            choices.append(
                {
                    "provider": name,
                    "gpu": selected_gpu,
                    "seconds": seconds,
                    "reservation": reservation,
                    "capacity": capacity,
                    "slots": slots,
                    "score": index,
                    "compute_budget_seconds": available_compute,
                    "max_segment_seconds": segment_limit,
                    "reason": "First feasible provider in free-allocation preference order",
                }
            )
    modeled = completion_schedule([c for c in choices if c["compute_budget_seconds"] is not None], spec)
    if modeled and not spec.get("chain"):
        first = modeled["route"][0]["provider"]
        choices.sort(key=lambda c: c["provider"] != first)
        choices[0]["reason"] = (
            "Lowest estimated completion time among enumerated known-capacity routes"
            if modeled["completes_with_current_known_capacity"]
            else "Most estimated work within currently known capacity; completion requires replanning"
        )
    return {
        "selected": choices[0] if choices else None,
        "alternatives": choices[1:],
        "unavailable": rejected,
        "strategy": "explicit cyclic chain"
        if spec.get("chain")
        else "completion model when estimates exist; otherwise conservative free-first",
        "estimate": "measuring",
        "future_schedule": "Replanned at boundaries; future capacity is conditional.",
        "completion_model": modeled if not spec.get("chain") else None,
        "chain": order if spec.get("chain") else None,
    }


def plan_many(specs, config, quotas, segments=()):
    """Greedy batch admission preview, sharing the same reservation arithmetic as execution."""
    from .util import now

    if not 1 <= len(specs) <= 32:
        raise ValueError("Plan between 1 and 32 independent jobs")
    reservations, jobs = list(segments), []
    for index, spec in enumerate(specs):
        decision = plan(spec, config, quotas, reservations)
        jobs.append({"index": index, "path": spec.get("path"), "plan": decision})
        selected = decision["selected"]
        if selected:
            reservations.append(
                {
                    "job_id": f"preview-{index}",
                    "provider": selected["provider"],
                    "reservation": selected["reservation"],
                    "state": "launching",
                    "created": now(),
                }
            )
    return {
        "jobs": jobs,
        "strategy": "Greedy request-order batch admission; per-job conditional completion model. Revalidated on launch.",
    }
