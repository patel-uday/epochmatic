"""Small deterministic completion model; no LLM or profiling execution required."""

import math
from itertools import permutations

PROVIDERS = ("kaggle", "colab", "modal", "local")


def validate_options(provider="auto", chain=(), estimated_seconds=None, provider_estimates=None):
    if provider not in ("auto", *PROVIDERS):
        raise ValueError("Unknown provider")
    if chain and (provider != "auto" or any(p not in PROVIDERS for p in chain)):
        raise ValueError("A chain requires provider=auto and known provider names")
    if len(set(chain)) != len(chain):
        raise ValueError("List each chain provider once; the chain cycles automatically")
    estimates = provider_estimates or {}
    if any(p not in PROVIDERS for p in estimates):
        raise ValueError("Unknown provider in runtime estimates")
    for value in [estimated_seconds, *estimates.values()]:
        if value is not None and (not math.isfinite(float(value)) or float(value) <= 0):
            raise ValueError("Runtime estimates must be positive finite seconds")


def compute_budget(seconds, segment_limit, margin=600):
    """Compute capacity after reserving a margin for every bounded segment."""
    count = math.floor(seconds / (segment_limit + margin))
    return count * segment_limit + max(0, seconds - count * (segment_limit + margin) - margin)


def completion_schedule(choices, spec):
    """Enumerate ordered provider subsets (at most 64).

    For each order consume its available capacity until finished. Compare predicted
    makespan including per-segment overhead. This is optimal over these enumerated
    routes, conditional on fixed speeds/budgets, immediate availability and no resets.
    It is not a global optimizer for several jobs or uncertain future allocations.
    """
    estimates = spec.get("provider_estimates", {})
    fallback = spec.get("estimated_seconds")
    known = [c for c in choices if estimates.get(c["provider"], fallback)]
    best = None
    partial = None
    for size in range(1, len(known) + 1):
        for order in permutations(known, size):
            work, elapsed, route = 1.0, 0.0, []
            for candidate in order:
                name = candidate["provider"]
                full_seconds = float(estimates.get(name, fallback))
                seconds = min(work * full_seconds, candidate["compute_budget_seconds"])
                if seconds < spec.get("min_segment_seconds", 5):
                    continue
                count = max(1, math.ceil(seconds / candidate["max_segment_seconds"]))
                elapsed += seconds + 600 * count
                work = max(0, work - seconds / full_seconds)
                route.append({"provider": name, "compute_seconds": seconds, "segments": count})
                if work < 1e-9:
                    break
            if not route:
                continue
            result = {"route": route, "estimated_elapsed_seconds": elapsed, "remaining_work": work}
            if work < 1e-9:
                if best is None or (elapsed, len(route)) < (
                    best["estimated_elapsed_seconds"],
                    len(best["route"]),
                ):
                    best = result
            elif partial is None or (work, elapsed) < (
                partial["remaining_work"],
                partial["estimated_elapsed_seconds"],
            ):
                partial = result
    result = best or partial
    if result:
        result["completes_with_current_known_capacity"] = best is not None
        result["assumptions"] = (
            "Fixed supplied/measured speeds; 600s overhead per segment; currently available slots and quotas; "
            "excludes queues, quota resets, unknown capacity and future contention. Equal speed is assumed "
            "where only estimated_seconds was supplied. Partial routes are not completion promises."
        )
    return result
