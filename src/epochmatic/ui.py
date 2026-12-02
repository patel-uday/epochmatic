from datetime import datetime

from rich.console import Console
from rich.table import Table
from rich.text import Text

console = Console()
BANNER = r"""
  ___                 _                     _   _
 | __|_ __  ___  __| |_  _ __  __ _ __ _| |_(_) __
 | _|| '_ \/ _ \/ _| ' \| '  \/ _` / _` |  _| |/ _|
 |___| .__/\___/\__|_||_|_|_|_\__,_\__,_|\__|_|\__|
     |_|       E P O C H M A T I C
"""


def banner():
    console.print(Text(BANNER, style="bold cyan"))


def bar(used, total, width=22):
    if used is None or not total:
        return "[" + "?" * width + "]  unknown"
    fraction = max(0, min(1, used / total))
    n = round(width * fraction)
    return "[" + "#" * n + "-" * (width - n) + f"]  {fraction:.0%} used"


def quota_table(items):
    table = Table(title="Free allocations", expand=True)
    for column in ("Provider / period", "Usage", "Remaining / reset"):
        table.add_column(column)
    for q in items:
        unit = q.get("unit", "")
        usage = bar(q.get("used"), q.get("total"))
        if q.get("used") is not None:
            usage += f"\n{q['used']:.2f} / {q['total']:.2f} {unit}"
        remaining = "unknown" if q["remaining"] is None else f"{q['remaining']:.2f} {unit}"
        reset = q.get("reset_at") or "not published" if q["provider"] == "colab" else q.get("reset_at", "—")
        info = f"{remaining}\nReset: {reset}\n{q.get('note', '')}"
        if q.get("reserved"):
            info += f"\nReserved: {q['reserved']:.2f} {unit}"
        if "observed_24h_hours" in q:
            info += f"\nRecorded here, last 24h: {q['observed_24h_hours']:.2f} h (not quota)\n{q.get('usage_note', '')}"
        for gpu, hours in q.get("estimated_device_hours", {}).items():
            info += f"\n~{hours:.1f} {gpu} h at configured cost bound (before reservations)"
        table.add_row(Text(f"{q['provider']} / {q.get('period', 'not configured')}"), Text(usage), Text(info))
    console.print(table)
    console.print("Source labels and collection timestamps are available with --json.", style="dim")


def job_view(job):
    console.print(Text(f"{job['id']}  {job['state']}  {job['spec']['entry']}", style="bold"))
    event = job.get("progress")
    if event:
        console.print(
            Text(
                f"{bar(event.get('step'), event.get('total'))}  "
                f"step {event.get('step')} / {event.get('total')}"
            )
        )
    estimate = job.get("forecast", {})
    if estimate.get("state") == "estimated":
        hours = estimate["remaining_compute_seconds"] / 3600
        finish = datetime.fromisoformat(estimate["finish_at"]).astimezone().strftime("%a %b %d %I:%M %p %Z")
        console.print(
            Text(
                f"Remaining training: ~{hours:.2f} h | Conditional finish: {finish} | "
                f"Confidence: {estimate['confidence']}"
            )
        )
        console.print(Text(estimate["conditional"], style="dim"))
    elif job["state"] == "running":
        console.print("Measuring training speed…", style="dim")
    console.print(Text(job["detail"].get("reason", "")))
