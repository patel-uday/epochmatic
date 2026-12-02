"""A dependency-free training-shaped job for testing handoff and resume."""
import time

from epochmatic.sdk import Session

TOTAL_STEPS = 80
session = Session()
step, state = session.restore()
value = state.get("value", 0)
for step in range(step + 1, TOTAL_STEPS + 1):
    time.sleep(0.05)
    value += step
    session.report(step, TOTAL_STEPS, loss=1 / step)
    if step % 5 == 0 or session.should_stop:
        session.commit({"value": value}, step)
    if session.should_stop:
        break
else:
    (session.output_dir / "result.txt").write_text(str(value), encoding="utf-8")
