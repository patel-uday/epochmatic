"""Local stdio MCP interface. Stdout is reserved for the MCP protocol."""

from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field

from . import config
from .db import Store
from .intake import inspect_source
from .planner import plan, plan_many
from .quota import snapshots
from .service import control, ensure_daemon, status, submit, submit_many


class TrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(
        description="Absolute .py/.ipynb path on the controller host; must integrate checkpoint/resume"
    )
    provider: str = Field(default="auto", description="auto, kaggle, colab, modal or local")
    gpu: str = Field(default="auto", description="auto, T4/L4 etc. for clouds, cpu/cuda for local")
    includes: list[str] = Field(
        default_factory=list, description="Explicit supporting file paths; never credential directories"
    )
    args: list[str] = Field(default_factory=list)
    segment_seconds: int = Field(default=39600, ge=1, le=39600)
    chain: list[str] = Field(
        default_factory=list,
        description="Optional ordered provider cycle, e.g. [kaggle, modal]. Requires provider=auto; skip unavailable members at checkpoint boundaries.",
    )
    estimated_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Optional full-job runtime estimate, seconds; equal speed assumed unless provider_estimates supplied",
    )
    provider_estimates: dict[str, float] = Field(
        default_factory=dict,
        description="Optional full-job runtime seconds per provider for this exact workload; measured speed improves replanning",
    )


def main():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise RuntimeError("Install epochmatic[mcp] in the same environment") from None
    server = FastMCP(
        "Epochmatic",
        instructions=(
            "Persistent training controller. Inspect source and plan before an authorized launch. "
            "Use start_training for one job, start_trainings for independent concurrent jobs; each returns IDs, not proof of execution. "
            "Use per-job chain=[provider,...] to cycle checkpoint/resume across providers at segment boundaries. "
            "Inputs need SDK/HF resume integration and explicit supporting files. Never upload credentials. "
            "Estimated runtime is conditional; supply estimates if known, otherwise the controller measures progress. "
            "Query get_status for actual progress; get_quota for shared allocations. Unknown Colab capacity is not a daily allowance. "
            "No paid fallback. Pause/cancel are requests until termination is confirmed. Never duplicate an uncertain launch. "
            "No separate skill installation is required."
        ),
    )

    @server.tool()
    def inspect_training(path: str) -> dict:
        """Read a local .py/.ipynb without executing it; identify checkpoint integration and missing inputs."""
        return inspect_source(Path(path))

    @server.tool()
    def get_quota() -> list[dict]:
        """Read provider usage; Colab free remaining capacity is unknown, not a daily fixed quota."""
        return snapshots(config.load(), Store())

    @server.tool()
    def plan_training(
        path: str,
        provider: str = "auto",
        gpu: str = "auto",
        segment_seconds: int = 39600,
        chain: list[str] | None = None,
        estimated_seconds: float | None = None,
        provider_estimates: dict[str, float] | None = None,
    ) -> dict:
        """Read-only current allocation plan. It does not upload code or start a benchmark."""
        inspection = inspect_source(Path(path))
        cfg = config.load()
        result = plan(
            {
                "provider": provider,
                "gpu": gpu,
                "segment_seconds": segment_seconds,
                "chain": chain or [],
                "estimated_seconds": estimated_seconds,
                "provider_estimates": provider_estimates or {},
            },
            cfg,
            snapshots(cfg, Store()),
            Store().segments(),
        )
        return {"inspection": inspection, "plan": result}

    @server.tool()
    def start_training(
        path: str,
        provider: str = "auto",
        gpu: str = "auto",
        includes: list[str] | None = None,
        args: list[str] | None = None,
        segment_seconds: int = 39600,
        chain: list[str] | None = None,
        estimated_seconds: float | None = None,
        provider_estimates: dict[str, float] | None = None,
    ) -> dict:
        """Execute a user-authorized training run; uploads selected code to the chosen provider.

        Requires a resumable SDK/HF integration. The controller continues after this tool returns.
        """
        jid = submit(
            path,
            provider=provider,
            gpu=gpu,
            includes=includes or [],
            args=args or [],
            segment_seconds=segment_seconds,
            chain=chain or [],
            estimated_seconds=estimated_seconds,
            provider_estimates=provider_estimates,
        )
        ensure_daemon()
        return {
            "job_id": jid,
            "state": "queued",
            "note": "Queued is not proof that a GPU is running; query get_status.",
        }

    @server.tool()
    def plan_trainings(jobs: list[TrainingRequest]) -> dict:
        """Read-only independent batch preview: slots and quota are shared across jobs.

        Supports two Kaggle jobs if configured slots and quota permit, mixed providers,
        and a per-job checkpoint chain. Greedy batch packing; conditional runtime model,
        not a globally optimal multi-job schedule. No uploads or training are started.
        """
        if not 1 <= len(jobs) <= 32:
            raise ValueError("Plan between 1 and 32 independent jobs")
        cfg, store = config.load(), Store()
        specs = [job.model_dump() for job in jobs]
        inspections = [inspect_source(Path(job.path)) for job in jobs]
        return {"inspections": inspections, **plan_many(specs, cfg, snapshots(cfg, store), store.segments())}

    @server.tool()
    def start_trainings(jobs: list[TrainingRequest]) -> dict:
        """Start a user-authorized batch of 1-32 independent notebooks/scripts.

        Stage all inputs before queueing. Each job may specify provider/device and a
        checkpoint chain. Jobs run concurrently within configured slots and quota;
        unavailable jobs wait. Queued does not mean running. Not distributed training
        of a single model. Inspect/plan first; get_status verifies actual progress.
        """
        ids = submit_many([job.model_dump() for job in jobs])
        ensure_daemon()
        return {
            "jobs": [{"job_id": jid, "state": "queued"} for jid in ids],
            "note": "Controller enforces slots/quota; query each job with get_status.",
        }

    @server.tool()
    def get_status(job_id: str) -> dict:
        """Get persisted training state, progress, checkpoint step, and conditional live ETA."""
        return status(job_id)

    @server.tool()
    def list_jobs() -> list[dict]:
        """List this controller's jobs."""
        return [{"id": j["id"], "state": j["state"], "entry": j["spec"]["entry"]} for j in Store().jobs()]

    @server.tool()
    def pause_training(job_id: str) -> dict:
        """Request a cooperative checkpoint/stop; some providers require manual cancellation."""
        control(job_id, "pause")
        ensure_daemon()
        return {"job_id": job_id, "state": Store().job(job_id)["state"]}

    @server.tool()
    def resume_training(job_id: str) -> dict:
        """Resume a user-authorized paused job from verified committed state."""
        control(job_id, "resume")
        ensure_daemon()
        return {"job_id": job_id, "state": "queued"}

    @server.tool()
    def cancel_training(job_id: str) -> dict:
        """Request cancellation; do not claim cancelled until workers have ended."""
        control(job_id, "cancel")
        ensure_daemon()
        return {"job_id": job_id, "state": Store().job(job_id)["state"]}

    server.run(transport="stdio")
