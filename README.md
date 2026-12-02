# Epochmatic

A self-hosted CLI and MCP server for resumable Python/notebook training on a persistent computer or VPS.

Alpha software. Local execution/recovery and simulated provider chains are covered by automated tests. A real Kaggle CUDA smoke job completed and its model was collected. An operator-assisted Kaggle T4 → local RTX 2050 notebook checkpoint/resume also passed. Fully automatic live cloud-to-cloud handoffs and Modal execution still need validation; the official Colab CLI adapter is experimental. No hosted service or guaranteed free capacity is included.

## Install and set up

With Python 3.11+ already installed, download the pinned alpha into an isolated environment and open the setup wizard in one command (Windows):

```powershell
python -c "import urllib.request;exec(urllib.request.urlopen('https://raw.githubusercontent.com/patel-uday/epochmatic/v0.1.0a4/bootstrap.py').read())"
```

Linux/macOS:

```bash
python3 -c "import urllib.request;exec(urllib.request.urlopen('https://raw.githubusercontent.com/patel-uday/epochmatic/v0.1.0a4/bootstrap.py').read())"
```

This executes the published bootstrap code. You can instead download and inspect [bootstrap.py](https://github.com/patel-uday/epochmatic/blob/v0.1.0a4/bootstrap.py) before running it. The bootstrap downloads the version-pinned GitHub release wheel, verifies its SHA-256 against the release checksum file, installs dependencies, and opens setup. It does not require Git or PyPI publishing credentials. A checksum from the same release detects corruption; it is not an independent publisher signature. Python 3.12+ is needed for the optional Colab integration.

The alpha is also published on [PyPI](https://pypi.org/project/epochmatic/0.1.0a4/). If you already use a Python virtual environment, install and configure it directly:

```bash
python -m pip install "epochmatic[all]==0.1.0a4"
epochmatic init --install-providers
```

Alternatively, download the source archive, enter its directory, and run:

```bash
python3 install.py
```

On Windows use `python install.py`. The installer creates a user-level virtual environment, installs the package and cloud/notebook/MCP dependencies, creates a launcher, then opens onboarding. It uses no sudo. Python 3.11+ and internet access are required; use Python 3.12+ on Linux/macOS for all three cloud integrations. Add the printed launcher directory to PATH if needed. `--prefix PATH --no-setup` supports an isolated installation.

The wizard prints the wordmark and offers a keyboard-driven provider checklist: use arrows to move, Space to select, and Enter to continue. Storage uses a selection menu too. Basic/redirected consoles get numbered options instead. Unsupported Colab configurations are disabled. A failed provider can be retried or skipped while other setup continues; completed steps are saved. Official provider logins still use each provider's own authentication interface.

Choose local storage or Google Drive backup through [rclone](https://rclone.org/drive/). The installer can add an official rclone binary into its user-owned environment after checking its published SHA-256 digest. On a headless VPS follow rclone's remote authorization flow. This avoids embedding a developer's OAuth credentials or copying a private Google login into the project.

**Storage and compute are independent. Drive backup still allows local CPU execution.** Local storage needs no Google account. Drive backup copies committed checkpoints/results from the controller; it is not a remote worker filesystem and cannot recover an upload that never reached the controller.

For development:

```bash
python -m venv .venv
# activate .venv using your shell
python -m pip install -e '.[all,dev]'
epochmatic init
```

## Try a real local recovery run without cloud accounts

```bash
epochmatic run examples/counter.py --provider local --gpu cpu --segment-seconds 2
epochmatic status --watch
```

The example checkpoints at safe points, resumes through bounded segments, and writes `result.txt` with the sum 1 through 80. This is a recovery demonstration, not a GPU benchmark. `epochmatic fetch JOB_ID ./results` copies collected results into a new directory.

## Bring your training

```bash
epochmatic inspect train.py
epochmatic plan train.py --provider auto --gpu auto
epochmatic run train.py --include model.py --include data_config.json
epochmatic run train.ipynb --provider kaggle --gpu T4
epochmatic run train.py --provider modal --gpu T4
epochmatic run train.py --provider local --gpu cpu
epochmatic quota
epochmatic status JOB_ID --json
epochmatic logs JOB_ID
epochmatic pause JOB_ID
epochmatic resume JOB_ID
epochmatic cancel JOB_ID
```

Use repeated `--arg VALUE` to forward script arguments (for options beginning with a dash, use `--arg=--epochs --arg=10`). Only the entrypoint, sibling `requirements.txt`, and explicitly included supporting files are staged. Notebook outputs are stripped before upload. Credential filenames and common hard-coded secret assignments are rejected; detection is not a substitute for reviewing your inputs. Training code executes with your worker's permissions, so only submit trusted code.

Notebook inputs run in a fresh kernel. They must declare dependencies and use an explicit checkpoint integration; arbitrary hidden notebook state cannot migrate. Missing local datasets must be included explicitly or obtained by the job from its own authorized dataset source. Provider-specific dataset mounting/secret setup is currently manual.

### PyTorch checkpoint integration

See [examples/train_torch.py](examples/train_torch.py). `Session.save_torch` stores model, optimizer, optional scheduler/scaler, Python/NumPy/PyTorch random state, and caller-supplied extra state. Use extra state for sampler position and other application-specific state. Support is single-GPU; changing GPU count requires explicit adaptation. Resume is not a bitwise reproducibility guarantee across hardware.

```python
from epochmatic.sdk import Session
session = Session()
step, extra = session.restore_torch(model, optimizer)
# Inside your optimizer-step loop:
session.report(step, total_steps, loss=float(loss))
if checkpoint_due or session.should_stop:
    session.save_torch(step, model, optimizer, extra={"sampler": sampler_state})
if session.should_stop:
    break
```

Checkpoints publish a manifest and checksums before updating the latest pointer. The controller adopts only matching code identities and refuses backward progress. A weights file without optimizer/application state is not a complete training checkpoint.

### Hugging Face Trainer

Before calling `trainer.train()`:

```python
from epochmatic.hf import integrate
integrate()
trainer.train()
```

This opt-in integration sets a managed output directory, attaches progress and checkpoint callbacks, and supplies the last verified Trainer checkpoint on resume. It disables external Trainer reporting. Keep a normal save strategy enabled. Validate the integration with a short stop/resume before a long run. This adapter has not been tested against a real GPU Trainer workload in this checkout.

`--non-resumable` explicitly permits a one-segment process without automatic recovery. There is no transparent arbitrary-Python snapshotting.

## Planning and estimates

The controller selects feasible free allocations in Kaggle → Colab → Modal → local GPU preference order, honoring explicit overrides, configured managed slots, atomic reservations, safe segment deadlines, and compatibility. An automatic GPU job waits when GPUs are unavailable; CPU execution requires an explicit local/CPU choice. Independent jobs can run in parallel within separate slots. It replans at boundaries; it does not interrupt a healthy job merely because a quota reset occurred.

The initial scheduler is deliberately conservative, not a globally optimal solver. It does not yet rank devices using learned throughput, run a separate automatic benchmark, or promise a complete multi-day schedule. Initial estimates say measuring. Representative SDK steps then provide a smoothed remaining-compute forecast and conditional local finish time. Startup timing is excluded. GPU/segment changes reset calibration. Unmeasured evaluation, transfer, and queues remain explicitly outside that forecast. No LLM or paid AI API is needed.

## Quotas and free-only limits

- **Kaggle:** official `kaggle quota --csv` weekly GPU hours and provider reset time. Slots and session limits are account-dependent. Reservations include a safety margin. A graceful bounded stop is important: abrupt provider termination can lose outputs not yet downloaded. Kaggle code and bundle datasets are private. Current cancellation may require Versions → Cancel in the provider UI; the tool never silently deletes notebooks. Segment datasets/notebooks remain until you explicitly remove them.
- **Colab:** free remaining capacity and reset are unknown. Show an unknown bar and observed usage from this controller over the last 24h, never a fabricated daily allowance. The official CLI is Linux/macOS only. Enable it only for an eligible account under current rules. Allocation refusal/uncertain launch stops retries and retains the reservation. No anti-idle tricks, SSH bypass, or multi-account quota evasion.
- **Modal:** reported monthly workspace metered cost against your configured included allowance. Setup asks you to verify a **$0 out-of-pocket provider spend limit** before launch. Conservative hourly upper bounds include GPU, CPU, memory, and setup/collection margin. Reservations are retained conservatively in the monthly ledger, so short runs may leave some credit unused. Billing may lag and other workspace jobs count. The software alone is not a zero-charge guarantee. Sandbox CPU/memory pricing differs from Functions; review current rates. Only explicitly configured GPU bounds are eligible.
- **Local:** your CPU/GPU is not metered by Epochmatic; hosting/electricity can still cost.

Provider changes may require adapter updates. Links: [Kaggle CLI](https://github.com/Kaggle/kaggle-cli), [Colab FAQ](https://research.google.com/colaboratory/faq.html), [Colab CLI](https://github.com/googlecolab/google-colab-cli), [Modal billing controls](https://modal.com/docs/guide/budgets), [Modal pricing](https://modal.com/pricing).

## Connect an AI assistant

For an installed local Claude Code or Codex CLI, register MCP with one command on the controller host:

```bash
epochmatic connect claude
# or: epochmatic connect codex
```

This invokes the client's public MCP registration command and preserves the selected Epochmatic state directory. Reload the client and accept its tool permissions. Registration adapters are contract-tested with mocked CLIs; a live client session still needs an installation-specific check. For other stdio MCP clients, export configuration:

```bash
epochmatic mcp-config ./epochmatic-mcp
```

Import the generated `mcp.json` into a client supporting local stdio MCP. No skill installation is required: tool descriptions and argument schemas describe the operations. The Python executable path is generated from your installation. Exporting files does not edit client settings; `connect` registers the named server through the selected client's CLI. Ask: "Use Epochmatic to inspect and train this notebook using my free allocations."

Claude Code and Codex are registration shortcuts, not an exclusive client list. Other MCP applications, including T3 configurations that support stdio servers, can import the generated configuration or launch `epochmatic mcp`. For a remote controller, a client can launch that command through its own authenticated SSH connection. A portal accepting only an HTTPS URL cannot connect directly: this alpha has no hosted or authenticated HTTP MCP endpoint.

Tools: inspect_training, plan_training, plan_trainings, get_quota, start_training, start_trainings, get_status, list_jobs, pause_training, resume_training, cancel_training. Long-running work belongs to the controller; MCP returns job IDs. A queued job is not reported as already training. Client permissions still apply. Browser-hosted clients may need an authenticated remote bridge; this release does not expose an unauthenticated web endpoint or automatically connect every chat product.

## Parallel jobs, checkpoint chains and scheduling

Independent jobs can run concurrently on the same or different enabled providers, subject to configured slots and shared quota reservations. Kaggle defaults to two managed slots; accounts may have additional provider-side restrictions. This is independent training, not distributed multi-GPU training of one model.

For a supported resumable script or notebook, explicitly cycle through providers at segment boundaries:

```bash
epochmatic plan train.py --chain kaggle,modal --estimated-hours 20
epochmatic run train.py --chain kaggle,modal --segment-seconds 36000
```

The first segment uses Kaggle, the next eligible segment uses Modal, then Kaggle again until complete. Unavailable members are skipped; if none are eligible the job waits and rechecks. Verified advancing checkpoints are copied to the next provider and the worker must acknowledge restoration. Handoffs happen after termination/collection, never by running the same model on two providers simultaneously. `--provider` pins a job to one provider and cannot be combined with `--chain`. Without a chain, automatic jobs replan at each boundary. Colab remains conditional on official CLI eligibility; its free capacity/reset are unknown, so no fixed daily allowance is promised.

For MCP, call `plan_trainings` then, when authorized, `start_trainings` with a `jobs` array. Example tool arguments for two Kaggle notebooks and one Modal notebook:

```json
{"jobs": [
  {"path": "/work/a.ipynb", "provider": "kaggle", "estimated_seconds": 36000},
  {"path": "/work/b.ipynb", "provider": "kaggle", "estimated_seconds": 36000},
  {"path": "/work/c.ipynb", "provider": "modal", "estimated_seconds": 36000}
]}
```

Each request accepts `gpu`, supporting `includes`, script `args`, `segment_seconds`, and an optional `chain` such as `["kaggle", "modal"]`. Mix in `{"path":"/work/d.py","provider":"local","gpu":"cpu"}` for CPU execution, or a separately configured Colab job. Source files must be on the controller host and integrate SDK/HF checkpointing. A batch is limited to 32 jobs; all inputs stage before any member is queued. Each job returns its own ID. Insufficient slots or allocation cause waiting, not a paid fallback.

The scheduler uses math, without an AI model. Supply `estimated_seconds` (or CLI `--estimated-hours`) for a full-job estimate, or MCP `provider_estimates`, e.g. `{"kaggle":7200,"modal":3600}` for different measured/expected speeds. It enumerates provider routes using available compute budgets and 600 seconds of assumed overhead per segment, choosing the lowest predicted completion time **among those routes**. If no route can finish, it labels the plan partial. Per-provider estimates override equal-speed fallback estimates. Short estimates reduce reservations with a 20% + 30-second runtime margin; underestimated jobs checkpoint and replan. Measured step rates update remaining-work estimates at subsequent boundaries.

Explicit chains take precedence over completion optimization. Without estimates, the fallback is conservative free-first. Batch planning greedily admits jobs in request order and shares reservations; it is not a globally optimal multi-job scheduler. No future quota reset, unknown Colab capacity, queue time or arbitrary notebook runtime is invented. The model is conditional on compatible code/data/dependencies and stable measured speeds.

## Keep the VPS controller running

`run` starts a detached controller automatically. For reboot recovery on Linux use the supplied systemd user-service template in `deploy/epochmatic.service`; replace the executable path, then install it under `~/.config/systemd/user/` and enable it with `systemctl --user enable --now epochmatic`. A user service may need administrator-enabled lingering to run after logout. No system service is installed automatically. A file lock prevents two controllers from scheduling the same state directory.

State defaults to the OS user-data directory; override with `EPOCHMATIC_HOME`. Do not point two machines at the same SQLite database. Checkpoints/results remain local even when Drive backup is selected. Keep that directory private; raw training logs may contain data printed by your code. Credentials remain in official provider/rclone stores and are never bundled into remote workers.

After a controller restart, persisted remote handles are reconciled. Ambiguous launches retain reservations rather than duplicating work. `epochmatic reconcile JOB --handle-file handle.json` attaches a recovered handle. `--ended` is an operator assertion: use it only after verifying the remote session ended. Cloud workers enforce deadlines even if the controller is offline. Modal and Colab adapters attempt periodic committed-checkpoint downloads while running; Kaggle relies on graceful end-of-segment output retrieval. Modal has a bounded collection window; being offline through it can lose outputs.

Apache-2.0.
