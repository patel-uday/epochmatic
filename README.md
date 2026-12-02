# Epochmatic

**Your GPU session ends. Pick up from your last checkpoint.**

Use more of the GPU time you already have. Plan, launch, and resume supported training across **Kaggle, Modal, Colab, and local hardware**, from your terminal or an AI assistant. One account per provider, official APIs and SDKs.

[![PyPI](https://img.shields.io/pypi/v/epochmatic?color=3775A9)](https://pypi.org/project/epochmatic/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://pypi.org/project/epochmatic/)
[![License](https://img.shields.io/github/license/patel-uday/epochmatic)](LICENSE)
[![Build](https://github.com/patel-uday/epochmatic/actions/workflows/check.yml/badge.svg)](https://github.com/patel-uday/epochmatic/actions/workflows/check.yml)
[![MCP](https://img.shields.io/badge/MCP-compatible-635BFF)](#use-it-from-an-ai-agent)

![Real local CPU recovery after a forced worker kill](docs/demo.gif)

*Real local CPU execution: the worker process tree is forcibly killed, then a new segment resumes from a checkpoint already copied to the controller. This is local recovery, not a live cloud handoff. [Demo details](docs/DEMO.md).*

## Why Epochmatic?

Free and credit-funded GPUs arrive in limited sessions. A session ending should cost the work since your last saved checkpoint, rather than the entire run.

- **Plan:** combine known quota, configured slots, and supplied or measured runtime estimates. ETA updates as training reports progress.
- **Resume:** validate checkpoint hashes and code identity before restoring supported training state.
- **Chain:** continue a job on the next eligible provider at a checkpoint boundary, or wait for capacity.
- **Parallelize:** submit independent jobs through CLI or MCP; shared reservations prevent managed jobs from claiming the same capacity.

**Experimental alpha.** Local recovery and Kaggle GPU execution have been exercised. The [verification table](#what-is-verified) separates those results from paths still needing live testing.

## Install

Requires **Python 3.11+**.

```bash
pip install epochmatic
epochmatic
```

First launch installs provider, notebook, and MCP integrations into a persistent environment, then opens keyboard-guided setup for provider selection, official authentication, and local or Google Drive storage. Credentials remain in provider stores. Drive storage also works with local CPU jobs.

Run the controller on a computer or server that stays online. An optional [systemd template](deploy/epochmatic.service) supports Linux service startup.

<details>
<summary>Alternative: download, install, and open setup in one command</summary>

```bash
python -c "import urllib.request;exec(urllib.request.urlopen('https://raw.githubusercontent.com/patel-uday/epochmatic/v0.1.0a6/bootstrap.py').read())"
```

Use `python3` where appropriate. This runs the pinned installer and checks the wheel against the release's published checksum. [Inspect the installer](bootstrap.py) first. Add the printed launcher directory to `PATH` if needed.

</details>

## Quickstart

From a repository checkout, try the dependency-free example:

```bash
epochmatic run examples/counter.py --provider local --gpu cpu
epochmatic status
```

For your checkpoint-integrated script or notebook:

```bash
epochmatic inspect train.py
epochmatic quota
epochmatic plan train.py --estimated-hours 6
epochmatic run train.py --provider kaggle --gpu T4
```

Use the returned ID with `epochmatic status <job-id> --watch`; watching one job exits when it completes, fails, or is cancelled. Use `--include FILE` for supporting inputs.

Request a checkpoint chain:

```bash
epochmatic run train.py --chain kaggle,modal --segment-seconds 36000
```

Eligible providers rotate at boundaries. Without `--chain`, automatic jobs replan at boundaries. Unknown or exhausted capacity can leave jobs waiting; no fixed number of free hours is promised.

Submit independent jobs with separate `run` commands, or MCP's `plan_trainings` and `start_trainings` batch tools. Kaggle defaults to two managed slots when your account and allocation permit.

## Make training resumable

Arbitrary notebooks cannot be resumed automatically. Your code must save and restore training state. Use the [PyTorch template](examples/train_torch.py), [dependency-free example](examples/counter.py), or [checkpoint integration guide](docs/RESUMING.md).

For Hugging Face Trainer, opt in before `train()`:

```python
import epochmatic.hf
epochmatic.hf.integrate()
trainer.train()
```

The SDK supports model, optimizer, scheduler, scaler, and RNG state. Your code remains responsible for data position and custom state. Remote recovery needs a checkpoint that survived outside the lost runtime.

## Use it from an AI agent

```bash
epochmatic connect claude
# or
epochmatic connect codex
```

Reload the client, then ask: **"Use Epochmatic to inspect this notebook, show the plan, and start it after approval."**

Any compatible **stdio MCP client** discovers the 11 tools and their argument schemas; Claude Code and Codex are registration shortcuts. Epochmatic requires no separate skill or AI API key.

```bash
epochmatic mcp-config ./epochmatic-mcp
```

Import the generated `mcp.json`, or configure your client to launch `epochmatic mcp`. Remote controllers can use authenticated SSH; a hosted HTTPS MCP endpoint is not included.

## Providers

| Provider | Connection | Allocation handling |
| --- | --- | --- |
| Kaggle | Official CLI | Account-reported weekly GPU quota, configured slots and safety margins |
| Modal | Official Python SDK | Monthly usage against configured credits; verified provider spending control required |
| Local | Local subprocess | Your CPU/GPU; electricity or hosting may cost |
| Colab | Experimental official CLI | Capacity/reset shown as unknown; explicit eligibility/configuration required |

One account per provider; no account pooling or limit evasion. Official tooling does not remove usage restrictions. The [provider guide](docs/PROVIDERS.md) explains setup, quota bars, cancellation, and Colab eligibility.

## What is verified

| Path | Evidence |
| --- | --- |
| Local recovery after a forced worker kill | Real CPU demo above; final result checked |
| Local boundaries, pause/resume, concurrent jobs, MCP handshake | Private automated checks |
| Kaggle GPU execution | Real T4 training and artifact collection |
| Kaggle to local GPU resume | Operator-assisted transfer; resumed weights matched an uninterrupted baseline within floating-point tolerance |
| Provider-chain scheduling and checkpoint handoff | Automated simulation using local workers |
| Windows/Linux pip installation and first setup | Exercised without uv on PATH |
| Live Modal/Colab execution, automatic cloud-to-cloud handoff, Drive recovery | Further live validation needed |

The local demo's date and reproducible steps are in [Demo details](docs/DEMO.md). Simulated providers do not establish live cloud reliability.

## Limits and direction

The controller must stay online to schedule the next segment. Plans use current known capacity and runtime estimates; they do not guarantee globally optimal schedules, quota resets, or GPU availability. There is no automatic paid fallback. Modal requires a separately verified provider spending limit; estimates alone cannot enforce a billing cap.

Cancellation may require a dashboard action. Only run trusted code and restore your own checkpoints: PyTorch checkpoints can contain executable data.

Immediate priorities are verified automatic cloud handoffs, recovery testing, and clearer checkpoint integration. Additional providers, including spot compute, are possible future work rather than release commitments.

[PyPI](https://pypi.org/project/epochmatic/) · [Releases](https://github.com/patel-uday/epochmatic/releases) · [Issues](https://github.com/patel-uday/epochmatic/issues) · [Apache-2.0](LICENSE)

Not affiliated with Kaggle, Google, or Modal.
