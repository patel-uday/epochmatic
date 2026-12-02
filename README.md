# Epochmatic

[![PyPI](https://img.shields.io/pypi/v/epochmatic?color=3775A9)](https://pypi.org/project/epochmatic/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://pypi.org/project/epochmatic/)
[![License](https://img.shields.io/github/license/patel-uday/epochmatic)](LICENSE)
[![Build](https://github.com/patel-uday/epochmatic/actions/workflows/check.yml/badge.svg)](https://github.com/patel-uday/epochmatic/actions/workflows/check.yml)
[![MCP](https://img.shields.io/badge/MCP-compatible-635BFF)](#connect-your-ai-assistant)

Checkpoint-aware training across your GPU accounts, controlled from the terminal or an AI assistant.

- **Plan:** select eligible capacity using quotas and runtime estimates.
- **Resume:** continue supported training from verified checkpoints.
- **Orchestrate:** run independent jobs in parallel or request a provider chain.
- **Connect:** inspect, launch, and monitor through 11 MCP tools. No AI API key required.

## Install

With [uv installed](https://docs.astral.sh/uv/getting-started/installation/), run:

```bash
uvx epochmatic
```

This installs a persistent copy with all integrations and opens guided setup. It does not leave your controller or MCP configuration tied to uv's disposable cache. Run it on a computer or server that stays online. If you previously installed an older alpha with uv, use `uvx epochmatic@latest` to refresh.

Keyboard menus guide provider selection, official authentication, and local/Google Drive storage. Credentials stay in provider stores. Storage and compute are independent; Drive backup also works with local CPU jobs.

<details>
<summary>Already using pip, or don’t have uv?</summary>

With Python **3.11+** and a virtual environment:

```bash
python -m pip install "epochmatic[all]==0.1.0a5"
epochmatic init --install-providers
```

Without uv, this command downloads the pinned installer, checks the release wheel's published checksum, installs into an isolated environment, and opens setup:

```bash
python -c "import urllib.request;exec(urllib.request.urlopen('https://raw.githubusercontent.com/patel-uday/epochmatic/v0.1.0a5/bootstrap.py').read())"
```

Use `python3` where Python is named `python3`. You can [inspect the installer](bootstrap.py) first. Add the printed launcher directory to `PATH` if needed.

</details>

## Run training

```bash
epochmatic inspect train.py
epochmatic plan train.py
epochmatic run train.ipynb --provider kaggle --gpu T4
epochmatic quota
epochmatic status
```

Request a checkpoint chain:

```bash
epochmatic run train.py --chain kaggle,modal --segment-seconds 36000
```

Eligible providers rotate at checkpoint boundaries; jobs wait when none are available. Without a chain, automatic jobs replan at boundaries. Use `--include FILE` for supporting inputs or `--provider local --gpu cpu` for CPU execution.

**Resuming requires checkpoint integration.** Use [`epochmatic.sdk.Session`](src/epochmatic/sdk.py), or call `epochmatic.hf.integrate()` before Hugging Face `Trainer.train()`. Start with the [PyTorch template](examples/train_torch.py) or [dependency-free checkpoint example](examples/counter.py). Arbitrary notebooks are not automatically resumable.

Submit independent jobs separately, or use MCP's `plan_trainings` and `start_trainings` for batches. Jobs share configured slots and quota reservations; Kaggle defaults to two managed slots when the account and allocation permit.

## Connect your AI assistant

On the controller machine:

```bash
epochmatic connect claude
# or
epochmatic connect codex
```

Reload the client, then ask: **“Use Epochmatic to inspect and train this notebook, then report its progress.”**

Any compatible **stdio MCP client** can connect, including T3 configurations that support stdio. Claude Code and Codex are registration shortcuts. For other clients:

```bash
epochmatic mcp-config ./epochmatic-mcp
```

Import `mcp.json`, or launch `epochmatic mcp` through your client. Remote controllers can use authenticated SSH. No skill installation or hosted HTTPS MCP endpoint is included.

## Providers & limits

| Provider | Allocation handling |
| --- | --- |
| Kaggle | Account-reported weekly GPU quota, slots, and safety margins |
| Colab | Experimental official CLI; free capacity/reset remain unknown |
| Modal | Monthly usage against configured credits; verified spending control required |
| Local | Your CPU/GPU; no Epochmatic quota |

**Experimental alpha.** Kaggle GPU execution and an operator-assisted Kaggle-to-local GPU resume have been verified. Automatic live cloud-to-cloud handoffs, Modal/Colab execution, and Drive recovery need further validation. Colab CLI requires an eligible account and Python 3.12+ on Linux/macOS.

Plans depend on current quotas and supplied/measured speeds; global multi-day optimality and free capacity are not guaranteed. No automatic paid fallback. Cancellation may require a provider dashboard action. Only submit trusted code and restore your own checkpoints.

The controller must stay online. An optional [Linux systemd template](deploy/epochmatic.service) supports reboot recovery. Run `epochmatic --help` for logs, pause/resume, cancellation, and result retrieval.

[PyPI](https://pypi.org/project/epochmatic/) · [Releases](https://github.com/patel-uday/epochmatic/releases) · [Issues](https://github.com/patel-uday/epochmatic/issues) · [Apache-2.0](LICENSE)
