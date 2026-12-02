# Providers and allocations

Use one account per provider through official tooling. Review each provider's current terms and eligibility; official APIs do not guarantee account approval or free capacity.

## Setup

Run `epochmatic`, or rerun `epochmatic init` to change configuration. Keyboard menus select providers. Setup moves through selected providers in sequence; authentication failures offer retry, skip, or stop. Skipping one lets you finish the others.

Keep the controller and state on a machine that stays online. `local` executes on that machine, not the laptop displaying an SSH session. Storage and compute are independent: Drive backup also works with local CPU jobs.

## Quota bars

Run `epochmatic quota`, or `epochmatic quota --json` for source labels and timestamps.

| Provider | Meaning |
| --- | --- |
| Kaggle | Account-reported weekly usage, remaining GPU hours, and reset time. Configured slots also apply. |
| Modal | Monthly usage compared with your configured credit allowance. A monetary budget, not a fixed GPU-hour allowance. |
| Colab | Unknown capacity/reset when no reliable allocation is available. A question-mark bar is intentional, not zero usage. |
| Local | Unmetered by Epochmatic; electricity and hosting can still cost. |

Reservations cover Epochmatic-managed jobs and safety margins. Other account activity can consume capacity too. Snapshots cannot guarantee admission or future availability.

## Kaggle

The official CLI stages a private dataset, submits a private kernel, polls status, and collects artifacts. Two configured slots are a controller limit; actual concurrency depends on your account. V1 training uses one visible GPU per worker for checkpoint portability.

Kaggle checkpoints are collected with final artifacts. State written only inside a runtime that disappears can be lost; not every checkpoint is already on the controller.

Cancellation currently requires the notebook version's Cancel action in Kaggle's dashboard. Epochmatic retains the reservation until termination is confirmed.

See the [official Kaggle CLI](https://github.com/Kaggle/kaggle-cli).

## Modal

Uses the official SDK and Sandboxes. Before enabling it, configure and verify a provider-side spending control preventing out-of-pocket usage. Also configure your credit allowance and conservative hardware rates. Epochmatic's budget estimates are not a hard billing cap.

The adapter requests clean stops and periodic checkpoint snapshots while a Sandbox is accessible. Live execution and recovery still need further Epochmatic validation. See [Modal billing](https://modal.com/docs/guide/billing).

## Colab

The [official Colab CLI](https://github.com/googlecolab/google-colab-cli) supports headless execution and SSH. That does not make every account tier eligible for every use.

The [Colab FAQ](https://research.google.com/colaboratory/faq.html) restricts SSH and related remote control on managed runtimes running free of charge without a positive compute-unit balance. It describes removing these restrictions through a paid plan with positive balance. Review current guidance and eligibility before explicitly enabling the adapter. This is provider policy, not a claim that SSH is illegal.

Epochmatic's experimental adapter requires Linux/macOS and Python 3.12+. It does not convert compute units into a reliable schedulable GPU-hour budget. It displays unknown free capacity rather than inventing a daily allowance. Live Epochmatic Colab execution remains unverified. Do not use important existing runtimes for experiments.

## Local

Use `--provider local --gpu cpu` for CPU execution. GPU requests fail when CUDA is unavailable rather than silently falling back to CPU. Laptop sleep pauses scheduling; a running controller is needed to launch subsequent segments.
