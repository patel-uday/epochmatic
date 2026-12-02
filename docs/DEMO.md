# Local recovery demo

Recorded on 2026-12-02 UTC (2026-12-01 in Arizona), using Epochmatic 0.1.0a6 on Windows with local CPU execution. The GIF renders actual status output and observed recovery events as terminal-style frames; it is an edited transcript, not a screen recording. Pauses are shortened for readability.

## What happened

1. Submitted the dependency-free counter for 80 steps, with a 60-second segment budget. For visibility, only its per-step sleep was increased from 0.05 to 0.12 seconds.
2. Waited until the controller retained a committed checkpoint at step 20.
3. Forcibly killed the worker process and its child training process before a final `result.json` was written. Displayed progress had reached step 27; the retained recovery point was step 20.
4. Created a fresh controller instance using the same database. It detected the lost worker and started a new segment.
5. Checked the new worker's resume acknowledgement: expected step 20, restored step 20.
6. Verified completion at step 80 and output `3240`, the sum of integers 1 through 80.

This proves recovery from a retained checkpoint after a real local worker kill. It does not prove cloud-to-cloud transfer, recovery of unsaved work, or recovery from a completely lost controller disk. No provider credentials, network GPU sessions, or paid resources were used.

## Try safe segment recovery yourself

From a repository checkout after setup:

```bash
epochmatic run examples/counter.py --provider local --gpu cpu --segment-seconds 2
```

Copy the returned job ID, replacing `<job-id>` below:

```bash
epochmatic status <job-id> --watch
epochmatic logs <job-id>
epochmatic --help
```

This command demonstrates clean bounded segments, rather than the hard kill shown in the GIF. Completed jobs should reach step 80 with collected output. Avoid killing any process attached to important training; the recorded hard-kill experiment used a separate temporary state directory and only its own worker process tree.
