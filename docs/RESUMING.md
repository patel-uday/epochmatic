# Checkpoint integration

Your code defines the state needed to continue training. A saved model alone is usually insufficient: preserve optimizer, scheduler, scaler, RNG, and data position where applicable.

## Plain PyTorch

Use this pattern after constructing your model and optimizer. Steps count completed optimizer updates. The data functions below are application-specific; restore their position from `extra` before entering the loop.

```python
from epochmatic.sdk import Session

session = Session()
completed, extra = session.restore_torch(model, optimizer, scheduler, scaler)
# Restore your sampler/data position and custom state from extra here.

for step in range(completed + 1, total_steps + 1):
    batch = next_batch()
    optimizer.zero_grad()
    loss = compute_loss(model, batch)
    loss.backward()
    optimizer.step()
    if scheduler is not None:
        scheduler.step()

    session.report(step, total_steps, loss=float(loss.detach()))
    if step % 400 == 0 or step == total_steps or session.should_stop:
        session.save_torch(
            step, model, optimizer, scheduler, scaler,
            extra={"data_position": current_data_position()},
        )
    if session.should_stop:
        break
```

Adapt update logic for mixed precision and gradient accumulation. Save at completed optimizer-update boundaries. For runnable examples, see the [PyTorch template](../examples/train_torch.py) or [dependency-free counter](../examples/counter.py).

`restore_torch` restores model, optimizer, optional scheduler/scaler, Python and torch RNG, NumPy RNG when present, and compatible CUDA RNG state. Dataloaders, custom generators, and external systems can need additional state. Hardware changes can affect numerical results.

## Hugging Face Trainer

```python
import epochmatic.hf
epochmatic.hf.integrate()
trainer.train()
```

The integration wraps Trainer, redirects output, enables full checkpoints, and adds progress/clean-stop callbacks. Existing committed state becomes `resume_from_checkpoint`. Install compatible training dependencies yourself. Broader real-workload validation is still needed.

## Guarantees and boundaries

The SDK writes versioned state and a manifest with hashes, completed step and code identity, then publishes `latest.json`. Loading checks integrity and code identity. A corrupted latest checkpoint is rejected instead of silently falling back. When a controller checkpoint is supplied, progress is refused until restoring its expected step is acknowledged.

Hashes detect changes; they are not signatures or proof that a checkpoint is safe to execute. Restore only your own trusted state.

For recovery, state must survive the runtime. Kaggle collection happens at segment completion; Modal/Colab have experimental snapshot paths. Automatic recovery cannot recreate a checkpoint that never reached persistent storage or the controller. A hard kill recovers only from an earlier committed and retained version. Validate a provider with small disposable jobs before a long run.
