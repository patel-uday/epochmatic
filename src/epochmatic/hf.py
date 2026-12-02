"""Optional Hugging Face Trainer integration. Call integrate() before trainer.train()."""

import os
import shutil
import uuid
from pathlib import Path

from .sdk import Session
from .util import atomic_json, sha256


def integrate():
    from transformers import Trainer, TrainerCallback

    if getattr(Trainer, "_epochmatic_integrated", False):
        return
    original = Trainer.train

    def train(self, *args, **kwargs):
        if args:
            raise ValueError("With Epochmatic integration, pass Trainer.train arguments by keyword")
        session = Session()
        restored = session.latest()
        self.args.output_dir = str(session.output_dir / "trainer")
        self.args.save_only_model = False
        self.args.save_total_limit = 2
        self.args.report_to = []
        if restored:
            kwargs["resume_from_checkpoint"] = str(restored / "trainer")

        class Callback(TrainerCallback):
            def on_train_begin(self, args, state, control, **kw):
                session.acknowledge_resume(state.global_step)

            def on_step_end(self, args, state, control, **kw):
                session.report(state.global_step, state.max_steps)
                if session.should_stop:
                    control.should_save = True
                    control.should_training_stop = True
                return control

            def on_save(self, args, state, control, **kw):
                origin = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                version = session.checkpoint_dir / f"{state.global_step:012d}-{uuid.uuid4().hex[:8]}"
                shutil.copytree(origin, version / "trainer")
                files = {str(f.relative_to(version)): sha256(f) for f in version.rglob("*") if f.is_file()}
                atomic_json(
                    version / "manifest.json",
                    {
                        "schema": 1,
                        "step": state.global_step,
                        "code_id": os.environ.get("EM_CODE_ID"),
                        "files": files,
                    },
                )
                atomic_json(session.checkpoint_dir / "latest.json", {"version": version.name})
                session.prune()

        callback = Callback()
        self.add_callback(callback)
        try:
            return original(self, **kwargs)
        finally:
            self.remove_callback(callback)

    Trainer.train = train
    Trainer._epochmatic_integrated = True
