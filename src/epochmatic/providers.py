"""Provider adapters. Only these modules import cloud SDKs or invoke provider CLIs."""

from __future__ import annotations

import json
import inspect
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import psutil

from .util import atomic_json, command, read_json, safe_extract
from .payload import prepare_payload


def package_runtime(root: Path):
    runtime = root / "runtime" / "epochmatic"
    runtime.mkdir(parents=True, exist_ok=True)
    for name in (
        "__init__.py",
        "util.py",
        "intake.py",
        "sdk.py",
        "worker.py",
        "notebook.py",
        "remote.py",
        "hf.py",
    ):
        shutil.copy2(Path(__file__).parent / name, runtime / name)


def bundle(root: Path) -> Path:
    package_runtime(root)
    path = root / "bundle.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("code", "runtime", "checkpoints", "spec.json"):
            item = root / name
            files = item.rglob("*") if item.is_dir() else [item]
            for file in files:
                if file.is_file() and not file.is_symlink():
                    z.write(file, file.relative_to(root))
    return path


class Local:
    def submit(self, root: Path, config, gpu):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
        log = (root / "driver.log").open("w", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "epochmatic.worker", "--spec", str(root / "spec.json")],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        finally:
            log.close()
        return {"pid": proc.pid, "created": psutil.Process(proc.pid).create_time()}

    def poll(self, root, handle):
        if (root / "result.json").exists():
            return "finished"
        try:
            proc = psutil.Process(handle["pid"])
            if abs(proc.create_time() - handle["created"]) < 0.01 and proc.status() != psutil.STATUS_ZOMBIE:
                return "running"
        except psutil.NoSuchProcess:
            pass
        # Completion can be published between the first file check and process exit.
        return "finished" if (root / "result.json").exists() else "lost"

    def collect(self, root, handle):
        return root

    def stop(self, root, handle):
        (root / "stop").touch()

    def progress(self, root, handle):
        return root / "progress.jsonl"


class Kaggle:
    def submit(self, root, config, gpu):
        user = config["username"]
        if not user or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in user
        ):
            raise ValueError("Configure a valid Kaggle username")
        slug = "em-" + root.name
        dataset_id, kernel_id = f"{user}/{slug}-data", f"{user}/{slug}"
        archive = bundle(root)
        data = root / "dataset"
        data.mkdir(exist_ok=True)
        shutil.copy2(archive, data / "bundle.zip")
        atomic_json(
            data / "dataset-metadata.json",
            {"title": slug + " data", "id": dataset_id, "licenses": [{"name": "other"}]},
        )
        # Unique IDs are persisted before network calls. Never retry a push with a new ID on uncertainty.
        handle = {"kernel": kernel_id, "dataset": dataset_id}
        atomic_json(root / "intent.json", handle)
        command(["kaggle", "datasets", "create", "-p", str(data), "-q"], timeout=600)
        kernel = root / "kernel"
        kernel.mkdir(exist_ok=True)
        bootstrap = (
            inspect.getsource(prepare_payload)
            + "\n"
            + f"""import os,sys,subprocess
from pathlib import Path
root=prepare_payload(Path('/kaggle/input'), Path('/kaggle/working/em'), {root.name!r})
os.environ['PYTHONPATH']=str(root/'runtime')
subprocess.run([sys.executable,'-m','epochmatic.remote','--root',str(root),'--no-wait'],env=os.environ,check=True)
"""
        )
        (kernel / "kernel.py").write_text(bootstrap, encoding="utf-8")
        accelerator = {"T4": "NvidiaTeslaT4", "L4": "NvidiaL4"}.get(gpu.upper())
        if not accelerator:
            raise ValueError("Kaggle adapter supports T4 or L4; availability depends on your account")
        atomic_json(
            kernel / "kernel-metadata.json",
            {
                "id": kernel_id,
                "title": slug,
                "code_file": "kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "machine_shape": accelerator,
                "dataset_sources": [dataset_id],
            },
        )
        command(
            [
                "kaggle",
                "kernels",
                "push",
                "-p",
                str(kernel),
                "--accelerator",
                accelerator,
                "-t",
                str(read_json(root / "spec.json")["seconds"] + 600),
            ],
            timeout=600,
        )
        return handle

    def poll(self, root, handle):
        result = command(["kaggle", "kernels", "status", handle["kernel"]]).lower()
        if any(word in result for word in ("complete", "error", "cancelled", "canceled")):
            return "finished"
        if "running" in result or "queued" in result:
            return "running"
        raise RuntimeError("Unrecognized Kaggle status; keeping reservation")

    def collect(self, root, handle):
        download = root / "download"
        command(
            [
                "kaggle",
                "kernels",
                "output",
                handle["kernel"],
                "-p",
                str(download),
                "--file-pattern",
                ".*artifacts[.]zip$",
            ],
            timeout=1800,
        )
        archives = list(download.rglob("artifacts.zip"))
        if len(archives) != 1:
            logs = list(download.rglob("*.log"))
            state = command(["kaggle", "kernels", "status", handle["kernel"]]).lower()
            if not archives and logs and "error" in state:
                target = root / "collected"
                target.mkdir(exist_ok=True)
                text = logs[0].read_text(encoding="utf-8", errors="replace")
                try:
                    text = "".join(record.get("data", "") for record in json.loads(text))
                except (ValueError, TypeError):
                    pass
                (target / "train.log").write_text(text, encoding="utf-8")
                atomic_json(
                    target / "result.json",
                    {
                        "state": "failed",
                        "segment": root.name,
                        "error_type": "ProviderBootstrapError",
                        "elapsed": 0,
                        "exit_code": None,
                    },
                )
                return target
            raise ValueError("No unambiguous Kaggle artifact archive; outputs may have been lost")
        target = root / "collected"
        safe_extract(archives[0], target)
        return target

    def stop(self, root, handle):
        # Do not delete notebooks as a cancellation mechanism; let bounded worker finish.
        raise RuntimeError(
            "Kaggle stop requires notebook Versions > Cancel on kaggle.com; reservation retained"
        )

    def progress(self, root, handle):
        try:
            raw = command(["kaggle", "kernels", "logs", handle["kernel"]], timeout=20)
        except (RuntimeError, subprocess.TimeoutExpired):
            return root / "progress.jsonl"
        lines = []
        for line in raw.splitlines():
            if "EPOCHMATIC_EVENT " in line:
                try:
                    lines.append(json.loads(line.split("EPOCHMATIC_EVENT ", 1)[1]))
                except ValueError:
                    continue
        if lines:
            (root / "progress.jsonl").write_text(
                "\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8"
            )
        return root / "progress.jsonl"


class Modal:
    def _sandbox(self, handle):
        import modal

        return modal.Sandbox.from_id(handle["sandbox"])

    def submit(self, root, config, gpu):
        import modal

        package_runtime(root)
        name = "em-" + root.name
        atomic_json(root / "intent.json", {"name": name, "app": "epochmatic"})
        image = modal.Image.debian_slim(python_version="3.11").pip_install("psutil", "torch")
        if read_json(root / "spec.json")["entry"].endswith(".ipynb"):
            image = image.pip_install("nbclient", "nbformat", "ipykernel")
        image = image.add_local_dir(root, "/em", copy=True, ignore=["driver.log", "intent.json"])
        spec = read_json(root / "spec.json")
        sb = modal.Sandbox.create(
            "python",
            "-m",
            "epochmatic.remote",
            "--root",
            "/em",
            app=modal.App.lookup("epochmatic", create_if_missing=True),
            name=name,
            image=image,
            env={"PYTHONPATH": "/em/runtime"},
            gpu=gpu if gpu != "cpu" else None,
            cpu=(config["cpu"], config["cpu"]),
            memory=(config["memory_mb"], config["memory_mb"]),
            timeout=spec["seconds"] + 600,
        )
        return {"sandbox": sb.object_id, "name": name}

    def poll(self, root, handle):
        sb = self._sandbox(handle)
        try:
            sb.filesystem.stat("/em/ready")
            return "finished"
        except FileNotFoundError:
            return "running" if sb.poll() is None else "lost"

    def collect(self, root, handle):
        sb = self._sandbox(handle)
        archive = root / "artifacts.zip"
        sb.filesystem.copy_to_local("/em/artifacts.zip", str(archive))
        target = root / "collected"
        safe_extract(archive, target)
        sb.terminate()
        return target

    def progress(self, root, handle):
        try:
            text = self._sandbox(handle).filesystem.read_text("/em/progress.jsonl")
            (root / "progress.jsonl").write_text(text, encoding="utf-8")
        except FileNotFoundError:
            pass
        return root / "progress.jsonl"

    def stop(self, root, handle):
        self._sandbox(handle).filesystem.write_text("", "/em/stop")

    def checkpoint(self, root, handle):
        sb = self._sandbox(handle)
        process = sb.exec(
            "python",
            "-c",
            "from pathlib import Path; from epochmatic.remote import snapshot; print(snapshot(Path('/em')))",
        )
        process.wait()
        if process.returncode != 0:
            raise RuntimeError("Remote snapshot failed")
        if "True" not in process.stdout.read():
            return None
        archive = root / "snapshot.zip"
        sb.filesystem.copy_to_local("/em/snapshot.zip", str(archive))
        target = root / "snapshot"
        safe_extract(archive, target)
        return target / "checkpoints"


class Colab:
    def _exec(self, root, handle, source):
        script = root / "control.py"
        script.write_text(source, encoding="utf-8")
        return command(["colab", "exec", "-s", handle["session"], "-f", str(script)], timeout=180)

    def submit(self, root, config, gpu):
        if not config["cli_enabled"] or not shutil.which("colab"):
            raise ValueError(
                "Enable the experimental official Colab CLI adapter after reviewing free-tier rules"
            )
        archive = bundle(root)
        handle = {"session": "em-" + root.name}
        atomic_json(root / "intent.json", handle)
        command(["colab", "new", "-s", handle["session"], "--gpu", gpu], timeout=300)
        command(
            ["colab", "upload", "-s", handle["session"], str(archive), "/content/em-bundle.zip"], timeout=1800
        )
        self._exec(
            root,
            handle,
            """import os,sys,subprocess,zipfile
from pathlib import Path
root=Path('/content/em');root.mkdir(exist_ok=True)
with zipfile.ZipFile('/content/em-bundle.zip') as z:z.extractall(root)
env=dict(os.environ,PYTHONPATH=str(root/'runtime'))
log=open(root/'driver.log','w')
subprocess.Popen([sys.executable,'-m','epochmatic.remote','--root',str(root),'--no-wait'],env=env,stdout=log,stderr=log,start_new_session=True)
""",
        )
        return handle

    def poll(self, root, handle):
        output = self._exec(
            root,
            handle,
            "from pathlib import Path\nprint('EM_READY' if Path('/content/em/ready').exists() else 'EM_RUNNING')",
        )
        return "finished" if "EM_READY" in output else "running"

    def collect(self, root, handle):
        archive = root / "artifacts.zip"
        command(
            ["colab", "download", "-s", handle["session"], "/content/em/artifacts.zip", str(archive)],
            timeout=1800,
        )
        target = root / "collected"
        safe_extract(archive, target)
        command(["colab", "stop", "-s", handle["session"]])
        return target

    def progress(self, root, handle):
        output = self._exec(
            root,
            handle,
            "from pathlib import Path\np=Path('/content/em/progress.jsonl')\nprint('EM_DATA_BEGIN')\nprint(p.read_text() if p.exists() else '')\nprint('EM_DATA_END')",
        )
        if "EM_DATA_BEGIN" in output and "EM_DATA_END" in output:
            text = output.split("EM_DATA_BEGIN", 1)[1].split("EM_DATA_END", 1)[0].strip()
            (root / "progress.jsonl").write_text(text + "\n", encoding="utf-8")
        return root / "progress.jsonl"

    def stop(self, root, handle):
        self._exec(root, handle, "from pathlib import Path\nPath('/content/em/stop').touch()")

    def checkpoint(self, root, handle):
        output = self._exec(
            root,
            handle,
            "import sys\nsys.path.insert(0,'/content/em/runtime')\n"
            "from pathlib import Path\nfrom epochmatic.remote import snapshot\n"
            "print('EM_SNAPSHOT' if snapshot(Path('/content/em')) else 'EM_NO_CHECKPOINT')",
        )
        if "EM_SNAPSHOT" not in output:
            return None
        archive = root / "snapshot.zip"
        command(
            ["colab", "download", "-s", handle["session"], "/content/em/snapshot.zip", str(archive)],
            timeout=600,
        )
        target = root / "snapshot"
        safe_extract(archive, target)
        return target / "checkpoints"


def adapter(name):
    return {"local": Local, "kaggle": Kaggle, "modal": Modal, "colab": Colab}[name]()
