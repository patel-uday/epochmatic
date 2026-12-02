from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from .util import atomic_json, command, read_json, sha256


def validate_checkpoint(root: Path, code_id: str) -> tuple[Path, dict] | None:
    pointer = read_json(root / "latest.json")
    if not pointer:
        return None
    version = (root / pointer["version"]).resolve()
    if version.parent != root.resolve():
        raise ValueError("Invalid checkpoint version")
    manifest = read_json(version / "manifest.json")
    if not manifest or manifest.get("schema") != 1 or manifest.get("code_id") != code_id:
        raise ValueError("Checkpoint code identity or format mismatch")
    if type(manifest.get("step")) is not int or manifest["step"] < 0 or not manifest.get("files"):
        raise ValueError("Invalid checkpoint manifest")
    for name, digest in manifest["files"].items():
        path = (version / name).resolve()
        if not path.is_relative_to(version) or path.is_symlink() or sha256(path) != digest:
            raise ValueError("Checkpoint checksum mismatch")
    return version, manifest


def adopt_checkpoint(source: Path, target: Path, code_id: str) -> int | None:
    checked = validate_checkpoint(source, code_id)
    if checked is None:
        return None
    version, manifest = checked
    previous = validate_checkpoint(target, code_id)
    if previous and manifest["step"] < previous[1]["step"]:
        raise ValueError("Refusing a checkpoint older than the last committed step")
    target.mkdir(parents=True, exist_ok=True)
    destination = target / version.name
    if not destination.exists():
        temporary = target / (".copy-" + uuid.uuid4().hex)
        temporary.mkdir()
        # Copy only files named by the verified manifest, not arbitrary adjacent data.
        for name in [*manifest["files"], "manifest.json"]:
            dest = temporary / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(version / name, dest)
        temporary.rename(destination)
    atomic_json(target / "latest.json", {"version": version.name})
    validate_checkpoint(target, code_id)
    versions = sorted(
        (p for p in target.iterdir() if p.is_dir() and not p.is_symlink() and (p / "manifest.json").exists()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in versions[3:]:
        if old.name != version.name and old.resolve().parent == target.resolve():
            shutil.rmtree(old)
    return manifest["step"]


def backup(job_root: Path, config: dict):
    storage = config["storage"]
    if storage["kind"] == "drive":
        remote = storage["rclone_remote"]
        if not remote or ":" not in remote or remote.startswith("-"):
            raise ValueError("Configure a dedicated rclone Drive destination")
        # Copy, never sync/delete. Provider credentials are outside this tree.
        for sub in ("checkpoints", "outputs"):
            path = job_root / sub
            if path.exists():
                command(
                    ["rclone", "copy", str(path), f"{remote.rstrip('/')}/{job_root.name}/{sub}"], timeout=1800
                )


def checkpoint_step(root: Path, code_id: str) -> int:
    checkpoint = validate_checkpoint(root, code_id)
    return checkpoint[1]["step"] if checkpoint else 0
