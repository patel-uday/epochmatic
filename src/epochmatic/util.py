from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".em-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(8):
            try:
                os.replace(name, path)
                break
            except PermissionError as exc:
                # Windows readers/scanners can briefly deny atomic replacement.
                # Keep the old pointer intact; never fall back to a partial write.
                if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 7:
                    raise
                time.sleep(min(0.02 * 2**attempt, 0.25))
    finally:
        Path(name).unlink(missing_ok=True)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def command(args: list[str], *, timeout=120, cwd=None) -> str:
    result = subprocess.run(
        args, cwd=cwd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace"
    )
    if result.returncode:
        # Provider stderr may contain auth URLs or tokens. Never put raw output in job events/MCP.
        raise RuntimeError(
            f"{Path(args[0]).name} {args[1] if len(args) > 1 else ''} failed "
            f"(exit {result.returncode}); run the provider CLI directly to diagnose."
        )
    return result.stdout


def safe_extract(archive: Path, target: Path, max_bytes=20 * 1024**3) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        if sum(f.file_size for f in z.infolist()) > max_bytes:
            raise ValueError("Archive exceeds extraction limit")
        for item in z.infolist():
            dest = (target / item.filename).resolve()
            if not dest.is_relative_to(target.resolve()) or (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Unsafe archive member")
        z.extractall(target)
