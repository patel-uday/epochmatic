from __future__ import annotations

import ast
import json
import re
import shutil
import sys
from pathlib import Path

from .util import atomic_json, sha256

DENIED = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".env",
    ".ssh",
    ".aws",
    ".azure",
    ".kaggle",
    "kaggle.json",
    ".modal.toml",
    "credentials.json",
    "token.json",
    ".epochmatic",
}
SECRET = re.compile(r"(?:api[_-]?key|access[_-]?token|password|secret)\s*=\s*['\"][^'\"]{8,}['\"]", re.I)


def inspect_source(path: Path) -> dict:
    path = path.resolve()
    if path.suffix not in {".py", ".ipynb"} or not path.is_file():
        raise ValueError("Supply an existing .py or .ipynb file")
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".ipynb":
        notebook = json.loads(raw)
        source = "\n".join(
            "".join(c.get("source", [])) for c in notebook.get("cells", []) if c.get("cell_type") == "code"
        )
    else:
        source = raw
    total = None
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                if (
                    any(
                        isinstance(t, ast.Name) and t.id.lower() in {"total_steps", "max_steps"}
                        for t in node.targets
                    )
                    and type(node.value.value) is int
                    and node.value.value > 0
                ):
                    total = node.value.value
    except SyntaxError:
        pass  # Notebook magics are valid; a clean kernel execution remains necessary.
    uses_sdk = "epochmatic.sdk" in source
    uses_trainer = "Trainer" in source and "transformers" in source
    return {
        "path": str(path),
        "kind": path.suffix[1:],
        "total_steps_hint": total,
        "checkpoint_integration": "sdk" if uses_sdk else "trainer" if uses_trainer else "unverified",
        "portable": uses_sdk or "epochmatic.hf" in source,
        "secret_warning": bool(SECRET.search(source)),
        "notes": (
            ["SDK import detected; verify a real save/restore round trip before a long run."]
            if uses_sdk
            else ["Automatic migration requires SDK checkpoints or an explicit resume contract."]
        ),
        "estimate": "Measure representative optimizer steps after warm-up; source alone is insufficient.",
    }


def _allowed(path: Path) -> bool:
    return not any(p in DENIED or p.startswith(".env") or p.endswith((".pem", ".key")) for p in path.parts)


def stage(source: Path, target: Path, includes: list[Path]) -> dict:
    """Only explicitly selected files leave the user's project, never its whole directory."""
    root = source.resolve().parent
    files = {source.resolve()}
    requirements = root / "requirements.txt"
    if requirements.is_file():
        files.add(requirements)
    for item in includes:
        item = item.resolve()
        if not item.is_relative_to(root):
            raise ValueError("Included files must be inside the entrypoint directory")
        files.update(p for p in item.rglob("*") if p.is_file()) if item.is_dir() else files.add(item)
    manifest = {}
    for file in sorted(files):
        rel = file.relative_to(root)
        if file.is_symlink() or not _allowed(rel) or not file.is_file():
            raise ValueError(f"Refusing sensitive, missing or symlinked input: {rel}")
        if file.stat().st_size > 512 * 1024**2:
            raise ValueError("Input file exceeds 512 MiB; use a dataset reference instead")
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if file.suffix == ".ipynb":
            notebook = json.loads(file.read_text(encoding="utf-8"))
            for cell in notebook.get("cells", []):
                if cell.get("cell_type") == "code":
                    cell["outputs"], cell["execution_count"] = [], None
            atomic_json(dest, notebook)
        else:
            shutil.copy2(file, dest)
        if dest.suffix in {".py", ".ipynb", ".txt", ".json", ".yaml", ".toml"} and SECRET.search(
            dest.read_text(encoding="utf-8", errors="replace")
        ):
            raise ValueError(f"Possible hard-coded secret in {rel}; use provider secret facilities")
        manifest[str(rel)] = sha256(dest)
    return manifest


def entry_command(entry: str, args: list[str]) -> list[str]:
    if entry.endswith(".ipynb"):
        return [sys.executable, "-m", "epochmatic.notebook", entry, *args]
    return [sys.executable, "-u", entry, *args]
