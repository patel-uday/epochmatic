"""Locate a segment payload whether the provider preserves ZIPs or expands them."""


def prepare_payload(input_root, target, segment):
    import json
    import shutil
    import zipfile
    from pathlib import Path

    input_root, target = Path(input_root), Path(target)
    matches = []
    for spec in input_root.rglob("spec.json"):
        try:
            record = json.loads(spec.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if record.get("segment") == segment and (spec.parent / "runtime").is_dir():
            matches.append(("expanded", spec.parent))
    for archive in input_root.rglob("bundle.zip"):
        try:
            with zipfile.ZipFile(archive) as z:
                record = json.loads(z.read("spec.json"))
            if record.get("segment") == segment:
                matches.append(("zip", archive))
        except (ValueError, KeyError, OSError, zipfile.BadZipFile):
            continue
    if len(matches) != 1:
        raise ValueError("Expected exactly one mounted Epochmatic payload for this segment")
    kind, source = matches[0]
    target.mkdir(parents=True, exist_ok=True)
    if kind == "expanded":
        for name in ("code", "runtime", "checkpoints", "spec.json"):
            item = source / name
            if not item.exists():
                continue
            if item.is_symlink() or (item.is_dir() and any(p.is_symlink() for p in item.rglob("*"))):
                raise ValueError("Payload contains a symlink")
            if item.is_dir():
                shutil.copytree(item, target / name, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target / name)
    else:
        with zipfile.ZipFile(source) as z:
            if sum(item.file_size for item in z.infolist()) > 20 * 1024**3:
                raise ValueError("Payload exceeds extraction limit")
            for item in z.infolist():
                if (
                    not (target / item.filename).resolve().is_relative_to(target.resolve())
                    or (item.external_attr >> 16) & 0o170000 == 0o120000
                ):
                    raise ValueError("Unsafe payload archive member")
            z.extractall(target)
    return target
