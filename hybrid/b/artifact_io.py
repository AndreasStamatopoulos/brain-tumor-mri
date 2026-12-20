"""Atomic local writes and portable, explicit artifact identity."""
import hashlib
import json
import math
import os
from pathlib import Path
import uuid


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_json(x):
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean_json(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if hasattr(x, "item"):
        return clean_json(x.item())
    return x


def atomic_write(path, writer, binary=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        kwargs = {} if binary else {"encoding": "utf-8", "newline": ""}
        with temp.open("wb" if binary else "w", **kwargs) as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def save_json(path, value):
    atomic_write(path, lambda f: json.dump(clean_json(value), f, indent=2,
                                         ensure_ascii=False, allow_nan=False), False)


def save_csv(path, df):
    atomic_write(path, lambda f: df.to_csv(f, index=False), False)


def source_identity(root):
    root = Path(root)
    return {p.name: sha256_file(p) for p in sorted(root.glob("*.py"))}


def artifact_manifest(run_dir):
    root = Path(run_dir)
    entries = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.endswith(".tmp") or p.name in {
                "ARTIFACT_MANIFEST.json", "run_status.json"}:
            continue
        if "Logs" in p.relative_to(root).parts:
            continue  # The parent logger remains open until the child exits.
        entries.append({"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
                        "sha256": sha256_file(p)})
    save_json(root / "ARTIFACT_MANIFEST.json", {"files": entries, "logs_excluded": True})
