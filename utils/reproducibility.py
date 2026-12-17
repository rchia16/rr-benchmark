"""Fold seeds, file digests and completion markers."""

import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def fold_seed(seed: int, subject: str) -> int:
    return int(seed) * 1000 + int(str(subject).lstrip("S"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=json_default) + "\n")
    temporary.replace(path)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}.")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mark_complete(directory, names, **details):
    hashes = {name: sha256(directory / name) for name in names}
    write_json(directory / "complete.json", dict(complete=True, artifacts=hashes, **details))


def completed(directory):
    marker = directory / "complete.json"
    if not marker.is_file():
        return False
    info = json.loads(marker.read_text())
    if not info.get("complete") or not info.get("artifacts"):
        raise ValueError(f"Invalid completion marker in {directory}")
    for name, digest in info["artifacts"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Corrupt artifact: {directory / name}")
    return True
