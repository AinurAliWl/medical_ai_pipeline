"""Run identity, reproducibility and artifact helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Some accelerator operations remain nondeterministic; versions/device are recorded.
    torch.use_deterministic_algorithms(True, warn_only=True)


def device_for(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable. Use --device cpu.")
    return torch.device(name)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, value: dict | list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def environment() -> dict:
    versions = {}
    for name in ["torch", "torchvision", "transformers", "numpy", "pandas", "scikit-learn", "Pillow"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_threads": torch.get_num_threads(),
    }


def start_run(path: str | Path, metadata: dict) -> Path:
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output directory is not empty: {path}. Choose a new --out directory.")
    path.mkdir(parents=True, exist_ok=True)
    write_json(
        path / "run.json",
        {
            **metadata,
            "schema_version": 1,
            "status": "training_incomplete",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "environment": environment(),
        },
    )
    return path


def complete_run(path: Path, extra: dict | None = None) -> None:
    meta = read_json(path / "run.json")
    meta.update(extra or {})
    meta["status"] = "training_complete"
    write_json(path / "run.json", meta)


def require_complete_run(path: str | Path, task: str | None = None) -> dict:
    meta = read_json(Path(path) / "run.json")
    if meta.get("schema_version") != 1 or meta.get("status") != "training_complete":
        raise ValueError(
            "This is not a complete v1 run bundle. Train a model with the updated pipeline first."
        )
    if task and meta.get("task") != task:
        raise ValueError(f"Expected a {task} run, got {meta.get('task')}.")
    return meta


def safe_relative_path(root: Path, name: str) -> Path:
    root = root.resolve()
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Path escapes the dataset directory: {name}")
    return candidate
