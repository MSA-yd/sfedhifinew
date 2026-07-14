"""Unified result-directory and metadata helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional


def git_commit_hash(cwd: str | os.PathLike[str] = ".") -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def file_sha256(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def runtime_metadata(
    *,
    cwd: str | os.PathLike[str] = ".",
    checkpoint_path: str = "",
) -> dict[str, Any]:
    metadata = {
        "git_commit": git_commit_hash(cwd),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "start_time_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": "",
        "torch": "unavailable",
        "cuda": "unavailable",
        "gpu_model": "unavailable",
    }
    if checkpoint_path and Path(checkpoint_path).exists() and Path(checkpoint_path).is_file():
        metadata["checkpoint_sha256"] = file_sha256(checkpoint_path)
    try:
        import torch

        metadata["torch"] = torch.__version__
        metadata["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            metadata["gpu_model"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return metadata


def result_dir(
    root: str | os.PathLike[str],
    *,
    dataset: str,
    partition: str,
    method: str,
    protocol: str,
    scale: str | float,
    seed: int,
) -> Path:
    return (
        Path(root)
        / str(dataset)
        / str(partition)
        / str(method)
        / str(protocol)
        / f"scale_{scale}"
        / f"seed_{int(seed)}"
    )


def write_yaml_or_json(path: str | os.PathLike[str], data: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml

            path.write_text(yaml.safe_dump(dict(data), sort_keys=False), encoding="utf-8")
            return
        except ImportError:
            pass
    path.write_text(json.dumps(data, indent=2, sort_keys=False), encoding="utf-8")


def write_metrics_json(path: str | os.PathLike[str], metrics: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")


def write_metrics_csv(path: str | os.PathLike[str], metrics: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (str, int, float, bool)) or value is None
    }
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat.keys()))
        writer.writeheader()
        writer.writerow(flat)


def parse_key_value_metrics(path: str | os.PathLike[str]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if not Path(path).exists():
        return metrics
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().replace(" ", "_")
        value = value.strip()
        try:
            metrics[key] = float(value)
        except ValueError:
            metrics[key] = value
    return metrics


def mark_run_status(run_dir: str | os.PathLike[str], status: str, error: Optional[str] = None) -> None:
    path = Path(run_dir) / "status.json"
    payload = {
        "status": status,
        "time_utc": datetime.now(timezone.utc).isoformat(),
    }
    if error:
        payload["error"] = error
    write_metrics_json(path, payload)
