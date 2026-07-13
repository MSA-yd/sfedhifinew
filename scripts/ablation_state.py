"""Thread/process-safe state file for multi-GPU ablation queues."""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional

try:
    import fcntl
except ImportError:  # pragma: no cover - non-Unix fallback
    fcntl = None  # type: ignore


REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = REPO_ROOT / "results" / "ablation_queue_state.json"
LOCK_PATH = REPO_ROOT / "results" / "ablation_queue_state.lock"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _empty_state() -> Dict[str, Any]:
    return {"jobs": {}, "workers": {}, "updated_at": utc_now()}


def _repair_json_text(text: str) -> str:
    """Best-effort repair for truncated/concatenated JSON writes."""
    text = text.strip()
    if not text:
        return "{}"
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    # Keep the first complete top-level object if file was concatenated.
    depth = 0
    in_string = False
    escape = False
    end = -1
    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    if end > 0:
        candidate = text[:end]
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    # Strip common corruption tail like '}42:13Z"\n}'
    cleaned = re.sub(r"\}\s*[0-9T:Z\"]+\s*\}\s*$", "}", text)
    cleaned = re.sub(r"\}\s*\}\s*$", "}", cleaned)
    return cleaned


@contextmanager
def state_lock() -> Iterator[None]:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a+", encoding="utf-8") as lock_fp:
        if fcntl is not None:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)


def load_state(path: Optional[Path] = None) -> Dict[str, Any]:
    path = path or STATE_PATH
    if not path.exists():
        return _empty_state()
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        repaired = _repair_json_text(raw)
        data = json.loads(repaired)
    if "jobs" not in data:
        data["jobs"] = {}
    if "workers" not in data:
        data["workers"] = {}
    return data


def _atomic_write(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = utc_now()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def update_state(
    mutator: Callable[[Dict[str, Any]], None],
    *,
    path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load under lock, mutate, and atomically persist."""
    path = path or STATE_PATH
    with state_lock():
        state = load_state(path)
        mutator(state)
        _atomic_write(path, state)
        return state


def merge_job_update(
    job_id: str,
    patch: Dict[str, Any],
    *,
    worker_id: Optional[str] = None,
    worker_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    def _mutator(state: Dict[str, Any]) -> None:
        jobs = state.setdefault("jobs", {})
        entry = dict(jobs.get(job_id, {}))
        entry.update(patch)
        jobs[job_id] = entry
        if worker_id is not None:
            workers = state.setdefault("workers", {})
            workers[worker_id] = worker_meta or workers.get(worker_id, {})

    return update_state(_mutator)
