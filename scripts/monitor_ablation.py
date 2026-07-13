#!/usr/bin/env python3
"""
Monitor CIFAR-10 IID ablation queue progress (local state + log tail + optional W&B link).

Usage:
    python scripts/monitor_ablation.py
    python scripts/monitor_ablation.py --watch --interval 30
    python scripts/monitor_ablation.py --tail
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.ablation_job_defs import cifar10_iid_jobs  # noqa: E402
from scripts.ablation_state import STATE_PATH, load_state  # noqa: E402


def _load_state() -> dict:
    return load_state()


def _gpu_snapshot() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "(no GPU data)"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "(nvidia-smi unavailable)"


def _count_running_python() -> int:
    try:
        out = subprocess.check_output(
            ["pgrep", "-fc", "main_unlearning_measure"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return int(out)
    except (subprocess.CalledProcessError, ValueError, FileNotFoundError):
        return 0


def _status_icon(status: str) -> str:
    return {
        "completed": "✓",
        "running": "→",
        "failed": "✗",
        "skipped": "↷",
        "pending": "·",
    }.get(status, "?")


def render_dashboard(state: dict, *, show_tail: bool = False) -> None:
    jobs = cifar10_iid_jobs()
    job_states = state.get("jobs", {})

    completed = sum(1 for j in jobs if job_states.get(j.job_id, {}).get("status") == "completed")
    skipped = sum(1 for j in jobs if job_states.get(j.job_id, {}).get("status") == "skipped")
    failed = sum(1 for j in jobs if job_states.get(j.job_id, {}).get("status") == "failed")
    running = sum(1 for j in jobs if job_states.get(j.job_id, {}).get("status") == "running")
    total = len(jobs)

    print("=" * 88)
    print("SFedHIFI CIFAR-10 IID Ablation Monitor")
    print(f"State file : {STATE_PATH}")
    print(f"Updated    : {state.get('updated_at', 'N/A')}")
    print(f"Progress   : {completed + skipped}/{total} done | running={running} failed={failed}")
    workers = state.get("workers", {})
    if workers:
        worker_desc = ", ".join(
            f"{wid}(GPU{info.get('gpu_id')})" for wid, info in sorted(workers.items())
        )
        print(f"Workers    : {worker_desc}")
    wandb_cfg = {}
    for info in workers.values():
        wandb_cfg = info.get("wandb") or wandb_cfg
    if not wandb_cfg:
        wandb_cfg = state.get("wandb", {})
    if wandb_cfg.get("enabled"):
        entity = os.environ.get("WANDB_ENTITY", "")
        project = wandb_cfg.get("project", "SFedHIFI-Ablation")
        url = f"https://wandb.ai/{entity}/{project}" if entity else f"https://wandb.ai (project={project})"
        print(f"W&B        : {url} | mode={wandb_cfg.get('mode', 'online')}")
    print(f"GPU        : {_gpu_snapshot()}")
    print(f"Active jobs: {_count_running_python()} python unlearning process(es)")
    print("-" * 88)
    print(f"{'ID':<4} {'Sweep':<10} {'Status':<10} {'FA':>6} {'RA':>6} {'Log'}")
    print("-" * 88)

    active_log = None
    for job in jobs:
        entry = job_states.get(job.job_id, {})
        status = entry.get("status", "pending")
        metrics = entry.get("metrics", {})
        fa = metrics.get("FA", "")
        ra = metrics.get("RA", "")
        log_file = entry.get("log_file", "")
        log_name = Path(log_file).name if log_file else ""
        print(
            f"{_status_icon(status)} {job.job_id:<3} {job.sweep:<10} {status:<10} "
            f"{str(fa):>6} {str(ra):>6}  {log_name}"
        )
        if status == "running" and log_file:
            active_log = log_file

    print("=" * 88)

    if show_tail and active_log and Path(active_log).exists():
        print(f"\n--- tail {active_log} ---")
        lines = Path(active_log).read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines[-20:]:
            print(line)


def parse_args():
    parser = argparse.ArgumentParser(description="Monitor ablation queue")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--tail", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.watch:
        while True:
            os.system("clear")
            render_dashboard(_load_state(), show_tail=args.tail)
            time.sleep(args.interval)
    else:
        render_dashboard(_load_state(), show_tail=args.tail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
