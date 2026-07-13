#!/usr/bin/env python3
"""
Re-run MIA/ReA for completed single-class ablation jobs after forget_class bugfix.

Only jobs with eval_mia=True (alpha/eta/placement sweeps) are eligible.
Protocol jobs (R*) skip MIA by design.

Usage:
    python scripts/rerun_mia_queue.py --gpu-id 0
    python scripts/rerun_mia_queue.py --gpu-id 0 --wait
    python scripts/rerun_mia_queue.py --job A1 --dry-run
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.ablation_job_defs import AblationJob, cifar10_iid_jobs  # noqa: E402
from scripts.ablation_state import load_state, merge_job_update, utc_now  # noqa: E402
from scripts.run_ablation_queue import (  # noqa: E402
    build_command,
    log_is_successful,
    parse_metrics_from_log,
)

MIA_LOG_DIR = REPO_ROOT / "logs" / "queue" / "mia_rerun"
BAD_MIA_RE = re.compile(r"MIA Accuracy:\s*100\.00%")
FORGET_CLASS_BUG_RE = re.compile(r"Forget class\s*:\s*-1")


def eligible_jobs(selected: Optional[List[str]] = None) -> List[AblationJob]:
    jobs = [job for job in cifar10_iid_jobs() if job.eval_mia]
    if selected:
        wanted = {j.strip().upper() for j in selected}
        jobs = [job for job in jobs if job.job_id.upper() in wanted]
    return jobs


def mia_needs_rerun(job: AblationJob, entry: Dict[str, Any]) -> bool:
    if entry.get("mia_rerun_status") == "completed":
        return False
    if entry.get("status") != "completed":
        return False

    log_name = entry.get("log_file") or entry.get("mia_rerun_log")
    if not log_name:
        return True

    log_path = Path(log_name)
    if not log_path.is_absolute():
        log_path = REPO_ROOT / log_path
    if not log_path.exists():
        return True

    text = log_path.read_text(encoding="utf-8", errors="ignore")
    if FORGET_CLASS_BUG_RE.search(text) and BAD_MIA_RE.search(text):
        return True

    metrics = entry.get("metrics") or {}
    mia = metrics.get("MIA_Acc")
    if mia is None:
        return True
    try:
        return float(mia) >= 99.9
    except (TypeError, ValueError):
        return True


def queue_finished(state: Dict[str, Any]) -> bool:
    jobs = state.get("jobs", {})
    if not jobs:
        return False
    for entry in jobs.values():
        if entry.get("status") in ("running", "pending"):
            return False
    return True


def wait_for_ablation_queue(poll_s: int = 30) -> None:
    print("[mia-rerun] Waiting for ablation queue to finish ...")
    while True:
        state = load_state()
        if queue_finished(state):
            print("[mia-rerun] Ablation queue idle.")
            return
        running = [
            jid for jid, e in state.get("jobs", {}).items()
            if e.get("status") == "running"
        ]
        print(f"[mia-rerun] Still running: {running or ['(checking)']}")
        time.sleep(poll_s)


def run_job(
    job: AblationJob,
    *,
    gpu_id: int,
    use_wandb: bool,
    wandb_project: str,
    wandb_entity: str,
    wandb_mode: str,
    dry_run: bool,
) -> int:
    MIA_LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = MIA_LOG_DIR / f"{job.job_id}_mia_rerun_{ts}.log"

    cmd = build_command(
        job,
        gpu_id=gpu_id,
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
        wandb_mode=wandb_mode,
    )
    if "--eval_mia" not in cmd:
        cmd.append("--eval_mia")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    merge_job_update(
        job.job_id,
        {
            "mia_rerun_status": "running",
            "mia_rerun_log": str(log_path.relative_to(REPO_ROOT)),
            "mia_rerun_started_at": utc_now(),
        },
    )

    header = (
        f"# mia_rerun job={job.job_id} gpu={gpu_id} started={utc_now()}\n"
        f"# command={' '.join(cmd)}\n"
    )
    print(f"[mia-rerun] {job.job_id} -> {log_path.name}")

    if dry_run:
        log_path.write_text(header, encoding="utf-8")
        merge_job_update(job.job_id, {"mia_rerun_status": "dry_run"})
        return 0

    with log_path.open("w", encoding="utf-8") as log_fp:
        log_fp.write(header)
        log_fp.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )
        return_code = proc.wait()

    metrics = parse_metrics_from_log(log_path)
    success = return_code == 0 and log_is_successful(log_path)
    patch: Dict[str, Any] = {
        "mia_rerun_status": "completed" if success else "failed",
        "mia_rerun_log": str(log_path.relative_to(REPO_ROOT)),
        "mia_rerun_finished_at": utc_now(),
        "mia_rerun_return_code": return_code,
    }
    if metrics:
        patch["mia_metrics"] = metrics
        merged = dict(load_state().get("jobs", {}).get(job.job_id, {}).get("metrics") or {})
        merged.update(metrics)
        patch["metrics"] = merged
    merge_job_update(job.job_id, patch)

    if success:
        print(
            f"[mia-rerun] {job.job_id} done "
            f"MIA={metrics.get('MIA_Acc', '?')}% "
            f"ReA_last={metrics.get('ReA_Last', '?')}"
        )
    else:
        print(f"[mia-rerun] {job.job_id} failed return_code={return_code}")
    return return_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-run MIA/ReA for ablation jobs")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--wait", action="store_true", help="Wait for ablation queue first")
    parser.add_argument("--job", action="append", default=[], help="Only rerun specific job IDs")
    parser.add_argument("--force", action="store_true", help="Rerun even if mia_rerun already done")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--use-wandb", action="store_true", default=True)
    parser.add_argument("--no-wandb", dest="use_wandb", action="store_false")
    parser.add_argument("--wandb-project", default="SFedHIFI-Ablation-MIA")
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", ""))
    parser.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "online"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.wait:
        wait_for_ablation_queue()

    state = load_state()
    jobs = eligible_jobs(args.job or None)
    if not jobs:
        print("No eligible MIA jobs.")
        return 0

    todo: List[AblationJob] = []
    for job in jobs:
        entry = state.get("jobs", {}).get(job.job_id, {})
        if args.force:
            todo.append(job)
        elif mia_needs_rerun(job, entry):
            todo.append(job)
        else:
            print(f"[skip] {job.job_id} MIA already OK")

    if not todo:
        print("Nothing to rerun.")
        return 0

    print(f"[mia-rerun] {len(todo)} job(s): {[j.job_id for j in todo]}")
    fail = 0
    for job in todo:
        rc = run_job(
            job,
            gpu_id=args.gpu_id,
            use_wandb=args.use_wandb,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            wandb_mode=args.wandb_mode,
            dry_run=args.dry_run,
        )
        if rc != 0:
            fail += 1
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
