#!/usr/bin/env python3
"""
Sequential ablation queue runner with local state tracking and W&B integration.

Usage:
    python scripts/run_ablation_queue.py --preset gpu0 --gpu-id 0
    python scripts/run_ablation_queue.py --queues alpha,placement --gpu-id 0 --use-wandb
    python scripts/run_ablation_queue.py --all --gpu-id 1 --dry-run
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

from scripts.ablation_job_defs import (  # noqa: E402
    AblationJob,
    GPU_QUEUE_PRESETS,
    jobs_for_queues,
)
from scripts.ablation_state import load_state, update_state, utc_now  # noqa: E402


LOG_DIR = REPO_ROOT / "logs" / "queue"
MAIN_SCRIPT = REPO_ROOT / "main_unlearning_measure_cifar10.py"
CKPT_DIR = REPO_ROOT / "experiment" / "fedavg_cifar10_iid"
SAVE_DIR = REPO_ROOT / "experiment_unlearn_cifar10_iid"

SUCCESS_MARKERS = (
    "Comp_Ulearn =",
    "Protocol resource file:",
    "Results saved to",
)


def log_is_successful(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return any(marker in text for marker in SUCCESS_MARKERS)


def build_command(
    job: AblationJob,
    *,
    gpu_id: int,
    use_wandb: bool,
    wandb_project: str,
    wandb_entity: str,
    wandb_mode: str,
) -> List[str]:
    patch_name = (
        f"cifar10_{job.delete_protocol}_{job.adapter_placement}_"
        f"{job.forget_classes.replace(',', '')}_r{job.unlearn_rounds}_"
        f"a{job.unlearn_alpha}_eta{job.eta}.pt"
    )
    cmd = [
        sys.executable,
        "-u",
        str(MAIN_SCRIPT),
        "--dir_data",
        str(REPO_ROOT / "data"),
        "--data_train",
        "cifar10",
        "--data_test",
        "cifar10",
        "--n_agents",
        "10",
        "--n_joined",
        "5",
        "--model_type",
        "snn",
        "--sn_type",
        "lif",
        "--split",
        job.split,
        "--T",
        "10",
        "--local_epochs",
        "2",
        "--batch_size",
        "32",
        "--epochs",
        "500",
        "--decay",
        "step-250-375",
        "--lr",
        "0.1",
        "--fraction_list",
        "0.25,0.5,0.75,1",
        "--template",
        "ResNet18",
        "--model",
        "spiking_resnet_flanc",
        "--basis_fraction",
        "0.125",
        "--n_basis",
        "0.25",
        "--save",
        str(SAVE_DIR),
        "--resume",
        "latest",
        "--ckpt_dir",
        str(CKPT_DIR),
        "--unlearn",
        "--save_patch",
        str(SAVE_DIR / "patches" / patch_name),
        "--forget_classes",
        job.forget_classes,
        "--forget_class",
        job.forget_classes.split(",")[0],
        "--delete_protocol",
        job.delete_protocol,
        "--unlearn_lr",
        str(job.unlearn_lr),
        "--unlearn_wd",
        "1e-4",
        "--unlearn_epochs",
        str(job.unlearn_epochs),
        "--unlearn_rounds",
        str(job.unlearn_rounds),
        "--unlearn_alpha",
        str(job.unlearn_alpha),
        "--topk_layer",
        "4",
        "--eta",
        str(job.eta),
        "--adapter_placement",
        job.adapter_placement,
        "--retain_ratio",
        "0.8",
        "--rea_epochs",
        str(job.rea_epochs),
    ]
    if job.eval_mia:
        cmd.append("--eval_mia")
    if use_wandb:
        cmd.extend(
            [
                "--use_wandb",
                "--wandb_project",
                wandb_project,
                "--wandb_run_name",
                job.wandb_run_name(),
                "--wandb_group",
                job.wandb_group(),
                "--wandb_tags",
                f"{job.dataset},{job.split},{job.sweep},ablation",
                "--wandb_mode",
                wandb_mode,
            ]
        )
        if wandb_entity:
            cmd.extend(["--wandb_entity", wandb_entity])
    return cmd


def job_entry_patch(
    job: AblationJob,
    *,
    status: str,
    log_file: Optional[str] = None,
    pid: Optional[int] = None,
    return_code: Optional[int] = None,
    error: Optional[str] = None,
    metrics: Optional[Dict[str, str]] = None,
    gpu_id: Optional[int] = None,
) -> Dict[str, Any]:
    patch: Dict[str, Any] = {
        "job_id": job.job_id,
        "sweep": job.sweep,
        "status": status,
        "config": job.to_dict(),
        "log_file": log_file,
        "pid": pid,
        "return_code": return_code,
        "error": error,
        "updated_at": utc_now(),
    }
    if gpu_id is not None:
        patch["gpu_id"] = gpu_id
    if status == "running":
        patch.setdefault("started_at", utc_now())
    if status in ("completed", "failed", "skipped"):
        patch["finished_at"] = utc_now()
    if metrics:
        patch["metrics"] = metrics
    return patch


def persist_job(job: AblationJob, args, patch: Dict[str, Any]) -> None:
    worker_id = f"gpu{args.gpu_id}"

    def _mutator(state: Dict[str, Any]) -> None:
        jobs = state.setdefault("jobs", {})
        entry = dict(jobs.get(job.job_id, {}))
        if patch.get("status") == "running" and entry.get("started_at"):
            patch.setdefault("started_at", entry["started_at"])
        entry.update({k: v for k, v in patch.items() if v is not None})
        jobs[job.job_id] = entry
        workers = state.setdefault("workers", {})
        worker = dict(workers.get(worker_id, {}))
        worker.update(
            {
                "gpu_id": args.gpu_id,
                "updated_at": utc_now(),
                "wandb": {
                    "enabled": args.use_wandb,
                    "project": args.wandb_project,
                    "mode": args.wandb_mode,
                },
            }
        )
        workers[worker_id] = worker

    update_state(_mutator)


def should_skip_job(job: AblationJob, jobs_state: Dict[str, Any], skip_completed: bool) -> bool:
    if not skip_completed:
        return False
    entry = jobs_state.get(job.job_id, {})
    if entry.get("status") == "completed":
        return True
    log_file = entry.get("log_file")
    if log_file and log_is_successful(Path(log_file)):
        return True
    return False


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def wait_for_pid(pid: int) -> None:
    while pid_alive(pid):
        time.sleep(5)


def parse_metrics_from_log(log_path: Path) -> Dict[str, str]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    metrics = {}
    patterns = {
        "FA": r"FA \(Forget Acc\):\s*([\d.]+)%",
        "RA": r"RA \(Retain Acc\):\s*([\d.]+)%",
        "Global_Acc": r"Global Test Acc:\s*([\d.]+)%",
        "MIA_Acc": r"MIA Accuracy:\s*([\d.]+)%",
        "ReA_Last": r"ReA \(last epoch\):\s*([\d.]+)%",
        "Total_Comp_s": r"Comp_Ulearn = ([\d.]+) s",
    }
    for key, pattern in patterns.items():
        m = re.search(pattern, text)
        if m:
            metrics[key] = m.group(1)
    return metrics


def register_worker(args, queues: List[str]) -> None:
    worker_id = f"gpu{args.gpu_id}"
    worker_meta = {
        "gpu_id": args.gpu_id,
        "queues": queues,
        "wandb": {
            "enabled": args.use_wandb,
            "project": args.wandb_project,
            "mode": args.wandb_mode,
        },
        "updated_at": utc_now(),
    }

    def _mutator(state: Dict[str, Any]) -> None:
        state.setdefault("workers", {})[worker_id] = worker_meta

    update_state(_mutator)


def finalize_job(
    job: AblationJob,
    args,
    log_path: Path,
    return_code: int,
) -> bool:
    success = return_code == 0 and log_is_successful(log_path)
    metrics = parse_metrics_from_log(log_path) if log_path.exists() else {}
    if success:
        print(f"[done] {job.job_id} FA={metrics.get('FA', '?')}% RA={metrics.get('RA', '?')}%")
        persist_job(
            job,
            args,
            job_entry_patch(
                job,
                status="completed",
                log_file=str(log_path),
                return_code=return_code,
                metrics=metrics,
                gpu_id=args.gpu_id,
            ),
        )
        return True
    print(f"[fail] {job.job_id} return_code={return_code}")
    persist_job(
        job,
        args,
        job_entry_patch(
            job,
            status="failed",
            log_file=str(log_path),
            return_code=return_code,
            error=f"return_code={return_code}",
            gpu_id=args.gpu_id,
        ),
    )
    return False


def run_queue(args) -> int:
    if args.preset:
        queues = GPU_QUEUE_PRESETS.get(args.preset)
        if queues is None:
            print(f"Unknown preset: {args.preset}. Choose from {list(GPU_QUEUE_PRESETS)}")
            return 1
    elif args.all:
        queues = GPU_QUEUE_PRESETS["all"]
    else:
        queues = [q.strip() for q in args.queues.split(",") if q.strip()]

    jobs = jobs_for_queues(queues)
    if not jobs:
        print("No jobs selected.")
        return 1

    if not list(CKPT_DIR.glob("model/model_m*_latest.pt")):
        print(f"ERROR: missing FL checkpoints under {CKPT_DIR}/model/")
        return 1

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    register_worker(args, queues)

    print(f"Queue: {[job.job_id for job in jobs]} on GPU {args.gpu_id}")
    if args.dry_run:
        for job in jobs:
            cmd = build_command(
                job,
                gpu_id=args.gpu_id,
                use_wandb=args.use_wandb,
                wandb_project=args.wandb_project,
                wandb_entity=args.wandb_entity,
                wandb_mode=args.wandb_mode,
            )
            print("DRY-RUN:", " ".join(cmd))
        return 0

    failures = 0
    for job in jobs:
        jobs_state = load_state().get("jobs", {})
        entry = jobs_state.get(job.job_id, {})

        if should_skip_job(job, jobs_state, args.skip_completed):
            print(f"[skip] {job.job_id} already completed")
            persist_job(job, args, job_entry_patch(job, status="skipped", gpu_id=args.gpu_id))
            continue

        log_path: Optional[Path] = None
        return_code = 1

        if entry.get("status") == "running":
            pid = entry.get("pid")
            existing_log = entry.get("log_file")
            if existing_log:
                log_path = Path(existing_log)
            if pid and pid_alive(pid):
                print(f"[resume] {job.job_id} waiting for pid={pid}")
                try:
                    return_code = os.waitpid(pid, 0)[1]
                    if hasattr(os, "waitstatus_toexitcode"):
                        return_code = os.waitstatus_toexitcode(return_code)
                    else:
                        return_code = return_code >> 8
                except ChildProcessError:
                    wait_for_pid(pid)
                    return_code = 0 if log_path and log_is_successful(log_path) else 1
                if not finalize_job(job, args, log_path or Path("/dev/null"), return_code):
                    failures += 1
                continue

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = LOG_DIR / f"{job.job_id}_{job.wandb_run_name()}_{timestamp}.log"
        cmd = build_command(
            job,
            gpu_id=args.gpu_id,
            use_wandb=args.use_wandb,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            wandb_mode=args.wandb_mode,
        )

        print(f"\n[start] {job.job_id} ({job.sweep}) -> {log_path.name}")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

        with log_path.open("w", encoding="utf-8") as log_fp:
            log_fp.write(f"# job_id={job.job_id}\n")
            log_fp.write(f"# started_at={utc_now()}\n")
            log_fp.write(f"# command={' '.join(cmd)}\n\n")
            log_fp.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                env=env,
            )

        persist_job(
            job,
            args,
            job_entry_patch(
                job,
                status="running",
                log_file=str(log_path),
                pid=proc.pid,
                gpu_id=args.gpu_id,
            ),
        )

        return_code = proc.wait()
        if not finalize_job(job, args, log_path, return_code):
            failures += 1

    print(f"\nQueue finished. failures={failures}")
    return 1 if failures else 0


def parse_args():
    parser = argparse.ArgumentParser(description="Run CIFAR-10 IID ablation queue")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--preset", choices=sorted(GPU_QUEUE_PRESETS.keys()), default="")
    parser.add_argument("--queues", default="alpha,placement")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--skip-completed", action="store_true", default=True)
    parser.add_argument("--no-skip-completed", dest="skip_completed", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--use-wandb", action="store_true", default=True)
    parser.add_argument("--no-wandb", dest="use_wandb", action="store_false")
    parser.add_argument("--wandb-project", default="SFedHIFI-Ablation")
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", ""))
    parser.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", "online"))
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_queue(parse_args()))
