"""Run resumable strong-submission unlearning suites.

This scheduler wraps the existing measurement entrypoints and writes each run
to a unified, non-overwriting results directory.
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.strong_submission_io import (  # noqa: E402
    mark_run_status,
    result_dir,
    runtime_metadata,
    write_metrics_csv,
    write_metrics_json,
    write_yaml_or_json,
)


@dataclass(frozen=True)
class Task:
    dataset: str
    partition: str
    method: str
    protocol: str
    scale: float
    seed: int
    forget_classes: str = "6"
    objective: str = "combined"
    aggregation: str = "vanilla"
    mask_strategy: str = "local"
    unlearn_lr: float = 1e-4
    alpha: float = 0.05
    eta: float = 0.99
    placement: str = "filterbank_core"
    rounds: int = 10
    local_epochs: int = 1


DATASET_SPECS = {
    "fashion_mnist": {
        "entry": "main_unlearning_measure.py",
        "data": "fashionmnist",
        "model": "spiking_cnn_flanc",
        "epochs": "500",
        "decay": "step-250-375",
        "lr": "0.01",
        "basis_fraction": "0.125",
        "n_basis": "0.25",
        "ckpt_iid": "./experiment/fedavg_fashion_mnist_iid",
        "ckpt_noniid": "./experiment/fedavg_fashion_mnist_noiid_alpha0.3",
    },
    "cifar10": {
        "entry": "main_unlearning_measure_cifar10.py",
        "data": "cifar10",
        "model": "spiking_resnet_flanc",
        "epochs": "500",
        "decay": "step-250-375",
        "lr": "0.1",
        "basis_fraction": "0.125",
        "n_basis": "0.25",
        "ckpt_iid": "./experiment/fedavg_cifar10_iid",
        "ckpt_noniid": "./experiment/fedavg_cifar10_noiid_alpha0.3",
    },
    "cifar100": {
        "entry": "main_unlearning_measure_cifar100.py",
        "data": "cifar100",
        "model": "spiking_resnet_flanc",
        "epochs": "800",
        "decay": "step-300-575",
        "lr": "0.1",
        "basis_fraction": "0.125",
        "n_basis": "0.25",
        "ckpt_iid": "./experiment/fedavg_cifar100_iid",
        "ckpt_noniid": "./experiment/fedavg_cifar100_noiid_alpha0.3",
    },
}


METHOD_DEFAULTS = {
    "spikebypass": ("local", "vanilla", 1e-4),
    "full_model_ft": ("dense", "vanilla", 1e-5),
    "dense_fb_adapter": ("dense", "vanilla", 1e-4),
    "random_mask_adapter": ("random", "vanilla", 1e-4),
    "naive_channel_saliency": ("naive_channel", "vanilla", 1e-4),
    "local_mask_fedavg": ("local", "vanilla", 1e-4),
    "mask_normalized_fedavg": ("local", "mask_normalized", 1e-4),
    "consensus_mask_fedavg": ("consensus", "vanilla", 1e-4),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--priority", choices=["p0", "p1", "all"], default="p0")
    parser.add_argument("--partition", choices=["iid", "noniid", "all"], default="all")
    parser.add_argument("--dataset", choices=["fashion_mnist", "cifar10", "cifar100", "all"], default="cifar10")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--rerun-failed", action="store_true")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Use 1 round and a compact task list.")
    return parser.parse_args()


def selected(values: Iterable[str], choice: str) -> list[str]:
    return list(values) if choice == "all" else [choice]


def build_tasks(args: argparse.Namespace) -> list[Task]:
    datasets = selected(DATASET_SPECS.keys(), args.dataset)
    partitions = selected(["iid", "noniid"], args.partition)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        methods = [
            "spikebypass",
            "full_model_ft",
            "dense_fb_adapter",
            "random_mask_adapter",
            "naive_channel_saliency",
        ]
        return [
            _task("cifar10", partition, method, 1.0, seeds[0], rounds=1)
            for partition in partitions
            for method in methods
        ]

    tasks: list[Task] = []
    p0_methods = [
        "spikebypass",
        "full_model_ft",
        "dense_fb_adapter",
        "random_mask_adapter",
        "naive_channel_saliency",
        "local_mask_fedavg",
        "mask_normalized_fedavg",
        "consensus_mask_fedavg",
    ]
    for dataset in datasets:
        for partition in partitions:
            for method in p0_methods:
                for seed in seeds:
                    tasks.append(_task(dataset, partition, method, 1.0, seed))

    # Loss ablation for final SpikeBypass.
    for partition in partitions:
        for objective in ["retain_only", "forget_only", "combined"]:
            for seed in seeds:
                tasks.append(
                    _task("cifar10", partition, "spikebypass", 1.0, seed, objective=objective)
                )

    # Heterogeneous scales.
    for partition in partitions:
        for scale in [0.25, 0.5, 0.75, 1.0]:
            for seed in seeds:
                tasks.append(_task("cifar10", partition, "spikebypass", scale, seed))

    # Multi-class protocols.
    for protocol, classes in [
        ("multi_union", "6,8"),
        ("sequential", "6,8"),
        ("patch_composition", "6,8"),
        ("multi_union", "6,8,9"),
        ("patch_composition", "6,8,9"),
    ]:
        for seed in seeds:
            tasks.append(
                _task("cifar10", "iid", "spikebypass", 1.0, seed, protocol=protocol, classes=classes)
            )
    return tasks


def _task(
    dataset: str,
    partition: str,
    method: str,
    scale: float,
    seed: int,
    *,
    protocol: str = "single",
    classes: str = "6",
    objective: str = "combined",
    rounds: int = 10,
) -> Task:
    mask_strategy, aggregation, lr = METHOD_DEFAULTS[method]
    return Task(
        dataset=dataset,
        partition=partition,
        method=method,
        protocol=protocol,
        scale=scale,
        seed=seed,
        forget_classes=classes,
        objective=objective,
        aggregation=aggregation,
        mask_strategy=mask_strategy,
        unlearn_lr=lr,
        rounds=rounds,
    )


def command_for_task(task: Task, args: argparse.Namespace, run_dir: Path) -> list[str]:
    spec = DATASET_SPECS[task.dataset]
    ckpt_key = "ckpt_iid" if task.partition == "iid" else "ckpt_noniid"
    split = "iid" if task.partition == "iid" else "noiid"
    delete_protocol = "sequential_training" if task.protocol == "sequential" else task.protocol
    cmd = [
        sys.executable,
        "-u",
        spec["entry"],
        "--dir_data",
        args.data_root,
        "--data_train",
        spec["data"],
        "--data_test",
        spec["data"],
        "--n_agents",
        "10",
        "--n_joined",
        "5",
        "--model_type",
        "snn",
        "--sn_type",
        "lif",
        "--split",
        split,
        "--alpha",
        "0.3",
        "--T",
        "10",
        "--local_epochs",
        "2",
        "--batch_size",
        "32",
        "--epochs",
        spec["epochs"],
        "--decay",
        spec["decay"],
        "--lr",
        spec["lr"],
        "--fraction_list",
        "0.25,0.5,0.75,1",
        "--template",
        "ResNet18",
        "--model",
        spec["model"],
        "--basis_fraction",
        spec["basis_fraction"],
        "--n_basis",
        spec["n_basis"],
        "--resume",
        "latest",
        "--ckpt_dir",
        spec[ckpt_key],
        "--run_dir",
        str(run_dir),
        "--unlearn",
        "--forget_classes",
        task.forget_classes,
        "--delete_protocol",
        delete_protocol,
        "--method",
        task.method,
        "--mask_strategy",
        task.mask_strategy,
        "--aggregation",
        task.aggregation,
        "--objective",
        task.objective,
        "--unlearn_lr",
        str(task.unlearn_lr),
        "--unlearn_wd",
        "1e-4",
        "--unlearn_epochs",
        str(task.local_epochs),
        "--unlearn_rounds",
        str(task.rounds),
        "--unlearn_alpha",
        str(task.alpha),
        "--eta",
        str(task.eta),
        "--adapter_placement",
        task.placement,
        "--seed",
        str(task.seed),
        "--unlearning_seed",
        str(task.seed),
        "--model_scale",
        str(task.scale),
        "--results_root",
        args.results_root,
        "--rea_epochs",
        "20",
    ]
    if args.cpu:
        cmd.append("--cpu")
    return cmd


def should_skip(run_dir: Path, args: argparse.Namespace) -> bool:
    status_path = run_dir / "status.json"
    if not status_path.exists():
        return False
    text = status_path.read_text(encoding="utf-8", errors="ignore")
    if '"status": "success"' in text and args.skip_existing:
        return True
    if '"status": "failed"' in text and not args.rerun_failed:
        return True
    return False


def run_one(task: Task, args: argparse.Namespace, gpu: str) -> tuple[Task, int]:
    run_dir = result_dir(
        args.results_root,
        dataset=task.dataset,
        partition=task.partition,
        method=task.method,
        protocol=task.protocol,
        scale=task.scale,
        seed=task.seed,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    write_yaml_or_json(run_dir / "config.yaml", asdict(task))
    write_yaml_or_json(run_dir / "metadata.json", runtime_metadata(cwd=ROOT))
    cmd = command_for_task(task, args, run_dir)
    (run_dir / "command.txt").write_text(" ".join(cmd), encoding="utf-8")

    if args.dry_run:
        print(" ".join(cmd))
        return task, 0
    if should_skip(run_dir, args):
        print(f"[skip] {run_dir}")
        return task, 0

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    mark_run_status(run_dir, "running")
    with (run_dir / "run.log").open("w", encoding="utf-8", errors="ignore") as log:
        try:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            metrics = extract_metrics(run_dir / "run.log")
            metrics.update(asdict(task))
            metrics["exit_code"] = proc.returncode
            write_metrics_json(run_dir / "metrics.json", metrics)
            write_metrics_csv(run_dir / "metrics.csv", metrics)
            mark_run_status(run_dir, "success" if proc.returncode == 0 else "failed")
            return task, proc.returncode
        except Exception as exc:
            log.write("\n" + traceback.format_exc())
            mark_run_status(run_dir, "failed", error=str(exc))
            return task, 1


def extract_metrics(log_path: Path) -> dict[str, float | str]:
    metrics: dict[str, float | str] = {}
    if not log_path.exists():
        return metrics
    patterns = {
        "FA": r"FA(?: \(Forget Acc\))?\s*[:=]\s*([\d.]+)",
        "RA": r"RA(?: \(Retain Acc\))?\s*[:=]\s*([\d.]+)",
        "Global_Test_Acc": r"Global(?: Test)? Acc(?:uracy)?\s*[:=]\s*([\d.]+)",
        "Comm_Ulearn_MB": r"Comm_Ulearn(?: \(MB\))?\s*=\s*([\d.]+)",
        "Comp_Ulearn_s": r"Comp_Ulearn(?: \(s\))?\s*=\s*([\d.]+)",
    }
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    for key, pattern in patterns.items():
        found = re.findall(pattern, text)
        if found:
            metrics[key] = float(found[-1])
    return metrics


def main() -> int:
    args = parse_args()
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpus:
        gpus = ["0"]
    tasks = build_tasks(args)
    print(f"Planned tasks: {len(tasks)} across GPUs {gpus}")
    if args.dry_run:
        for task in tasks:
            run_one(task, args, gpus[0])
        return 0

    work = queue.Queue()
    for task in tasks:
        work.put(task)

    def worker(gpu: str) -> int:
        failures = 0
        while True:
            try:
                task = work.get_nowait()
            except queue.Empty:
                return failures
            _, code = run_one(task, args, gpu)
            failures += int(code != 0)
            done = len(tasks) - work.qsize()
            print(f"[gpu {gpu}] {done}/{len(tasks)} complete; last={task.method}/{task.partition}/seed{task.seed}")

    failures = 0
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [executor.submit(worker, gpu) for gpu in gpus]
        for future in as_completed(futures):
            failures += future.result()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
