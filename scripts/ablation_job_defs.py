#!/usr/bin/env python3
"""Job definitions for CIFAR-10 IID ablation sweeps."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class AblationJob:
    job_id: str
    sweep: str
    forget_classes: str = "6"
    unlearn_rounds: int = 10
    unlearn_lr: float = 0.0001
    unlearn_epochs: int = 1
    adapter_placement: str = "filterbank_core"
    delete_protocol: str = "single"
    unlearn_alpha: float = 0.05
    eta: float = 0.99
    rea_epochs: int = 20
    eval_mia: bool = True
    dataset: str = "cifar10"
    split: str = "iid"
    extra_args: Dict[str, Any] = field(default_factory=dict)

    def wandb_group(self) -> str:
        return f"{self.split}_{self.dataset}_{self.sweep}"

    def wandb_run_name(self) -> str:
        parts = [
            self.job_id,
            self.dataset,
            self.sweep,
            f"fc{self.forget_classes.replace(',', '-')}",
            self.delete_protocol,
            self.adapter_placement,
        ]
        if self.sweep == "alpha":
            parts.append(f"ua{self.unlearn_alpha}")
        elif self.sweep == "eta":
            parts.append(f"eta{self.eta}")
        return "_".join(parts)

    def log_stem(self) -> str:
        forget = self.forget_classes.replace(",", "")
        return (
            f"{self.dataset}_{self.delete_protocol}_{self.adapter_placement}_"
            f"{forget}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _base(**kwargs) -> AblationJob:
    defaults = dict(
        forget_classes="6",
        unlearn_rounds=10,
        unlearn_lr=0.0001,
        unlearn_epochs=1,
        adapter_placement="filterbank_core",
        delete_protocol="single",
        unlearn_alpha=0.05,
        eta=0.99,
        rea_epochs=20,
    )
    defaults.update(kwargs)
    return AblationJob(**defaults)


def cifar10_iid_jobs() -> List[AblationJob]:
    jobs: List[AblationJob] = []

    for idx, alpha in enumerate([0.01, 0.05, 0.1, 0.5], start=1):
        jobs.append(
            _base(
                job_id=f"A{idx}",
                sweep="alpha",
                unlearn_alpha=alpha,
            )
        )

    for idx, eta in enumerate([0.90, 0.95, 0.99, 0.995], start=1):
        jobs.append(
            _base(
                job_id=f"E{idx}",
                sweep="eta",
                eta=eta,
            )
        )

    for idx, placement in enumerate(
        ["filterbank_core", "shallow_fb", "deep_fb"], start=1
    ):
        jobs.append(
            _base(
                job_id=f"P{idx}",
                sweep="placement",
                adapter_placement=placement,
            )
        )

    protocol_cases = [
        ("R1", "6,8", "multi_union"),
        ("R2", "6,8,9", "multi_union"),
        ("R3", "6,8", "patch_composition"),
        ("R4", "6,8,9", "patch_composition"),
        ("R5", "6,8", "sequential_training"),
        ("R6", "6,8,9", "sequential_training"),
    ]
    for job_id, forget, protocol in protocol_cases:
        jobs.append(
            _base(
                job_id=job_id,
                sweep="protocols",
                forget_classes=forget,
                delete_protocol=protocol,
                eval_mia=False,
            )
        )

    return jobs


def jobs_for_queues(queues: Optional[List[str]] = None) -> List[AblationJob]:
    all_jobs = cifar10_iid_jobs()
    if not queues:
        return all_jobs
    allowed = {q.strip().lower() for q in queues}
    return [job for job in all_jobs if job.sweep in allowed]


GPU_QUEUE_PRESETS = {
    "gpu0": ["alpha", "placement"],
    "gpu1": ["eta", "protocols"],
    "all": ["alpha", "eta", "placement", "protocols"],
}
