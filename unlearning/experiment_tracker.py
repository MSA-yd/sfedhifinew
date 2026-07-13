"""Optional Weights & Biases logging for unlearning experiments."""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, Optional


class ExperimentTracker:
    """Thin wrapper around wandb with safe no-op when disabled."""

    def __init__(self, args, dataset: str = "cifar10"):
        self.enabled = bool(getattr(args, "use_wandb", False))
        self.run = None
        self.dataset = dataset

        if not self.enabled:
            return

        try:
            import wandb
        except ImportError as exc:
            raise ImportError(
                "wandb is not installed. Run: pip install wandb"
            ) from exc

        tags = _split_csv(getattr(args, "wandb_tags", ""))
        if dataset and dataset not in tags:
            tags.append(dataset)

        config = {
            k: getattr(args, k)
            for k in (
                "split",
                "alpha",
                "forget_classes",
                "delete_protocol",
                "adapter_placement",
                "unlearn_rounds",
                "unlearn_epochs",
                "unlearn_alpha",
                "unlearn_lr",
                "eta",
                "rea_epochs",
                "eval_mia",
                "ckpt_dir",
            )
            if hasattr(args, k)
        }
        config["dataset"] = dataset

        run_name = getattr(args, "wandb_run_name", "") or _default_run_name(args, dataset)
        init_kwargs = {
            "project": getattr(args, "wandb_project", "SFedHIFI-Ablation"),
            "name": run_name,
            "config": config,
            "tags": tags or None,
            "group": getattr(args, "wandb_group", "") or None,
            "mode": getattr(args, "wandb_mode", "online"),
            "reinit": True,
        }
        entity = getattr(args, "wandb_entity", "")
        if entity:
            init_kwargs["entity"] = entity

        self.run = wandb.init(**init_kwargs)

    @classmethod
    def from_args(cls, args, dataset: str = "cifar10") -> "ExperimentTracker":
        return cls(args, dataset=dataset)

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self.enabled or self.run is None:
            return
        import wandb

        wandb.log(metrics, step=step)

    def log_round(
        self,
        round_idx: int,
        *,
        comp_s: float,
        comm_mb: float,
        wall_clock_s: float,
        agg_s: float = 0.0,
    ) -> None:
        self.log(
            {
                "round/comp_s": comp_s,
                "round/comm_mb": comm_mb,
                "round/wall_clock_s": wall_clock_s,
                "round/agg_s": agg_s,
            },
            step=round_idx + 1,
        )

    def log_final(
        self,
        eval_results: Dict[str, Any],
        *,
        total_comp: float,
        comm_cumulative_mb: float,
        peak_gpu_mem_mb: float,
        resource_stats: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        metrics: Dict[str, Any] = {
            "final/FA": eval_results.get("FA"),
            "final/RA": eval_results.get("RA"),
            "final/Global_Test_Acc": eval_results.get("Global_Test_Acc"),
            "final/Total_Comp_s": total_comp,
            "final/Total_Comm_MB": comm_cumulative_mb,
            "final/GPU_memory_peak_MB": peak_gpu_mem_mb,
        }
        if eval_results.get("MIA_Accuracy") is not None:
            metrics["final/MIA_Accuracy"] = eval_results["MIA_Accuracy"]
        rea_scores = eval_results.get("ReA_Scores") or []
        if rea_scores:
            metrics["final/ReA_Last"] = rea_scores[-1]

        if resource_stats:
            for key in (
                "adapter_params_dense",
                "adapter_params_active",
                "trainable_param_ratio",
                "active_param_ratio",
                "adapter_sparsity",
            ):
                if key in resource_stats:
                    metrics[f"resource/{key}"] = resource_stats[key]

        if extra:
            metrics.update(extra)

        self.log(metrics)

    def log_protocol_results(
        self,
        results: Dict[str, Any],
        *,
        protocol_time: float,
        comm_total_mb: float,
        peak_gpu_mem_mb: float,
        resource_stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        metrics: Dict[str, Any] = {
            "final/Protocol_wall_clock_s": protocol_time,
            "final/Total_Comm_MB": comm_total_mb,
            "final/GPU_memory_peak_MB": peak_gpu_mem_mb,
        }
        for key, value in results.items():
            if isinstance(value, (int, float)):
                metrics[f"protocol/{key}"] = value
        if resource_stats:
            metrics["resource/adapter_params_dense"] = resource_stats.get(
                "adapter_params_dense"
            )
        self.log(metrics)

    def finish(self, exit_code: int = 0) -> None:
        if not self.enabled or self.run is None:
            return
        import wandb

        wandb.finish(exit_code=exit_code)


def _split_csv(text: str) -> list[str]:
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def _default_run_name(args, dataset: str) -> str:
    forget = getattr(args, "forget_classes", "") or str(getattr(args, "forget_class", ""))
    protocol = getattr(args, "delete_protocol", "single")
    placement = getattr(args, "adapter_placement", "filterbank_core")
    ualpha = getattr(args, "unlearn_alpha", "")
    eta = getattr(args, "eta", "")
    split = getattr(args, "split", "iid")
    parts = [
        dataset,
        split,
        f"fc{forget}",
        protocol,
        placement,
        f"ua{ualpha}",
        f"eta{eta}",
    ]
    if split == "noiid":
        parts.insert(2, f"da{getattr(args, 'alpha', '')}")
    return "_".join(str(p) for p in parts if p not in ("", "None", "-1"))
