"""Deterministic seed helpers for unlearning experiments."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np


@dataclass
class SeedState:
    seed: int
    cudnn_deterministic: bool
    cudnn_benchmark: bool
    pythonhashseed: str


def set_deterministic_seed(
    seed: int,
    *,
    deterministic: bool = True,
    benchmark: bool = False,
) -> SeedState:
    """Seed Python, NumPy, PyTorch CPU/CUDA, and CuDNN flags."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = bool(deterministic)
        torch.backends.cudnn.benchmark = bool(benchmark)
    except ImportError:
        pass
    return SeedState(
        seed=seed,
        cudnn_deterministic=bool(deterministic),
        cudnn_benchmark=bool(benchmark),
        pythonhashseed=str(seed),
    )


def seed_worker(worker_id: int) -> None:
    worker_seed = (np.random.get_state()[1][0] + int(worker_id)) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
