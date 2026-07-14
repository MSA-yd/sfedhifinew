"""Class-Residual Inference Attack (CRIA).

CRIA is not sample-level membership inference. It classifies forget-class
outputs versus retain-class outputs using temporally averaged pre-softmax logits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


class CRIAFCNet(nn.Module):
    def __init__(self, num_classes: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_classes, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return self.net(x)


@dataclass
class CRIAResult:
    accuracy: float
    roc_auc: float
    pr_auc: float
    n_train: int
    n_test: int


def temporally_average_logits(outputs: torch.Tensor) -> torch.Tensor:
    return outputs.mean(dim=0) if outputs.dim() == 3 else outputs


def build_cria_features(model, loader, forget_classes: Iterable[int], device) -> tuple[np.ndarray, np.ndarray]:
    forget_set = {int(c) for c in forget_classes}
    xs, ys = [], []
    model.eval()
    try:
        from spikingjelly.activation_based import functional
    except Exception:
        functional = None
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = temporally_average_logits(model(images))
            xs.append(logits.detach().cpu())
            ys.extend([1 if int(label) in forget_set else 0 for label in labels])
            if functional is not None:
                functional.reset_net(model)
    return torch.cat(xs, dim=0).numpy(), np.asarray(ys, dtype=np.int64)


def run_cria_from_features(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    *,
    attack_seed: int = 1,
    epochs: int = 30,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> CRIAResult:
    torch.manual_seed(int(attack_seed))
    device = torch.device(device)
    model = CRIAFCNet(num_classes=train_x.shape[1]).to(device)
    loader = DataLoader(
        TensorDataset(torch.tensor(train_x).float(), torch.tensor(train_y).long()),
        batch_size=batch_size,
        shuffle=True,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(int(epochs)):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(test_x).float().to(device))
        probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
    pred = (probs >= 0.5).astype(np.int64)
    return CRIAResult(
        accuracy=float(accuracy_score(test_y, pred)),
        roc_auc=float(roc_auc_score(test_y, probs)) if len(set(test_y)) > 1 else float("nan"),
        pr_auc=float(average_precision_score(test_y, probs)) if len(set(test_y)) > 1 else float("nan"),
        n_train=int(len(train_y)),
        n_test=int(len(test_y)),
    )
