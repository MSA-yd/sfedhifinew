"""Relearning Attack (ReA) curve utilities."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn.functional as F


REA_EPOCHS = [0, 1, 2, 5, 10, 20]
REA_LR_GRID = [0.001, 0.005, 0.01, 0.05, 0.1]


@dataclass
class ReARecord:
    epoch: int
    forget_acc: float
    retain_acc: float
    global_acc: float
    loss: float
    lr: float
    n_forget_train: int


def _reset(model) -> None:
    try:
        from spikingjelly.activation_based import functional

        functional.reset_net(model)
    except Exception:
        pass


def _eval(model, loader, device) -> tuple[float, float]:
    if loader is None:
        return 0.0, 0.0
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            if out.dim() == 3:
                out = out.mean(dim=0)
            loss_sum += F.cross_entropy(out, y, reduction="sum").item()
            correct += (out.argmax(dim=1) == y).sum().item()
            total += y.numel()
            _reset(model)
    if total == 0:
        return 0.0, 0.0
    return 100.0 * correct / total, loss_sum / total


def run_relearning_curve(
    model,
    forget_train_loader,
    forget_eval_loader,
    *,
    retain_eval_loader=None,
    global_eval_loader=None,
    device=None,
    lr: float = 0.01,
    epochs: Iterable[int] = REA_EPOCHS,
    weight_decay: float = 5e-4,
) -> list[ReARecord]:
    """Fine-tune a full model on forget-class samples and record ReA epochs."""
    device = device or next(model.parameters()).device
    attack_model = copy.deepcopy(model).to(device)
    for param in attack_model.parameters():
        param.requires_grad = True
    opt = torch.optim.SGD(attack_model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    checkpoints = sorted(set(int(e) for e in epochs))
    max_epoch = max(checkpoints)
    n_forget = len(getattr(forget_train_loader, "dataset", []))
    records: list[ReARecord] = []

    def record(epoch: int) -> None:
        f_acc, f_loss = _eval(attack_model, forget_eval_loader, device)
        r_acc, _ = _eval(attack_model, retain_eval_loader, device)
        g_acc, _ = _eval(attack_model, global_eval_loader, device)
        records.append(ReARecord(epoch, f_acc, r_acc, g_acc, f_loss, lr, n_forget))

    if 0 in checkpoints:
        record(0)
    for epoch in range(1, max_epoch + 1):
        attack_model.train()
        for x, y in forget_train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = attack_model(x)
            if out.dim() == 3:
                out = out.mean(dim=0)
            loss = F.cross_entropy(out, y)
            loss.backward()
            opt.step()
            _reset(attack_model)
        if epoch in checkpoints:
            record(epoch)
    return records


def select_strongest_rea_lr(
    model,
    forget_train_loader,
    forget_eval_loader,
    *,
    device=None,
    lr_grid: Iterable[float] = REA_LR_GRID,
) -> float:
    """Pick the LR with highest final forget accuracy under a fixed budget."""
    best_lr = None
    best_acc = -1.0
    for lr in lr_grid:
        records = run_relearning_curve(
            model,
            forget_train_loader,
            forget_eval_loader,
            device=device,
            lr=float(lr),
            epochs=[1],
        )
        acc = records[-1].forget_acc
        if acc > best_acc:
            best_acc = acc
            best_lr = float(lr)
    return float(best_lr)
