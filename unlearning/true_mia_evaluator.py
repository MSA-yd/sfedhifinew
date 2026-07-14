"""Sample-level membership inference attack for forget-class samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score


@dataclass
class MIAResult:
    accuracy: float
    roc_auc: float
    pr_auc: float
    ci95_low: float
    ci95_high: float


def logits_to_mia_features(logits: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    """Build true MIA features from temporally averaged logits."""
    if logits.dim() == 3:
        logits = logits.mean(dim=0)
    probs = torch.softmax(logits, dim=1)
    max_conf = probs.max(dim=1).values
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)
    true_conf = probs.gather(1, labels.view(-1, 1)).squeeze(1)
    return torch.cat(
        [logits.detach().cpu(), max_conf[:, None].cpu(), entropy[:, None].cpu(), true_conf[:, None].cpu()],
        dim=1,
    ).numpy()


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = 1000) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, values.size, values.size)
        samples.append(values[idx].mean())
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def run_true_mia_from_features(
    member_x: np.ndarray,
    nonmember_x: np.ndarray,
    *,
    seed: int = 1,
) -> MIAResult:
    """Train/evaluate a logistic-regression sample-level MIA."""
    rng = np.random.default_rng(int(seed))
    x = np.concatenate([member_x, nonmember_x], axis=0)
    y = np.concatenate([np.ones(len(member_x)), np.zeros(len(nonmember_x))]).astype(int)
    perm = rng.permutation(len(y))
    x, y = x[perm], y[perm]
    split = int(0.7 * len(y))
    clf = LogisticRegression(max_iter=1000, random_state=int(seed))
    clf.fit(x[:split], y[:split])
    probs = clf.predict_proba(x[split:])[:, 1]
    pred = (probs >= 0.5).astype(int)
    correct = (pred == y[split:]).astype(float)
    ci_low, ci_high = bootstrap_ci(correct, rng)
    return MIAResult(
        accuracy=float(accuracy_score(y[split:], pred)),
        roc_auc=float(roc_auc_score(y[split:], probs)),
        pr_auc=float(average_precision_score(y[split:], probs)),
        ci95_low=ci_low,
        ci95_high=ci_high,
    )
