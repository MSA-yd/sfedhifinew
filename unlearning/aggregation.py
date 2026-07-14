"""Federated adapter aggregation helpers."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, Mapping, Optional

import torch

from .basis_saliency import expand_basis_mask, top_cumulative_mask


TensorDict = Mapping[str, torch.Tensor]


def _normalize_weights(client_ids: Iterable[int], weights: Optional[Mapping[int, float]]) -> dict[int, float]:
    ids = list(client_ids)
    if not ids:
        return {}
    if weights is None:
        return {cid: 1.0 / len(ids) for cid in ids}
    total = sum(float(weights.get(cid, 0.0)) for cid in ids)
    if total <= 0:
        return {cid: 1.0 / len(ids) for cid in ids}
    return {cid: float(weights.get(cid, 0.0)) / total for cid in ids}


def fedavg_tensors(
    tensors: Iterable[torch.Tensor],
    weights: Optional[Iterable[float]] = None,
) -> torch.Tensor:
    """Average tensors with optional normalized weights."""
    tensor_list = [t.detach() for t in tensors]
    if not tensor_list:
        raise ValueError("fedavg_tensors requires at least one tensor.")
    if weights is None:
        return torch.stack(tensor_list, dim=0).mean(dim=0)
    weight_list = [float(w) for w in weights]
    total = sum(weight_list)
    if total <= 0:
        raise ValueError("FedAvg weights must sum to a positive value.")
    result = torch.zeros_like(tensor_list[0])
    for tensor, weight in zip(tensor_list, weight_list):
        result = result + tensor.to(result.device) * (weight / total)
    return result


def vanilla_fedavg(
    client_adapters: Mapping[int, TensorDict],
    client_ids: Optional[Iterable[int]] = None,
    weights: Optional[Mapping[int, float]] = None,
) -> Dict[str, torch.Tensor]:
    """FedAvg over adapter tensors."""
    ids = list(client_ids if client_ids is not None else client_adapters.keys())
    norm_weights = _normalize_weights(ids, weights)
    fb_names = sorted({name for cid in ids for name in client_adapters.get(cid, {})})
    aggregated: Dict[str, torch.Tensor] = {}
    for fb_name in fb_names:
        tensors = []
        tensor_weights = []
        for cid in ids:
            if fb_name in client_adapters.get(cid, {}):
                tensors.append(client_adapters[cid][fb_name])
                tensor_weights.append(norm_weights[cid])
        if tensors:
            aggregated[fb_name] = fedavg_tensors(tensors, tensor_weights)
    return aggregated


def mask_normalized_fedavg(
    client_adapters: Mapping[int, TensorDict],
    client_masks: Mapping[int, TensorDict],
    client_ids: Optional[Iterable[int]] = None,
    weights: Optional[Mapping[int, float]] = None,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Mask-normalized FedAvg that prevents inactive coordinates from diluting updates."""
    ids = list(client_ids if client_ids is not None else client_adapters.keys())
    norm_weights = _normalize_weights(ids, weights)
    fb_names = sorted({name for cid in ids for name in client_adapters.get(cid, {})})
    aggregated: Dict[str, torch.Tensor] = {}

    for fb_name in fb_names:
        reference = None
        for cid in ids:
            if fb_name in client_adapters.get(cid, {}):
                reference = client_adapters[cid][fb_name]
                break
        if reference is None:
            continue
        numerator = torch.zeros_like(reference)
        denominator = torch.zeros_like(reference)
        for cid in ids:
            adapter = client_adapters.get(cid, {}).get(fb_name)
            if adapter is None:
                continue
            raw_mask = client_masks.get(cid, {}).get(fb_name)
            if raw_mask is None:
                mask = torch.ones_like(adapter)
            else:
                mask = expand_basis_mask(raw_mask, adapter)
            weight = norm_weights[cid]
            numerator = numerator + adapter.to(numerator.device) * mask * weight
            denominator = denominator + mask * weight
        active = denominator > eps
        avg = torch.zeros_like(reference)
        avg[active] = numerator[active] / denominator[active]
        aggregated[fb_name] = avg
    return aggregated


def consensus_basis_scores(
    client_basis_scores: Mapping[int, TensorDict],
    forget_counts: Mapping[int, int],
    client_ids: Optional[Iterable[int]] = None,
) -> Dict[str, torch.Tensor]:
    """Weighted mean of basis-level saliency scores for clients with forget data."""
    ids = list(client_ids if client_ids is not None else client_basis_scores.keys())
    fb_names = sorted({name for cid in ids for name in client_basis_scores.get(cid, {})})
    consensus: Dict[str, torch.Tensor] = {}
    for fb_name in fb_names:
        total_weight = 0.0
        accum = None
        for cid in ids:
            score = client_basis_scores.get(cid, {}).get(fb_name)
            count = int(forget_counts.get(cid, 0))
            if score is None or count <= 0:
                continue
            if accum is None:
                accum = torch.zeros_like(score)
            accum = accum + score * float(count)
            total_weight += float(count)
        if accum is not None and total_weight > 0:
            consensus[fb_name] = accum / total_weight
    return consensus


def consensus_masks_by_layer(
    client_basis_scores: Mapping[int, TensorDict],
    forget_counts: Mapping[int, int],
    eta: float = 0.99,
    client_ids: Optional[Iterable[int]] = None,
) -> Dict[str, torch.Tensor]:
    """Build eta masks from weighted consensus basis scores."""
    scores = consensus_basis_scores(client_basis_scores, forget_counts, client_ids)
    return {layer: top_cumulative_mask(score, eta=eta) for layer, score in scores.items()}


def group_clients_by_scale(client_to_scale: Mapping[int, float]) -> dict[float, list[int]]:
    grouped: dict[float, list[int]] = defaultdict(list)
    for cid, scale in client_to_scale.items():
        grouped[float(scale)].append(int(cid))
    return dict(grouped)
