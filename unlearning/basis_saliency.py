"""Basis-aligned saliency helpers for SpikeBypass.

The filter-bank path emits logical spike channels that can be indexed as
``(group, basis)``. Adapter parameters live on the physical basis axis, so
saliency must be aggregated over groups before selecting a mask.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional

import torch
import torch.nn.functional as F


def validate_forget_classes(
    forget_classes: Iterable[int],
    num_classes: Optional[int] = None,
) -> list[int]:
    """Validate and deduplicate forget class labels."""
    deduped: list[int] = []
    seen = set()
    for cls in forget_classes:
        cls_int = int(cls)
        if cls_int < 0:
            raise ValueError(
                f"forget_class must be non-negative; got {cls_int}. "
                "Use --forget_classes with explicit valid class ids."
            )
        if num_classes is not None and cls_int >= int(num_classes):
            raise ValueError(
                f"forget_class={cls_int} is invalid for num_classes={num_classes}."
            )
        if cls_int not in seen:
            deduped.append(cls_int)
            seen.add(cls_int)
    return deduped


def basis_channel_mapping(num_channels: int, num_basis: int) -> torch.Tensor:
    """Return a ``[num_channels, 2]`` tensor of ``(group, basis)`` indices."""
    num_channels = int(num_channels)
    num_basis = int(num_basis)
    if num_channels <= 0 or num_basis <= 0:
        raise ValueError("num_channels and num_basis must be positive.")
    if num_channels % num_basis != 0:
        raise ValueError(
            f"Cannot map {num_channels} channels to {num_basis} shared bases; "
            "channel count must be an integer multiple of basis count."
        )
    channel_ids = torch.arange(num_channels, dtype=torch.long)
    groups = torch.div(channel_ids, num_basis, rounding_mode="floor")
    basis = channel_ids.remainder(num_basis)
    return torch.stack([groups, basis], dim=1)


def aggregate_fire_rates_to_basis(
    channel_fire_rates: torch.Tensor,
    num_basis: int,
    reduction: str = "sum",
) -> torch.Tensor:
    """Aggregate logical ``(group, basis)`` channel fire rates to basis scores."""
    if channel_fire_rates.dim() != 1:
        raise ValueError(
            f"channel_fire_rates must be 1D, got shape {tuple(channel_fire_rates.shape)}."
        )
    num_basis = int(num_basis)
    if channel_fire_rates.numel() == num_basis:
        return channel_fire_rates.clone()
    mapping = basis_channel_mapping(channel_fire_rates.numel(), num_basis)
    grouped = channel_fire_rates.view(mapping[:, 0].max().item() + 1, num_basis)
    if reduction == "sum":
        return grouped.sum(dim=0)
    if reduction == "mean":
        return grouped.mean(dim=0)
    raise ValueError(f"Unknown reduction: {reduction}")


def top_cumulative_mask(
    scores: torch.Tensor,
    eta: float = 0.99,
    eps: float = 0.0,
) -> torch.Tensor:
    """Select the smallest top-score set whose cumulative activity reaches eta."""
    if scores.dim() != 1:
        raise ValueError(f"scores must be 1D, got shape {tuple(scores.shape)}.")
    if not 0.0 < float(eta) <= 1.0:
        raise ValueError(f"eta must be in (0, 1], got {eta}.")
    if scores.numel() == 0:
        return torch.zeros_like(scores, dtype=torch.float32)

    finite_scores = torch.nan_to_num(scores.detach(), nan=0.0, posinf=0.0, neginf=0.0)
    finite_scores = torch.clamp(finite_scores, min=0.0)
    if finite_scores.mean().item() < eps:
        return torch.zeros_like(finite_scores, dtype=torch.float32)
    total = finite_scores.sum()
    if total.item() <= 0.0:
        return torch.zeros_like(finite_scores, dtype=torch.float32)

    order = torch.argsort(finite_scores, descending=True)
    sorted_scores = finite_scores[order]
    ratios = torch.cumsum(sorted_scores, dim=0) / total
    hit = torch.nonzero(ratios >= float(eta), as_tuple=False)
    k = int(hit[0].item() + 1) if hit.numel() else int(scores.numel())
    selected = order[:k]
    mask = torch.zeros_like(finite_scores, dtype=torch.float32)
    mask[selected] = 1.0
    return mask.to(device=scores.device)


def basis_aligned_mask_from_channels(
    channel_fire_rates: torch.Tensor,
    num_basis: int,
    eta: float = 0.99,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(basis_mask, basis_scores)`` from logical channel fire rates."""
    basis_scores = aggregate_fire_rates_to_basis(channel_fire_rates, num_basis)
    return top_cumulative_mask(basis_scores, eta=eta, eps=eps), basis_scores


def naive_channel_saliency_mask(
    channel_fire_rates: torch.Tensor,
    num_basis: int,
    eta: float = 0.99,
    eps: float = 0.0,
) -> torch.Tensor:
    """Select channels first, then map selected channels to physical bases."""
    channel_mask = top_cumulative_mask(channel_fire_rates, eta=eta, eps=eps)
    if channel_mask.numel() == num_basis:
        return channel_mask
    mapping = basis_channel_mapping(channel_mask.numel(), num_basis).to(channel_mask.device)
    basis_mask = torch.zeros(num_basis, dtype=torch.float32, device=channel_mask.device)
    selected = channel_mask > 0
    if selected.any():
        basis_mask[mapping[selected, 1]] = 1.0
    return basis_mask


def random_mask_with_cardinality(
    reference_mask: torch.Tensor,
    seed: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample a random binary mask with exactly the reference cardinality."""
    flat = reference_mask.reshape(-1)
    k = int((flat > 0).sum().item())
    out = torch.zeros_like(flat, dtype=torch.float32)
    if k <= 0:
        return out.reshape_as(reference_mask).to(reference_mask.device)
    if k >= flat.numel():
        return torch.ones_like(flat, dtype=torch.float32).reshape_as(reference_mask)
    if generator is None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
    perm = torch.randperm(flat.numel(), generator=generator, device="cpu")[:k]
    out_cpu = out.cpu()
    out_cpu[perm] = 1.0
    return out_cpu.to(reference_mask.device).reshape_as(reference_mask)


def expand_basis_mask(mask: torch.Tensor, target_tensor: torch.Tensor) -> torch.Tensor:
    """Broadcast a basis-level mask to a filter-bank/adaptor tensor shape."""
    if mask.shape == target_tensor.shape:
        return mask.to(device=target_tensor.device, dtype=target_tensor.dtype)
    mask = mask.to(device=target_tensor.device, dtype=target_tensor.dtype)
    if mask.dim() == 1:
        if mask.numel() == target_tensor.shape[0]:
            mask = mask.view(-1, *([1] * (target_tensor.dim() - 1)))
        elif target_tensor.dim() > 1 and mask.numel() == target_tensor.shape[1]:
            mask = mask.view(1, -1, *([1] * (target_tensor.dim() - 2)))
        else:
            raise ValueError(
                f"Cannot broadcast 1D mask of length {mask.numel()} to "
                f"target shape {tuple(target_tensor.shape)}."
            )
    try:
        return mask.expand_as(target_tensor)
    except RuntimeError as exc:
        raise ValueError(
            f"Cannot expand mask shape {tuple(mask.shape)} to "
            f"target shape {tuple(target_tensor.shape)}."
        ) from exc


def mask_jaccard(mask_a: torch.Tensor, mask_b: torch.Tensor) -> float:
    """Compute Jaccard overlap between two binary masks."""
    a = mask_a.detach().reshape(-1).bool()
    b = mask_b.detach().reshape(-1).bool()
    if a.numel() != b.numel():
        raise ValueError("Masks must have the same number of elements.")
    union = torch.logical_or(a, b).sum().item()
    if union == 0:
        return 1.0
    inter = torch.logical_and(a, b).sum().item()
    return float(inter / union)


def mask_overlap_matrix(masks: Mapping[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
    """Return a nested dict with pairwise Jaccard overlaps."""
    keys = list(masks.keys())
    return {
        ki: {kj: mask_jaccard(masks[ki], masks[kj]) for kj in keys}
        for ki in keys
    }


def adapter_cosine_similarity(adapter_a: torch.Tensor, adapter_b: torch.Tensor) -> float:
    """Cosine similarity for flattened adapter tensors."""
    a = adapter_a.detach().reshape(1, -1).float()
    b = adapter_b.detach().reshape(1, -1).float()
    if a.numel() != b.numel():
        raise ValueError("Adapters must have the same number of elements.")
    if a.norm().item() == 0.0 and b.norm().item() == 0.0:
        return 1.0
    if a.norm().item() == 0.0 or b.norm().item() == 0.0:
        return 0.0
    return float(F.cosine_similarity(a, b).item())


def summarize_layer_masks(masks: Mapping[str, torch.Tensor]) -> list[dict[str, float]]:
    """Create per-layer active-ratio records for metrics/CSV writers."""
    rows = []
    for layer, mask in masks.items():
        total = int(mask.numel())
        active = int((mask.detach() != 0).sum().item())
        rows.append(
            {
                "layer": layer,
                "active": active,
                "total": total,
                "active_ratio": float(active / total) if total else 0.0,
            }
        )
    return rows
