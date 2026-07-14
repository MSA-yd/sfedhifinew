"""Auditable communication accounting derived from tensor shapes and dtypes."""

from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Mapping, Optional

import torch


class CommunicationAccountingError(RuntimeError):
    """Raised when logged communication values fail audit checks."""


@dataclass
class CommunicationRecord:
    dataset: str
    partition: str
    method: str
    scale: str
    rounds: int
    clients_per_round: int
    adapter_params: int
    adapter_bytes: int
    mask_bytes: int
    upload_bytes: int
    download_bytes: int
    total_bytes: int
    total_mb: float
    total_mib: float


def dtype_nbytes(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def tensor_nbytes(tensor: torch.Tensor, dtype: Optional[torch.dtype] = None) -> int:
    item_size = dtype_nbytes(dtype) if dtype is not None else tensor.element_size()
    return int(tensor.numel() * item_size)


def tensors_nbytes(tensors: Mapping[str, torch.Tensor], dtype: Optional[torch.dtype] = None) -> int:
    return sum(tensor_nbytes(tensor, dtype=dtype) for tensor in tensors.values())


def mask_payload_bytes(mask: torch.Tensor, fmt: str = "dense_bool") -> int:
    """Bytes for one transmitted mask in the selected representation."""
    fmt = fmt.lower()
    if fmt == "dense_bool":
        return int(mask.numel())
    if fmt == "dense_float":
        return tensor_nbytes(mask.float())
    if fmt == "indices_int64":
        active = int((mask.detach() != 0).sum().item())
        return active * torch.empty((), dtype=torch.int64).element_size()
    if fmt == "indices_int32":
        active = int((mask.detach() != 0).sum().item())
        return active * torch.empty((), dtype=torch.int32).element_size()
    raise ValueError(f"Unknown mask payload format: {fmt}")


def masks_payload_bytes(masks: Mapping[str, torch.Tensor], fmt: str = "dense_bool") -> int:
    return sum(mask_payload_bytes(mask, fmt=fmt) for mask in masks.values())


def build_communication_record(
    *,
    dataset: str,
    partition: str,
    method: str,
    scale: str,
    rounds: int,
    clients_per_round: int,
    adapter_tensors: Mapping[str, torch.Tensor],
    masks: Optional[Mapping[str, torch.Tensor]] = None,
    mask_format: str = "dense_bool",
    include_mask_upload: bool = True,
    include_mask_download: bool = False,
    sparse_adapter_serialization: bool = False,
) -> CommunicationRecord:
    """Create one auditable communication row for a scale/method/protocol."""
    adapter_params = int(sum(t.numel() for t in adapter_tensors.values()))
    if sparse_adapter_serialization:
        if masks is None:
            raise ValueError("Sparse adapter serialization requires masks.")
        adapter_bytes = 0
        for name, tensor in adapter_tensors.items():
            mask = masks[name]
            active = int((mask.detach() != 0).sum().item())
            adapter_bytes += active * tensor.element_size()
    else:
        adapter_bytes = tensors_nbytes(adapter_tensors)

    mask_bytes = masks_payload_bytes(masks or {}, fmt=mask_format)
    single_upload = adapter_bytes + (mask_bytes if include_mask_upload else 0)
    single_download = adapter_bytes + (mask_bytes if include_mask_download else 0)
    upload_bytes = int(single_upload * clients_per_round * rounds)
    download_bytes = int(single_download * clients_per_round * rounds)
    total_bytes = upload_bytes + download_bytes
    return CommunicationRecord(
        dataset=dataset,
        partition=partition,
        method=method,
        scale=str(scale),
        rounds=int(rounds),
        clients_per_round=int(clients_per_round),
        adapter_params=adapter_params,
        adapter_bytes=int(adapter_bytes),
        mask_bytes=int(mask_bytes),
        upload_bytes=upload_bytes,
        download_bytes=download_bytes,
        total_bytes=total_bytes,
        total_mb=total_bytes / 1e6,
        total_mib=total_bytes / (2**20),
    )


def validate_payload_size(adapter_params: int, dtype_bytes: int, observed_bytes: int) -> None:
    expected = int(adapter_params) * int(dtype_bytes)
    if expected != int(observed_bytes):
        raise CommunicationAccountingError(
            f"Adapter payload mismatch: {adapter_params} params * {dtype_bytes} bytes "
            f"= {expected} bytes, observed {observed_bytes} bytes."
        )


def validate_logged_total(logged_mb: float, record: CommunicationRecord, tolerance_mb: float = 1e-3) -> None:
    if abs(float(logged_mb) - record.total_mb) > tolerance_mb:
        raise CommunicationAccountingError(
            f"Logged communication {logged_mb:.6f} MB does not match audited "
            f"{record.total_mb:.6f} MB for {record.method}/{record.scale}."
        )


def write_communication_audit_csv(records: Iterable[CommunicationRecord], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(record) for record in records]
    fieldnames = [
        "dataset", "partition", "method", "scale", "rounds",
        "clients_per_round", "adapter_params", "adapter_bytes",
        "mask_bytes", "upload_bytes", "download_bytes", "total_bytes",
        "total_mb", "total_mib",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
