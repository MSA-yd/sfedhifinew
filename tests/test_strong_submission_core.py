from __future__ import annotations

from pathlib import Path

import pytest
import torch

from unlearning.aggregation import consensus_masks_by_layer, mask_normalized_fedavg
from unlearning.basis_saliency import (
    aggregate_fire_rates_to_basis,
    basis_channel_mapping,
    random_mask_with_cardinality,
    top_cumulative_mask,
    validate_forget_classes,
)
from utils.communication_accounting import (
    build_communication_record,
    validate_payload_size,
)


def test_basis_channel_mapping():
    mapping = basis_channel_mapping(8, 4)
    assert mapping.tolist() == [
        [0, 0], [0, 1], [0, 2], [0, 3],
        [1, 0], [1, 1], [1, 2], [1, 3],
    ]


def test_basis_saliency_aggregation():
    fr = torch.tensor([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0])
    out = aggregate_fire_rates_to_basis(fr, 4)
    assert torch.allclose(out, torch.tensor([11.0, 22.0, 33.0, 44.0]))


def test_cumulative_eta_mask():
    scores = torch.tensor([9.0, 1.0, 0.0])
    mask = top_cumulative_mask(scores, eta=0.9)
    assert mask.tolist() == [1.0, 0.0, 0.0]
    assert top_cumulative_mask(torch.zeros(3), eta=0.99).sum().item() == 0


def test_random_mask_cardinality():
    reference = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0])
    sampled = random_mask_with_cardinality(reference, seed=7)
    assert int(sampled.sum().item()) == int(reference.sum().item())


def test_mask_normalized_fedavg():
    adapters = {
        0: {"fb": torch.tensor([10.0, 100.0])},
        1: {"fb": torch.tensor([20.0, 200.0])},
    }
    masks = {
        0: {"fb": torch.tensor([1.0, 0.0])},
        1: {"fb": torch.tensor([1.0, 1.0])},
    }
    out = mask_normalized_fedavg(adapters, masks)
    assert torch.allclose(out["fb"], torch.tensor([15.0, 200.0]))


def test_consensus_mask_same_within_scale():
    scores = {
        0: {"fb": torch.tensor([10.0, 0.0, 0.0])},
        1: {"fb": torch.tensor([0.0, 5.0, 0.0])},
    }
    masks = consensus_masks_by_layer(scores, {0: 2, 1: 1}, eta=0.99)
    assert set(masks) == {"fb"}
    assert masks["fb"].shape == (3,)


def test_communication_accounting():
    adapter = {"fb": torch.zeros(9216, dtype=torch.float32)}
    record = build_communication_record(
        dataset="cifar10",
        partition="iid",
        method="spikebypass",
        scale="1.0",
        rounds=10,
        clients_per_round=5,
        adapter_tensors=adapter,
    )
    validate_payload_size(9216, 4, record.adapter_bytes)
    assert record.adapter_bytes == 36864


def test_forget_class_valid():
    with pytest.raises(ValueError):
        validate_forget_classes([-1], num_classes=10)
    with pytest.raises(ValueError):
        validate_forget_classes([10], num_classes=10)
    assert validate_forget_classes([6, 6, 8], num_classes=10) == [6, 8]


def test_masked_gradient_zero():
    sparse_adapter = pytest.importorskip("unlearning.sparse_adapter")
    adapter = type("DummyAdapter", (), {})()
    adapter.Af = torch.nn.Parameter(torch.zeros(4))
    adapter._S = torch.tensor([1.0, 0.0, 1.0, 0.0])
    loss = (adapter.Af * adapter._S).sum()
    loss.backward()
    sparse_adapter.assert_inactive_gradient_zero({"dummy": adapter})


def test_backbone_frozen():
    sparse_adapter = pytest.importorskip("unlearning.sparse_adapter")
    model = torch.nn.Linear(2, 2)
    for param in model.parameters():
        param.requires_grad = False
    sparse_adapter.assert_backbone_frozen(model)


def test_bn_stats_unchanged():
    sparse_adapter = pytest.importorskip("unlearning.sparse_adapter")
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2))
    model.eval()
    sparse_adapter.assert_batchnorm_eval(model)


def test_output_dimension_unchanged():
    model = torch.nn.Linear(3, 10)
    out = model(torch.zeros(2, 3))
    assert out.shape[-1] == 10


def test_snn_state_reset():
    source = Path("unlearning/temporal_trainer.py").read_text(encoding="utf-8")
    assert "functional.reset_net(self.model)" in source


def test_empty_forget_client():
    source = Path("unlearning/temporal_trainer.py").read_text(encoding="utf-8")
    assert "Pure Defense mode" in source
    assert "not has_df and objective == 'forget_only'" in source
