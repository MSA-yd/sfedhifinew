"""
unlearning/: SFedHIFI-SNN Federated Unlearning Framework Module
"""
from .saliency import (
    compute_layer_saliency,
    adaptive_saliency_mask,
    get_neuron_saliency_stats,
    visualize_saliency_heatmap,
    NeuronFireRateHook,
)

from .sparse_adapter import (
    SparseSpikingAdapter,
    SpikingResidualAdapter,
    FLANCFILTERBankAdapter,
    AdapterGradientMasker,
    freeze_model_backbone,
    unfreeze_model_backbone,
    inject_sparse_adapters_to_model,
    inject_legacy_filterbank_adapter,
    assert_backbone_frozen,
    assert_batchnorm_eval,
    assert_inactive_adapter_zero,
    assert_inactive_gradient_zero,
)

from .temporal_trainer import (
    TemporalUnlearningTrainer,
    TETLossUnlearning,
    UnlearningAccuracyTracker,
    ForgettingEffectEvaluator,
)

from .inference_engine import (
    UnlearningInferenceEngine,
    FLUnlearningCoordinator,
)

from .agent_unlearning import SFedHIFIUnlearningAgent
from .basis_saliency import (
    aggregate_fire_rates_to_basis,
    basis_channel_mapping,
    mask_jaccard,
    random_mask_with_cardinality,
    top_cumulative_mask,
)
from .aggregation import mask_normalized_fedavg, vanilla_fedavg

__all__ = [
    # Saliency (Stage 1)
    "compute_layer_saliency",
    "adaptive_saliency_mask",
    "get_neuron_saliency_stats",
    "visualize_saliency_heatmap",
    "NeuronFireRateHook",
    # Sparse Adapter (Stage 2)
    "SparseSpikingAdapter",
    "SpikingResidualAdapter",
    "FLANCFILTERBankAdapter",
    "AdapterGradientMasker",
    "freeze_model_backbone",
    "unfreeze_model_backbone",
    "inject_sparse_adapters_to_model",
    "inject_legacy_filterbank_adapter",
    "assert_backbone_frozen",
    "assert_batchnorm_eval",
    "assert_inactive_adapter_zero",
    "assert_inactive_gradient_zero",
    # Temporal Trainer (Stage 3)
    "TemporalUnlearningTrainer",
    "TETLossUnlearning",
    "UnlearningAccuracyTracker",
    "ForgettingEffectEvaluator",
    # Inference (Stage 4)
    "UnlearningInferenceEngine",
    "FLUnlearningCoordinator",
    # Orchestrator
    "SFedHIFIUnlearningAgent",
    # Strong-submission helpers
    "aggregate_fire_rates_to_basis",
    "basis_channel_mapping",
    "mask_jaccard",
    "random_mask_with_cardinality",
    "top_cumulative_mask",
    "mask_normalized_fedavg",
    "vanilla_fedavg",
]
