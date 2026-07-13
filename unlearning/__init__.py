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
]
