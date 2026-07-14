"""
Stage 1: Adaptive Spike Saliency Localization
SFedHIFI-SNN Federated Unlearning Framework

Uses SNN's natural fire rate as a feature energy indicator to precisely locate
neural pathways that carry the core knowledge of the forget data D_f.
The output is a per-layer binary saliency mask S, driven entirely by data.
"""
import torch
from spikingjelly.activation_based import functional

from .basis_saliency import (
    aggregate_fire_rates_to_basis,
    naive_channel_saliency_mask,
    random_mask_with_cardinality,
    top_cumulative_mask,
)


class NeuronFireRateHook:
    """Hook-based fire rate recorder for spiking neurons.
    
    Reuses the pattern from agent_federation.test_firerate() but
    records per-neuron (per-channel) fire rates rather than per-layer scalars.
    """

    def __init__(self, target_neuron_types=None, verbose=False):
        if target_neuron_types is None:
            target_neuron_types = ['ifnode', 'lifnode']
        self.target = target_neuron_types
        self.verbose = verbose
        self.hooks = []
        self.fire_rates = {}          # module_id -> [fr_1, fr_2, ...]
        self._id_to_name = {}         # module_id -> layer_name
        self.total_timesteps = 0

    def subscribe(self, model):
        """Register forward hooks on all matching spiking neuron modules."""
        for name, module in model.named_modules():
            if module.__class__.__name__.lower() in self.target:
                module_id = id(module)
                self.fire_rates[module_id] = []
                if self.verbose:
                    count = sum(1 for _, m in model.named_modules()
                            if m.__class__.__name__.lower() in self.target)
                    print(f"[DEBUG] Found {count} spiking neuron modules")
                self._id_to_name[module_id] = name
                hook = module.register_forward_hook(
                    lambda _m, _i, _o, _id=module_id: self._hook_fn(_m, _i, _o, _id)
                )
                self.hooks.append(hook)

    def _hook_fn(self, module, input, output, module_id):
        x = output  # 抓取真实脉冲
        layer_name = self._id_to_name.get(module_id, "Unknown")
        
        if self.verbose:
            total_spikes = x.sum().item()
            print(
                f"[FireRate] Layer: {layer_name:10} | "
                f"Shape: {list(x.shape)} | Total Spikes: {total_spikes}"
            )

        # 下面是严格正确的降维逻辑
        if x.dim() == 5:
            T = x.shape[0]
            fr_per_channel = x.sum(dim=0).mean(dim=(0, 2, 3)) / T  
        elif x.dim() == 4:
            fr_per_channel = x.mean(dim=(0, 2, 3))  
        elif x.dim() == 3:
            T = x.shape[0]
            fr_per_channel = x.sum(dim=0).mean(dim=0) / T  
        elif x.dim() == 2:
            fr_per_channel = x.mean(dim=0)  
        else:
            return

        self.fire_rates[module_id].append(fr_per_channel.detach().cpu())
        self.total_timesteps += x.shape[0] if (x.dim() == 5 or x.dim() == 3) else 1

    def unsubscribe(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def get_layer_fire_rates(self):
        """Aggregate fire rates per layer across all batches.
        
        Returns:
            dict: {layer_name: mean_fr_tensor [C]} per layer
        """
        result = {}
        for module_id, fr_list in self.fire_rates.items():
            if len(fr_list) == 0:
                continue
            stacked = torch.stack(fr_list, dim=0)  # [n_batches, C]
            layer_name = self._id_to_name[module_id]
            result[layer_name] = stacked.mean(dim=0)  # [C]
        return result


def compute_neuron_fire_rates(model, forget_loader, args, device=None):
    """Run forget data through the model and record per-neuron fire rates.
    
    Args:
        model: The SNN model (e.g., CNN_FLANC or spiking_ResNet18_FLANC)
        forget_loader: DataLoader containing the forget data D_f
        args: Experiment arguments (must have T = num timesteps)
        device: torch device (defaults to model's device)
    
    Returns:
        dict: {layer_name: fire_rate_tensor [C]} per spiking neuron layer
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    fr_recorder = NeuronFireRateHook(
        verbose=bool(getattr(args, 'verbose_saliency', False))
    )
    fr_recorder.subscribe(model)

    with torch.no_grad():
        for img, label in forget_loader:
            img = img.to(device)
            if hasattr(args, 'T'):
                functional.set_step_mode(model, 'm')
            _ = model(img)
            functional.reset_net(model)

    fr_recorder.unsubscribe()
    return fr_recorder.get_layer_fire_rates()


def adaptive_saliency_mask(fr_tensor, eta=0.99, eps=1e-2):
    """Generate a binary saliency mask from fire rate tensor.
    
    Implements the adaptive energy accumulation method from the paper:
    
    1. Noise floor filtering: if global mean FR < eps, the layer is immune
    2. Unconstrained energy accumulation: find smallest K s.t.
       sum(FR_1..FR_K) / sum(FR_all) >= eta
    3. Threshold: tau = FR_K, mask = (FR >= tau)
    
    Args:
        fr_tensor: torch.Tensor of shape [N_neurons] with fire rates
        eta: Target energy retention ratio in (0, 1), default 0.8 (80%)
        eps: Noise floor threshold, default 1e-2
    
    Returns:
        torch.Tensor: Binary mask [N_neurons] with values {0, 1}
            S_i = 1 means neuron i is significant for D_f
            S_i = 0 means neuron i is immune or insignificant
    """
    return top_cumulative_mask(fr_tensor, eta=eta, eps=eps)


def compute_layer_saliency(model, forget_loader, args, device=None, eta=0.99, eps=0.0):
    print("\n[Stage 1] Starting compute_layer_saliency...")
    layer_fr = compute_neuron_fire_rates(model, forget_loader, args, device)
    print(f"[Stage 1] Hook captured fire rates for: {list(layer_fr.keys())}")
    
    prefix_map = _build_default_prefix_map(model)
    
    saliency_masks = {}
    raw_fire_rates = {}
    
    # 强制穿透联邦学习或并行的外壳，拿到最底层的 model 实例
    base_model = model
    while hasattr(base_model, 'module') or hasattr(base_model, 'model'):
        base_model = getattr(base_model, 'module', getattr(base_model, 'model', base_model))
    
    for neuron_name, fr_tensor in layer_fr.items():
        if neuron_name not in prefix_map:
            print(f"[Stage 1] Dropping {neuron_name} (not mapped to an adapter target)")
            continue
            
        target_layer_name = prefix_map[neuron_name]
        channel_fr_tensor = fr_tensor
        
        target_param = getattr(base_model, target_layer_name, None)
        
        # 兼容嵌套属性的情况（比如 classifier.0.weight）
        if target_param is None and '.' in target_layer_name:
            parts = target_layer_name.split('.')
            curr = base_model
            try:
                for part in parts[:-1]:
                    curr = getattr(curr, part)
                target_param = getattr(curr, parts[-1])
            except AttributeError:
                pass
                
        if target_param is not None and hasattr(target_param, 'shape'):
            num_filters = target_param.shape[0]  # 物理滤波器数量 (比如 64)
            num_channels = fr_tensor.numel()     # 抓取到的脉冲通道数量 (比如 256)
            
            if num_channels > num_filters and num_channels % num_filters == 0:
                fr_tensor = aggregate_fire_rates_to_basis(fr_tensor, num_filters)
                print(
                    f"[Stage 1] Aggregated {num_channels} logical channels "
                    f"into {num_filters} physical bases."
                )
                
            elif num_channels != num_filters:
                raise ValueError(
                    f"Basis alignment failed: neuron hook {neuron_name} produced "
                    f"{num_channels} channels, but target {target_layer_name} has "
                    f"{num_filters} physical bases and the counts are not divisible."
                )
        
        mask = _build_mask_for_strategy(
            args=args,
            target_layer_name=target_layer_name,
            basis_fire_rates=fr_tensor,
            channel_fire_rates=channel_fr_tensor,
            eta=eta,
            eps=eps,
        )
        
        active_count = mask.sum().item()
        print(
            f"[Stage 1] {neuron_name} -> {target_layer_name}: "
            f"active bases {active_count:.0f}/{mask.numel()}"
        )
        
        if active_count > 0:
            saliency_masks[target_layer_name] = mask
            raw_fire_rates[target_layer_name] = fr_tensor
            
    print(f"[Stage 1] Final saliency_masks contains {len(saliency_masks)} target layers.\n")
    return saliency_masks, raw_fire_rates


def _build_mask_for_strategy(
    args,
    target_layer_name,
    basis_fire_rates,
    channel_fire_rates,
    eta,
    eps,
):
    method = getattr(args, 'method', 'spikebypass')
    mask_strategy = getattr(args, 'mask_strategy', 'local')
    if method == 'dense_fb_adapter' or mask_strategy == 'dense':
        return torch.ones_like(basis_fire_rates, dtype=torch.float32)

    spike_mask = adaptive_saliency_mask(basis_fire_rates, eta=eta, eps=eps)

    if method == 'random_mask_adapter' or mask_strategy == 'random':
        seed_value = getattr(args, 'unlearning_seed', None)
        if seed_value is None:
            seed_value = getattr(args, 'seed', 1)
        seed = int(seed_value)
        return random_mask_with_cardinality(
            spike_mask,
            seed=seed + _stable_layer_seed(target_layer_name),
        )

    if method == 'naive_channel_saliency' or mask_strategy == 'naive_channel':
        return naive_channel_saliency_mask(
            channel_fire_rates,
            num_basis=basis_fire_rates.numel(),
            eta=eta,
            eps=eps,
        )

    return spike_mask


def _stable_layer_seed(layer_name):
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(str(layer_name))) % 1000003

def get_neuron_saliency_stats(saliency_masks, raw_fire_rates):
    """Compute summary statistics of the saliency analysis.
    
    Args:
        saliency_masks: dict from build_layer_saliency_dict
        raw_fire_rates: dict from build_layer_saliency_dict
    
    Returns:
        dict: Statistics including total active neurons, sparsity, energy coverage
    """
    stats = {
        'total_active_neurons': 0,
        'total_neurons': 0,
        'layer_details': [],
    }
    
    for layer_name, mask in saliency_masks.items():
        fr = raw_fire_rates.get(layer_name, torch.tensor([]))
        n_active = mask.sum().item()
        n_total = mask.numel()
        sparsity = 1.0 - (n_active / n_total) if n_total > 0 else 0.0
        
        stats['total_active_neurons'] += n_active
        stats['total_neurons'] += n_total
        stats['layer_details'].append({
            'layer': layer_name,
            'active': int(n_active),
            'total': int(n_total),
            'sparsity': f"{sparsity:.2%}",
            'mean_fr': f"{fr.mean().item():.4f}" if fr.numel() > 0 else "N/A",
            'max_fr': f"{fr.max().item():.4f}" if fr.numel() > 0 else "N/A",
        })
    
    if stats['total_neurons'] > 0:
        stats['overall_sparsity'] = 1.0 - (stats['total_active_neurons'] / stats['total_neurons'])
    else:
        stats['overall_sparsity'] = 0.0
    
    return stats


def _build_default_prefix_map(model):
    prefix_map = {}

    base_model = model
    while hasattr(base_model, 'module') or hasattr(base_model, 'model'):
        base_model = getattr(base_model, 'module', getattr(base_model, 'model', base_model))

    model_name = base_model.__class__.__name__.lower()

    if 'resnet' in model_name:
        # CIFAR-10 / ResNet: auto-scan all BasicBlocks
        for name, module in base_model.named_modules():
            if module.__class__.__name__ == 'BasicBlock':
                prefix_map[f'{name}.sn1'] = f'{name}.filter_bank_1'
                prefix_map[f'{name}.sn2'] = f'{name}.filter_bank_2'
    else:
        # FashionMNIST / CNN: hard-coded paths
        if hasattr(base_model, 'head'):
            prefix_map['sn1'] = 'head.0'
        if hasattr(base_model, 'filter_bank_1'):
            prefix_map['conv1.conv.1'] = 'filter_bank_1'
        if hasattr(base_model, 'filter_bank_2'):
            prefix_map['conv2.conv.1'] = 'filter_bank_2'
        if hasattr(base_model, 'classifier'):
            prefix_map['sn4'] = 'classifier.0'

    print(f"[DEBUG-MAP] Model: {model_name} | Built prefix_map with {len(prefix_map)} mapping rules.")
    return prefix_map


def visualize_saliency_heatmap(saliency_masks, raw_fire_rates, save_path=None):
    """Visualize the saliency analysis results as heatmaps.
    
    Args:
        saliency_masks: dict from build_layer_saliency_dict
        raw_fire_rates: dict from build_layer_saliency_dict
        save_path: Optional path to save the figure
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        
        n_layers = len(saliency_masks)
        if n_layers == 0:
            return
        
        fig, axes = plt.subplots(n_layers, 2, figsize=(10, 3 * n_layers))
        if n_layers == 1:
            axes = axes.reshape(1, -1)
        
        for idx, (layer_name, mask) in enumerate(saliency_masks.items()):
            fr = raw_fire_rates.get(layer_name, torch.tensor([]))
            
            ax_fr = axes[idx, 0]
            ax_mask = axes[idx, 1]
            
            if fr.numel() > 0:
                fr_np = fr.cpu().numpy()
                ax_fr.bar(range(len(fr_np)), fr_np)
                ax_fr.set_title(f'{layer_name} Fire Rates')
                ax_fr.set_xlabel('Neuron Index')
                ax_fr.set_ylabel('Fire Rate')
            
            if mask.numel() > 0:
                mask_np = mask.cpu().numpy()
                ax_mask.bar(range(len(mask_np)), mask_np)
                ax_mask.set_title(f'{layer_name} Saliency Mask (S)')
                ax_mask.set_xlabel('Neuron Index')
                ax_mask.set_ylabel('Mask (0/1)')
                ax_mask.set_ylim(-0.1, 1.1)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    except ImportError:
        pass
