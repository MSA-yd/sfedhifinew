"""
Stage 2: Mask-Driven Spiking Sparse Adapter Injection
SFedHIFI-SNN Federated Unlearning Framework

Implements the lightweight learnable patch overlaid on the frozen backbone.
The adapter A^f is forced sparse via Hadamard product with the saliency mask S:
    effective_weight = A^f ⊙ S

Key design:
- Backbone weights are frozen (requires_grad=False)
- Only A^f has trainable parameters
- Gradients are zeroed wherever S=0 (physics-level isolation)
- SpikingJelly neurons use v_reset=None to enable soft reset dynamics
  (critical for temporal residual propagation)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import types
from spikingjelly.activation_based import layer, neuron, functional, surrogate
import copy

from .basis_saliency import expand_basis_mask


# =============================================================================
# Runtime Method Override: Optimized conv_basis forward
# Replaces SpikingJelly's internal Conv2d wrapper with direct F.conv2d,
# which correctly handles multi-dim inputs and preserves autograd graph.
# =============================================================================
def _optimized_conv_basis_forward(self, x):
    """
    Runtime override of conv_basis.forward.
    Uses direct F.conv2d to avoid SpikingJelly's Conv2d layer wrapper
    which raises TypeError on multi-dim inputs (T,B,C,H,W).
    Preserves autograd graph: weight is still a Parameter, not a plain tensor.
    """
    T_dim, B_dim, C_dim, H_dim, W_dim = x.shape
    x_flat = x.view(T_dim * B_dim, C_dim, H_dim, W_dim)
    pad = self.kernel_size // 2

    if self.group == 1:
        out_flat = F.conv2d(x_flat, self.weight, self.bias,
                             stride=self.stride, padding=pad)
    else:
        x_list = []
        for xi in torch.split(x_flat, self.basis_size, dim=1):
            xi_out = F.conv2d(xi, self.weight, self.bias,
                              stride=self.stride, padding=pad)
            x_list.append(xi_out)
        out_flat = torch.cat(x_list, dim=1)

    _, C_out, H_out, W_out = out_flat.shape
    return out_flat.view(T_dim, B_dim, C_out, H_out, W_out)


class SparseSpikingAdapter(nn.Module):
    """Sparse adapter that adds a learnable compensatory patch to backbone output."""
    def __init__(self, backbone_module, adapter_shape, saliency_mask,
                 init_zero=True, scale=1.0):
        super().__init__()
        self.backbone = backbone_module
        self.saliency_mask = saliency_mask  # Binary mask {0, 1}
        self.scale = scale
        
        # Initialize adapter to zero (no perturbation at start)
        if init_zero:
            self.adapter = nn.Parameter(torch.zeros(adapter_shape))
        else:
            self.adapter = nn.Parameter(
                torch.randn(adapter_shape) * 0.01
            )
        
        # Mark saliency mask as non-trainable buffer
        self.register_buffer('_saliency_mask', saliency_mask.float())
    
    def forward(self, x):
        backbone_out = self.backbone(x)
        effective_patch = self.adapter * self._saliency_mask * self.scale
        return backbone_out + effective_patch
    
    def extra_repr(self):
        n_total = self.adapter.numel()
        n_active = self._saliency_mask.sum().item()
        sparsity = 1.0 - (n_active / n_total) if n_total > 0 else 0.0
        return (
            f'shape={tuple(self.adapter.shape)}, '
            f'active_params={int(n_active)}/{n_total}, '
            f'sparsity={sparsity:.2%}'
        )


class SpikingResidualAdapter(nn.Module):
    """Adapter that directly modifies membrane potential dynamics."""
    def __init__(self, backbone_neuron, saliency_mask,
                 v_threshold=None, tau=2.0, init_zero=True):
        super().__init__()
        self.backbone_neuron = backbone_neuron
        self.saliency_mask = saliency_mask
        
        v_th = v_threshold or getattr(backbone_neuron, 'v_threshold', 1.0)
        self.v_threshold = v_th
        
        adapter_shape = saliency_mask.shape
        if init_zero:
            self.adapter_current = nn.Parameter(torch.zeros(adapter_shape))
        else:
            self.adapter_current = nn.Parameter(
                torch.randn(adapter_shape) * 0.01
            )
        
        self.register_buffer('_saliency_binary', saliency_mask.float())
    
    def forward(self, x):
        effective_patch = self.adapter_current * self._saliency_binary
        x_patched = x + effective_patch
        return self.backbone_neuron(x_patched)
    
    def extra_repr(self):
        return (
            f'v_threshold={self.v_threshold}, '
            f'adapter_shape={tuple(self.adapter_current.shape)}'
        )


def freeze_model_backbone(model):
    """Freeze all parameters of the backbone model."""
    for param in model.parameters():
        param.requires_grad = False
    return model


def unfreeze_model_backbone(model):
    """Restore gradient capability to all backbone parameters."""
    for param in model.parameters():
        param.requires_grad = True
    return model


def assert_backbone_frozen(model):
    """Assert that all parameters registered on the backbone are frozen."""
    trainable = [
        name for name, param in model.named_parameters()
        if param.requires_grad
    ]
    if trainable:
        raise AssertionError(
            "Backbone parameters must be frozen during adapter unlearning; "
            f"trainable parameters found: {trainable[:10]}"
        )


def assert_batchnorm_eval(model):
    """Assert BatchNorm modules are in eval mode."""
    bad = [
        name for name, module in model.named_modules()
        if 'BatchNorm' in module.__class__.__name__ and module.training
    ]
    if bad:
        raise AssertionError(f"BatchNorm modules must stay eval(): {bad[:10]}")


def assert_inactive_gradient_zero(adapters, atol=0.0):
    """Assert inactive adapter coordinates have exactly zero gradients."""
    for name, adapter in adapters.items():
        if not hasattr(adapter, 'Af') or adapter.Af.grad is None:
            continue
        mask = expand_basis_mask(adapter._S, adapter.Af).bool()
        inactive = adapter.Af.grad.detach()[~mask]
        if inactive.numel() and not torch.allclose(
            inactive,
            torch.zeros_like(inactive),
            atol=atol,
            rtol=0.0,
        ):
            raise AssertionError(f"Inactive adapter gradient is nonzero for {name}.")


def assert_inactive_adapter_zero(adapters, atol=0.0):
    """Assert inactive adapter coordinates remain zero after optimizer steps."""
    for name, adapter in adapters.items():
        if not hasattr(adapter, 'Af'):
            continue
        mask = expand_basis_mask(adapter._S, adapter.Af).bool()
        inactive = adapter.Af.detach()[~mask]
        if inactive.numel() and not torch.allclose(
            inactive,
            torch.zeros_like(inactive),
            atol=atol,
            rtol=0.0,
        ):
            raise AssertionError(f"Inactive adapter parameter is nonzero for {name}.")


class AdapterGradientMasker:
    """Manages gradient masking so only S=1 positions get gradients."""
    def __init__(self, model, param_masks):
        self.model = model
        self.param_masks = param_masks
        self._hooks = []
    
    def apply_gradient_masks(self):
        self.remove_gradient_masks()
        for name, param in self.model.named_parameters():
            if name in self.param_masks and param.requires_grad:
                mask = self.param_masks[name].to(param.device)
                def hook(grad, m=mask):
                    return grad * m
                handle = param.register_hook(hook)
                self._hooks.append(handle)
    
    def remove_gradient_masks(self):
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
    
    def __del__(self):
        self.remove_gradient_masks()


def inject_sparse_adapters_to_model(model, param_masks, adapter_type='output'):
    injected_adapters = {}
    device = next(model.parameters()).device
    
    for param_name, mask in param_masks.items():
        mask = mask.to(device)
        if adapter_type == 'output':
            adapter = _build_output_adapter(model, param_name, mask)
        elif adapter_type == 'membrane':
            adapter = _build_membrane_adapter(model, param_name, mask)
        else:
            raise ValueError(f"Unknown adapter type: {adapter_type}")
        
        if adapter is not None:
            injected_adapters[param_name] = adapter
    
    return injected_adapters


def _build_output_adapter(model, param_name, mask):
    parts = param_name.split('.')
    if len(parts) < 2:
        return None
    module_path = '.'.join(parts[:-1])
    param_leaf = parts[-1]
    parent_module = model.get_submodule(module_path) if module_path else model
    target_module = parent_module
    if not hasattr(target_module, param_leaf):
        return None
    adapter_shape = mask.shape
    adapter = SparseSpikingAdapter(
        backbone_module=target_module,
        adapter_shape=adapter_shape,
        saliency_mask=mask,
        init_zero=True,
        scale=1.0
    )
    setattr(parent_module, param_leaf + '_adapter', adapter)
    return adapter


def _build_membrane_adapter(model, param_name, mask):
    parts = param_name.split('.')
    if len(parts) < 2:
        return None
    module_path = '.'.join(parts[:-1])
    target_module = model.get_submodule(module_path) if module_path else model
    if not hasattr(target_module, '__class__'):
        return None
    sn_types = ['ifnode', 'lifnode']
    if target_module.__class__.__name__.lower() not in sn_types:
        return None
    adapter = SpikingResidualAdapter(
        backbone_neuron=target_module,
        saliency_mask=mask,
        v_threshold=getattr(target_module, 'v_threshold', 1.0),
        tau=getattr(target_module, 'tau', 2.0) if hasattr(target_module, 'tau') else 2.0,
        init_zero=True
    )
    parent_path = module_path
    parent_parts = parent_path.split('.')
    if parent_parts:
        parent_module = model.get_submodule('.'.join(parent_parts[:-1]))
    else:
        parent_module = model
    leaf_name = parent_parts[-1] if parent_parts else module_path
    setattr(parent_module, leaf_name + '_adapter', adapter)
    return adapter


def inject_legacy_filterbank_adapter(model, filter_bank_name, saliency_mask, surrogate_beta=2.0):
    if not hasattr(model, filter_bank_name):
        return None
    original_fb = getattr(model, filter_bank_name)
    adapter = nn.Parameter(torch.zeros_like(original_fb))
    setattr(model, filter_bank_name + '_adapter', adapter)
    mask_buffer = saliency_mask.float()
    if mask_buffer.shape != original_fb.shape:
        mask_buffer = _resize_mask(mask_buffer, original_fb.shape)
    model.register_buffer(filter_bank_name + '_saliency_mask', mask_buffer)
    return adapter


def _resize_mask(mask, target_shape):
    if mask.shape == target_shape:
        return mask
    mask_4d = mask.view(1, -1, 1, 1)
    resized = F.interpolate(
        mask_4d.float(),
        size=(target_shape[2], target_shape[3]),
        mode='nearest'
    )
    n_repeat = target_shape[0] // resized.shape[1] + 1
    resized = resized.repeat(1, n_repeat, 1, 1)[:target_shape[0]]
    return resized


# 🌟 修复后的核心类：继承 nn.Module，移除 resize，使用原生广播
# ==========================================
class FLANCFILTERBankAdapter(nn.Module):
    """Adapter specifically designed for FLANC filter_bank parameters."""
    
    def __init__(self, model, filter_bank_name, saliency_mask, scale=1.0):
        super().__init__()
        self.model = model
        self.scale = scale

        # 🌟 1. 解析嵌套路径
        parts = filter_bank_name.split('.')
        parent_module = model
        for part in parts[:-1]:
            parent_module = getattr(parent_module, part)
        target_attr_name = parts[-1]

        self._parent_module = parent_module
        self._target_attr_name = target_attr_name
        self.fb_name = filter_bank_name

        original_fb = getattr(parent_module, target_attr_name)
        self.original_shape = original_fb.shape

        print(f"[DEBUG] 正在為 {filter_bank_name} 創建 Adapter...")

        target_device = original_fb.device

        self.Af = nn.Parameter(torch.zeros_like(original_fb))
        self.Af.register_hook(self.masked_backward)

        mask = saliency_mask.float()
        if mask.dim() == 1:
            if len(self.original_shape) > 1 and mask.size(0) == self.original_shape[1]:
                mask = mask.view(1, -1, 1, 1)
            else:
                mask = mask.view(-1, 1, 1, 1)
        elif mask.dim() == 4 and mask.shape[1] == 1:
            pass

        mask = mask.to(target_device)
        self.register_buffer('_S', mask)
        self.register_buffer('_backup_fb', original_fb.data.clone())

        self.patch_active = True

        # ========================================================
        # 🌟 黑魔法 1：强制降级 Parameter 为 Tensor，避免 TypeError
        # ========================================================
        if hasattr(parent_module, target_attr_name):
            delattr(parent_module, target_attr_name)
            setattr(parent_module, target_attr_name, original_fb.data)

        # ========================================================
        # 🌟 黑魔法 2：根据架构精确定位，解决 target_modules 为空的问题！
        # ========================================================
        self.target_modules = []
        if target_attr_name == 'filter_bank_1':
            if hasattr(parent_module, 'conv1') and hasattr(parent_module.conv1, 'conv'):
                self.target_modules.append(parent_module.conv1.conv[0])
        elif target_attr_name == 'filter_bank_2':
            if hasattr(parent_module, 'conv2') and hasattr(parent_module.conv2, 'conv'):
                self.target_modules.append(parent_module.conv2.conv[0])

        # 作为备用保险：如果上面没抓到，再用 named_modules 扫底
        if not self.target_modules:
            for name, module in model.named_modules():
                if hasattr(module, 'weight') and module.weight is original_fb:
                    self.target_modules.append(module)

        # ========================================================
        # 🌟 黑魔法 3：替换子模块的权重属性与 forward 方法
        # ========================================================
        for m in self.target_modules:
            if hasattr(m, 'weight'):
                delattr(m, 'weight')
                setattr(m, 'weight', original_fb.data)
                
            if m.__class__.__name__ == 'conv_basis':
                m.forward = types.MethodType(_optimized_conv_basis_forward, m)

        self.hook_handle = model.register_forward_pre_hook(self._dynamic_patch_hook)
        self.to(target_device)

    def _dynamic_patch_hook(self, module, inputs):
        """在每次 forward 前触发，动态路由决定是否打补丁"""
        if self.patch_active:
            # patched 带有 Af 的梯度计算图！
            patched = self._backup_fb + (self.Af * self._S * self.scale)
        else:
            patched = self._backup_fb
            
        patched_norm = patched.norm().item()

        import os
        _counter = getattr(self, '_print_counter', 0) + 1
        self._print_counter = _counter
        if _counter % 20 == 1:
            print(f"  [DEBUG HOOK] patch_active={self.patch_active}, "
                  f"patched_norm={patched_norm:.6f}, "
                  f"Af norm={self.Af.norm().item():.6f}")
            
        # 🌟 直接赋 Tensor，梯度计算图完美联通！
        setattr(self._parent_module, self._target_attr_name, patched)
        for m in self.target_modules:
            m.weight = patched
            
    def apply_patch(self):
        self.patch_active = True
    
    def remove_patch(self):
        self.patch_active = False
    
    def train_adapter(self):
        self.Af.requires_grad = True
    
    def eval_adapter(self):
        self.Af.requires_grad = False
    
    def masked_backward(self, grad):
        return grad * self._S
    
    def get_adapter_state_dict(self):
        return {
            'Af': self.Af.data.clone(),
            'S': self._S.clone(),
            'scale': self.scale,
            'fb_name': self.fb_name,
            'original_shape': self.original_shape,
        }
    
    def load_adapter_state_dict(self, state_dict):
        self.Af.data = state_dict['Af'].to(self.Af.device)
        self._S = state_dict['S'].to(self._S.device)
        self.scale = state_dict.get('scale', 1.0)
    
    def __repr__(self):
        n_active = self._S.sum().item()
        n_total = self._S.numel()
        sparsity = 1.0 - (n_active / n_total) if n_total > 0 else 0.0
        return (
            f"FLANCFILTERBankAdapter(fb={self.fb_name}, "
            f"shape={tuple(self.Af.shape)}, "
            f"active={n_active}/{n_total}, "
            f"sparsity={sparsity:.2%})"
        )
