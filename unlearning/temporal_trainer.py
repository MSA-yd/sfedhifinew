"""
Stage 3: Temporal Residual Correction & Spiking Knowledge Overwriting
SFedHIFI-SNN Federated Unlearning Framework

Implements BPTT-based training of the sparse adapter using retained data D_r.
Key techniques:
- TET (Temporal Efficient Training) loss: (1/T) * sum_t CE(output[t], y)
- ATan surrogate gradient for spiking neurons (softens the step function)
- Soft reset dynamics (v_reset=None) preserving temporal residual propagation
- Only trains A^f at S=1 positions via gradient masking

The trained adapter A^f ⊙ S generates compensatory currents that:
1. Neutralize D_f's high-frequency activation patterns
2. Preserve D_r's correct responses on the same pathways
3. Break temporal encoding alignment that D_f relies on
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import functional, surrogate
from tqdm import tqdm

from .sparse_adapter import (
    assert_backbone_frozen,
    assert_batchnorm_eval,
    assert_inactive_adapter_zero,
    assert_inactive_gradient_zero,
)


class TETLossUnlearning(nn.Module):
    """Temporal Efficient Training loss for the unlearning phase.
    
    L_TET = (1/T) * sum_t(CE(output[t], y)) + lamb * MSE(output, 0)
    
    Uses TET loss from the original SFedHIFI framework, adapted for
    the unlearning context where the goal is to redirect the model's
    response on D_r toward correct predictions while suppressing D_f.
    
    Args:
        criterion: Base loss function (default: CrossEntropyLoss)
        means: Regularization target for output values (default: 0.0)
        lamb: Regularization weight (default: 1e-3)
    """
    def __init__(self, criterion=None, means=0.0, lamb=1e-3):
        super().__init__()
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.means = means
        self.lamb = lamb

    def forward(self, outputs, labels):
        """Compute TET loss over T timesteps.
        
        Args:
            outputs: Tensor of shape [T, N, num_classes] (multi-step mode)
            labels: Tensor of shape [N]
        
        Returns:
            Scalar loss
        """
        if outputs.dim() == 3:
            T, N, C = outputs.shape
        elif outputs.dim() == 2:
            T = 1
            N, C = outputs.shape
            outputs = outputs.unsqueeze(0)
        else:
            return self.criterion(outputs, labels)
        
        loss_es = 0.0
        for t in range(T):
            loss_es += self.criterion(outputs[t, ...], labels)
        loss_es = loss_es / T
        
        if self.lamb != 0:
            y = torch.zeros_like(outputs).fill_(self.means)
            regularization_loss = F.mse_loss(outputs, y)
        else:
            regularization_loss = 0.0
        
        return (1 - self.lamb) * loss_es + self.lamb * regularization_loss


class UnlearningAccuracyTracker:
    """Tracks accuracy metrics during unlearning training."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.correct = 0
        self.total = 0
        self.loss_sum = 0.0
        self.n_batches = 0
    
    def update(self, outputs, labels, loss):
        """Update metrics with a batch result."""
        if outputs.dim() == 3:
            preds = outputs.mean(0)
        else:
            preds = outputs
        
        _, pred_cls = preds.topk(1, dim=1, largest=True, sorted=True)
        correct = pred_cls.squeeze(-1).eq(labels).sum().item()
        
        self.correct += correct
        self.total += labels.size(0)
        self.loss_sum += loss.item()
        self.n_batches += 1
    
    @property
    def accuracy(self):
        return 100.0 * self.correct / self.total if self.total > 0 else 0.0
    
    @property
    def avg_loss(self):
        return self.loss_sum / self.n_batches if self.n_batches > 0 else 0.0


class TemporalUnlearningTrainer:
    """BPTT trainer for the sparse adapter in the unlearning phase.
    
    Only trains the injected adapter parameters A^f on retained data D_r.
    Uses TET loss + surrogate gradient spiking neurons with soft reset.
    
    Key dynamics from the paper:
        H(t) = λU(t-1) + (M + A^f ⊙ S)X(t)     [Charge]
        Y(t) = Θ(H(t) - V_th)                  [Fire]
        U(t) = H(t) - V_th * Y(t)              [Soft Reset, v_reset=None]
    
    The ATan surrogate gradient:
        ∂Y/∂H ≈ α / (1 + (β(H - V_th))^2)
    
    Args:
        model: The SNN model with injected adapters
        args: Experiment arguments
        adapters: dict of injected adapter modules
        param_masks: dict {param_name: mask} for gradient masking
        device: torch device
        surrogate_beta: Beta parameter for ATan surrogate (default 2.0)
        lr: Learning rate for adapter (default 0.01)
        weight_decay: Weight decay (default 0)
    """
    
    def __init__(self, model, args, adapters=None, param_masks=None,
                 device=None, surrogate_beta=2.0, lr=0.01, unlearn_alpha=3.0,
                 weight_decay=0.0):
        self.model = model
        self.args = args
        self.device = device or next(model.parameters()).device
        self.surrogate_beta = surrogate_beta
        self.unlearn_alpha = unlearn_alpha
        self.method = getattr(args, 'method', 'spikebypass')
        self.objective = getattr(args, 'objective', 'combined')
        self.strict_asserts = not bool(
            getattr(args, 'skip_strict_unlearning_asserts', False)
        )
        
        self.adapters = adapters or {}
        self.param_masks = param_masks or {}
        
        trainable_params = []
        if self.method == 'full_model_ft':
            for _, param in model.named_parameters():
                param.requires_grad = True
                trainable_params.append(param)
        else:
            # FLANCFILTERBankAdapter is stored in self.adapters (Python dict),
            # NOT as a sub-module of the model, so model.named_parameters()
            # will never find the adapter's Af parameter.
            for fb_name, adapter in self.adapters.items():
                if hasattr(adapter, 'Af'):
                    adapter.Af.requires_grad = True
                    trainable_params.append(adapter.Af)
                if hasattr(adapter, 'adapter_current'):
                    adapter.adapter_current.requires_grad = True
                    trainable_params.append(adapter.adapter_current)
        
        if not trainable_params:
            raise ValueError(
                f"No trainable adapter parameters found. "
                f"Ensure FLANCFILTERBankAdapter was injected via run_stage2() "
                f"before calling run_stage3(). Adapters present: {list(self.adapters.keys())}"
            )
        
        print(f"[Stage 3] Collected {len(trainable_params)} trainable adapter params:")
        for i, p in enumerate(trainable_params):
            print(f"  [{i}] id={id(p)}, shape={tuple(p.shape)}, "
                  f"requires_grad={p.requires_grad}, grad={p.grad}")
        
        if self.method != 'full_model_ft':
            # Freeze all backbone parameters. Adapter parameters live outside model.
            for name, param in model.named_parameters():
                param.requires_grad = False
            if self.strict_asserts:
                assert_backbone_frozen(model)
        
        self.optimizer = torch.optim.Adam(
            trainable_params,
            lr=lr,
            weight_decay=weight_decay
        )
        self.lr = lr
        self.weight_decay = weight_decay
        
        self.loss_fn = TETLossUnlearning(
            criterion=nn.CrossEntropyLoss(),
            means=1.0,
            lamb=1e-3
        )
        
        self.gradient_masker = None
        if self.param_masks:
            from .sparse_adapter import AdapterGradientMasker
            self.gradient_masker = AdapterGradientMasker(model, self.param_masks)

    def rebuild_optimizer(self):
        """Rebuild optimizer over the current adapter Parameters."""
        trainable_params = []
        if self.method == 'full_model_ft':
            for _, param in self.model.named_parameters():
                param.requires_grad = True
                trainable_params.append(param)
        else:
            for _, adapter in self.adapters.items():
                if hasattr(adapter, 'Af'):
                    adapter.Af.requires_grad = True
                    trainable_params.append(adapter.Af)
                if hasattr(adapter, 'adapter_current'):
                    adapter.adapter_current.requires_grad = True
                    trainable_params.append(adapter.adapter_current)
        if not trainable_params:
            raise ValueError("No trainable adapter parameters found.")
        self.optimizer = torch.optim.Adam(
            trainable_params,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
    
    def _configure_soft_reset(self, model):
        """Ensure all spiking neurons use soft reset (v_reset=None).
        
        This is critical: without explicit v_reset=None, SpikingJelly's
        JIT compiler hard-resets the membrane to zero after each spike,
        destroying the temporal residual U(t) that carries across timesteps.
        
        Soft reset preserves residual potential: U(t) = H(t) - V_th * Y(t)
        """
        for module in model.modules():
            module_name = module.__class__.__name__.lower()
            if 'ifnode' in module_name or 'lifnode' in module_name:
                if not hasattr(module, 'v_reset') or module.v_reset is not None:
                    module.v_reset = None
    
    def _configure_surrogate_gradient(self, model, beta=None):
        """Configure surrogate gradient for spiking neurons using ATan.
        
        SpikingJelly's ATan signature: ATan(alpha=2.0, spiking=True)
        The alpha parameter maps directly from beta intent:
            beta=2.0 → alpha=2.0 (steeper gradient)
            beta=1.0 → alpha=1.0 (moderate)
            beta=0.5 → alpha=0.5 (flatter, easier for sparse params)
        
        A flatter gradient (lower alpha) helps sparse parameters receive
        usable gradients even when far from threshold, accelerating the
        "neutralization effect" formation.
        
        Args:
            beta: Beta parameter (default: self.surrogate_beta)
                Maps to ATan alpha; lower = flatter surrogate gradient.
        """
        alpha = beta if beta is not None else self.surrogate_beta
        sg = surrogate.ATan(alpha=alpha, spiking=True)
        
        for module in model.modules():
            module_name = module.__class__.__name__.lower()
            if 'ifnode' in module_name or 'lifnode' in module_name:
                if hasattr(module, 'surrogate_function'):
                    module.surrogate_function = sg
    def _set_train_but_lock_bn(self):
        """🌟 強制模型進入訓練模式計算梯度，但死死鎖住 BatchNorm 防止毒化！"""
        self.model.train()
        for module in self.model.modules():
            # 兼容 SpikingJelly 和原生 PyTorch 的各種 BatchNorm
            if 'BatchNorm' in module.__class__.__name__:
                module.eval()

    def _snapshot_bn_stats(self):
        stats = {}
        for name, module in self.model.named_modules():
            if 'BatchNorm' not in module.__class__.__name__:
                continue
            item = {}
            if hasattr(module, 'running_mean') and module.running_mean is not None:
                item['running_mean'] = module.running_mean.detach().clone()
            if hasattr(module, 'running_var') and module.running_var is not None:
                item['running_var'] = module.running_var.detach().clone()
            if hasattr(module, 'num_batches_tracked') and module.num_batches_tracked is not None:
                item['num_batches_tracked'] = module.num_batches_tracked.detach().clone()
            stats[name] = item
        return stats

    def _assert_bn_stats_unchanged(self, before):
        for name, item in before.items():
            module = dict(self.model.named_modules())[name]
            for key, old_value in item.items():
                new_value = getattr(module, key)
                if not torch.equal(old_value.to(new_value.device), new_value.detach()):
                    raise AssertionError(f"BatchNorm statistic changed during unlearning: {name}.{key}")

    def _combine_losses(self, loss_retain, loss_forget, has_df):
        objective = self.objective
        if not has_df and objective == 'forget_only':
            objective = 'retain_only'
        if objective == 'retain_only':
            return loss_retain
        if objective == 'forget_only':
            return self.unlearn_alpha * loss_forget
        if objective == 'combined':
            return loss_retain + self.unlearn_alpha * loss_forget
        raise ValueError(f"Unknown objective: {self.objective}")
    
    def prepare_model(self):
        """Configure model for unlearning training."""
        self._set_train_but_lock_bn() # 🌟 替換了原本的 self.model.train()
        self._configure_soft_reset(self.model)
        self._configure_surrogate_gradient(self.model)
        if self.strict_asserts:
            assert_batchnorm_eval(self.model)
            if self.method != 'full_model_ft':
                assert_backbone_frozen(self.model)
        
        if self.gradient_masker is not None:
            self.gradient_masker.apply_gradient_masks()
    
    def train_unlearning_epoch(self, retain_loader, forget_loader, epoch=0):
        """Run one epoch of unlearning training on D_r and D_f (Dual-Objective).

        Handles two cases:
          - forget_loader is not None and non-empty: Dual-objective (attack + defense)
          - forget_loader is None or empty:  Pure defense (loss_forget = 0.0)
        """
        self.prepare_model()
        for name, adapter in self.adapters.items():
            if hasattr(adapter, 'Af'):
                adapter.Af.requires_grad = True
            if hasattr(adapter, 'apply_patch'):
                adapter.apply_patch()

        tracker = UnlearningAccuracyTracker()
        T = getattr(self.args, 'T', 10)

        has_df = forget_loader is not None and len(forget_loader) > 0
        bn_snapshot = self._snapshot_bn_stats() if self.strict_asserts else None
        if has_df:
            forget_iter = iter(forget_loader)
        else:
            print(f"[Stage 3] Client has NO forget data -> Pure Defense mode")

        pbar = tqdm(retain_loader, ncols=80, desc=f'Unlearn Ep{epoch}')
        for batch_idx, (img_r, label_r) in enumerate(pbar):
            img_r = img_r.to(self.device)
            label_r = label_r.to(self.device)

            self.optimizer.zero_grad()

            functional.reset_net(self.model)
            functional.set_step_mode(self.model, 'm')
            outputs_r = self.model(img_r)
            if outputs_r.size(-1) <= int(label_r.max().item()):
                raise AssertionError("Model output dimension no longer covers retain labels.")
            loss_retain = self.loss_fn(outputs_r, label_r)

            if has_df:
                functional.reset_net(self.model)
                functional.set_step_mode(self.model, 'm')
                try:
                    img_f, label_f = next(forget_iter)
                except StopIteration:
                    forget_iter = iter(forget_loader)
                    img_f, label_f = next(forget_iter)
                img_f = img_f.to(self.device)
                label_f = label_f.to(self.device)

                outputs_f = self.model(img_f)
                if outputs_f.size(-1) <= int(label_f.max().item()):
                    raise AssertionError("Model output dimension no longer covers forget labels.")
                outputs_f_mean = outputs_f.mean(0) if outputs_f.dim() == 3 else outputs_f
                probs_f = F.softmax(outputs_f_mean, dim=1)
                target_probs = probs_f.gather(1, label_f.unsqueeze(1))
                loss_forget = torch.mean(target_probs)
                functional.reset_net(self.model)
            else:
                loss_forget = torch.zeros((), device=self.device, dtype=loss_retain.dtype)

            total_loss = self._combine_losses(loss_retain, loss_forget, has_df)

            if not total_loss.requires_grad:
                adapter_debug = []
                for name, adapter in self.adapters.items():
                    if hasattr(adapter, 'Af'):
                        adapter_debug.append(
                            f"{name}: Af.requires_grad={adapter.Af.requires_grad}, "
                            f"patch_active={getattr(adapter, 'patch_active', 'NA')}, "
                            f"targets={len(getattr(adapter, 'target_modules', []))}"
                        )
                raise RuntimeError(
                    "Unlearning loss is detached from adapter parameters; "
                    "the forward pass did not use any trainable adapter. "
                    + " | ".join(adapter_debug)
                )

            total_loss.backward()

            if self.strict_asserts and self.method != 'full_model_ft':
                assert_inactive_gradient_zero(self.adapters)

            if self.gradient_masker is not None:
                self.gradient_masker.apply_gradient_masks()

            self.optimizer.step()
            if self.strict_asserts and self.method != 'full_model_ft':
                assert_inactive_adapter_zero(self.adapters)
            functional.reset_net(self.model)

            tracker.update(outputs_r.detach(), label_r, total_loss)

            pbar.set_postfix({
                'loss': f'{tracker.avg_loss:.4f}',
                'acc': f'{tracker.accuracy:.1f}%'
            })

        if self.strict_asserts and bn_snapshot is not None:
            self._assert_bn_stats_unchanged(bn_snapshot)

        return {
            'loss': tracker.avg_loss,
            'accuracy': tracker.accuracy,
        }

    
    def _compute_accuracy_on_loader(self, loader, desc=''):
        """Evaluate model accuracy on any DataLoader."""
        self.model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for img, label in loader:
                img = img.to(self.device)
                label = label.to(self.device)
                functional.set_step_mode(self.model, 'm')
                outputs = self.model(img)
                outputs = outputs.mean(0)
                pred = outputs.argmax(dim=1)
                correct += (pred == label).sum().item()
                total += label.size(0)
                functional.reset_net(self.model)

        self._set_train_but_lock_bn() # 🌟 替換了原本的 self.model.train()
        return 100.0 * correct / total if total > 0 else 0.0

    def full_unlearning_training(self, retain_loader, n_epochs=10,
                                  forget_loader=None, eval_every=1,
                                  plot_dir=None):
        """Run full unlearning training for multiple epochs.

        Args:
            retain_loader: DataLoader with retained data D_r
            n_epochs: Number of unlearning training epochs
            forget_loader: DataLoader with forget data D_f (for per-epoch eval)
            eval_every: Evaluate D_f/D_r every N epochs (default 1 = every epoch)
            save_dir: Directory to save per-epoch accuracy curves.
                      If None, saves to the project root.

        Returns:
            dict: Training history with per-epoch forget_acc / retain_acc
        """
        self.prepare_model()

        print(f"[Stage 3] Starting unlearning training: {n_epochs} epochs")

        history = {
            'train_loss': [],
            'train_acc': [],
            'forget_acc': [],
            'retain_acc': [],
        }

        for epoch in range(n_epochs):
            # 🌟 传入 forget_loader 以便进行联合训练
            metrics = self.train_unlearning_epoch(retain_loader, forget_loader, epoch=epoch)
            history['train_loss'].append(metrics['loss'])
            history['train_acc'].append(metrics['accuracy'])

            # Per-epoch evaluation on D_f and D_r
            if forget_loader is not None and (epoch + 1) % eval_every == 0:
                forget_acc = self._compute_accuracy_on_loader(
                    forget_loader, desc=f'D_f @ Ep{epoch+1}'
                )
                retain_acc = self._compute_accuracy_on_loader(
                    retain_loader, desc=f'D_r @ Ep{epoch+1}'
                )
                history['forget_acc'].append(forget_acc)
                history['retain_acc'].append(retain_acc)
                print(f"[Stage 3] Ep {epoch+1}/{n_epochs} — "
                      f"D_f acc: {forget_acc:.2f}%  |  D_r acc: {retain_acc:.2f}%  |  "
                      f"train_loss: {metrics['loss']:.4f}  |  train_acc: {metrics['accuracy']:.1f}%")
            else:
                print(f"[Stage 3] Ep {epoch+1}/{n_epochs} — "
                      f"train_loss: {metrics['loss']:.4f}  |  train_acc: {metrics['accuracy']:.1f}%")

        plot_unlearning_curves(history, plot_dir=plot_dir)
        return history
    
    def init_training(self):
        """Run once before the first epoch of unlearning training.

        Configures soft reset, surrogate gradient, and registers gradient masks.
        Call this once after the adapter is injected, then call
        train_unlearning_epoch() repeatedly for each communication round.
        """
        self.prepare_model()

    def _evaluate(self, eval_loader):
        """Evaluate the model during unlearning training."""
        self.model.eval()
        tracker = UnlearningAccuracyTracker()
        
        with torch.no_grad():
            for img, label in eval_loader:
                img = img.to(self.device)
                label = label.to(self.device)
                
                functional.set_step_mode(self.model, 'm')
                outputs = self.model(img)
                
                loss = self.loss_fn(outputs, label)
                tracker.update(outputs, label, loss)
                functional.reset_net(self.model)
        
        self._set_train_but_lock_bn() # 🌟 替換了原本的 self.model.train()
        return {'loss': tracker.avg_loss, 'accuracy': tracker.accuracy}
    def get_adapter_weights(self):
        """Export adapter parameters for saving."""
        adapter_state = {}
        for fb_name, adapter in self.adapters.items():
            if hasattr(adapter, 'Af'):
                adapter_state[fb_name] = {'Af': adapter.Af.data.clone()}
            if hasattr(adapter, 'adapter_current'):
                adapter_state[fb_name] = {
                    'adapter_current': adapter.adapter_current.data.clone()
                }
        return adapter_state
    
    def set_adapter_weights(self, state_dict):
        """Import adapter parameters from saved state."""
        for fb_name, state in state_dict.items():
            if fb_name in self.adapters:
                adapter = self.adapters[fb_name]
                if 'Af' in state and hasattr(adapter, 'Af'):
                    adapter.Af.data = state['Af'].to(adapter.Af.device)
                if 'adapter_current' in state and hasattr(adapter, 'adapter_current'):
                    adapter.adapter_current.data = state['adapter_current'].to(
                        adapter.adapter_current.device
                    )


class ForgettingEffectEvaluator:
    """Evaluates the effectiveness of the unlearning process.
    
    Measures:
    - Forgetting rate on D_f: accuracy should drop to ~1/num_classes (random)
    - Retention rate on D_r: accuracy should stay close to original
    - Global test accuracy: should not degrade significantly
    """
    
    def __init__(self, model, device=None):
        self.model = model
        self.device = device or next(model.parameters()).device
    
    def evaluate(self, forget_loader, retain_loader, test_loader=None):
        """Evaluate all three metrics.
        
        Args:
            forget_loader: DataLoader with forget data D_f
            retain_loader: DataLoader with retain data D_r
            test_loader: Optional global test DataLoader
        
        Returns:
            dict: {metric_name: value}
        """
        results = {}
        
        results['forget_acc'] = self._compute_accuracy(forget_loader)
        results['retain_acc'] = self._compute_accuracy(retain_loader)
        
        if test_loader is not None:
            results['test_acc'] = self._compute_accuracy(test_loader)
        
        n_classes = self._detect_num_classes(forget_loader)
        random_baseline = 100.0 / n_classes
        results['forgetting_ratio'] = results['forget_acc'] / random_baseline
        
        return results
    
    def _compute_accuracy(self, loader):
        """Compute accuracy on a given loader."""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for img, label in loader:
                img = img.to(self.device)
                label = label.to(self.device)
                
                from spikingjelly.activation_based import functional
                functional.set_step_mode(self.model, 'm')
                outputs = self.model(img)
                
                if outputs.dim() == 3:
                    outputs = outputs.mean(0)
                elif outputs.dim() == 2 and outputs.size(0) > 1:
                    pass
                
                _, predicted = outputs.max(1)
                correct += predicted.eq(label).sum().item()
                total += label.size(0)
                functional.reset_net(self.model)
        return 100.0 * correct / total if total > 0 else 0.0
    
    def _detect_num_classes(self, loader):
        """Detect number of classes from a loader."""
        for _, labels in loader:
            n_classes = labels.max().item() + 1
            return n_classes
        return 10


# ─── Plotting utilities ───────────────────────────────────────────────────────

def plot_unlearning_curves(history, plot_dir=None):
    """Plot D_f / D_r accuracy curves from unlearning training history.

    Generates two side-by-side subplots:
      - Left : D_f (forget) accuracy over epochs  → should decrease
      - Right: D_r (retain) accuracy over epochs → should stay high

    Args:
        history: dict with optional keys 'forget_acc', 'retain_acc',
                 'train_loss', 'train_acc'. Values are lists indexed by epoch.
        plot_dir: directory to save figures. If None, displays interactively.
    """
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    forget_acc = history.get('forget_acc', [])
    retain_acc = history.get('retain_acc', [])
    train_loss  = history.get('train_loss', [])
    train_acc   = history.get('train_acc', [])

    n = len(forget_acc)
    if n == 0:
        print("[Plotting] No per-epoch D_f/D_r accuracy data found in history.")
        return

    epochs = list(range(1, n + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # ── Left: D_f accuracy (should fall toward ~random) ──
    ax = axes[0]
    ax.plot(epochs, forget_acc, marker='o', linewidth=2,
            color='#e63946', label='D_f (forget)')
    ax.axhline(y=100.0 / 10, color='gray', linestyle='--',
               linewidth=1, label='Random baseline (10%)')
    ax.set_xlabel('Unlearning Epoch', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('D_f (Forget) Accuracy', fontsize=13, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── Right: D_r accuracy (should stay high) ──
    ax = axes[1]
    ax.plot(epochs, retain_acc, marker='s', linewidth=2,
            color='#2a9d8f', label='D_r (retain)')
    ax.set_xlabel('Unlearning Epoch', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('D_r (Retain) Accuracy', fontsize=13, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.suptitle('SFedHIFI-SNN Unlearning: D_f vs D_r', fontsize=14,
                 fontweight='bold', y=1.02)
    fig.tight_layout()

    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
        fig.savefig(os.path.join(plot_dir, 'unlearning_df_acc.png'),
                    dpi=150, bbox_inches='tight')
        fig.savefig(os.path.join(plot_dir, 'unlearning_dr_acc.png'),
                    dpi=150, bbox_inches='tight')
        print(f"[Plotting] Figures saved to {plot_dir}/")
    else:
        fig.savefig('/home/member/ziru/SFedHIFIUL/unlearning_curves.png',
                    dpi=150, bbox_inches='tight')
        print("[Plotting] Figure saved to unlearning_curves.png")
    plt.close(fig)
