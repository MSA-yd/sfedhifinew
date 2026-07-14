"""
SFedHIFIUnlearningAgent: Orchestrator combining all 4 stages
SFedHIFI-SNN Federated Unlearning Framework

Main orchestrator class that sequences the 4 stages:
    Stage 1: Adaptive Spike Saliency Localization
    Stage 2: Mask-Driven Sparse Adapter Injection
    Stage 3: Temporal Residual Correction
    Stage 4: Plug-and-Play Inference

Usage:
    ul_agent = SFedHIFIUnlearningAgent(base_agent, args)
    ul_agent.full_unlearn(forget_client_id, forget_loader, retain_loader)
"""
import os
import torch
import torch.nn as nn
import copy
from tqdm import tqdm

from .saliency import (
    compute_layer_saliency,
    get_neuron_saliency_stats,
    NeuronFireRateHook,
)
from .sparse_adapter import (
    FLANCFILTERBankAdapter,
    AdapterGradientMasker,
    freeze_model_backbone,
    unfreeze_model_backbone,
    inject_legacy_filterbank_adapter,
)
from .temporal_trainer import (
    TemporalUnlearningTrainer,
    UnlearningAccuracyTracker,
    ForgettingEffectEvaluator,
)
from .inference_engine import UnlearningInferenceEngine


class SFedHIFIUnlearningAgent:
    """Main orchestrator for the 4-stage SFedHIFI-SNN unlearning pipeline.
    
    Wraps an existing Agent from agent_federation.py and adds unlearning
    capability. The unlearning is entirely client-local:
    - No global model broadcasting
    - No cross-client interference
    - Reversible: patch can be removed to restore original state
    
    Args:
        base_agent: Agent from model/agent_federation.py
        args: Experiment arguments
        device: Optional torch device override
    """
    
    def __init__(self, base_agent, args, device=None):
        self.base_agent = base_agent
        self.args = args
        self.device = device or torch.device(
            'cpu' if getattr(args, 'cpu', False) else 'cuda'
        )
        
        self.saliency_masks = {}   # Stage 1: {layer_name: mask}
        self.raw_fire_rates = {}   # Stage 1: {layer_name: fr_tensor}
        self.param_masks = {}      # Stage 1 mapped to params
        self.filterbank_adapters = {}  # Stage 2: {fb_name: FLANCFILTERBankAdapter}
        self.inference_engines = {}     # Stage 4: {model_id: engine}
        
        self.unlearning_history = {}
        self.is_unlearned = False

    def _method(self):
        return getattr(self.args, 'method', 'spikebypass')

    def _is_full_model_ft(self):
        return self._method() == 'full_model_ft'
    
    def _get_model_for_client(self, client_id, budget=None):
        """Get the appropriate model from the base agent.
        
        In the heterogeneous FL setting, clients may have models at
        different scales (0.25, 0.5, 0.75, 1.0 of full model).
        
        Args:
            client_id: Client identifier
            budget: Model fraction to use (e.g., 0.5). If None, uses
                the largest available model.
        
        Returns:
            model: The SNN model
            model_id: The index in agent.model_list
        """
        if budget is None:
            budget = max(self.base_agent.fractions)
        
        model_id = self.base_agent.budget_to_model(budget)
        model = self.base_agent.model_list[model_id].to(self.device)
        return model, model_id
    
    # ─── Stage 1 ────────────────────────────────────────────────────────────
    
    def _filter_param_masks_by_adapter_placement(self, param_masks):
        """Select filter-bank layers for adapter placement ablations."""
        placement = getattr(self.args, 'adapter_placement', 'filterbank_core')
        aliases = {
            'original': 'filterbank_core',
            'shallow': 'shallow_fb',
            'deep': 'deep_fb',
        }
        placement = aliases.get(placement, placement)

        if placement == 'filterbank_core':
            selected = {
                name: mask for name, mask in param_masks.items()
                if 'filter_bank' in name
            }
        elif placement == 'shallow_fb':
            selected = {
                name: mask for name, mask in param_masks.items()
                if name.endswith('filter_bank_1')
            }
        elif placement == 'deep_fb':
            selected = {
                name: mask for name, mask in param_masks.items()
                if name.endswith('filter_bank_2')
            }
        else:
            raise ValueError(f"Unknown adapter_placement: {placement}")

        print(f"[Stage 1] Adapter placement: {placement}")
        print(f"[Stage 1] Selected adapter layers: {list(selected.keys())}")
        if not selected:
            print("[Stage 1] WARNING: adapter placement selected no layers. "
                  "Stage 2 will not be able to inject adapters.")
        return selected

    def run_stage1(self, forget_loader, budget=None, eta=0.99, eps=1e-4):
        """Stage 1: Adaptive Spike Saliency Localization.
        
        Run forget data D_f through the model, record per-neuron fire rates,
        and compute binary saliency masks using adaptive energy accumulation.
        
        Args:
            forget_loader: DataLoader with forget data D_f
            budget: Model fraction (default: largest available)
            eta: Energy retention ratio (default 0.8 = 80%)
            eps: Noise floor threshold (default 1e-2)
        
        Returns:
            dict: Stage 1 results {layer_name: {'mask': tensor, 'fr': tensor}}
        """
        if self._is_full_model_ft():
            self.saliency_masks = {}
            self.raw_fire_rates = {}
            self.param_masks = {}
            return {
                'saliency_masks': {},
                'raw_fire_rates': {},
                'param_masks': {},
                'stats': {'total_active_neurons': 0, 'total_neurons': 0, 'layer_details': []},
            }

        model, model_id = self._get_model_for_client(None, budget)
        model.eval()
        
        print(f"[Stage 1] Computing fire rates on forget data...")
        layer_masks, layer_fr = compute_layer_saliency(
            model=model,
            forget_loader=forget_loader,
            args=self.args,
            device=self.device,
            eta=eta,
            eps=eps
        )
        
        self.saliency_masks = layer_masks
        self.raw_fire_rates = layer_fr

        # === 替換 run_stage1 裡的 param_masks 收集邏輯 ===
        param_masks = {}
        is_resnet = hasattr(self.args, 'model') and 'resnet' in self.args.model.lower()

        if is_resnet:
            def get_nested_attr(obj, attr_path):
                curr = obj
                for part in attr_path.split('.'):
                    curr = getattr(curr, part)
                return curr

            base_model = model
            while hasattr(base_model, 'module') or hasattr(base_model, 'model'):
                base_model = getattr(base_model, 'module', getattr(base_model, 'model', base_model))

            for layer_name, mask in layer_masks.items():
                if 'filter_bank' in layer_name:
                    try:
                        n_fb = get_nested_attr(base_model, layer_name)
                        if n_fb is not None:
                            param_masks[layer_name] = mask
                    except AttributeError:
                        continue
        else:
            for fb_name in ['filter_bank_1', 'filter_bank_2']:
                mask = layer_masks.get(fb_name)
                if mask is not None:
                    n_fb = getattr(model, fb_name, None)
                    if n_fb is not None:
                        param_masks[fb_name] = mask

        self.param_masks = self._filter_param_masks_by_adapter_placement(param_masks)
        
        stats = get_neuron_saliency_stats(self.saliency_masks, self.raw_fire_rates)
        print(f"[Stage 1] Saliency stats: "
              f"{stats['total_active_neurons']}/{stats['total_neurons']} neurons active, "
              f"sparsity={stats['overall_sparsity']:.2%}")
        
        return {
            'saliency_masks': self.saliency_masks,
            'raw_fire_rates': self.raw_fire_rates,
            'param_masks': self.param_masks,
            'stats': stats,
        }
    
    # ─── Stage 2 ────────────────────────────────────────────────────────────
    
    def run_stage2(self, budget=None):
        """Stage 2: Mask-Driven Sparse Adapter Injection.
        
        Freeze the backbone and inject FLANCFILTERBankAdapter instances
        into the filter_bank parameters that correspond to salient neurons.
        
        The adapter A^f has the same shape as the filter_bank, and
        its effective contribution is constrained to A^f ⊙ S via the
        saliency mask S from Stage 1.
        
        Args:
            budget: Model fraction (default: largest available)
        
        Returns:
            dict: {filter_bank_name: FLANCFILTERBankAdapter}
        """
        model, model_id = self._get_model_for_client(None, budget)

        if self._is_full_model_ft():
            print("[Stage 2] full_model_ft selected: unfreezing full model, no adapter injection.")
            unfreeze_model_backbone(model)
            self.filterbank_adapters = {}
            self._patch_model = model
            self._patch_model_id = model_id
            return self.filterbank_adapters
        
        print(f"[Stage 2] Freezing backbone, injecting sparse adapters...")
        freeze_model_backbone(model)

        if not self.param_masks:
            self.param_masks = self._infer_dense_filterbank_masks(model)
            print(
                "[Stage 2] No saliency masks were available; using dense "
                "filter-bank masks so retain-only clients do not crash."
            )

        # === 替換 run_stage2 裡的 Adapter 生成邏輯 ===
        self.filterbank_adapters = {}
        is_resnet = hasattr(self.args, 'model') and 'resnet' in self.args.model.lower()

        if is_resnet:
            def get_nested_attr(obj, attr_path):
                curr = obj
                for part in attr_path.split('.'):
                    curr = getattr(curr, part)
                return curr

            base_model = model
            while hasattr(base_model, 'module') or hasattr(base_model, 'model'):
                base_model = getattr(base_model, 'module', getattr(base_model, 'model', base_model))

            for fb_name, mask in self.param_masks.items():
                try:
                    fb_tensor = get_nested_attr(base_model, fb_name)
                    print(f"[Stage 2 - ResNet] Creating adapter for {fb_name}: shape={tuple(fb_tensor.shape)}")
                    adapter = FLANCFILTERBankAdapter(
                        model=model,
                        filter_bank_name=fb_name,
                        saliency_mask=mask,
                        scale=1.0
                    )
                    self.filterbank_adapters[fb_name] = adapter
                except AttributeError:
                    print(f"[Stage 2] ❌ Attribute {fb_name} not found, skipping.")
        else:
            for fb_name, mask in self.param_masks.items():
                if hasattr(model, fb_name):
                    fb_tensor = getattr(model, fb_name)
                    print(f"[Stage 2 - CNN] Creating adapter for {fb_name}: shape={tuple(fb_tensor.shape)}")
                    adapter = FLANCFILTERBankAdapter(
                        model=model,
                        filter_bank_name=fb_name,
                        saliency_mask=mask,
                        scale=1.0
                    )
                    self.filterbank_adapters[fb_name] = adapter
                    print(f"[Stage 2] Injected adapter on {fb_name}: {adapter}")
                    print(f"[Stage 2]   Af requires_grad={adapter.Af.requires_grad}, "
                          f"id={id(adapter.Af)}")
        # ==========================================================
        # 🌟 修复部分：适应动态钩子的日志打印
        # ==========================================================
        print(f"[Stage 2] Adapters injected! (Dynamic Forward Hooks attached)")
        for fb_name, adapter in self.filterbank_adapters.items():
            adapter.apply_patch() # 保持兼容性调用 (内部是 pass)
            
            # 不再使用 getattr 去强行读取模型上被删除的静态属性
            # 直接通过 adapter 打印内部状态，确认动态钩子已就绪
            print(f"[Stage 2]   {fb_name}: Dynamic hook registered successfully. "
                  f"Af requires_grad={adapter.Af.requires_grad}, "
                  f"Af_id={id(adapter.Af)}")
        # ==========================================================
        
        self._patch_model = model
        self._patch_model_id = model_id
        
        return self.filterbank_adapters
    
    # ─── Stage 3 ────────────────────────────────────────────────────────────
    
    def run_stage3(self, retain_loader, forget_loader=None, budget=None,
                   unlearning_epochs=10, unlearn_lr=0.01, unlearn_alpha=3.0,
                   surrogate_beta=2.0, plot_dir=None):
        """Stage 3: Temporal Residual Correction & Spiking Knowledge Overwriting.

        Train the injected adapters on retained data D_r using BPTT with
        TET loss and ATan surrogate gradient. The adapters learn to produce
        compensatory currents that suppress D_f while preserving D_r.

        After each epoch, evaluates D_f/D_r accuracy with the unlearned patch active.

        Args:
            retain_loader: DataLoader with retained data D_r
            forget_loader: DataLoader with forget data D_f (for per-epoch eval)
            budget: Model fraction (default: largest available)
            unlearning_epochs: Number of training epochs (default 10)
            unlearn_lr: Learning rate for adapter training (default 0.01)
            surrogate_beta: ATan surrogate beta (default 2.0)

        Returns:
            dict: Training history with per-epoch forget_acc / retain_acc
        """
        if not self.filterbank_adapters and not self._is_full_model_ft():
            raise RuntimeError(
                "Stage 2 must be run before Stage 3. "
                "Call run_stage2() first."
            )

        model = self._patch_model
        model_id = self._patch_model_id

        print(f"[Stage 3] Training adapters on retain data "
              f"({unlearning_epochs} epochs, lr={unlearn_lr})...")

        trainer = TemporalUnlearningTrainer(
            model=model,
            args=self.args,
            adapters=self.filterbank_adapters,
            param_masks=self.param_masks,
            device=self.device,
            surrogate_beta=surrogate_beta,
            lr=unlearn_lr,
            unlearn_alpha=unlearn_alpha,
            weight_decay=0.0
        )

        history = trainer.full_unlearning_training(
            retain_loader=retain_loader,
            n_epochs=unlearning_epochs,
            forget_loader=forget_loader,
            eval_every=1,
            plot_dir=plot_dir,
        )

        print(f"[Stage 3] Training complete.")
        if history.get('forget_acc') and history['forget_acc']:
            print(f"  Final D_f acc: {history['forget_acc'][-1]:.2f}%  |  "
                  f"Final D_r acc: {history['retain_acc'][-1]:.2f}%")

        return history

    # ─── Multi-round Stage 3 (per-epoch aggregation) ──────────────────────────

    def init_stage3(self, retain_loader, forget_loader=None, budget=None,
                    unlearn_lr=0.01, unlearn_alpha=3.0, surrogate_beta=2.0):
        """Initialize Stage 3 trainer once; call before the first round.

        Sets up the TemporalUnlearningTrainer and calls prepare_model().
        Subsequent rounds only need to call run_stage3_one_epoch().
        """
        if not self.filterbank_adapters and not self._is_full_model_ft():
            raise RuntimeError(
                "Stage 2 must be run before init_stage3(). "
                "Call run_stage2() first."
            )

        self._stage3_trainer = TemporalUnlearningTrainer(
            model=self._patch_model,
            args=self.args,
            adapters=self.filterbank_adapters,
            param_masks=self.param_masks,
            device=self.device,
            surrogate_beta=surrogate_beta,
            lr=unlearn_lr,
            unlearn_alpha=unlearn_alpha,
            weight_decay=0.0
        )
        self._stage3_trainer.init_training()
        print(f"[init_stage3] Trainer ready (lr={unlearn_lr})")

    def run_stage3_one_epoch(self, retain_loader, forget_loader=None, epoch=0):
        """Run ONE epoch of Stage 3 training.

        To be called repeatedly, once per communication round.
        Call init_stage3() once before the first invocation.

        Returns:
            dict: {'loss': float, 'accuracy': float}
        """
        if not hasattr(self, '_stage3_trainer'):
            raise RuntimeError(
                "init_stage3() must be called before run_stage3_one_epoch()."
            )
        return self._stage3_trainer.train_unlearning_epoch(
            retain_loader, forget_loader, epoch=epoch
        )

    def get_adapters_for_aggregation(self):
        """Return {fb_name: Af_tensor} for FedAvg aggregation."""
        if self._is_full_model_ft():
            model = getattr(self, '_patch_model', None)
            if model is None:
                return {}
            return {
                name: tensor.detach().clone()
                for name, tensor in model.state_dict().items()
                if torch.is_tensor(tensor) and torch.is_floating_point(tensor)
            }
        return {
            fb_name: self.filterbank_adapters[fb_name].Af.data.clone()
            for fb_name in self.filterbank_adapters
        }

    def get_masks_for_aggregation(self):
        """Return {fb_name: mask_tensor} for mask-normalized aggregation."""
        return {
            fb_name: self.filterbank_adapters[fb_name]._S.detach().clone()
            for fb_name in self.filterbank_adapters
            if hasattr(self.filterbank_adapters[fb_name], '_S')
        }

    def inject_aggregated_af(self, aggregated_per_fb):
        """Overwrite each adapter's Af with the globally averaged value.

        Called by the server after scale-wise FedAvg, before the next round.

        Args:
            aggregated_per_fb: {fb_name: avg_Af_tensor}
        """
        if self._is_full_model_ft():
            model = getattr(self, '_patch_model', None)
            if model is None:
                return
            state = model.state_dict()
            for name, tensor in aggregated_per_fb.items():
                if name in state:
                    state[name] = tensor.to(state[name].device)
            model.load_state_dict(state, strict=False)
            return

        for fb_name, avg_af in aggregated_per_fb.items():
            if fb_name in self.filterbank_adapters:
                adapter = self.filterbank_adapters[fb_name]
                print(f"  [DEBUG inject_agg] {fb_name}: "
                      f"_backup_fb norm BEFORE={adapter._backup_fb.norm().item():.6f}, "
                      f"Af norm BEFORE={adapter.Af.norm().item():.6f}")
                adapter.Af.data = avg_af.to(adapter.Af.device)
                print(f"  [DEBUG inject_agg] {fb_name}: "
                      f"_backup_fb norm AFTER={adapter._backup_fb.norm().item():.6f}, "
                      f"Af norm AFTER={adapter.Af.norm().item():.6f}")

    def _infer_dense_filterbank_masks(self, model):
        placement = getattr(self.args, 'adapter_placement', 'filterbank_core')
        aliases = {'original': 'filterbank_core', 'shallow': 'shallow_fb', 'deep': 'deep_fb'}
        placement = aliases.get(placement, placement)
        base_model = model
        while hasattr(base_model, 'module') or hasattr(base_model, 'model'):
            base_model = getattr(base_model, 'module', getattr(base_model, 'model', base_model))
        masks = {}
        for name, param in base_model.named_parameters():
            if 'filter_bank' not in name:
                continue
            if placement == 'shallow_fb' and not name.endswith('filter_bank_1'):
                continue
            if placement == 'deep_fb' and not name.endswith('filter_bank_2'):
                continue
            masks[name] = torch.ones(param.shape[0], device=param.device)
        return masks

    def eval_stage3(self, retain_loader, forget_loader):
        """Evaluate current adapter on D_f and D_r. Returns (forget_acc, retain_acc)."""
        if not hasattr(self, '_stage3_trainer'):
            return None, None
        fa = self._stage3_trainer._compute_accuracy_on_loader(
            forget_loader, desc='D_f'
        ) if forget_loader else None
        ra = self._stage3_trainer._compute_accuracy_on_loader(
            retain_loader, desc='D_r'
        )
        return fa, ra

    # ─── Stage 4 ────────────────────────────────────────────────────────────

    def run_stage4_inference(self, mode='unlearned'):
        """Stage 4: Plug-and-Play inference deployment.
        
        Configure the inference engine for production use:
        - 'unlearned': Apply patch (D_f suppressed)
        - 'normal': Remove patch (original model)
        
        Args:
            mode: 'unlearned' or 'normal'
        
        Returns:
            UnlearningInferenceEngine: Configured inference engine
        """
        model = self._patch_model
        model_id = self._patch_model_id
        
        engine = UnlearningInferenceEngine(
            model=model,
            adapters=self.filterbank_adapters,
            saliency_masks=self.param_masks,
            device=self.device
        )
        
        if mode == 'unlearned':
            engine.apply_patch()
        else:
            engine.remove_patch()
        
        self.inference_engines[model_id] = engine
        self.is_unlearned = (mode == 'unlearned')
        
        return engine
    
    # ─── Full Pipeline ───────────────────────────────────────────────────────
    
    def full_unlearn(self, forget_loader, retain_loader, budget=None,
                     eta=0.99, eps=1e-4, unlearning_epochs=10,
                     unlearn_lr=0.01, unlearn_alpha=3.0, surrogate_beta=2.0,
                     plot_dir=None):
        """Execute the complete 4-stage unlearning pipeline.

        This is the main entry point for initiating unlearning on a client.

        Args:
            forget_loader: DataLoader with forget data D_f
            retain_loader: DataLoader with retain data D_r
            budget: Model fraction (default: largest available)
            eta: Energy retention ratio (default 0.8)
            eps: Noise floor threshold (default 1e-4)
            unlearning_epochs: Training epochs for Stage 3 (default 10)
            unlearn_lr: Learning rate for adapter (default 0.01)
            surrogate_beta: ATan beta (default 2.0)

        Returns:
            dict: Complete results from all 4 stages
        """
        print("=" * 60)
        print("SFedHIFI-SNN Unlearning Pipeline")
        print("=" * 60)
        
        stage1_results = self.run_stage1(
            forget_loader=forget_loader,
            budget=budget,
            eta=eta,
            eps=eps
        )
        
        stage2_results = self.run_stage2(budget=budget)
        
        stage3_results = self.run_stage3(
            retain_loader=retain_loader,
            forget_loader=forget_loader,
            budget=budget,
            unlearning_epochs=unlearning_epochs,
            unlearn_lr=unlearn_lr,
            unlearn_alpha=unlearn_alpha,
            surrogate_beta=surrogate_beta,
            plot_dir=plot_dir,
        )
        
        engine = self.run_stage4_inference(mode='unlearned')
        
        print("=" * 60)
        print("Unlearning Complete")
        print(f"  Model: {'unlearned' if self.is_unlearned else 'normal'}")
        print(f"  Active adapters: {len(self.filterbank_adapters)}")
        print("=" * 60)
        
        return {
            'stage1': stage1_results,
            'stage2': stage2_results,
            'stage3': stage3_results,
            'inference_engine': engine,
            'is_unlearned': self.is_unlearned,
        }
    
    # ─── Evaluation ─────────────────────────────────────────────────────────
    
    def evaluate_unlearning(self, forget_loader, retain_loader,
                            test_loader=None):
        """Evaluate the effectiveness of the unlearning process.
        
        Args:
            forget_loader: DataLoader with D_f
            retain_loader: DataLoader with D_r
            test_loader: Optional global test DataLoader
        
        Returns:
            dict: Evaluation metrics
        """
        model = self._patch_model
        model_id = self._patch_model_id
        
        engine = self.inference_engines.get(model_id)
        if engine is None:
            engine = UnlearningInferenceEngine(
                model=model,
                adapters=self.filterbank_adapters,
                saliency_masks=self.param_masks,
                device=self.device
            )
        
        evaluator = ForgettingEffectEvaluator(model, device=self.device)
        
        results = evaluator.evaluate(
            forget_loader=forget_loader,
            retain_loader=retain_loader,
            test_loader=test_loader
        )
        
        print(f"[Evaluation] Unlearning Results:")
        print(f"  Forget data accuracy: {results['forget_acc']:.2f}%")
        print(f"  Retain data accuracy: {results['retain_acc']:.2f}%")
        if 'test_acc' in results:
            print(f"  Global test accuracy: {results['test_acc']:.2f}%")
        print(f"  Forgetting ratio: {results['forgetting_ratio']:.3f} "
              f"(1.0 = fully forgotten)")
        
        return results
    
    # ─── Save / Load ────────────────────────────────────────────────────────
    
    def export_all_patches(self, save_dir, prefix='client'):
        """Export all adapter patches to disk.
        
        Saves only the patches (A^f, S) — the backbone M is NOT saved,
        enabling independent storage and transfer.
        
        Args:
            save_dir: Directory to save patch files
            prefix: Filename prefix
        
        Returns:
            list: Paths to saved patch files
        """
        os.makedirs(save_dir, exist_ok=True)
        paths = []
        
        for model_id, engine in self.inference_engines.items():
            path = os.path.join(save_dir, f'{prefix}_model{model_id}_patch.pt')
            engine.export_patch(path)
            paths.append(path)
        
        return paths
    
    def import_all_patches(self, load_dir, prefix='client'):
        """Import pre-trained patches from disk."""
        paths = []
        
        for model_id in range(len(self.base_agent.model_list)):
            path = os.path.join(load_dir, f'{prefix}_model{model_id}_patch.pt')
            if os.path.exists(path):
                if model_id not in self.inference_engines:
                    model = self.base_agent.model_list[model_id].to(self.device)
                    self.inference_engines[model_id] = UnlearningInferenceEngine(
                        model=model,
                        adapters={},
                        saliency_masks={},
                        device=self.device
                    )
                self.inference_engines[model_id].import_patch(path)
                paths.append(path)
        
        return paths
