"""
UnlearningTrainer orchestrates SFedHIFI unlearning in the FL workflow.

It splits client data into forget/retain subsets, runs the staged
unlearning pipeline, aggregates sparse adapter patches, and evaluates
forget/retain accuracy plus resource metrics.
"""

import collections
import copy
import types
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset, DataLoader
from tqdm import tqdm
from spikingjelly.activation_based import functional

from .aggregation import mask_normalized_fedavg, vanilla_fedavg
from .agent_unlearning import SFedHIFIUnlearningAgent
from .basis_saliency import validate_forget_classes


def parse_forget_classes(args, fallback=None):
    """Return requested forget classes as a deduplicated list of ints."""
    raw = getattr(args, 'forget_classes', '')
    if raw:
        classes = [int(x.strip()) for x in raw.split(',') if x.strip()]
    else:
        fc = getattr(args, 'forget_class', -1)
        classes = [int(fc)] if fc is not None and int(fc) >= 0 else []

    if not classes and fallback is not None:
        if isinstance(fallback, (list, tuple, set)):
            classes = [int(x) for x in fallback]
        else:
            classes = [int(fallback)]

    num_classes = getattr(args, 'num_classes', None)
    data_train = str(getattr(args, 'data_train', '')).lower()
    if num_classes is None and 'cifar100' in data_train:
        num_classes = 100
    elif num_classes is None and data_train:
        num_classes = 10
    return validate_forget_classes(classes, num_classes=num_classes)


def normalize_delete_protocol(protocol):
    if protocol == 'sequential':
        return 'sequential_training'
    return protocol


def sync_forget_class_args(args, forget_classes):
    """Keep args.forget_class in sync with forget_classes for MIA/ReA helpers."""
    if not forget_classes:
        return
    args.forget_class = int(forget_classes[0])
    args.forget_classes = ','.join(str(c) for c in forget_classes)


def reset_peak_gpu_memory():
    """Start a fresh CUDA peak-memory window when CUDA is available."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def get_peak_gpu_memory_mb():
    """Return max allocated CUDA memory in MB for the current peak window."""
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def get_cuda_memory_stats_mb():
    """Return allocated/reserved/free CUDA memory stats in MB."""
    if not torch.cuda.is_available():
        return {
            'allocated_mb': 0.0,
            'reserved_mb': 0.0,
            'max_allocated_mb': 0.0,
            'max_reserved_mb': 0.0,
            'free_mb': 0.0,
            'total_mb': 0.0,
        }

    torch.cuda.synchronize()
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return {
        'allocated_mb': torch.cuda.memory_allocated() / (1024 ** 2),
        'reserved_mb': torch.cuda.memory_reserved() / (1024 ** 2),
        'max_allocated_mb': torch.cuda.max_memory_allocated() / (1024 ** 2),
        'max_reserved_mb': torch.cuda.max_memory_reserved() / (1024 ** 2),
        'free_mb': free_bytes / (1024 ** 2),
        'total_mb': total_bytes / (1024 ** 2),
    }


def print_cuda_memory(prefix):
    """Print current and peak CUDA memory stats; return the stats dict."""
    stats = get_cuda_memory_stats_mb()
    print(
        f"  [GPU Memory] {prefix}: "
        f"allocated={stats['allocated_mb']:.2f} MB, "
        f"reserved={stats['reserved_mb']:.2f} MB, "
        f"peak_allocated={stats['max_allocated_mb']:.2f} MB, "
        f"peak_reserved={stats['max_reserved_mb']:.2f} MB, "
        f"free={stats['free_mb']:.2f} MB / total={stats['total_mb']:.2f} MB"
    )
    return stats


def print_cuda_peak(prefix):
    """Print and return the CUDA peak memory for the current peak window."""
    stats = print_cuda_memory(prefix)
    return stats['max_allocated_mb']


def _expanded_active_mask_count(mask, target_tensor):
    """Count active adapter entries after broadcasting the saliency mask."""
    if mask is None:
        return target_tensor.numel()
    mask = mask.to(device=target_tensor.device)
    try:
        expanded = mask.expand_as(target_tensor)
    except RuntimeError:
        if mask.numel() == target_tensor.numel():
            expanded = mask.reshape_as(target_tensor)
        else:
            expanded = torch.ones_like(target_tensor)
    return int((expanded != 0).sum().item())


def compute_adapter_resource_stats(ul_agent):
    """
    Estimate patch resource usage for one client's active unlearning model.

    The filter-bank adapter replaces original filter-bank Parameters with
    tensors, so the original filter-bank size is added back via _backup_fb
    when estimating the frozen full-model size.
    """
    empty = {
        'full_model_params': 0,
        'full_model_size_mb': 0.0,
        'adapter_layers': 0,
        'adapter_params_dense': 0,
        'adapter_params_active': 0,
        'adapter_size_dense_mb': 0.0,
        'adapter_size_active_mb': 0.0,
        'trainable_param_ratio': 0.0,
        'active_param_ratio': 0.0,
        'adapter_sparsity': 0.0,
    }
    if ul_agent is None or not getattr(ul_agent, 'filterbank_adapters', None):
        return empty

    model = getattr(ul_agent, '_patch_model', None)
    model_params = 0
    model_bytes = 0
    if model is not None:
        for param in model.parameters():
            model_params += param.numel()
            model_bytes += param.numel() * param.element_size()

    backup_params = 0
    backup_bytes = 0
    adapter_params = 0
    active_params = 0
    adapter_bytes = 0
    active_bytes = 0

    for adapter in ul_agent.filterbank_adapters.values():
        Af = adapter.Af
        n_dense = Af.numel()
        n_active = _expanded_active_mask_count(getattr(adapter, '_S', None), Af)
        adapter_params += n_dense
        active_params += n_active
        adapter_bytes += n_dense * Af.element_size()
        active_bytes += n_active * Af.element_size()

        backup_fb = getattr(adapter, '_backup_fb', None)
        if backup_fb is not None:
            backup_params += backup_fb.numel()
            backup_bytes += backup_fb.numel() * backup_fb.element_size()

    full_params = model_params + backup_params
    full_bytes = model_bytes + backup_bytes
    if full_params <= 0:
        return empty

    return {
        'full_model_params': int(full_params),
        'full_model_size_mb': full_bytes / 1e6,
        'adapter_layers': len(ul_agent.filterbank_adapters),
        'adapter_params_dense': int(adapter_params),
        'adapter_params_active': int(active_params),
        'adapter_size_dense_mb': adapter_bytes / 1e6,
        'adapter_size_active_mb': active_bytes / 1e6,
        'trainable_param_ratio': adapter_params / full_params,
        'active_param_ratio': active_params / full_params,
        'adapter_sparsity': (
            1.0 - active_params / adapter_params if adapter_params > 0 else 0.0
        ),
    }


def compute_aggregated_adapter_resource_stats(aggregated, reference_model=None):
    """Estimate resource usage directly from aggregated adapter tensors."""
    empty = {
        'full_model_params': 0,
        'full_model_size_mb': 0.0,
        'adapter_layers': 0,
        'adapter_params_dense': 0,
        'adapter_params_active': 0,
        'adapter_size_dense_mb': 0.0,
        'adapter_size_active_mb': 0.0,
        'trainable_param_ratio': 0.0,
        'active_param_ratio': 0.0,
        'adapter_sparsity': 0.0,
    }
    if not aggregated:
        return empty

    if isinstance(aggregated, dict):
        first_value = next(iter(aggregated.values()), None)
        if isinstance(first_value, dict):
            adapter_dict = first_value
        else:
            adapter_dict = aggregated
    else:
        return empty

    adapter_params = 0
    adapter_bytes = 0
    for tensor in adapter_dict.values():
        if not torch.is_tensor(tensor):
            continue
        adapter_params += tensor.numel()
        adapter_bytes += tensor.numel() * tensor.element_size()

    if adapter_params <= 0:
        return empty

    full_params = 0
    full_bytes = 0
    if reference_model is not None:
        for param in reference_model.parameters():
            full_params += param.numel()
            full_bytes += param.numel() * param.element_size()

    return {
        'full_model_params': int(full_params),
        'full_model_size_mb': full_bytes / 1e6,
        'adapter_layers': len(adapter_dict),
        'adapter_params_dense': int(adapter_params),
        'adapter_params_active': int(adapter_params),
        'adapter_size_dense_mb': adapter_bytes / 1e6,
        'adapter_size_active_mb': adapter_bytes / 1e6,
        'trainable_param_ratio': (
            adapter_params / full_params if full_params > 0 else 0.0
        ),
        'active_param_ratio': (
            adapter_params / full_params if full_params > 0 else 0.0
        ),
        'adapter_sparsity': 0.0,
    }


def print_adapter_resource_stats(stats, prefix='  '):
    """Print a compact resource table for paper/log reporting."""
    print(f"{prefix}Adapter layers:          {stats['adapter_layers']}")
    print(f"{prefix}Full model params:       {stats['full_model_params']:,}")
    print(f"{prefix}Full model size:         {stats['full_model_size_mb']:.4f} MB")
    print(f"{prefix}Adapter params (dense):  {stats['adapter_params_dense']:,}")
    print(f"{prefix}Adapter params (active): {stats['adapter_params_active']:,}")
    print(f"{prefix}Adapter size (dense):    {stats['adapter_size_dense_mb']:.4f} MB")
    print(f"{prefix}Adapter size (active):   {stats['adapter_size_active_mb']:.4f} MB")
    print(f"{prefix}Trainable param ratio:   {stats['trainable_param_ratio'] * 100:.6f}%")
    print(f"{prefix}Active param ratio:      {stats['active_param_ratio'] * 100:.6f}%")
    print(f"{prefix}Adapter sparsity:        {stats['adapter_sparsity'] * 100:.2f}%")


# =============================================================================
# Helper: Aggregated Adapter Wrapper (standalone, defined before the class)
# =============================================================================

class _AggregatedAdapterWrapper(nn.Module):
    """
    Lightweight adapter wrapper that injects an aggregated Af into a filter bank
    at runtime via a forward pre-hook. (Uses Smart Value-Matching Targeting).
    """
    def __init__(self, model, fb_name, Af_tensor):
        super().__init__()
        self.model = model
        self.fb_name = fb_name

        self._Af_full = nn.Parameter(Af_tensor.detach().clone())
        self.register_buffer('_S_full', torch.ones_like(Af_tensor))
        self._Af = nn.Parameter(Af_tensor.detach().clone())
        self.register_buffer('_S', torch.ones_like(Af_tensor))
        self.patch_active = True

        # Resolve a dotted filter-bank path such as layer1.0.filter_bank_1.
        parts = fb_name.split('.')
        parent_module = model
        for part in parts[:-1]:
            parent_module = getattr(parent_module, part)
        self._target_attr_name = parts[-1]
        self._parent_module_ref = parent_module
        
        original_fb = getattr(parent_module, self._target_attr_name)
        self.register_buffer('_backup_fb', original_fb.data.clone())

        self.target_modules = []
        for name, m in parent_module.named_modules():
            if hasattr(m, 'weight') and isinstance(m.weight, torch.Tensor):
                if m.weight.shape == original_fb.shape:
                    if (m.weight is original_fb) or torch.equal(m.weight.data, original_fb.data):
                        self.target_modules.append(m)

        if hasattr(parent_module, self._target_attr_name):
            delattr(parent_module, self._target_attr_name)
            setattr(parent_module, self._target_attr_name, original_fb.data)

    def hook_fn(self, module, inputs):
        """Injector used by the eval-time forward pre-hook."""
        if self.patch_active:
            patched = self._backup_fb + (self._Af * self._S)
        else:
            patched = self._backup_fb

        setattr(self._parent_module_ref, self._target_attr_name, patched)

        for m in self.target_modules:
            m.weight.data.copy_(patched)
            
        # Optional debug print for the first filter bank.
        if self.fb_name == 'layer1.0.filter_bank_1':
            print(f"  [DEBUG hook] {self.fb_name}: matched "
                  f"{len(self.target_modules)} target conv module(s)")
            if len(self.target_modules) > 0:
                print(f"  [DEBUG hook] first target weight.norm = "
                      f"{self.target_modules[0].weight.data.norm().item():.4f}")
    def apply_patch(self):
        self._Af.data.copy_(self._Af_full.clone())
        self._S.copy_(self._S_full)
        self.patch_active = True

    def remove_patch(self):
        self.patch_active = False

# =============================================================================
# UnlearningTrainer
# =============================================================================

class UnlearningTrainer:
    """
    Orchestrates the unlearning process within the FL workflow.

    Operates on a pre-trained FL Trainer. All unlearning is local to
    the forget client; the server global model is never modified.
    """

    def __init__(self, fl_trainer, args):
        """
        Args:
            fl_trainer: Pre-trained Trainer instance from trainer_FL.py.
            args: CLI arguments (from unlearning_option.py).
        """
        self.fl_trainer = fl_trainer
        self.args = args
        self.ul_agents = {}   # forget_client_id -> SFedHIFIUnlearningAgent
        self._client_meta = {}  # client_id -> {has_df, budget, forget_loader, retain_loader}
        self.plot_dir = getattr(args, 'plot_dir', None)

    # ------------------------------------------------------------------
    # Data splitting
    # ------------------------------------------------------------------

    def _get_client_dataset(self, client_id):
        """
        Return the raw dataset and per-client data indices used by the FL loader.
        Handles both Subset-wrapped and raw datasets.
        """
        loader = self.fl_trainer.loaders_train[client_id]
        dataset = loader.dataset
        if isinstance(dataset, Subset):
            return dataset.dataset, dataset.indices
        return dataset, np.arange(len(dataset))

    def _split_client_data(self, client_id):
        """
        Split the forget client's data into D_f (forget) and D_r (retain).

        Strategy:
          - If args.forget_class >= 0: class unlearning
          - Else: sample unlearning (random split by args.retain_ratio)

        Returns:
            D_f_indices: np.ndarray of dataset indices for forget data
            D_r_indices: np.ndarray of dataset indices for retain data
        """
        dataset, all_indices = self._get_client_dataset(client_id)

        if hasattr(dataset, 'targets'):
            labels = np.array(dataset.targets)
        elif hasattr(dataset, 'target'):
            labels = np.array(dataset.target)
        elif hasattr(dataset, 'labels'):
            labels = np.array(dataset.labels)
        else:
            raise AttributeError(
                f"Dataset {type(dataset)} has no 'targets', 'target', or 'labels' attribute. "
                "Please add label extraction in _split_client_data()."
            )

        client_labels = labels[all_indices]

        forget_classes = parse_forget_classes(self.args)
        if forget_classes:
            mask = np.isin(client_labels, forget_classes)
            D_f_indices = np.array(all_indices)[mask]
            D_r_indices = np.array(all_indices)[~mask]
            print(f"[Data Split] Class unlearning: forget_classes={forget_classes}, "
                  f"D_f={len(D_f_indices)}, D_r={len(D_r_indices)}")
        else:
            retain_ratio = getattr(self.args, 'retain_ratio', 0.8)
            rng = np.random.default_rng(42)
            shuffled = np.array(all_indices).copy()
            rng.shuffle(shuffled)
            split = int(len(shuffled) * retain_ratio)
            D_r_indices = shuffled[:split]
            D_f_indices = shuffled[split:]
            print(f"[Data Split] Sample unlearning: retain_ratio={retain_ratio}, "
                  f"D_f={len(D_f_indices)}, D_r={len(D_r_indices)}")

        return D_f_indices, D_r_indices

    def _make_subset_loader(self, client_id, indices):
        """Build a DataLoader from a subset of the client's dataset."""
        dataset, _ = self._get_client_dataset(client_id)
        subset = Subset(dataset, indices.tolist() if hasattr(indices, 'tolist') else list(indices))
        bs = getattr(self.args, 'batch_size', 32)
        loader = DataLoader(subset, batch_size=bs, shuffle=True, num_workers=0)
        return loader

    def _filter_test_by_class(self, test_loader, exclude_class=None, keep_class=None):
        """Build a new DataLoader filtered by class.

        Args:
            test_loader: Source DataLoader
            exclude_class: If set, exclude this class or list of classes
            keep_class:   If set, keep only this class or list of classes
        """
        dataset = test_loader.dataset
        if isinstance(dataset, Subset):
            underlying = dataset.dataset
            indices = dataset.indices
        else:
            underlying = dataset
            indices = None

        if hasattr(underlying, 'targets'):
            all_labels = np.array(underlying.targets)
        elif hasattr(underlying, 'labels'):
            all_labels = np.array(underlying.labels)
        elif hasattr(underlying, 'target'):
            all_labels = np.array(underlying.target)
        else:
            raise AttributeError(
                f"Test dataset {type(underlying)} has no 'targets'/'labels'/'target' attribute."
            )

        labels = all_labels[indices] if indices is not None else all_labels

        if keep_class is not None:
            keep_values = list(keep_class) if isinstance(keep_class, (list, tuple, set)) else [keep_class]
            mask = np.isin(labels, keep_values)
        elif exclude_class is not None:
            exclude_values = list(exclude_class) if isinstance(exclude_class, (list, tuple, set)) else [exclude_class]
            mask = ~np.isin(labels, exclude_values)
        else:
            raise ValueError("Either exclude_class or keep_class must be specified.")

        kept_indices = np.where(mask)[0].tolist()
        if indices is not None:
            kept_indices = [indices[i] for i in kept_indices]

        filtered_dataset = Subset(underlying, kept_indices)
        return DataLoader(
            filtered_dataset,
            batch_size=test_loader.batch_size,
            shuffle=False,
            num_workers=test_loader.num_workers,
            pin_memory=test_loader.pin_memory,
        )

    # ------------------------------------------------------------------
    # Unlearning trigger (single-client, legacy)
    # ------------------------------------------------------------------

    def trigger_unlearning(self, forget_client_id):
        """Execute the full unlearning pipeline for one client (legacy single-client path)."""
        agent = self.fl_trainer.agent_list[forget_client_id]
        D_f_idx, D_r_idx = self._split_client_data(forget_client_id)
        forget_loader = self._make_subset_loader(forget_client_id, D_f_idx)
        retain_loader = self._make_subset_loader(forget_client_id, D_r_idx)

        ul_agent = SFedHIFIUnlearningAgent(agent, self.args)
        ul_agent.full_unlearn(
            forget_loader, retain_loader,
            budget=getattr(self.args, 'unlearn_budget', None),
            unlearning_epochs=getattr(self.args, 'unlearn_epochs', 10),
            unlearn_lr=getattr(self.args, 'unlearn_lr', 0.01),
            plot_dir=self.plot_dir,
        )

        self.ul_agents[forget_client_id] = ul_agent
        print(f"\n=== Unlearning complete for client {forget_client_id} ===\n")

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def _eval_model_on_loader(self, model, loader, device, loader_name='eval'):
        """Evaluate a single model on a DataLoader. Returns top-1 acc."""
        model.eval()
        model = model.to(device)
        correct = 0
        total = 0
        try:
            n_batches = len(loader)
        except TypeError:
            n_batches = 'unknown'
        n_samples = len(loader.dataset) if hasattr(loader, 'dataset') else 'unknown'
        print_cuda_memory(
            f"Eval start [{loader_name}] batches={n_batches}, samples={n_samples}"
        )

        # Debug: hook and patch status.
        fb1_exists = hasattr(model, 'filter_bank_1')
        fb2_exists = hasattr(model, 'filter_bank_2')
        fb1 = getattr(model, 'filter_bank_1', None)
        fb2 = getattr(model, 'filter_bank_2', None)
        fb1_norm = fb1.norm().item() if fb1 is not None else 0.0
        fb2_norm = fb2.norm().item() if fb2 is not None else 0.0

        patch_adapters = getattr(model, '_patch_adapters', {})
        adapter_states = {}
        for fb_name, wrapper in patch_adapters.items():
            adapter_states[fb_name] = getattr(wrapper, 'patch_active', 'NO_ATTR')
        adapter_str = ', '.join([f"{k}:{v}" for k, v in adapter_states.items()])

        # Number of registered forward pre-hooks.
        n_hooks = len(model._forward_pre_hooks) if hasattr(model, '_forward_pre_hooks') else 0

        print(f"  [DEBUG _eval] model_id={id(model)}, "
              f"has_fb1={fb1_exists}, has_fb2={fb2_exists}, "
              f"fb1_norm={fb1_norm:.4f}, fb2_norm={fb2_norm:.4f}, "
              f"patch_adapters={adapter_str}, "
              f"forward_pre_hooks={n_hooks}")

        with torch.no_grad():
            for batch_idx, (img, label) in enumerate(loader):
                img, label = img.to(device), label.to(device)
                functional.reset_net(model)
                try:
                    output = model(img)   # [T, B, num_classes]
                except torch.OutOfMemoryError:
                    print(
                        f"  [OOM] Eval loader={loader_name}, "
                        f"batch_idx={batch_idx}, batch_size={img.size(0)}"
                    )
                    print_cuda_memory(f"OOM before re-raise [{loader_name}]")
                    raise
                output = output.mean(dim=0)  # TET average
                pred = output.argmax(dim=1)
                correct += (pred == label).sum().item()
                total += label.size(0)
                if batch_idx == 0:
                    print_cuda_memory(f"After first eval batch [{loader_name}]")
                    fb1_now = getattr(model, 'filter_bank_1', None)
                    fb2_now = getattr(model, 'filter_bank_2', None)
                    if fb1_now is not None and fb2_now is not None:
                        print(f"    [DEBUG after forward] fb1_norm={fb1_now.norm().item():.4f}, "
                              f"fb2_norm={fb2_now.norm().item():.4f}, "
                              f"correct_so_far={correct}/{label.size(0)}")
                    else:
                        print(f"    [DEBUG after forward] filter_bank deleted from model (expected), "
                              f"correct_so_far={correct}/{label.size(0)}, "
                              f"patches active: {list(getattr(model, '_patch_adapters', {}).keys())}")

        print_cuda_memory(f"Eval end [{loader_name}]")
        return correct / total * 100

    def _eval_client(self, agent, loader, device, mode_desc):
        """Evaluate an agent on a loader. Returns top-1 accuracy."""
        budget = getattr(self.args, 'unlearn_budget', None) or agent.fractions[-1]
        model_id = agent.budget_to_model(budget)
        model = agent.model_list[model_id]
        return self._eval_model_on_loader(model, loader, device)

    # ------------------------------------------------------------------
    # Client-local evaluation (legacy)
    # ------------------------------------------------------------------

    def evaluate_unlearning(self, test_loader=None):
        """Measure unlearning quality on forget/retain/test sets (legacy single-client)."""
        if test_loader is None:
            test_loader = self.fl_trainer.loader_test
        device = self.fl_trainer.device
        results = {}

        for cid, ul_agent in self.ul_agents.items():
            agent = ul_agent.base_agent
            print(f"\n=== Evaluation for client {cid} ===")
            D_f_idx, D_r_idx = self._split_client_data(cid)
            forget_loader = self._make_subset_loader(cid, D_f_idx)
            retain_loader = self._make_subset_loader(cid, D_r_idx)

            if getattr(self.args, 'eval_unlearned', True):
                acc_forget = self._eval_client(
                    agent, forget_loader, device, f"U-learned D_f @ client {cid}")
                acc_retain = self._eval_client(
                    agent, retain_loader, device, f"U-learned D_r @ client {cid}")
                results[f'client_{cid}_unlearned'] = {
                    'forget_acc': acc_forget, 'retain_acc': acc_retain}
                print(f"  Unlearned - D_f acc: {acc_forget:.2f}%  |  D_r acc: {acc_retain:.2f}%")

        forget_class = getattr(self.args, 'forget_class', -1)
        acc_list = []
        for cid, ul_agent in self.ul_agents.items():
            agent = ul_agent.base_agent
            acc = self._eval_client(agent, test_loader, device,
                                    f"Global test @ client {cid}")
            acc_list.append(acc)
        results['global_test_acc'] = sum(acc_list) / len(acc_list)
        return results

    # ===================================================================
    # ===================================================================

    def scale_wise_adapter_fedavg(self, client_adapters_dict, budget_record):
        """
        Aggregate adapter Af across clients at the SAME scale (FedAvg).

        client_adapters_dict: {client_id: {fb_name: Af_tensor}}
            (from get_adapters_for_aggregation)

        budget_record:        {scale: [client_id, ...]} for all trained clients

        Only A^f (sparse patch) is aggregated. Filter banks M are NEVER touched.
        All clients participate (attack + pure-defense) to prevent Over-scrubbing.
        """
        aggregation = getattr(self.args, 'aggregation', 'vanilla')
        method = getattr(self.args, 'method', 'spikebypass')
        if method == 'mask_normalized_fedavg':
            aggregation = 'mask_normalized'
        aggregated = {}  # {scale: {fb_name: avg_Af_tensor}}

        for scale, client_ids in budget_record.items():
            ids = [cid for cid in client_ids if cid in client_adapters_dict]
            if not ids:
                continue
            if aggregation == 'mask_normalized' and method != 'full_model_ft':
                client_masks = {
                    cid: self.ul_agents[cid].get_masks_for_aggregation()
                    for cid in ids
                    if cid in self.ul_agents
                }
                aggregated[scale] = mask_normalized_fedavg(
                    client_adapters_dict,
                    client_masks,
                    client_ids=ids,
                )
            elif aggregation == 'vanilla':
                aggregated[scale] = vanilla_fedavg(
                    client_adapters_dict,
                    client_ids=ids,
                )
            else:
                raise ValueError(f"Unknown aggregation: {aggregation}")

        return aggregated

    def _snapshot_agent_models(self, agent):
        """Deep-copy an Agent's model list to CPU for later clean restore."""
        return [copy.deepcopy(model).cpu() for model in agent.model_list]

    def _restore_agent_models(self, agent, snapshot):
        """Restore an Agent's model list from a snapshot and drop old patch hooks."""
        agent.model_list = [copy.deepcopy(model).cpu() for model in snapshot]

    def _snapshot_all_models(self):
        return {
            'clients': [
                self._snapshot_agent_models(agent)
                for agent in self.fl_trainer.agent_list
            ],
            'tester': self._snapshot_agent_models(self.fl_trainer.tester),
        }

    def _restore_all_models(self, snapshots):
        for agent, snapshot in zip(self.fl_trainer.agent_list, snapshots['clients']):
            self._restore_agent_models(agent, snapshot)
        self._restore_agent_models(self.fl_trainer.tester, snapshots['tester'])
        self.ul_agents = {}
        self._client_meta = {}

    def _set_forget_classes(self, forget_classes):
        classes = parse_forget_classes(self.args, fallback=forget_classes)
        if not classes:
            raise ValueError("No forget classes specified.")
        self.args.forget_class = classes[0]
        self.args.forget_classes = ','.join(str(x) for x in classes)
        return classes

    def _setup_unlearning_agents_for_current_classes(self, unlearn_lr, unlearn_alpha):
        """Run Stage 1+2+init once for every client under current args."""
        self.ul_agents = {}
        self._client_meta = {}
        for client_id in range(self.args.n_agents):
            D_f_idx, D_r_idx = self._split_client_data(client_id)
            has_df = len(D_f_idx) > 0

            forget_loader = (
                self._make_subset_loader(client_id, D_f_idx)
                if has_df else None
            )
            retain_loader = self._make_subset_loader(client_id, D_r_idx)

            agent = self.fl_trainer.agent_list[client_id]
            ul_agent = SFedHIFIUnlearningAgent(agent, self.args)
            ul_agent.device = self.fl_trainer.device
            budget = max(agent.fractions)

            if has_df:
                ul_agent.run_stage1(
                    forget_loader=forget_loader,
                    budget=budget,
                    eta=getattr(self.args, 'eta', 0.99),
                )
            ul_agent.run_stage2(budget=budget)
            ul_agent.init_stage3(
                retain_loader=retain_loader,
                forget_loader=forget_loader,
                budget=budget,
                unlearn_lr=unlearn_lr,
                unlearn_alpha=unlearn_alpha,
            )
            self.ul_agents[client_id] = ul_agent
            self._client_meta[client_id] = {
                'has_df': has_df,
                'budget': budget,
                'forget_loader': forget_loader,
                'retain_loader': retain_loader,
            }
            print(f"  Client {client_id}: Stage 1+2+init done "
                  f"(has_df={has_df}, budget={budget})")

    def _refresh_client_loaders_for_current_classes(self):
        """Refresh D_f/D_r loaders while keeping existing adapters/trainers."""
        for client_id in range(self.args.n_agents):
            D_f_idx, D_r_idx = self._split_client_data(client_id)
            has_df = len(D_f_idx) > 0
            self._client_meta[client_id]['has_df'] = has_df
            self._client_meta[client_id]['forget_loader'] = (
                self._make_subset_loader(client_id, D_f_idx)
                if has_df else None
            )
            self._client_meta[client_id]['retain_loader'] = (
                self._make_subset_loader(client_id, D_r_idx)
            )

    def _current_budget_record(self):
        budget_record = collections.defaultdict(list)
        for cid in range(self.args.n_agents):
            budget = self._client_meta[cid]['budget']
            budget_record[budget].append(cid)
        return budget_record

    def _collect_current_adapters(self):
        return {
            cid: self.ul_agents[cid].get_adapters_for_aggregation()
            for cid in range(self.args.n_agents)
        }

    def _aggregate_current_adapters(self):
        aggregated = self.scale_wise_adapter_fedavg(
            self._collect_current_adapters(),
            self._current_budget_record(),
        )
        self._last_aggregated = copy.deepcopy(aggregated)
        return aggregated

    def _train_current_agents_for_rounds(self, n_rounds, round_prefix='Round'):
        """Train already initialized unlearning agents and aggregate each round."""
        for round_idx in range(n_rounds):
            print(f"\n{'='*40}")
            print(f"  {round_prefix} {round_idx + 1}/{n_rounds}")
            print(f"{'='*40}")

            for client_id in range(self.args.n_agents):
                meta = self._client_meta[client_id]
                ul_agent = self.ul_agents[client_id]
                metrics = ul_agent.run_stage3_one_epoch(
                    retain_loader=meta['retain_loader'],
                    forget_loader=meta['forget_loader'],
                    epoch=round_idx,
                )

                if meta['has_df']:
                    fa, ra = ul_agent.eval_stage3(
                        meta['retain_loader'], meta['forget_loader']
                    )
                    print(f"  [Client {client_id}] "
                          f"D_f acc: {fa:.2f}%  |  D_r acc: {ra:.2f}%  |  "
                          f"train_loss: {metrics['loss']:.4f}  |  "
                          f"train_acc: {metrics['accuracy']:.1f}%")
                else:
                    print(f"  [Client {client_id}] (pure defense)  |  "
                          f"train_loss: {metrics['loss']:.4f}  |  "
                          f"train_acc: {metrics['accuracy']:.1f}%")

            aggregated = self._aggregate_current_adapters()
            for client_id in range(self.args.n_agents):
                ul_agent = self.ul_agents[client_id]
                client_budget = self._client_meta[client_id]['budget']
                if client_budget in aggregated:
                    ul_agent.inject_aggregated_af(aggregated[client_budget])
            print(f"  [{round_prefix} {round_idx + 1}] Aggregation done")

    def _compose_aggregated_patches(self, patch_states):
        rule = getattr(self.args, 'composition_rule', 'sum')
        scale = getattr(self.args, 'composition_scale', 1.0)
        composed = {}
        scales = sorted({scale_key for state in patch_states for scale_key in state})

        for scale_key in scales:
            fb_names = sorted({
                fb_name
                for state in patch_states
                for fb_name in state.get(scale_key, {})
            })
            for fb_name in fb_names:
                tensors = [
                    state[scale_key][fb_name]
                    for state in patch_states
                    if scale_key in state and fb_name in state[scale_key]
                ]
                if not tensors:
                    continue
                stacked = torch.stack([t.detach().clone() for t in tensors], dim=0)
                if rule == 'sum':
                    merged = stacked.sum(dim=0)
                elif rule == 'mean':
                    merged = stacked.mean(dim=0)
                elif rule == 'scaled_sum':
                    merged = stacked.sum(dim=0) * scale
                else:
                    raise ValueError(f"Unknown composition_rule: {rule}")
                composed.setdefault(scale_key, {})[fb_name] = merged
        return composed

    def distribute_aggregated_adapters(self, aggregated, tester):
        """
        Inject aggregated Af into the tester model's adapters.

        aggregated: {scale: {fb_name: avg_Af_tensor}}
        tester:     Agent instance (tester)

        Each aggregated Af is written into a _AggregatedAdapterWrapper
        registered on the tester model. The hook then applies Af * S during inference.
        """
        print(f"\n  [DEBUG distribute] tester model_list IDs: {[id(m) for m in tester.model_list]}")
        if getattr(self.args, 'method', 'spikebypass') == 'full_model_ft':
            for scale, state_update in aggregated.items():
                model_id = tester.budget_to_model(scale)
                model = tester.model_list[model_id]
                state = model.state_dict()
                for name, tensor in state_update.items():
                    if name in state:
                        state[name] = tensor.to(state[name].device)
                model.load_state_dict(state, strict=False)
                print(f"  [Distribute] full_model_ft state loaded for scale={scale}")
            return

        for scale, fb_dict in aggregated.items():
            model_id = tester.budget_to_model(scale)
            model = tester.model_list[model_id]
            print(f"  [DEBUG distribute] scale={scale} -> model_id={model_id}, model={id(model)}")
            n_hooks_before = len(model._forward_pre_hooks) if hasattr(model, '_forward_pre_hooks') else 0
            print(f"  [DEBUG distribute] hooks before injection: {n_hooks_before}")

            if not hasattr(model, '_patch_adapters'):
                model._patch_adapters = {}

            for fb_name, avg_af in fb_dict.items():
                device = self.fl_trainer.device
                wrapper = _AggregatedAdapterWrapper(model, fb_name, avg_af).to(device)
                model._patch_adapters[fb_name] = wrapper
                model.register_forward_pre_hook(wrapper.hook_fn)
                wrapper.apply_patch()  # activate patch so server-side eval uses it
                print(f"  [Distribute] {fb_name} (scale={scale}): norm={avg_af.norm().item():.4f}")

            n_hooks_after = len(model._forward_pre_hooks) if hasattr(model, '_forward_pre_hooks') else 0
            print(f"  [DEBUG distribute] hooks after injection: {n_hooks_after}")

        n_fb = len(list(aggregated.values())[0]) if aggregated else 0
        print(f"  [Distribute] Done - {n_fb} filter banks patched across {len(aggregated)} scale(s).")

    def global_evaluate_unlearning(self, forget_class):
        """
        Server-side global evaluation after scale-wise adapter FedAvg.

        Evaluates on the FULL test set (not client-local splits).

        Args:
            forget_class: int or list of labels of the forgotten classes

        Returns:
            dict: {'FA': float, 'RA': float, 'Global_Test_Acc': float}
        """
        forget_classes = parse_forget_classes(self.args, fallback=forget_class)
        tester = self.fl_trainer.tester
        device = self.fl_trainer.device
        full_test = self.fl_trainer.loader_test

        df_test = self._filter_test_by_class(full_test, keep_class=forget_classes)
        dr_test = self._filter_test_by_class(full_test, exclude_class=forget_classes)

        # Use the model from the largest budget (fraction=1.0)
        max_fraction = max(tester.fractions)
        model_id = tester.budget_to_model(max_fraction)
        model = tester.model_list[model_id]
        print(f"  [DEBUG global_eval] tester model IDs: {[id(m) for m in tester.model_list]}")
        print(f"  [DEBUG global_eval] max_fraction={max_fraction}, model_id={model_id}, model={id(model)}, fractions={tester.fractions}")

        pre_eval_gpu_stats = print_cuda_memory("Before global evaluation")
        pre_eval_gpu_peak_mb = pre_eval_gpu_stats['max_allocated_mb']
        reset_peak_gpu_memory()
        try:
            fa = self._eval_model_on_loader(
                model, df_test, device, loader_name='DF/forget-union'
            )
            ra = self._eval_model_on_loader(
                model, dr_test, device, loader_name='DR/retain'
            )
            global_acc = self._eval_model_on_loader(
                model, full_test, device, loader_name='Full-test'
            )
            per_class_fa = {}
            for cls in forget_classes:
                cls_test = self._filter_test_by_class(full_test, keep_class=cls)
                per_class_fa[f'FA_class_{cls}'] = self._eval_model_on_loader(
                    model, cls_test, device, loader_name=f'FA_class_{cls}'
                )
        except torch.OutOfMemoryError:
            print_cuda_peak("Global evaluation peak before OOM")
            raise
        eval_gpu_stats = print_cuda_memory("Global evaluation end")
        eval_gpu_peak_mb = eval_gpu_stats['max_allocated_mb']

        print(f"\n{'='*50}")
        print(f"  Global Unlearning Evaluation (Server-Side)")
        print(f"{'='*50}")
        print(f"  Forget Classes       : {forget_classes}")
        print(f"  FA-Union             : {fa:.2f}%  [target: ~0%]")
        for key, value in per_class_fa.items():
            print(f"  {key:<20}: {value:.2f}%")
        print(f"  RA (Retain Accuracy) : {ra:.2f}%  [target: ~85%]")
        print(f"  Global Test Accuracy : {global_acc:.2f}%  [target: ~80%]")
        print(f"  Pre-eval GPU peak    : {pre_eval_gpu_peak_mb:.2f} MB")
        print(f"  Eval GPU memory peak : {eval_gpu_peak_mb:.2f} MB")
        print(f"  Eval GPU reserved pk : {eval_gpu_stats['max_reserved_mb']:.2f} MB")
        print(f"  Eval GPU free end    : {eval_gpu_stats['free_mb']:.2f} MB")
        print(f"{'='*50}")

        results = {
            'FA': fa,
            'RA': ra,
            'Global_Test_Acc': global_acc,
            'Pre_Eval_GPU_memory_peak_mb': pre_eval_gpu_peak_mb,
            'Eval_GPU_memory_peak_mb': eval_gpu_peak_mb,
            'Eval_GPU_reserved_peak_mb': eval_gpu_stats['max_reserved_mb'],
            'Eval_GPU_free_end_mb': eval_gpu_stats['free_mb'],
            'Eval_GPU_total_mb': eval_gpu_stats['total_mb'],
            'Run_GPU_memory_peak_mb': max(pre_eval_gpu_peak_mb, eval_gpu_peak_mb),
        }
        results.update(per_class_fa)
        return results

    def federated_class_unlearning(self, forget_class):
        """
        Federated class unlearning with PER-ROUND aggregation.

        Each communication round:
          1. All 10 clients run Stage 3 for 1 epoch on their D_r (with D_f eval)
          2. Server collects all adapters, runs scale-wise FedAvg
          3. Server injects aggregated Af back to ALL clients
          4. Repeat for `unlearn_rounds` rounds
        5. Server evaluates FA / RA / Global Acc on the tester

        Args:
            forget_class: int label of class to forget (e.g., 6)

        Returns:
            dict: {'FA': float, 'RA': float, 'Global_Test_Acc': float}
        """
        forget_classes = parse_forget_classes(self.args, fallback=forget_class)
        if not forget_classes:
            raise ValueError(
                "No forget class specified. Use --forget_class 6 or "
                "--forget_classes 6,8,9."
            )
        self.args.forget_class = forget_classes[0]
        self.args.forget_classes = ','.join(str(x) for x in forget_classes)
        n_rounds = getattr(self.args, 'unlearn_rounds', 10)
        unlearn_lr = getattr(self.args, 'unlearn_lr', 0.01)
        unlearn_alpha = getattr(self.args, 'unlearn_alpha', 3.0)

        print(f"\n>>> Federated Class Unlearning: forget_classes={forget_classes}, "
              f"{n_rounds} rounds (1 ep/round, then aggregate)")

        # Phase 1: Stage 1+2 is run once by every client.
        print("\n=== Phase 1: Stage 1+2 (once per client) ===")
        for client_id in range(self.args.n_agents):
            D_f_idx, D_r_idx = self._split_client_data(client_id)
            has_df = len(D_f_idx) > 0

            if has_df:
                forget_loader = self._make_subset_loader(client_id, D_f_idx)
            else:
                forget_loader = None
            retain_loader = self._make_subset_loader(client_id, D_r_idx)

            agent = self.fl_trainer.agent_list[client_id]
            ul_agent = SFedHIFIUnlearningAgent(agent, self.args)
            ul_agent.device = self.fl_trainer.device
            budget = max(agent.fractions)

            if has_df:
                ul_agent.run_stage1(
                    forget_loader=forget_loader,
                    budget=budget,
                    eta=getattr(self.args, 'eta', 0.99),
                )
            ul_agent.run_stage2(budget=budget)
            ul_agent.init_stage3(
                retain_loader=retain_loader,
                forget_loader=forget_loader,
                budget=budget,
                unlearn_lr=unlearn_lr,
                unlearn_alpha=unlearn_alpha,
            )
            self.ul_agents[client_id] = ul_agent
            self._client_meta[client_id] = {
                'has_df': has_df,
                'budget': budget,
                'forget_loader': forget_loader,
                'retain_loader': retain_loader,
            }
            print(f"  Client {client_id}: Stage 1+2+init done "
                  f"(has_df={has_df}, budget={budget})")

        print(f"\n=== Phase 2: {n_rounds} rounds of Stage 3 + aggregation ===")

        for round_idx in range(n_rounds):
            print(f"\n{'='*40}")
            print(f"  Round {round_idx + 1}/{n_rounds}")
            print(f"{'='*40}")

            # Step A: all clients train 1 epoch
            for client_id in range(self.args.n_agents):
                meta = self._client_meta[client_id]
                ul_agent = self.ul_agents[client_id]
                metrics = ul_agent.run_stage3_one_epoch(
                    retain_loader=meta['retain_loader'],
                    forget_loader=meta['forget_loader'],
                    epoch=round_idx,
                )

                # Per-client eval on D_f / D_r
                if meta['has_df']:
                    fa, ra = ul_agent.eval_stage3(
                        meta['retain_loader'], meta['forget_loader']
                    )
                    print(f"  [Client {client_id}] Ep 1 - "
                          f"D_f acc: {fa:.2f}%  |  D_r acc: {ra:.2f}%  |  "
                          f"train_loss: {metrics['loss']:.4f}  |  "
                          f"train_acc: {metrics['accuracy']:.1f}%")
                else:
                    print(f"  [Client {client_id}] Ep 1 - "
                          f"(pure defense)  |  "
                          f"train_loss: {metrics['loss']:.4f}  |  "
                          f"train_acc: {metrics['accuracy']:.1f}%")

            # Step B: collect adapters from ALL clients
            client_adapters_dict = {
                cid: self.ul_agents[cid].get_adapters_for_aggregation()
                for cid in range(self.args.n_agents)
            }

            # Step C: scale-wise FedAvg
            budget_record = collections.defaultdict(list)
            for cid in range(self.args.n_agents):
                budget = self._client_meta[cid]['budget']
                budget_record[budget].append(cid)

            aggregated = self.scale_wise_adapter_fedavg(
                client_adapters_dict, budget_record
            )

            # Step D: inject aggregated Af back to ALL clients (only their own scale)
            for client_id in range(self.args.n_agents):
                ul_agent = self.ul_agents[client_id]
                client_budget = self._client_meta[client_id]['budget']
                if client_budget in aggregated:
                    ul_agent.inject_aggregated_af(aggregated[client_budget])
            print(f"  [Round {round_idx + 1}] Aggregation done - "
                  f"fed back to all {self.args.n_agents} clients")

        # Phase 3: distribute aggregated adapters to tester and evaluate.
        client_adapters_dict = {
            cid: self.ul_agents[cid].get_adapters_for_aggregation()
            for cid in range(self.args.n_agents)
        }
        budget_record = collections.defaultdict(list)
        for cid in range(self.args.n_agents):
            budget = self._client_meta[cid]['budget']
            budget_record[budget].append(cid)

        aggregated = self.scale_wise_adapter_fedavg(client_adapters_dict, budget_record)
        self._last_aggregated = copy.deepcopy(aggregated)
        self.distribute_aggregated_adapters(aggregated, self.fl_trainer.tester)

        # Phase 4: build inference engines for each unlearning agent.
        # This enables eval_unlearned/eval_restored to work correctly after
        # federated class unlearning, matching the single-client code path.
        for cid, ul_agent in self.ul_agents.items():
            ul_agent.run_stage4_inference(mode='unlearned')
        results = self.global_evaluate_unlearning(forget_classes)
        # Phase 4: build inference engines for each unlearning agent.

    def federated_sequential_training(self, forget_classes):
        """Forget requested classes one by one, continuing the same adapters."""
        classes = self._set_forget_classes(forget_classes)
        n_rounds = getattr(self.args, 'unlearn_rounds', 10)
        unlearn_lr = getattr(self.args, 'unlearn_lr', 0.01)
        unlearn_alpha = getattr(self.args, 'unlearn_alpha', 3.0)
        scope = getattr(self.args, 'sequential_forget_scope', 'all_seen')
        tester_snapshot = self._snapshot_agent_models(self.fl_trainer.tester)
        step_results = {}

        print(f"\n>>> Sequential Training Deletion: classes={classes}, "
              f"scope={scope}, {n_rounds} rounds per request")

        for step_idx, cls in enumerate(classes):
            active_classes = classes[:step_idx + 1] if scope == 'all_seen' else [cls]
            self._set_forget_classes(active_classes)
            print(f"\n=== Sequential Step {step_idx + 1}/{len(classes)}: "
                  f"active forget classes={active_classes} ===")

            if step_idx == 0:
                print("\n=== Phase 1: Stage 1+2 (initial request only) ===")
                self._setup_unlearning_agents_for_current_classes(
                    unlearn_lr=unlearn_lr,
                    unlearn_alpha=unlearn_alpha,
                )
            else:
                self._refresh_client_loaders_for_current_classes()
                for _, ul_agent in self.ul_agents.items():
                    if hasattr(ul_agent, '_stage3_trainer'):
                        ul_agent._stage3_trainer.rebuild_optimizer()

            self._train_current_agents_for_rounds(
                n_rounds,
                round_prefix=f"Seq Step {step_idx + 1} Round",
            )
            aggregated = self._aggregate_current_adapters()

            self._restore_agent_models(self.fl_trainer.tester, tester_snapshot)
            self.distribute_aggregated_adapters(aggregated, self.fl_trainer.tester)
            step_results[f'step_{step_idx + 1}_class_{cls}'] = (
                self.global_evaluate_unlearning(active_classes)
            )

        final_results = step_results[f'step_{len(classes)}_class_{classes[-1]}']
        final_results['Sequential_Steps'] = step_results
        return final_results

    def federated_patch_composition(self, forget_classes):
        """Train one patch per class from the same original state, then compose."""
        classes = self._set_forget_classes(forget_classes)
        snapshots = self._snapshot_all_models()
        patch_states = []
        single_results = {}

        print(f"\n>>> Patch Composition Deletion: classes={classes}, "
              f"rule={getattr(self.args, 'composition_rule', 'sum')}")

        for cls in classes:
            print(f"\n=== Independent Patch Training: class {cls} ===")
            self._restore_all_models(snapshots)
            self._set_forget_classes([cls])
            result = self.federated_class_unlearning([cls])
            single_results[f'class_{cls}'] = result
            patch_states.append(copy.deepcopy(self._last_aggregated))

        composed = self._compose_aggregated_patches(patch_states)
        self._last_composed_aggregated = copy.deepcopy(composed)

        print("\n=== Evaluating Composed Patch ===")
        self._restore_all_models(snapshots)
        self._set_forget_classes(classes)
        self.distribute_aggregated_adapters(composed, self.fl_trainer.tester)
        composed_results = self.global_evaluate_unlearning(classes)
        composed_results['Single_Patch_Results'] = single_results
        composed_results['Composition_Rule'] = getattr(
            self.args, 'composition_rule', 'sum'
        )
        return composed_results

    def federated_delete_requests(self, forget_classes=None):
        """Run single-class or multi-class deletion through one interface."""
        classes = parse_forget_classes(self.args, fallback=forget_classes)
        protocol = normalize_delete_protocol(getattr(self.args, 'delete_protocol', 'single'))
        if not classes:
            raise ValueError(
                "No forget class specified. Use --forget_class 6 or "
                "--forget_classes 6,8,9."
            )

        if protocol in ('single', 'multi_union'):
            return self.federated_class_unlearning(classes)

        if protocol == 'sequential_training':
            return self.federated_sequential_training(classes)

        if protocol == 'patch_composition':
            return self.federated_patch_composition(classes)

        if protocol == 'both':
            snapshots = self._snapshot_all_models()
            composition_results = self.federated_patch_composition(classes)
            self._restore_all_models(snapshots)
            sequential_results = self.federated_sequential_training(classes)
            comparison = copy.deepcopy(sequential_results)
            comparison['Patch_Composition_Results'] = composition_results
            comparison['Sequential_Training_Results'] = sequential_results
            return comparison

        raise ValueError(f"Unknown delete_protocol: {protocol}")
