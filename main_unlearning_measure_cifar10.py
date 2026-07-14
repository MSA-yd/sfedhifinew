"""
Measure Unlearning Comm & Comp for SFedHIFI-SNN on CIFAR-10.

Runs after the ORIGINAL FL checkpoint (experiment/fedavg_cifar10_iid) is ready.
Tracks: FA / RA / Global_Test_Acc / MIA / ReA + Comp / Comm

Usage:
    python main_unlearning_measure_cifar10.py --resume latest --forget_class 6 \
        --unlearn_rounds 1 --eval_mia
"""
import copy
import os
import sys
import time
import collections
import random
import argparse

import torch
import numpy as np
from spikingjelly.activation_based import functional
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from option import parser as base_parser
from unlearning.unlearning_option import get_unlearning_parser
from unlearning.mia_evaluator import MIAEvaluator
from torch.utils.data import TensorDataset
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Merge unlearning-specific args BEFORE parse_args()
ul_parser = get_unlearning_parser()
base_option_strings = {a.option_strings[0] for a in base_parser._actions if a.option_strings}
for action in ul_parser._actions:
    if action.option_strings and action.option_strings[0] not in base_option_strings:
        base_parser._add_action(action)

args = base_parser.parse_args()

import template as _tmpl
_tmpl.set_template(args)

if args.epochs == 0:
    args.epochs = 1e8
if args.pretrained and args.pretrained != 'download':
    args.n_init = 1
    args.max_iter = 1
if args.fraction_list:
    fracts = args.fraction_list.split(',')
    fracts = [float(f) for f in fracts]
    args.fraction_list = fracts
if args.tucker_epochs is None:
    import numpy as np
    args.tucker_epochs = int(np.round(0.45 * args.epochs))

random.seed(0)
torch.manual_seed(args.seed)
np.random.seed(0)
if not args.cpu:
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True

import utility
from data import Data
import model as Model
from loss import Loss
from trainer_FL import Trainer
from model.agent_federation import Agent
from unlearning.unlearning_trainer import (
    UnlearningTrainer,
    compute_aggregated_adapter_resource_stats,
    compute_adapter_resource_stats,
    get_peak_gpu_memory_mb,
    parse_forget_classes,
    sync_forget_class_args,
    print_adapter_resource_stats,
    reset_peak_gpu_memory,
)
from unlearning.experiment_tracker import ExperimentTracker


# CIFAR-10 global forget-class loaders
def get_global_forget_loaders(args, forget_class):
    """Build global train/test loaders for the forget class, used by ReA."""
    from torchvision import transforms
    from data import cifar10

    norm_mean = [x / 255.0 for x in [125.3, 123.0, 113.9]]
    norm_std  = [x / 255.0 for x in [63.0, 62.1, 66.7]]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    full_train = cifar10.CIFAR10_truncated(
        root=args.dir_data, train=True, transform=transform, download=True)
    mask_train = np.isin(full_train.target, [forget_class])
    idx_train = np.where(mask_train)[0]
    ds_train = cifar10.CIFAR10_truncated(
        root=args.dir_data, train=True, transform=transform, download=False, dataidxs=idx_train)
    loader_train = torch.utils.data.DataLoader(
        ds_train, batch_size=args.batch_size, shuffle=True, num_workers=0)

    full_test = cifar10.CIFAR10_truncated(
        root=args.dir_data, train=False, transform=transform, download=True)
    mask_test = np.isin(full_test.target, [forget_class])
    idx_test = np.where(mask_test)[0]
    ds_test = cifar10.CIFAR10_truncated(
        root=args.dir_data, train=False, transform=transform, download=False, dataidxs=idx_test)
    loader_test = torch.utils.data.DataLoader(
        ds_test, batch_size=args.batch_size, shuffle=False, num_workers=0)

    return loader_train, loader_test


# Relearning Attack
def relearning_attack(model, train_loader, test_loader, device, epochs=5):
    """Run relearning attack and return ReA accuracy for each epoch."""
    attack_model = copy.deepcopy(model).to(device)
    functional.reset_net(attack_model)
    optimizer = torch.optim.SGD(attack_model.parameters(), lr=0.005, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    rea_scores = []
    print(f"\n>>> Relearning Attack ({epochs} epochs)...")

    for epoch in range(epochs):
        attack_model.train()
        for img, label in train_loader:
            img, label = img.to(device), label.to(device)
            optimizer.zero_grad()
            out = attack_model(img)
            if out.dim() == 3:
                out = out.mean(0)
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()
            functional.reset_net(attack_model)

        attack_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for img, label in test_loader:
                img, label = img.to(device), label.to(device)
                out = attack_model(img)
                if out.dim() == 3:
                    out = out.mean(0)
                pred = out.argmax(dim=1)
                correct += (pred == label).sum().item()
                total += label.size(0)
                functional.reset_net(attack_model)

        rea_acc = (correct / total) * 100.0
        rea_scores.append(rea_acc)
        print(f"    [Relearning] Epoch {epoch+1}/{epochs} | ReA: {rea_acc:.2f}%")

    return rea_scores


# Adapter communication size
def compute_adapter_comm_mb(ul_agent):
    total_mb = 0.0
    adapters = ul_agent.get_adapters_for_aggregation()
    for fb_name, Af in adapters.items():
        total_mb += Af.numel() * Af.element_size() / 1e6
    return total_mb


# CIFAR-10 test loaders for retrain-oracle evaluation
def get_retrain_test_loaders(data_dir, forget_class, batch_size):
    from torchvision import transforms
    from data import cifar10

    norm_mean = [x / 255.0 for x in [125.3, 123.0, 113.9]]
    norm_std  = [x / 255.0 for x in [63.0, 62.1, 66.7]]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    full_ds = cifar10.CIFAR10_truncated(
        data_dir, train=False, transform=transform, download=False)
    full_targets = np.array(full_ds.target)

    # Full test set
    ds_full = cifar10.CIFAR10_truncated(
        data_dir, train=False, transform=transform, download=False)
    loader_full = torch.utils.data.DataLoader(
        ds_full, batch_size=batch_size, shuffle=False, num_workers=0)

    # Retain classes (exclude forget)
    dr_classes = [c for c in range(10) if c != forget_class]
    dr_idx = np.where(np.isin(full_targets, dr_classes))[0]
    ds_dr = cifar10.CIFAR10_truncated(
        data_dir, train=False, transform=transform, download=False, dataidxs=dr_idx)
    loader_dr = torch.utils.data.DataLoader(
        ds_dr, batch_size=batch_size, shuffle=False, num_workers=0)

    # Forget class only
    df_idx = np.where(full_targets == forget_class)[0]
    ds_df = cifar10.CIFAR10_truncated(
        data_dir, train=False, transform=transform, download=False, dataidxs=df_idx)
    loader_df = torch.utils.data.DataLoader(
        ds_df, batch_size=batch_size, shuffle=False, num_workers=0)

    return loader_full, loader_dr, loader_df


def get_retrain_train_loaders(data_dir, forget_class, batch_size):
    from torchvision import transforms
    from data import cifar10

    norm_mean = [x / 255.0 for x in [125.3, 123.0, 113.9]]
    norm_std  = [x / 255.0 for x in [63.0, 62.1, 66.7]]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    # Forget class train set
    full_train = cifar10.CIFAR10_truncated(
        root=data_dir, train=True, transform=transform, download=False)
    mask_train = np.isin(full_train.target, [forget_class])
    idx_train = np.where(mask_train)[0]
    ds_train = cifar10.CIFAR10_truncated(
        root=data_dir, train=True, transform=transform, download=False, dataidxs=idx_train)
    loader_train = torch.utils.data.DataLoader(
        ds_train, batch_size=batch_size, shuffle=True, num_workers=0)

    # Retain classes train set
    dr_classes = [c for c in range(10) if c != forget_class]
    dr_mask = np.isin(full_train.target, dr_classes)
    dr_idx = np.where(dr_mask)[0]
    ds_dr = cifar10.CIFAR10_truncated(
        root=data_dir, train=True, transform=transform, download=False, dataidxs=dr_idx)
    loader_dr = torch.utils.data.DataLoader(
        ds_dr, batch_size=batch_size, shuffle=False, num_workers=0)

    return loader_train, loader_dr


class _AverageMeter:
    def __init__(self):
        self.correct, self.total = 0, 0
    def reset(self):
        self.correct, self.total = 0, 0
    def update(self, out, label):
        _, top1 = out.max(1)
        self.correct += top1.eq(label).sum().item()
        self.total += label.size(0)
    @property
    def acc(self):
        return 0.0 if self.total == 0 else self.correct / self.total * 100.0


def _eval_model(model, loader, device, T=10):
    meter = _AverageMeter()
    meter.reset()
    model.eval()
    with torch.no_grad():
        for img, label in loader:
            img = img.to(device)
            out = model(img)
            if out.dim() == 3:
                out = out.mean(0)
            meter.update(out, label.to(device))
            functional.reset_net(model)
    return meter.acc


# Retrain oracle accuracy: DR / DF / Full
def evaluate_retrain_oracle(model, data_dir, forget_class, device, T=10, batch_size=128):
    loader_full, loader_dr, loader_df = get_retrain_test_loaders(
        data_dir, forget_class, batch_size)
    full_acc = _eval_model(model, loader_full, device, T)
    dr_acc    = _eval_model(model, loader_dr,    device, T)
    df_acc    = _eval_model(model, loader_df,     device, T)
    return {
        'Full_Acc': full_acc,
        'DR_Acc':   dr_acc,
        'DF_Acc':   df_acc,
    }


# Distance ratio: ||f(D_f)|| / ||f(D_r)||
def compute_distance_ratio(model, data_dir, forget_class, device, T=10, batch_size=128):
    _, loader_dr = get_retrain_train_loaders(
        data_dir, forget_class, batch_size)
    loader_train_f, _ = get_global_forget_loaders(
        argparse.Namespace(dir_data=data_dir, batch_size=batch_size), forget_class)

    model.eval()

    def _collect(loader, desc):
        out_list = []
        with torch.no_grad():
            for img, _ in tqdm(loader, ncols=80, desc=desc):
                img = img.to(device)
                functional.reset_net(model)
                out = model(img)
                if out.dim() == 3:
                    out = out.mean(0)
                out_list.append(out.cpu())
        return torch.cat(out_list, dim=0)

    logits_f = _collect(loader_train_f, 'D_f')
    logits_r = _collect(loader_dr,      'D_r')

    max_f = logits_f.max(dim=1).values.numpy()
    max_r = logits_r.max(dim=1).values.numpy()
    mean_f = float(max_f.mean())
    mean_r = float(max_r.mean())
    ratio  = mean_f / mean_r if mean_r != 0 else float('inf')
    return ratio, mean_f, mean_r


# MIA on retrain oracle (FCNet, CVPR protocol)
class _FCNet(nn.Module):
    def __init__(self, num_classes=10, dim_hidden=32):
        super().__init__()
        self.fc1 = nn.Linear(num_classes, dim_hidden)
        self.fc2 = nn.Linear(dim_hidden, dim_hidden)
        self.fc3 = nn.Linear(dim_hidden, 2)

    def forward(self, x):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


def _reduce_majority(x, y, classes):
    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]
    if len(idx_0) == 0 or len(idx_1) == 0:
        return x, y, classes
    keep, drop = (idx_0, idx_1) if len(idx_0) <= len(idx_1) else (idx_1, idx_0)
    keep = np.concatenate([keep, np.random.choice(drop, len(keep), replace=False)])
    perm = np.random.permutation(len(keep))
    return x[keep[perm]], y[keep[perm]], classes[keep[perm]]


def _get_model_logits(model, loader, device, T=10):
    model.eval()
    all_out, all_lab = [], []
    with torch.no_grad():
        for img, label in tqdm(loader, ncols=80, desc='Extracting logits'):
            img = img.to(device)
            functional.reset_net(model)
            out = model(img)
            if out.dim() == 3:
                out = out.mean(0)
            all_out.append(out.cpu())
            all_lab.append(label)
    return torch.cat(all_out, dim=0).numpy(), torch.cat(all_lab, dim=0).numpy()


def run_mia_retrain(model, data_dir, forget_class, device, T=10, batch_size=128, mia_epochs=30):
    loader_train_f, _ = get_global_forget_loaders(
        argparse.Namespace(dir_data=data_dir, batch_size=batch_size), forget_class)
    _, loader_dr = get_retrain_train_loaders(data_dir, forget_class, batch_size)

    print("  Extracting logits from forget-class train set ...")
    out_tr, lab_tr = _get_model_logits(model, loader_train_f, device, T)
    print("  Extracting logits from retain-class train set ...")
    out_te, lab_te = _get_model_logits(model, loader_dr, device, T)

    target_x = np.concatenate([out_tr, out_te], axis=0)
    target_y = np.ones(len(target_x))
    target_y[np.concatenate([lab_tr, lab_te]) == forget_class] = 0
    target_classes = np.concatenate([lab_tr, lab_te])

    print(f"  Total samples: {len(target_x)}, forget(y=0)={int((target_y==0).sum())}, "
          f"retain(y=1)={int((target_y==1).sum())}")

    bal_x, bal_y, bal_classes = _reduce_majority(target_x, target_y, target_classes)
    print(f"  After 1:1 balance: {len(bal_x)}")

    tr_x, te_x, tr_y, te_y, tr_c, te_c = train_test_split(
        bal_x, bal_y, bal_classes, test_size=0.5, random_state=42, stratify=bal_classes)

    attack_model = _FCNet(num_classes=10).to(device)
    optimizer = torch.optim.SGD(attack_model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    attack_ds = TensorDataset(
        torch.tensor(tr_x, dtype=torch.float32),
        torch.tensor(tr_y, dtype=torch.long),
    )
    attack_loader = torch.utils.data.DataLoader(attack_ds, batch_size=batch_size, shuffle=True)

    attack_model.train()
    for epoch in range(mia_epochs):
        for bx, by in attack_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(attack_model(bx), by)
            loss.backward()
            optimizer.step()

    attack_model.eval()
    with torch.no_grad():
        logits = attack_model(torch.tensor(te_x, dtype=torch.float32).to(device))
        pred = logits.argmax(1).cpu().numpy()

    overall_acc = accuracy_score(te_y, pred)

    per_class = {}
    for c in range(10):
        mask = te_c == c
        if mask.sum() == 0:
            per_class[c] = 0.0
        else:
            cx = torch.tensor(te_x[mask], dtype=torch.float32).to(device)
            cp = attack_model(cx).argmax(1).cpu().numpy()
            per_class[c] = accuracy_score(te_y[mask], cp)

    return overall_acc, per_class


# ReA on retrain oracle
def run_rea_retrain(model, data_dir, forget_class, device, T=10,
                    rea_epochs=20, rea_lr=0.1, batch_size=128):
    """
    ReA: fine-tune the retrained-oracle model on forget-class data,
    then measure forget-class accuracy. A successful unlearning method
    should make it HARD to re-learn (ReA stays low).
    """
    loader_train, loader_test = get_global_forget_loaders(
        argparse.Namespace(dir_data=data_dir, batch_size=batch_size), forget_class)

    functional.reset_net(model)   # clear stale v states before first forward
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=rea_lr, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

# ReA on retrain oracle
    rea_scores = []
    for epoch in range(rea_epochs):
        model.train()
        for img, label in loader_train:
            img, label = img.to(device), label.to(device)
            optimizer.zero_grad()
            out = model(img)
            if out.dim() == 3:
                out = out.mean(0)
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()
            functional.reset_net(model)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for img, label in loader_test:
                img, label = img.to(device), label.to(device)
                out = model(img)
                if out.dim() == 3:
                    out = out.mean(0)
                pred = out.argmax(dim=1)
                correct += (pred == label).sum().item()
                total += label.size(0)
                functional.reset_net(model)

        rea_acc = (correct / total) * 100.0 if total > 0 else 0.0
        rea_scores.append(rea_acc)
        print(f"    Epoch {epoch+1:2d}/{rea_epochs} | ReA Acc: {rea_acc:.2f}%")

    return rea_scores


# Main entry
def main():
    tracker = ExperimentTracker.from_args(args, dataset='cifar10')
    exit_code = 0
    try:
        _run_main(tracker)
    except Exception:
        exit_code = 1
        raise
    finally:
        tracker.finish(exit_code)


def _run_main(tracker):
    device = torch.device('cpu' if args.cpu else 'cuda')

    print("=" * 60)
    print("SFedHIFI SNN - Unlearning Comm & Comp Measurement (CIFAR-10)")
    print(f"  Forget class   : {getattr(args, 'forget_class', 'N/A')}")
    print(f"  Forget classes : {getattr(args, 'forget_classes', '') or '(single-class mode)'}")
    print(f"  Delete protocol: {getattr(args, 'delete_protocol', 'single')}")
    print(f"  FL checkpoint  : {getattr(args, 'ckpt_dir', 'N/A')}  (ORIGINAL FL, not retrain)")
    print(f"  Unlearn rounds : {getattr(args, 'unlearn_rounds', 10)}")
    print(f"  Unlearn epochs : {getattr(args, 'unlearn_epochs', 10)}")
    print(f"  Adapter place  : {getattr(args, 'adapter_placement', 'filterbank_core')}")
    print(f"  Eval MIA       : {getattr(args, 'eval_mia', False)}")
    print(f"  Eval Retrain Oracle: {getattr(args, 'eval_retrain', False)}")
    print(f"  Retrain CKPT  : {getattr(args, 'retrain_ckpt', 'N/A')}")
    print("=" * 60)

    # Setup
    if args.ckpt_dir:
        args.load = args.ckpt_dir
        args.save = ''
    checkpoint = utility.checkpoint(args)
    ckpt_model_dir = args.ckpt_dir if args.ckpt_dir else checkpoint.dir
    if getattr(args, 'run_dir', ''):
        checkpoint.dir = args.run_dir
    elif args.ckpt_dir:
        checkpoint.dir = args.ckpt_dir
    os.makedirs(checkpoint.dir, exist_ok=True)
    if getattr(checkpoint, 'log_file', None):
        checkpoint.log_file.close()
    checkpoint.log_file = open(os.path.join(checkpoint.dir, 'log.txt'), 'a')
    checkpoint.write_log(str(args))

    loader = Data(args)
    print(f"Data: train={len(loader.loader_train.dataset)}, "
          f"test={len(loader.loader_test.dataset)}, "
          f"n_agents={args.n_agents}")

    agent_list = [
        Agent(args, checkpoint, my_id)
        for my_id in range(args.n_agents)
    ]
    tester = Agent(args, checkpoint, args.n_agents)
    agent_list.append(tester)

    for agent in agent_list:
        agent.make_loss_all(Loss)
    tester.make_loss_all(Loss)

    _saved_load = args.load
    args.load = ''
    fl_trainer = Trainer(args, loader, agent_list, checkpoint)
    args.load = _saved_load

    # Load FL checkpoint
    if args.resume:
        print(f"\n>>> Loading FL checkpoint from {args.resume} ...")
        for agent in agent_list:
            agent.load_all(
                ckpt_model_dir,
                pretrained='',
                load='checkpoint',
                resume=args.resume,
                cpu=args.cpu
            )
        print("Checkpoint loaded.")

    # Backup pure original FL models for shadow training (MIA)
    print("\n>>> Backing up pure original FL models for MIA shadow training ...")
    pure_original_models = {
        cid: [copy.deepcopy(m).cpu()
              for m in agent_list[cid].model_list]
        for cid in range(args.n_agents)
    }
    print(f"    Saved {args.n_agents} clients x {len(pure_original_models[0])} model(s) each")

    ul_trainer = UnlearningTrainer(fl_trainer, args)

    forget_classes = parse_forget_classes(args)
    if not forget_classes:
        raise ValueError("Specify --forget_class 6 or --forget_classes 6,8,9.")
    sync_forget_class_args(args, forget_classes)
    forget_class = forget_classes[0]
    n_rounds = getattr(args, 'unlearn_rounds', 10)

    print(f"\n{'='*60}")
    print(f"  Federated Class Unlearning (CIFAR-10): forget_classes={forget_classes}")
    print(f"{'='*60}")

    reset_peak_gpu_memory()
    protocol = getattr(args, 'delete_protocol', 'single')
    if protocol in ('sequential_training', 'patch_composition', 'both'):
        protocol_start = time.time()
        results = ul_trainer.federated_delete_requests(forget_classes)
        protocol_time = time.time() - protocol_start
        peak_gpu_mem_mb = get_peak_gpu_memory_mb()
        ref_ul_agent = next(iter(ul_trainer.ul_agents.values()), None)
        resource_stats = compute_adapter_resource_stats(ref_ul_agent)
        if resource_stats['adapter_params_dense'] == 0:
            aggregated_ref = (
                getattr(ul_trainer, '_last_composed_aggregated', None)
                or getattr(ul_trainer, '_last_aggregated', None)
            )
            max_fraction = max(tester.fractions)
            reference_model = tester.model_list[tester.budget_to_model(max_fraction)]
            resource_stats = compute_aggregated_adapter_resource_stats(
                aggregated_ref,
                reference_model=reference_model,
            )
        protocol_rounds = n_rounds * len(forget_classes)
        if protocol == 'both':
            protocol_rounds *= 2
        adapter_mb = resource_stats['adapter_size_dense_mb']
        comm_round_mb = adapter_mb * args.n_agents * 2
        comm_total_mb = comm_round_mb * protocol_rounds
        wall_clock_per_round = (
            protocol_time / protocol_rounds if protocol_rounds > 0 else 0.0
        )
        print("\n=== Delete Protocol Results (CIFAR-10) ===")
        for key, value in results.items():
            if isinstance(value, (int, float)):
                print(f"  {key}: {value}")
        print("\n=== Resource / Efficiency Summary (CIFAR-10) ===")
        print_adapter_resource_stats(resource_stats)
        print(f"  Comm/round:             {comm_round_mb:.4f} MB")
        print(f"  Total Comm approx:      {comm_total_mb:.4f} MB")
        print(f"  Wall-clock total:       {protocol_time:.2f} s")
        print(f"  Wall-clock/round approx:{wall_clock_per_round:.2f} s")
        print(f"  GPU memory peak:        {peak_gpu_mem_mb:.2f} MB")
        protocol_results_path = os.path.join(
            checkpoint.dir, 'unlearning_resource_protocol_cifar10.txt'
        )
        with open(protocol_results_path, 'w') as f:
            f.write(f"Delete_protocol = {protocol}\n")
            f.write(f"Forget_classes = {forget_classes}\n")
            f.write(f"Protocol_rounds_approx = {protocol_rounds}\n")
            f.write(f"Comm_per_round_mb = {comm_round_mb:.6f}\n")
            f.write(f"Comm_total_approx_mb = {comm_total_mb:.6f}\n")
            f.write(f"Wall_clock_total_s = {protocol_time:.6f}\n")
            f.write(f"Wall_clock_per_round_approx_s = {wall_clock_per_round:.6f}\n")
            f.write(f"GPU_memory_peak_mb = {peak_gpu_mem_mb:.6f}\n")
            for key, value in resource_stats.items():
                f.write(f"{key} = {value}\n")
            for key, value in results.items():
                if isinstance(value, (int, float)):
                    f.write(f"{key} = {value}\n")
        print(f"  Protocol resource file: {protocol_results_path}")
        tracker.log_protocol_results(
            results,
            protocol_time=protocol_time,
            comm_total_mb=comm_total_mb,
            peak_gpu_mem_mb=peak_gpu_mem_mb,
            resource_stats=resource_stats,
        )
        return

    # Phase 1: Stage 1 + Stage 2 (once per client)
    print("\n=== Phase 1: Stage 1+2 (once per client) ===")

    stage12_start = time.time()
    for client_id in range(args.n_agents):
        D_f_idx, D_r_idx = ul_trainer._split_client_data(client_id)
        has_df = len(D_f_idx) > 0

        if has_df:
            forget_loader = ul_trainer._make_subset_loader(client_id, D_f_idx)
        else:
            forget_loader = None
        retain_loader = ul_trainer._make_subset_loader(client_id, D_r_idx)

        agent = fl_trainer.agent_list[client_id]
        ul_agent = ul_trainer.ul_agents.get(client_id)
        if ul_agent is None:
            ul_agent = ul_trainer.ul_agents.setdefault(
                client_id,
                __import__('unlearning.agent_unlearning',
                           fromlist=['SFedHIFIUnlearningAgent']
                          ).SFedHIFIUnlearningAgent(agent, args)
            )
        ul_agent.device = fl_trainer.device
        budget = max(agent.fractions)

        if has_df:
            ul_agent.run_stage1(
                forget_loader=forget_loader,
                budget=budget,
                eta=getattr(args, 'eta', 0.99),
            )
        ul_agent.run_stage2(budget=budget)
        ul_agent.init_stage3(
            retain_loader=retain_loader,
            forget_loader=forget_loader,
            budget=budget,
            unlearn_lr=getattr(args, 'unlearn_lr', 0.01),
            unlearn_alpha=getattr(args, 'unlearn_alpha', 3.0),
        )
        ul_trainer._client_meta[client_id] = {
            'has_df': has_df,
            'budget': budget,
            'forget_loader': forget_loader,
            'retain_loader': retain_loader,
        }
        print(f"  Client {client_id}: Stage 1+2 done (has_df={has_df})")

    stage12_time = time.time() - stage12_start

    # Comm reference
    ref_ul_agent = ul_trainer.ul_agents.get(0)
    resource_stats = compute_adapter_resource_stats(ref_ul_agent)
    adapter_mb = compute_adapter_comm_mb(ref_ul_agent) if ref_ul_agent else 0.0
    if ref_ul_agent:
        adapter_mb = resource_stats['adapter_size_dense_mb']
    comm_per_round_mb = adapter_mb * 2
    print(f"\n  [Comm Reference] Adapter size: {adapter_mb:.4f} MB/round "
          f"(bidirectional: {comm_per_round_mb:.4f} MB/round)")
    print("\n  [Resource Reference] Adapter / trainable parameter footprint")
    print_adapter_resource_stats(resource_stats)

    # Phase 2: Stage 3 rounds with timing
    print(f"\n=== Phase 2: {n_rounds} rounds of Stage 3 + aggregation ===")

    comm_upload_mb   = adapter_mb * args.n_agents
    comm_download_mb = adapter_mb * args.n_agents
    comm_total_mb    = adapter_mb * args.n_agents * 2

    comp_per_round_s   = []
    comm_cumulative_mb  = 0.0
    comp_cumulative_s   = 0.0

    for round_idx in range(n_rounds):
        print(f"\n  Round {round_idx + 1}/{n_rounds}")
        round_start = time.time()

        client_times = []
        for client_id in range(args.n_agents):
            meta = ul_trainer._client_meta[client_id]
            ul_agent = ul_trainer.ul_agents[client_id]

            ep_start = time.time()
            ul_agent.run_stage3_one_epoch(
                retain_loader=meta['retain_loader'],
                forget_loader=meta['forget_loader'],
                epoch=round_idx,
            )
            ep_time = time.time() - ep_start
            client_times.append(ep_time)

            if meta['has_df']:
                fa, ra = ul_agent.eval_stage3(
                    meta['retain_loader'], meta['forget_loader'])
                print(f"    [Client {client_id}] ep_time={ep_time:.2f}s, "
                      f"D_f={fa:.2f}%, D_r={ra:.2f}%")
            else:
                print(f"    [Client {client_id}] ep_time={ep_time:.2f}s (pure defense)")

        round_comp_s = max(client_times)
        comp_per_round_s.append(round_comp_s)
        comp_cumulative_s += round_comp_s

        # Aggregation
        agg_start = time.time()
        client_adapters_dict = {
            cid: ul_trainer.ul_agents[cid].get_adapters_for_aggregation()
            for cid in range(args.n_agents)
        }
        budget_record = collections.defaultdict(list)
        for cid in range(args.n_agents):
            budget = ul_trainer._client_meta[cid]['budget']
            budget_record[budget].append(cid)

        aggregated = ul_trainer.scale_wise_adapter_fedavg(
            client_adapters_dict, budget_record)
        for client_id in range(args.n_agents):
            ul_agent = ul_trainer.ul_agents[client_id]
            client_budget = ul_trainer._client_meta[client_id]['budget']
            if client_budget in aggregated:
                ul_agent.inject_aggregated_af(aggregated[client_budget])
        agg_time = time.time() - agg_start

        comm_cumulative_mb += comm_total_mb

        round_total = time.time() - round_start
        print(f"    [Round Summary] Comp={round_comp_s:.3f}s, "
              f"Agg={agg_time:.3f}s, Comm={comm_total_mb:.4f} MB, "
              f"Total={round_total:.3f}s")
        tracker.log_round(
            round_idx,
            comp_s=round_comp_s,
            comm_mb=comm_total_mb,
            wall_clock_s=round_total,
            agg_s=agg_time,
        )

    # Phase 3: Distribute aggregated adapters to tester and evaluate
    # Phase 3: Distribute aggregated adapters to tester and evaluate

    final_agg_start = time.time()
    client_adapters_dict = {
        cid: ul_trainer.ul_agents[cid].get_adapters_for_aggregation()
        for cid in range(args.n_agents)
    }
    budget_record = collections.defaultdict(list)
    for cid in range(args.n_agents):
        budget = ul_trainer._client_meta[cid]['budget']
        budget_record[budget].append(cid)

    aggregated = ul_trainer.scale_wise_adapter_fedavg(
        client_adapters_dict, budget_record)
    ul_trainer.distribute_aggregated_adapters(aggregated, fl_trainer.tester)

    for cid, ul_agent in ul_trainer.ul_agents.items():
        ul_agent.run_stage4_inference(mode='unlearned')

    eval_results = ul_trainer.global_evaluate_unlearning(forget_classes)
    final_agg_time = time.time() - final_agg_start
    peak_gpu_mem_mb = get_peak_gpu_memory_mb()

    # Phase 4: MIA Evaluation
    if (getattr(args, 'eval_mia', False) or os.environ.get('RUN_MIA', '') == '1') and len(forget_classes) > 1:
        print("[MIA/ReA] Skipped: current CIFAR helper expects one forget class; "
              f"received {forget_classes}.")
        eval_results['MIA_Accuracy'] = None
        eval_results['ReA_Scores'] = None
    elif getattr(args, 'eval_mia', False) or os.environ.get('RUN_MIA', '') == '1':
        print(f"\n{'='*60}")
        print(f"  Phase 4: MIA Evaluation")
        print(f"{'='*60}")

        save_dir = os.path.join(args.dir_save, 'test_unlearned')
        os.makedirs(save_dir, exist_ok=True)
        checkpoint.dir = save_dir

        mia_client_id = getattr(args, 'mia_client_id', 0)
        ul_agent = ul_trainer.ul_agents.get(mia_client_id)
        mia_eval = MIAEvaluator(
            fl_trainer=fl_trainer,
            tester=tester,
            loader=loader,
            ul_trainer=ul_trainer,
            args=args,
            ul_agent=ul_agent,
            original_models=pure_original_models[mia_client_id],
            n_shadow=getattr(args, 'n_shadow', 3),
            n_epochs_attack=getattr(args, 'n_epochs_attack', 30),
            client_id=mia_client_id,
        )
        mia_results = mia_eval.run()
        eval_results['MIA_Accuracy'] = mia_results['MIA_Accuracy']

        # ReA attack
        print(f"\n{'='*60}")
        print(f"  Phase 5: Relearning Attack (ReA)")
        print(f"{'='*60}")

        target_model = tester.model_list[tester.budget_to_model(max(tester.fractions))]
        fg_train_loader, fg_test_loader = get_global_forget_loaders(args, forget_class)
        rea_epochs = getattr(args, 'rea_epochs', 20)
        rea_scores = relearning_attack(
            target_model, fg_train_loader, fg_test_loader,
            fl_trainer.device, epochs=rea_epochs)
        eval_results['ReA_Scores'] = rea_scores
    else:
        eval_results['MIA_Accuracy'] = None
        eval_results['ReA_Scores'] = None

    # Final summary
    total_comp = stage12_time + comp_cumulative_s + final_agg_time
    wall_clock_avg_s = (
        sum(comp_per_round_s) / len(comp_per_round_s)
        if comp_per_round_s else 0.0
    )
    wall_clock_max_s = max(comp_per_round_s) if comp_per_round_s else 0.0

    print(f"\n{'='*60}")
    print(f"  Unlearning Comm & Comp Measurement Results (CIFAR-10)")
    print(f"{'='*60}")
    print(f"  -- Resource Footprint --")
    print_adapter_resource_stats(resource_stats)
    print(f"  GPU memory peak:        {peak_gpu_mem_mb:.2f} MB")
    print(f"  -- Computation (Comp) --")
    print(f"  Stage 1+2 (sequential): {stage12_time:.2f} s")
    print(f"  Stage 3 per round:      {comp_per_round_s}")
    print(f"  Wall-clock/round avg:   {wall_clock_avg_s:.2f} s")
    print(f"  Wall-clock/round max:   {wall_clock_max_s:.2f} s")
    print(f"  Stage 3 total:          {comp_cumulative_s:.2f} s")
    print(f"  Aggregation:            {final_agg_time:.2f} s")
    print(f"  Total Comp:             {total_comp:.2f} s")
    print(f"  -- Communication (Comm) --")
    print(f"  Adapter size:    {adapter_mb:.4f} MB")
    print(f"  Comm/round:     {comm_total_mb:.4f} MB")
    print(f"  Total Comm:     {comm_cumulative_mb:.4f} MB ({n_rounds} rounds)")
    print(f"  -- Unlearning Quality --")
    print(f"  FA (Forget Acc):       {eval_results['FA']:.2f}%")
    print(f"  RA (Retain Acc):      {eval_results['RA']:.2f}%")
    print(f"  Global Test Acc:       {eval_results['Global_Test_Acc']:.2f}%")
    if eval_results['MIA_Accuracy'] is not None:
        print(f"  MIA Accuracy:         {eval_results['MIA_Accuracy']:.2%}  (random: 50.00%)")
    if eval_results['ReA_Scores']:
        last_rea = eval_results['ReA_Scores'][-1]
        print(f"  ReA (last epoch):     {last_rea:.2f}%")
    print(f"{'='*60}")
    print(f"\n  Comp_Ulearn = {total_comp:.2f} s")
    print(f"  Comm_Ulearn = {comm_cumulative_mb:.4f} MB")

    tracker.log_final(
        eval_results,
        total_comp=total_comp,
        comm_cumulative_mb=comm_cumulative_mb,
        peak_gpu_mem_mb=peak_gpu_mem_mb,
        resource_stats=resource_stats,
        extra={
            "final/Wall_clock_per_round_avg_s": wall_clock_avg_s,
            "final/Stage12_time_s": stage12_time,
        },
    )

    # Save to file
    results_path = os.path.join(checkpoint.dir, 'unlearning_comm_comp_cifar10.txt')
    with open(results_path, 'w') as f:
        f.write(f"Comp_Ulearn (s) = {total_comp:.4f}\n")
        f.write(f"Comm_Ulearn (MB) = {comm_cumulative_mb:.4f}\n")
        f.write(f"Stage12_time (s) = {stage12_time:.4f}\n")
        f.write(f"Comp_per_round (s) = {comp_per_round_s}\n")
        f.write(f"Wall_clock_per_round_avg (s) = {wall_clock_avg_s:.4f}\n")
        f.write(f"Wall_clock_per_round_max (s) = {wall_clock_max_s:.4f}\n")
        f.write(f"Comp_cumulative (s) = {comp_cumulative_s:.4f}\n")
        f.write(f"Aggregation_time (s) = {final_agg_time:.4f}\n")
        f.write(f"Adapter_mb_per_round (MB) = {comm_total_mb:.4f}\n")
        f.write(f"Full_model_params = {resource_stats['full_model_params']}\n")
        f.write(f"Full_model_size_mb = {resource_stats['full_model_size_mb']:.6f}\n")
        f.write(f"Adapter_layers = {resource_stats['adapter_layers']}\n")
        f.write(f"Adapter_params_dense = {resource_stats['adapter_params_dense']}\n")
        f.write(f"Adapter_params_active = {resource_stats['adapter_params_active']}\n")
        f.write(f"Adapter_size_dense_mb = {resource_stats['adapter_size_dense_mb']:.6f}\n")
        f.write(f"Adapter_size_active_mb = {resource_stats['adapter_size_active_mb']:.6f}\n")
        f.write(f"Trainable_param_ratio = {resource_stats['trainable_param_ratio']:.10f}\n")
        f.write(f"Active_param_ratio = {resource_stats['active_param_ratio']:.10f}\n")
        f.write(f"Adapter_sparsity = {resource_stats['adapter_sparsity']:.10f}\n")
        f.write(f"GPU_memory_peak_mb = {peak_gpu_mem_mb:.4f}\n")
        f.write(f"n_rounds = {n_rounds}\n")
        f.write(f"n_agents = {args.n_agents}\n")
        f.write(f"FA = {eval_results['FA']:.4f}\n")
        f.write(f"RA = {eval_results['RA']:.4f}\n")
        f.write(f"Global_Test_Acc = {eval_results['Global_Test_Acc']:.4f}\n")
        if eval_results['MIA_Accuracy'] is not None:
            f.write(f"MIA_Accuracy = {eval_results['MIA_Accuracy']:.4f}\n")
        if eval_results['ReA_Scores']:
            f.write(f"ReA_Scores = {eval_results['ReA_Scores']}\n")
    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()

