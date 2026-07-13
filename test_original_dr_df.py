"""
Test original model on DR and DF datasets.
- DR: all classes EXCEPT class 6 (retained data after unlearning)
- DF: only class 6 (forget data)
- Full: all 10 classes
"""
import os
import sys
import pickle
import argparse
import json
import datetime

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from spikingjelly.activation_based import functional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data.fashionmnist as fm


# ---- Simple test harness (mirrors Agent.test_all logic) ----

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.acc = 0.0
        self.count = 0

    def update(self, pred, target, n=1):
        # pred: [N, 10], target: [N]
        _, pred_top1 = pred.max(1)
        correct = pred_top1.eq(target).sum().item()
        self.acc += correct
        self.count += target.size(0)


def build_model(args, device):
    import argparse
    from importlib import import_module
    module = import_module('model.' + args.model.lower())
    fractions = args.fraction_list
    model_list = []
    for net_f in fractions:
        new_args = argparse.Namespace(
            T=args.T,
            model=args.model,
            net_fraction=net_f,
            # These match config.txt: basis_fraction=0.125, n_basis=0.25
            basis_fraction=getattr(args, 'basis_fraction', 0.125),
            n_basis=getattr(args, 'n_basis', 0.25),
        )
        model_list.append(module.make_model(new_args))
    return model_list


def get_test_loader(data_dir, dataidxs=None, batch_size=128):
    """Build a test DataLoader for FashionMNIST, optionally filtered by dataidxs."""
    transform = fm.transforms.Compose([
        fm.transforms.ToTensor(),
        fm.transforms.Normalize(0.1307, 0.3081),
    ])
    ds = fm.FashionMNIST_truncated(
        root=data_dir, train=False, transform=transform, download=True, dataidxs=dataidxs
    )
    return fm.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)


def get_partition_indices(pkl_path, client_id=0):
    """Load a partition pkl and return all indices for a given client."""
    with open(pkl_path, 'rb') as f:
        partition = pickle.load(f)
    return partition[client_id]


def build_filtered_loader(data_dir, class_to_keep, batch_size=128):
    """
    Build a test loader filtered to contain only samples from `class_to_keep`.
    class_to_keep: list of class indices to INCLUDE.
    """
    # Load full test set
    transform = fm.transforms.Compose([
        fm.transforms.ToTensor(),
        fm.transforms.Normalize(0.1307, 0.3081),
    ])
    full_ds = fm.FashionMNIST_truncated(
        root=data_dir, train=False, transform=transform, download=True
    )
    all_targets = full_ds.target
    mask = np.isin(all_targets, class_to_keep)
    indices = np.where(mask)[0]
    filtered_ds = fm.FashionMNIST_truncated(
        root=data_dir, train=False, transform=transform, download=False, dataidxs=indices
    )
    return fm.DataLoader(filtered_ds, batch_size=batch_size, shuffle=False, num_workers=4)


def evaluate_model(model, loader, device, T=10):
    """Run inference. Model internally repeats input T times via unsqueeze(0).repeat(T,...).
    Output is [T, B, 10] -> average over T then compute Top-1 accuracy."""
    model.eval()
    model.to(device)
    meter = AverageMeter()
    with torch.no_grad():
        for img, label in tqdm(loader, ncols=80, desc='eval'):
            img = img.to(device)
            label = label.to(device)
            # Model forward: expects [B, 1, 28, 28], internally repeats T times
            out = model(img)           # [T, B, 10]
            out = out.mean(0)            # [B, 10]
            meter.update(out, label)
            functional.reset_net(model)
    acc = meter.acc / meter.count * 100.0 if meter.count > 0 else 0.0
    model.to('cpu')
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir_data', default='./data', type=str)
    parser.add_argument('--dir_model', default='./experiment/test/model', type=str)
    parser.add_argument('--T', default=10, type=int)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--fraction_list', type=lambda s: [float(x) for x in s.split(',')],
                        default='0.25,0.5,0.75,1.0')
    parser.add_argument('--model', default='spiking_cnn_flanc', type=str)
    parser.add_argument('--net_fraction', default=1.0, type=float)
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--log_dir', default='./logs', type=str)
    args = parser.parse_args()

    # ---- Setup logging: write to both stdout and log file ----
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(args.log_dir, f'test_original_dr_df_{timestamp}.log')
    log_file = open(log_path, 'w', encoding='utf-8')

    def log_print(*msg, **kwargs):
        text = ' '.join(str(m) for m in msg)
        print(*msg, **kwargs)
        print(text, file=log_file, flush=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    log_print(f"[{timestamp}] Starting test_original_dr_df.py")
    log_print(f"  dir_data   : {args.dir_data}")
    log_print(f"  dir_model  : {args.dir_model}")
    log_print(f"  T          : {args.T}")
    log_print(f"  device     : {device}")
    log_print(f"  fraction_list: {args.fraction_list}")
    log_print(f"  model      : {args.model}")
    log_print()

    # Build models (will load weights below)
    log_print("Building models...")
    model_list = build_model(args, device)

    # Load per-network-fraction weights
    fraction_labels = ['0.25', '0.5', '0.75', '1.0']
    for i, (model, frac_label) in enumerate(zip(model_list, fraction_labels)):
        ckpt_path = os.path.join(args.dir_model, f'model_m{i}_best.pt')
        if os.path.exists(ckpt_path):
            state_dict = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state_dict)
            log_print(f"  Loaded model_m{i} (fraction={frac_label}) from {ckpt_path}")
        else:
            log_print(f"  WARNING: {ckpt_path} not found, skipping.")

    # ---- Build test loaders ----
    log_print("\nBuilding test loaders...")
    loader_full = get_test_loader(args.dir_data)
    log_print(f"  Full test set: {len(loader_full.dataset)} samples")

    loader_dr = build_filtered_loader(args.dir_data, [c for c in range(10) if c != 6])
    log_print(f"  DR test set (no class 6): {len(loader_dr.dataset)} samples")

    loader_df = build_filtered_loader(args.dir_data, [6])
    log_print(f"  DF test set (class 6 only): {len(loader_df.dataset)} samples")

    # ---- Evaluate ----
    loaders = {
        'Full (all 10 classes)': loader_full,
        'DR  (exclude class 6)': loader_dr,
        'DF  (class 6 only)':    loader_df,
    }

    sep = "=" * 70
    header = f"{'Dataset':<25} | {'m0(0.25)':>9} | {'m1(0.5)':>9} | {'m2(0.75)':>9} | {'m3(1.0)':>9}"
    log_print(f"\n{sep}")
    log_print(header)
    log_print("-" * 70)

    results = {}
    for name, loader in loaders.items():
        results[name] = {}
        vals = []
        for i, model in enumerate(model_list):
            acc = evaluate_model(model, loader, device, T=args.T)
            results[name][fraction_labels[i]] = acc
            vals.append(f"{acc:8.2f}%")
        log_print(f"{name:<25} | {' | '.join(vals)}")

    log_print(sep)

    # ---- Summary & per-class detail ----
    log_print("\nSummary:")
    for name, res in results.items():
        log_print(f"\n  [{name}]")
        for frac, acc in res.items():
            log_print(f"    fraction={frac}: Top-1 Acc = {acc:.2f}%")

    # ---- Per-class breakdown for full test set ----
    log_print("\nPer-class accuracy (model_m3_best, full test set):")
    class_names = ['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
    model3 = model_list[3]
    model3.eval()
    class_correct = {i: 0 for i in range(10)}
    class_total   = {i: 0 for i in range(10)}
    with torch.no_grad():
        for img, label in tqdm(loader_full, ncols=80, desc='per-class eval'):
            out = model3(img).mean(0)
            pred = out.argmax(1)
            for p, t in zip(pred, label):
                class_total[t.item()] += 1
                if p.item() == t.item():
                    class_correct[t.item()] += 1
            functional.reset_net(model3)
    for c in range(10):
        acc = class_correct[c] / class_total[c] * 100 if class_total[c] > 0 else 0.0
        log_print(f"  Class {c} ({class_names[c]:<9}): {acc:5.1f}%  ({class_correct[c]}/{class_total[c]})")

    log_print(f"\nLog saved to: {log_path}")
    log_file.close()
    print(f"\n[Log saved to {log_path}]")


if __name__ == '__main__':
    main()
