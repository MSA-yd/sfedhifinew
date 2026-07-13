"""
test_original_all_metrics_fashionmnist.py
Evaluate the ORIGINAL (pre-unlearning) FashionMNIST model from experiment/test/.
Reports:
  1. DF / DR / Full  Top-1 accuracy  (FA, RA, Full)
  2. MIA  (CVPR FCNet protocol, adapted for 10 classes)
  3. Relearning Attack  (ReA, adapted for FashionMNIST)

Usage:
    python test_original_all_metrics_fashionmnist.py \\
        --dir_model ./experiment/test/model \\
        --dir_data  ./data \\
        --forget_class 6 \\
        --batch_size 128 \\
        --T 10
"""
import os
import sys
import datetime
import random
import argparse
import pickle

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data.fashionmnist as fm
from spikingjelly.activation_based import functional


# ─────────────────────────────────────────────────────────────────────────────
# FashionMNIST class names
# ─────────────────────────────────────────────────────────────────────────────
FM_CLASSES = [
    'T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot',
]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_model(args, device):
    from importlib import import_module
    module = import_module('model.' + args.model.lower())
    new_args = argparse.Namespace(
        T=args.T,
        model=args.model,
        net_fraction=1.0,
        basis_fraction=getattr(args, 'basis_fraction', 0.125),
        n_basis=getattr(args, 'n_basis', 0.25),
    )
    return module.make_model(new_args)


class AverageMeter:
    def __init__(self):
        self.correct = 0
        self.total = 0

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, pred, target, n=1):
        _, top1 = pred.max(1)
        self.correct += top1.eq(target).sum().item()
        self.total += target.size(0)

    @property
    def acc(self):
        return 0.0 if self.total == 0 else self.correct / self.total * 100.0


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DF / DR / Full  accuracy
# ─────────────────────────────────────────────────────────────────────────────

def get_fm_transform():
    return fm.transforms.Compose([
        fm.transforms.ToTensor(),
        fm.transforms.Normalize(0.1307, 0.3081),
    ])


def get_test_loader(data_dir, dataidxs=None, batch_size=128):
    transform = get_fm_transform()
    ds = fm.FashionMNIST_truncated(
        root=data_dir, train=False, transform=transform,
        download=True, dataidxs=dataidxs,
    )
    return fm.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)


def build_filtered_loader(data_dir, classes_to_keep, batch_size=128):
    transform = get_fm_transform()
    full_ds = fm.FashionMNIST_truncated(
        root=data_dir, train=False, transform=transform, download=True,
    )
    all_targets = full_ds.target
    mask = np.isin(all_targets, classes_to_keep)
    indices = np.where(mask)[0]
    filtered_ds = fm.FashionMNIST_truncated(
        root=data_dir, train=False, transform=transform,
        download=False, dataidxs=indices,
    )
    return fm.DataLoader(filtered_ds, batch_size=batch_size, shuffle=False, num_workers=4)


def eval_model(model, loader, device, T=10):
    model.eval()
    meter = AverageMeter()
    meter.reset()
    with torch.no_grad():
        for img, label in tqdm(loader, ncols=80, desc='eval'):
            img = img.to(device)
            label = label.to(device)
            out = model(img)
            if out.dim() == 3:
                out = out.mean(0)
            meter.update(out, label)
            functional.reset_net(model)
    return meter.acc


def per_class_accuracy(model, loader, device, T=10, num_classes=10):
    counts   = {c: 0 for c in range(num_classes)}
    correct  = {c: 0 for c in range(num_classes)}
    model.eval()
    with torch.no_grad():
        for img, label in tqdm(loader, ncols=80, desc='per-class eval'):
            img = img.to(device)
            out = model(img)
            if out.dim() == 3:
                out = out.mean(0)
            pred = out.argmax(1)
            for p, t in zip(pred, label):
                counts[t.item()] += 1
                if p.item() == t.item():
                    correct[t.item()] += 1
            functional.reset_net(model)
    return {
        c: (correct[c] / counts[c] * 100.0) if counts[c] > 0 else 0.0
        for c in range(num_classes)
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Membership Inference Attack (CVPR FCNet protocol, 10-class version)
# ─────────────────────────────────────────────────────────────────────────────

class FCNet(nn.Module):
    def __init__(self, num_classes=10, dim_hidden=128, dim_out=2):
        super().__init__()
        self.fc1 = nn.Linear(num_classes, dim_hidden)
        self.fc2 = nn.Linear(dim_hidden, dim_hidden)
        self.fc3 = nn.Linear(dim_hidden, dim_out)

    def forward(self, x):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


def reduce_majority(x, y, classes):
    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]
    if len(idx_0) == 0 or len(idx_1) == 0:
        return x, y, classes
    keep_idx = idx_0 if len(idx_0) <= len(idx_1) else idx_1
    drop_idx = idx_1 if len(idx_0) <= len(idx_1) else idx_0
    keep_idx = np.concatenate([
        keep_idx,
        np.random.choice(drop_idx, len(keep_idx), replace=False),
    ])
    perm = np.random.permutation(len(keep_idx))
    return x[keep_idx[perm]], y[keep_idx[perm]], classes[keep_idx[perm]]


def get_model_logits(model, loader, device, T=10):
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


def run_mia(model, loader_train, loader_test, device, forget_class,
            mia_epochs=30, batch_size=128, T=10, num_classes=10, logger=None):
    def log(*msg):
        text = '  ' + ' '.join(str(m) for m in msg)
        print(text)
        if logger:
            logger.write(text + '\n')

    log("Extracting train logits ...")
    out_tr, lab_tr = get_model_logits(model, loader_train, device, T=T)
    log("Extracting test  logits ...")
    out_te, lab_te = get_model_logits(model, loader_test, device, T=T)

    target_x = np.concatenate([out_tr, out_te], axis=0)
    target_y = np.ones(len(target_x))
    target_y[np.concatenate([lab_tr, lab_te]) == forget_class] = 0
    target_classes = np.concatenate([lab_tr, lab_te])

    log(f"Total samples: {len(target_x)}, "
        f"forget(y=0)={int((target_y==0).sum())}, "
        f"retain(y=1)={int((target_y==1).sum())}")

    bal_x, bal_y, bal_classes = reduce_majority(target_x, target_y, target_classes)
    log(f"After 1:1 balance: {len(bal_x)}")

    train_x, test_x, train_y, test_y, train_c, test_c = train_test_split(
        bal_x, bal_y, bal_classes, test_size=0.5, random_state=42,
        stratify=bal_classes,
    )

    attack_model = FCNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        attack_model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4,
    )

    attack_ds = TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.long),
    )
    attack_loader = DataLoader(attack_ds, batch_size=batch_size, shuffle=True)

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
        logits = attack_model(torch.tensor(test_x, dtype=torch.float32).to(device))
        pred = logits.argmax(1).cpu().numpy()

    overall = accuracy_score(test_y, pred)

    per_class = {}
    per_class_n = {}
    for c in range(num_classes):
        mask = test_c == c
        if mask.sum() == 0:
            per_class[c] = 0.0
            per_class_n[c] = 0
        else:
            cx = torch.tensor(test_x[mask], dtype=torch.float32).to(device)
            with torch.no_grad():
                cp = attack_model(cx).argmax(1).cpu().numpy()
            per_class[c] = accuracy_score(test_y[mask], cp)
            per_class_n[c] = int(mask.sum())

    return overall, per_class, per_class_n


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Relearning Attack (ReA) — FashionMNIST
# ─────────────────────────────────────────────────────────────────────────────

def get_fm_forget_class_loaders(data_dir, forget_class, batch_size):
    transform = get_fm_transform()

    full_train = fm.FashionMNIST_truncated(
        root=data_dir, train=True, transform=transform, download=True,
    )
    mask_train = np.isin(full_train.target, [forget_class])
    idx_train = np.where(mask_train)[0]
    ds_train = fm.FashionMNIST_truncated(
        root=data_dir, train=True, transform=transform,
        download=False, dataidxs=idx_train,
    )
    loader_train = fm.DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=4)

    full_test = fm.FashionMNIST_truncated(
        root=data_dir, train=False, transform=transform, download=True,
    )
    mask_test = np.isin(full_test.target, [forget_class])
    idx_test = np.where(mask_test)[0]
    ds_test = fm.FashionMNIST_truncated(
        root=data_dir, train=False, transform=transform,
        download=False, dataidxs=idx_test,
    )
    loader_test = fm.DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=4)

    return loader_train, loader_test


def run_rea(model, data_dir, forget_class, device, T=10,
            rea_epochs=20, batch_size=128, rea_lr=0.1, logger=None):
    def log(*msg):
        text = '  ' + ' '.join(str(m) for m in msg)
        print(text)
        if logger:
            logger.write(text + '\n')

    log("Preparing forget-class data loaders ...")
    loader_train, loader_test = get_fm_forget_class_loaders(
        data_dir, forget_class, batch_size,
    )
    log(f"Forget-class train: {len(loader_train.dataset)} samples, "
        f"test: {len(loader_test.dataset)} samples")

    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=rea_lr, momentum=0.9, weight_decay=5e-4,
    )
    criterion = nn.CrossEntropyLoss()

    log(f"\nStarting Relearning Attack ({rea_epochs} epochs, lr={rea_lr}) ...")
    rea_results = []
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
        rea_results.append(rea_acc)
        log(f"    Epoch {epoch+1:2d}/{rea_epochs} | ReA Acc: {rea_acc:.2f}%")

    final_rea_acc = rea_results[-1]
    log(f"\n  ReA Final Accuracy : {final_rea_acc:.2f}%  "
        f"(forget-class accuracy after {rea_epochs} re-learning epochs)")
    log(f"  ReA History        : {[f'{a:.2f}%' for a in rea_results]}")
    return final_rea_acc, rea_results


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir_model',      default='./experiment/test/model', type=str)
    parser.add_argument('--dir_data',       default='./data', type=str)
    parser.add_argument('--T',              default=10, type=int)
    parser.add_argument('--batch_size',     default=128, type=int)
    parser.add_argument('--model',          default='spiking_cnn_flanc', type=str)
    parser.add_argument('--basis_fraction', default=0.125, type=float)
    parser.add_argument('--n_basis',        default=0.25, type=float)
    parser.add_argument('--forget_class',   default=6, type=int)
    parser.add_argument('--mia_epochs',     default=30, type=int)
    parser.add_argument('--rea_epochs',     default=20, type=int)
    parser.add_argument('--rea_lr',         default=0.1, type=float)
    parser.add_argument('--log_dir',        default='./logs', type=str)
    parser.add_argument('--skip_mia',       action='store_true', help='Skip MIA evaluation')
    parser.add_argument('--skip_rea',       action='store_true', help='Skip ReA evaluation')
    args = parser.parse_args()

    NUM_CLASSES = 10

    os.makedirs(args.log_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(args.log_dir, f'test_fmnist_all_metrics_{ts}.log')
    log_file = open(log_path, 'w', encoding='utf-8')

    def log(*msg):
        text = ' '.join(str(m) for m in msg)
        print(text)
        print(text, file=log_file, flush=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    log("=" * 70)
    log("Original Model (Pre-Unlearning) — FashionMNIST Unified Metric Evaluation")
    log("=" * 70)
    log(f"  dir_model       : {args.dir_model}")
    log(f"  dir_data        : {args.dir_data}")
    log(f"  forget_class    : {args.forget_class}  ({FM_CLASSES[args.forget_class]})")
    log(f"  num_classes     : {NUM_CLASSES}")
    log(f"  model           : {args.model}")
    log(f"  T               : {args.T}")
    log(f"  device          : {device}")

    # ── Load model (m3, net_fraction=1.0) ──────────────────────────────────────
    model = build_model(args, device)
    ckpt = os.path.join(args.dir_model, 'model_m3_best.pt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device)
    log(f">>> Loaded model_m3 (fraction=1.0) from {ckpt}")

    # ── Data loaders ────────────────────────────────────────────────────────────
    loader_full = get_test_loader(args.dir_data)
    log(f">>> Loaders: Full={len(loader_full.dataset)}")

    loader_dr = build_filtered_loader(
        args.dir_data, [c for c in range(NUM_CLASSES) if c != args.forget_class],
    )
    log(f">>> DR={len(loader_dr.dataset)}, "
        f"DF={len(build_filtered_loader(args.dir_data, [args.forget_class]).dataset)}")

    loader_df = build_filtered_loader(args.dir_data, [args.forget_class])

    # Training set for MIA (full FM training set)
    transform_train = get_fm_transform()
    ds_train_full = fm.FashionMNIST_truncated(
        root=args.dir_data, train=True, transform=transform_train, download=True,
    )
    loader_train = fm.DataLoader(
        ds_train_full, batch_size=args.batch_size, shuffle=False, num_workers=4,
    )

    # ── Section 1: DF / DR / Full accuracy ─────────────────────────────────────
    log("\n" + "=" * 70)
    log("1.  Top-1 Accuracy  (DF / DR / Full)")
    log("=" * 70)

    acc_results = {}
    loaders_all = {
        'Full (all 10 classes)':                    loader_full,
        f'DR  (exclude class {args.forget_class})': loader_dr,
        f'DF  (class {args.forget_class} only)':    loader_df,
    }
    for name, loader in loaders_all.items():
        acc = eval_model(model, loader, device, T=args.T)
        acc_results[name] = acc
        log(f"  {name:<45}: {acc:.2f}%")

    log(f"\nPer-class accuracy (model_m3, full test set):")
    per_cls = per_class_accuracy(model, loader_full, device, T=args.T,
                                 num_classes=NUM_CLASSES)
    for c in range(NUM_CLASSES):
        tag = '(forget)' if c == args.forget_class else '(retain)'
        log(f"  Class {c} ({FM_CLASSES[c]:<12}): {per_cls[c]:5.1f}%  {tag}")

    # ── Section 2: MIA ─────────────────────────────────────────────────────────
    if not args.skip_mia:
        log("\n" + "=" * 70)
        log("2.  Membership Inference Attack  (CVPR FCNet, 50/50 split)")
        log("=" * 70)

        functional.reset_net(model)

        mia_acc, per_cls_mia, per_cls_n = run_mia(
            model, loader_train, loader_full, device,
            args.forget_class,
            mia_epochs=args.mia_epochs,
            batch_size=args.batch_size,
            T=args.T,
            num_classes=NUM_CLASSES,
            logger=log_file,
        )

        log(f"\n  Overall Balanced MIA Accuracy : {mia_acc:.2%}  "
            f"(random baseline: 50.00%)")
        log(f"  {'Class':<14} {'Idx':>4} {'N_test':>8}  {'MIA Acc':>10}  Note")
        log(f"  {'-'*60}")
        for c in range(NUM_CLASSES):
            tag = '(forget)' if c == args.forget_class else '(retain)'
            n = per_cls_n.get(c, 0)
            log(f"  {FM_CLASSES[c]:<14} {c:>4} {n:>8}  {per_cls_mia[c]:>10.2%}  {tag}")

        functional.reset_net(model)

    # ── Section 3: ReA ─────────────────────────────────────────────────────────
    if not args.skip_rea:
        functional.reset_net(model)
        orig_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        model_rea = build_model(args, device)
        model_rea.load_state_dict(orig_state)
        model_rea.to(device)

        log("\n" + "=" * 70)
        log("3.  Relearning Attack  (ReA)")
        log("=" * 70)

        rea_acc, rea_history = run_rea(
            model_rea, args.dir_data, args.forget_class, device,
            T=args.T, rea_epochs=args.rea_epochs,
            rea_lr=args.rea_lr,
            batch_size=args.batch_size, logger=log_file,
        )

        # Restore original weights
        model.load_state_dict(orig_state)
        model.to(device)

    # ── Summary ─────────────────────────────────────────────────────────────────
    df_name   = f'DF  (class {args.forget_class} only)'
    dr_name   = f'DR  (exclude class {args.forget_class})'
    full_name = 'Full (all 10 classes)'

    log("\n" + "=" * 70)
    log("Summary — Original Model (Pre-Unlearning Baseline, FashionMNIST)")
    log("=" * 70)
    log(f"  Forget Class       : {args.forget_class}  ({FM_CLASSES[args.forget_class]})")
    log(f"  DF  Acc  (FA)     : {acc_results[df_name]:.2f}%")
    log(f"  DR  Acc  (RA)     : {acc_results[dr_name]:.2f}%")
    log(f"  Full Acc          : {acc_results[full_name]:.2f}%")
    if not args.skip_mia:
        log(f"  MIA  Acc          : {mia_acc:.2%}")
    if not args.skip_rea:
        log(f"  ReA   Acc         : {rea_acc:.2f}%")

    log(f"\n>>> All done.  Log: {log_path}")
    log_file.close()
    print(f"\n[Log saved to {log_path}]")


if __name__ == '__main__':
    main()
