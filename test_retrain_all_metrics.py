"""
test_retrain_all_metrics.py — Unified evaluation of the Retrained Oracle baseline.
Reports three families of metrics:
  1. DR / DF / Full  Top-1 accuracy
  2. MIA  (balanced accuracy, per-class)
  3. Distance Ratio  ||f(x_D_f)|| / ||f(x_D_r)||

Usage:
    python test_retrain_all_metrics.py \\
        --dir_model ./experiment_retrain/fedavg_cifar10_retrain/model \\
        --dir_data  ./data \\
        --forget_class 6 \\
        --batch_size 128 \\
        --T 10

No retraining is performed — evaluates model_m3_best.pt (max-fraction client).
"""
import os
import sys
import datetime
import random
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.cifar10 import CIFAR10_truncated
from spikingjelly.activation_based import functional


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_model(args, device):
    from importlib import import_module
    module = import_module('model.' + args.model.lower())
    new_args = argparse.Namespace(
        T=args.T, model=args.model, net_fraction=1.0,
        basis_fraction=args.basis_fraction, n_basis=args.n_basis,
        data_train='cifar10',
        pretrained='',
    )
    return module.make_model(new_args)


class AverageMeter:
    def __init__(self):
        self.correct = 0
        self.total = 0

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, pred, target):
        _, top1 = pred.max(1)
        self.correct += top1.eq(target).sum().item()
        self.total += target.size(0)

    @property
    def acc(self):
        return 0.0 if self.total == 0 else self.correct / self.total * 100.0


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DR / DF / Full  accuracy
# ─────────────────────────────────────────────────────────────────────────────

def get_test_loaders(data_dir, forget_class, batch_size):
    norm_mean = [x / 255.0 for x in [125.3, 123.0, 113.9]]
    norm_std  = [x / 255.0 for x in [63.0, 62.1, 66.7]]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    full_ds = CIFAR10_truncated(data_dir, train=False, transform=transform, download=False)
    full_targets = full_ds.target

    loader_full = DataLoader(full_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    dr_classes = [c for c in range(10) if c != forget_class]
    dr_indices = np.where(np.isin(full_targets, dr_classes))[0]
    ds_dr = CIFAR10_truncated(data_dir, train=False, transform=transform,
                              download=False, dataidxs=dr_indices)
    loader_dr = DataLoader(ds_dr, batch_size=batch_size, shuffle=False, num_workers=4)

    df_indices = np.where(full_targets == forget_class)[0]
    ds_df = CIFAR10_truncated(data_dir, train=False, transform=transform,
                              download=False, dataidxs=df_indices)
    loader_df = DataLoader(ds_df, batch_size=batch_size, shuffle=False, num_workers=4)

    return loader_full, loader_dr, loader_df


def eval_model(model, loader, device, T=10):
    model.eval()
    meter = AverageMeter()
    meter.reset()
    with torch.no_grad():
        for img, label in loader:
            img = img.to(device)
            out = model(img)
            if out.dim() == 3:
                out = out.mean(0)
            meter.update(out, label.to(device))
            functional.reset_net(model)
    return meter.acc


def per_class_accuracy(model, loader, device, T=10):
    counts  = {c: 0 for c in range(10)}
    correct = {c: 0 for c in range(10)}
    model.eval()
    with torch.no_grad():
        for img, label in loader:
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
    return {c: (correct[c] / counts[c] * 100.0) if counts[c] > 0 else 0.0
            for c in range(10)}


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Membership Inference Attack (CVPR FCNet protocol)
# ─────────────────────────────────────────────────────────────────────────────

class FCNet(nn.Module):
    def __init__(self, num_classes=10, dim_hidden=32, dim_out=2):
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
            mia_epochs=30, batch_size=128, T=10, logger=None):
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
        bal_x, bal_y, bal_classes, test_size=0.5, random_state=42, stratify=bal_classes
    )

    attack_model = FCNet(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(attack_model.parameters(), lr=0.01,
                                 momentum=0.9, weight_decay=5e-4)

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
    for c in range(10):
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
# 3.  Distance Ratio  ||f(D_f)|| / ||f(D_r)||
# ─────────────────────────────────────────────────────────────────────────────

def compute_logits_norm_ratio(model, loader_forget, loader_retain, device, T=10, logger=None):
    def log(*msg):
        text = '  ' + ' '.join(str(m) for m in msg)
        print(text)
        if logger:
            logger.write(text + '\n')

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

    log("Collecting logits for D_f ...")
    logits_f = _collect(loader_forget, 'D_f')
    log("Collecting logits for D_r ...")
    logits_r = _collect(loader_retain, 'D_r')

    # Per-sample argmax logit value (confidence of predicted class)
    max_f = logits_f.max(dim=1).values.numpy()
    max_r = logits_r.max(dim=1).values.numpy()

    mean_f = float(max_f.mean())
    mean_r = float(max_r.mean())
    ratio = mean_f / mean_r if mean_r != 0 else float('inf')

    log(f"||f(D_f)||_mean = {mean_f:.4f}  (std={max_f.std():.4f}, n={len(max_f)})")
    log(f"||f(D_r)||_mean = {mean_r:.4f}  (std={max_r.std():.4f}, n={len(max_r)})")
    log(f"Ratio  ||f(D_f)|| / ||f(D_r)|| = {ratio:.4f}")

    return ratio, mean_f, mean_r


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Relearning Attack (ReA)
# ─────────────────────────────────────────────────────────────────────────────

def get_forget_class_loaders(data_dir, forget_class, batch_size):
    norm_mean = [x / 255.0 for x in [125.3, 123.0, 113.9]]
    norm_std  = [x / 255.0 for x in [63.0, 62.1, 66.7]]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    full_train = CIFAR10_truncated(data_dir, train=True, transform=transform, download=False)
    mask_train = np.isin(full_train.target, [forget_class])
    idx_train = np.where(mask_train)[0]
    ds_train = CIFAR10_truncated(data_dir, train=True, transform=transform,
                                 download=False, dataidxs=idx_train)
    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=4)

    full_test = CIFAR10_truncated(data_dir, train=False, transform=transform, download=False)
    mask_test = np.isin(full_test.target, [forget_class])
    idx_test = np.where(mask_test)[0]
    ds_test = CIFAR10_truncated(data_dir, train=False, transform=transform,
                                download=False, dataidxs=idx_test)
    loader_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=4)

    return loader_train, loader_test


def run_rea(model, data_dir, forget_class, device, T=10,
            rea_epochs=20, batch_size=128, rea_lr=0.1, logger=None):
    def log(*msg):
        text = '  ' + ' '.join(str(m) for m in msg)
        print(text)
        if logger:
            logger.write(text + '\n')

    log("Preparing forget-class data loaders ...")
    loader_train, loader_test = get_forget_class_loaders(
        data_dir, forget_class, batch_size
    )
    log(f"Forget-class train: {len(loader_train.dataset)} samples, "
        f"test: {len(loader_test.dataset)} samples")

    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=rea_lr, momentum=0.9, weight_decay=5e-4)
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
    parser.add_argument('--dir_model',     default='./experiment_retrain/fedavg_cifar10_retrain/model', type=str)
    parser.add_argument('--dir_data',      default='./data', type=str)
    parser.add_argument('--T',             default=10, type=int)
    parser.add_argument('--batch_size',    default=128, type=int)
    parser.add_argument('--model',         default='spiking_resnet_flanc', type=str)
    parser.add_argument('--basis_fraction',default=0.125, type=float)
    parser.add_argument('--n_basis',       default=0.25, type=float)
    parser.add_argument('--forget_class',  default=6, type=int)
    parser.add_argument('--mia_epochs',    default=30, type=int)
    parser.add_argument('--rea_epochs',    default=20, type=int)
    parser.add_argument('--rea_lr',       default=0.1, type=float)
    parser.add_argument('--log_dir',       default='./logs', type=str)
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(args.log_dir, f'test_retrain_all_{ts}.log')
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
    log("Retrained Oracle — Unified Metric Evaluation")
    log("=" * 70)
    log(f"  dir_model       : {args.dir_model}")
    log(f"  dir_data        : {args.dir_data}")
    log(f"  forget_class    : {args.forget_class}")
    log(f"  model           : {args.model}")
    log(f"  T               : {args.T}")
    log(f"  device          : {device}")

    # ── Load model ──────────────────────────────────────────────────────────────
    model = build_model(args, device)
    ckpt = os.path.join(args.dir_model, 'model_m3_best.pt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device)
    log(f">>> Retrained model loaded: {ckpt}")

    # ── Data loaders ────────────────────────────────────────────────────────────
    loader_full, loader_dr, loader_df = get_test_loaders(
        args.dir_data, args.forget_class, args.batch_size
    )
    log(f">>> Loaders: Full={len(loader_full.dataset)}, "
        f"DR={len(loader_dr.dataset)}, DF={len(loader_df.dataset)}")

    # MIA train-split: use the full CIFAR-10 training set
    norm_mean = [x / 255.0 for x in [125.3, 123.0, 113.9]]
    norm_std  = [x / 255.0 for x in [63.0, 62.1, 66.7]]
    transform_train = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])
    ds_train = CIFAR10_truncated(args.dir_data, train=True,
                                 transform=transform_train, download=False)
    loader_train = DataLoader(ds_train, batch_size=args.batch_size,
                              shuffle=False, num_workers=4)

    # ── Section 1: DR / DF / Full accuracy ──────────────────────────────────────
    log("\n" + "=" * 70)
    log("1.  Top-1 Accuracy  (DR / DF / Full)")
    log("=" * 70)

    datasets_acc = [
        ('Full (all 10 classes)',                    loader_full),
        (f'DR  (exclude class {args.forget_class})', loader_dr),
        (f'DF  (class {args.forget_class} only)',    loader_df),
    ]

    acc_results = {}
    for name, loader in datasets_acc:
        acc = eval_model(model, loader, device, T=args.T)
        acc_results[name] = acc
        log(f"  {name:<40}: {acc:.2f}%")

    class_names = ['plane','car','bird','cat','deer','dog','frog','horse','ship','truck']
    log("\n  Per-class accuracy (model_m3, full test set):")
    per_cls = per_class_accuracy(model, loader_full, device, T=args.T)
    for c in range(10):
        tag = '(forget)' if c == args.forget_class else '(retain) '
        log(f"    Class {c} ({class_names[c]:<7}) {tag}: {per_cls[c]:5.1f}%")

    # ── Section 2: MIA ───────────────────────────────────────────────────────────
    log("\n" + "=" * 70)
    log("2.  Membership Inference Attack  (CVPR FCNet, 50/50 split)")
    log("=" * 70)

    # Clear residual membrane potential from Section 1 evaluation
    functional.reset_net(model)

    mia_acc, per_cls_mia, per_cls_n = run_mia(
        model, loader_train, loader_full, device,
        args.forget_class,
        mia_epochs=args.mia_epochs,
        batch_size=args.batch_size,
        T=args.T,
        logger=log_file,
    )

    log(f"\n  Overall Balanced MIA Accuracy : {mia_acc:.2%}  (random baseline: 50.00%)")
    log(f"  {'Class':<10} {'N_test':>8}  {'MIA Acc':>10}  {'Note'}")
    log(f"  {'-'*45}")
    for c in range(10):
        tag = '(forget)' if c == args.forget_class else '(retain) '
        n = per_cls_n.get(c, 0)
        log(f"  {c:<10} {n:>8}  {per_cls_mia[c]:>10.2%}  {tag}")

    # Clear residual membrane potential from Section 2
    functional.reset_net(model)

    # ── Section 3: ReA ────────────────────────────────────────────────────────
    # Save and reload a copy so ReA training doesn't corrupt the original model
    functional.reset_net(model)
    orig_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model_rea = build_model(args, device)
    model_rea.load_state_dict(torch.load(
        os.path.join(args.dir_model, 'model_m3_best.pt'), map_location=device
    ))
    model_rea.to(device)

    log("\n" + "=" * 70)
    log("4.  Relearning Attack  (ReA)")
    log("=" * 70)

    rea_acc, rea_history = run_rea(
        model_rea, args.dir_data, args.forget_class, device,
        T=args.T, rea_epochs=args.rea_epochs,
        rea_lr=args.rea_lr,
        batch_size=args.batch_size, logger=log_file
    )

    # Reload original weights after ReA so the model is clean for any follow-up
    model.load_state_dict(orig_state)
    model.to(device)

    # ── Summary ─────────────────────────────────────────────────────────────────
    df_name = f'DF  (class {args.forget_class} only)'
    dr_name = f'DR  (exclude class {args.forget_class})'
    full_name = 'Full (all 10 classes)'

    log("\n" + "=" * 70)
    log("Summary — Retrained Oracle")
    log("=" * 70)
    log(f"  Forget Class       : {args.forget_class}  ({class_names[args.forget_class]})")
    log(f"  DF  Acc  (FA)      : {acc_results[df_name]:.2f}%")
    log(f"  DR  Acc  (RA)      : {acc_results[dr_name]:.2f}%")
    log(f"  Full Acc           : {acc_results[full_name]:.2f}%")
    log(f"  MIA  Acc           : {mia_acc:.2%}")
    log(f"  ReA   Acc          : {rea_acc:.2f}%")

    log(f"\n>>> All done.  Log: {log_path}")
    log_file.close()
    print(f"\n[Log saved to {log_path}]")


if __name__ == '__main__':
    main()
