#!/usr/bin/env python
"""
Generate CIFAR-100 retain/forget partitions for retraining.

This script splits the CIFAR-100 TRAIN set by class:
- forget set: all samples whose label == forget_class
- retain set: all remaining training samples

Then it partitions the retain set across clients and saves a pickle file that can be
loaded directly by main_FL_retrain_cifar100.py.

Outputs:
1. ./data/partition_results/fedavg_cifar100_{split}_retrain_class{forget_class}.pkl
   - dict[int, np.ndarray]: client_id -> retain sample indices in CIFAR-100 train set
2. ./data/partition_results/cifar100_forget_class{forget_class}_global.npz
   - global retain/forget indices for reuse in other scripts
"""
import argparse
import os
import pickle
import random
from collections import Counter

import numpy as np
import torch
from torchvision import transforms

from data.cifar100 import CIFAR100_truncated


def parse_args():
    parser = argparse.ArgumentParser(description="Generate CIFAR-100 retain/forget partitions")
    parser.add_argument('--dir_data', type=str, default='./data', help='dataset directory')
    parser.add_argument('--output_dir', type=str, default='./data/partition_results', help='output directory')
    parser.add_argument('--forget_class', type=int, default=6, help='class label to forget (0-99)')
    parser.add_argument('--n_agents', type=int, default=10, help='number of federated clients')
    parser.add_argument('--split', type=str, default='iid', choices=['iid', 'dirichlet'], help='partition mode for retain set')
    parser.add_argument('--alpha', type=float, default=0.1, help='dirichlet alpha when split=dirichlet')
    parser.add_argument('--seed', type=int, default=1, help='random seed')
    return parser.parse_args()


def iid_partition(indices, n_agents, rng):
    shuffled = np.array(indices, dtype=np.int64).copy()
    rng.shuffle(shuffled)
    splits = np.array_split(shuffled, n_agents)
    return {i: np.array(split, dtype=np.int64) for i, split in enumerate(splits)}


def dirichlet_partition(indices, labels, n_agents, alpha, rng):
    retain_indices = np.array(indices, dtype=np.int64)
    retain_labels = np.array(labels, dtype=np.int64)[retain_indices]
    classes = sorted(np.unique(retain_labels).tolist())

    agent_dataid = {i: np.array([], dtype=np.int64) for i in range(n_agents)}
    for c in classes:
        cls_idx = retain_indices[retain_labels == c]
        rng.shuffle(cls_idx)
        fracs = rng.dirichlet([alpha] * n_agents)
        split_points = (np.cumsum(fracs)[:-1] * len(cls_idx)).astype(int)
        chunks = np.split(cls_idx, split_points)
        for i, chunk in enumerate(chunks):
            agent_dataid[i] = np.concatenate((agent_dataid[i], chunk), axis=0)

    for i in range(n_agents):
        rng.shuffle(agent_dataid[i])
    return agent_dataid


def print_partition_stats(agent_dataid, labels, forget_class):
    total_samples = sum(len(v) for v in agent_dataid.values())
    print(f"[Retain Partition] Total samples: {total_samples}, Clients: {len(agent_dataid)}")
    for client_id, indices in agent_dataid.items():
        client_labels = labels[indices]
        counter = Counter(client_labels.tolist())
        # Show only classes with samples (truncated display for 100 classes)
        class_summary = ', '.join(f"{c}:{counter.get(c, 0)}" for c in sorted(counter.keys()))
        print(f"  Client {client_id:2d}: {len(indices):5d} samples | {class_summary}")

    unique_labels = sorted({int(x) for idxs in agent_dataid.values() for x in labels[idxs]})
    print(f"Retain classes present: {len(unique_labels)} classes (indices {min(unique_labels)}-{max(unique_labels)})")
    if forget_class in unique_labels:
        print(f"[Warning] forget_class={forget_class} still appears in retain partition.")
    else:
        print(f"Confirmed: forget_class={forget_class} is excluded from retain partition.")


def main():
    args = parse_args()

    if args.forget_class < 0 or args.forget_class > 99:
        raise ValueError('--forget_class must be between 0 and 99 for CIFAR-100')
    if args.n_agents <= 0:
        raise ValueError('--n_agents must be positive')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = CIFAR100_truncated(
        root=args.dir_data,
        train=True,
        transform=transform,
        download=True,
    )

    labels = np.array(train_ds.target, dtype=np.int64)
    all_indices = np.arange(len(labels), dtype=np.int64)

    forget_mask = labels == args.forget_class
    forget_indices = all_indices[forget_mask]
    retain_indices = all_indices[~forget_mask]

    print('=' * 60)
    print('Generate CIFAR-100 retain/forget partition')
    print(f'  forget_class : {args.forget_class}')
    print(f'  n_agents     : {args.n_agents}')
    print(f'  split        : {args.split}')
    if args.split == 'dirichlet':
        print(f'  alpha        : {args.alpha}')
    print('=' * 60)
    print(f'Train set total : {len(all_indices)}')
    print(f'Forget samples  : {len(forget_indices)}')
    print(f'Retain samples  : {len(retain_indices)}')

    if args.split == 'iid':
        agent_dataid = iid_partition(retain_indices, args.n_agents, rng)
    else:
        agent_dataid = dirichlet_partition(retain_indices, labels, args.n_agents, args.alpha, rng)

    partition_pkl = os.path.join(
        args.output_dir,
        f'fedavg_cifar100_{args.split}_retrain_class{args.forget_class}.pkl'
    )
    global_npz = os.path.join(
        args.output_dir,
        f'cifar100_forget_class{args.forget_class}_global.npz'
    )

    with open(partition_pkl, 'wb') as f:
        pickle.dump(agent_dataid, f)

    np.savez(
        global_npz,
        retain_indices=retain_indices,
        forget_indices=forget_indices,
        forget_class=np.array([args.forget_class], dtype=np.int64),
    )

    print_partition_stats(agent_dataid, labels, args.forget_class)
    print(f'Saved retain partition to: {partition_pkl}')
    print(f'Saved global retain/forget indices to: {global_npz}')


if __name__ == '__main__':
    main()
