#!/usr/bin/env python
"""
Federated Learning training script using existing Dr partition file.
Loads partition from fedavg_fashion_mnist_iid_Dr_class6.pkl (without class 6).
"""
import torch
import os
import sys
import pickle
import random
import numpy as np
import utility
from data import Data
from model import Model
from loss import Loss
from trainer_FL import Trainer
from option import args

import swanlab
os.environ["WANDB_MODE"] = "offline"
swanlab.init(mode="local", project="SFedHIFI-DR", name=args.save)

random.seed(0)
torch.manual_seed(args.seed)
checkpoint = utility.checkpoint(args)
np.random.seed(0)
torch.cuda.manual_seed(args.seed)
torch.backends.cudnn.enabled = True
torch.backends.cudnn.deterministic = True

# Load Dr partition from pickle file
PARTITION_PATH = "./data/partition_results/fedavg_fashion_mnist_iid_Dr_class6.pkl"
print(f"Loading Dr partition from: {PARTITION_PATH}")
with open(PARTITION_PATH, 'rb') as f:
    dr_partition = pickle.load(f)

# Store partition in args for data module to use
args.dr_partition = dr_partition

# Patch the data module to use loaded partition
import data.fashionmnist as fm
_original_get_agent_loader = fm.get_agent_loader

def patched_get_agent_loader(args, kwargs):
    """Use pre-loaded Dr partition instead of generating new one."""
    loaders_train = []
    agent_dataid = args.dr_partition

    # Print partition stats
    total_samples = sum(len(v) for v in agent_dataid.values())
    print(f"[Dr Partition] Total samples: {total_samples}, Clients: {len(agent_dataid)}")
    for client_id, indices in agent_dataid.items():
        print(f"  Client {client_id}: {len(indices)} samples")

    data_train = fm.load_FashionMNIST_data(args.dir_data)[4]

    norm_mean = 0.1307
    norm_std = 0.3081
    g = torch.Generator()
    g.manual_seed(0)

    if not args.test_only:
        transform_list = [
            fm.transforms.ToTensor(),
            fm.transforms.Normalize(norm_mean, norm_std)]
        if not args.no_flip:
            transform_list.insert(1, fm.transforms.RandomHorizontalFlip())
        transform_train = fm.transforms.Compose(transform_list)

    for i in range(args.n_agents):
        train_ds = fm.FashionMNIST_truncated(
            root=args.dir_data, dataidxs=agent_dataid[i], train=True,
            transform=transform_train, download=True)
        train_dl = fm.DataLoader(
            dataset=train_ds, batch_size=args.batch_size, shuffle=True,
            worker_init_fn=fm.seed_worker, generator=g, **kwargs)
        loaders_train.append(train_dl)

    return loaders_train

fm.get_agent_loader = patched_get_agent_loader

if args.model_type.lower() == 'ann':
    from model.agent_federation_ann import Agent
    print("Import ANN models.")
else:
    if args.classic:
        from model.agent_federation_classic import Agent
        print("Classic Methods.")
    else:
        from model.agent_federation import Agent
    print("Import SNN models.")

if checkpoint.ok:
    loader = Data(args)
    agent_list = [Agent(args, checkpoint, my_id) for my_id in range(args.n_agents)]
    tester = Agent(args, checkpoint, 1828)
    for agent in agent_list:
        agent.make_loss_all(Loss)
    tester.make_loss_all(Loss)
    t = Trainer(args, loader, agent_list + [tester], checkpoint)
    while not t.terminate():
        if agent_list[0].scheduler_list[0].last_epoch == -1 and not args.test_only:
            t.test()
        t.train()
        t.test()

    checkpoint.done()

# Restore original function
fm.get_agent_loader = _original_get_agent_loader
