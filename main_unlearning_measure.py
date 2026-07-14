"""
Measure Unlearning Comm & Comp for SFedHIFI-SNN.

Run after FL training checkpoint is ready.
This script instruments federated_class_unlearning() to track:
  - Comp_Ulearn (s): wall-clock time of Stage 3 training across all clients (max = parallel)
  - Comm_Ulearn (MB): total adapter upload+download volume across all rounds
  - Per-round breakdown: Comp per round + Comm per round

Usage:
    python main_unlearning_measure.py --resume 200 --forget_class 6 --unlearn_rounds 10
"""
import copy
import os
import sys
import time
import collections
import random

import torch
import numpy as np
from spikingjelly.activation_based import functional
import torch.nn as nn

def get_global_forget_loaders(args, forget_class):
    """獲取全局的 Class 6 (Forget Class) 的訓練集和測試集"""
    import data.fashionmnist as fm
    transform = fm.transforms.Compose([
        fm.transforms.ToTensor(),
        fm.transforms.Normalize(0.1307, 0.3081),
    ])
    # Forget Train Set
    full_train = fm.FashionMNIST_truncated(root=args.dir_data, train=True, transform=transform, download=True)
    mask_train = np.isin(full_train.target, [forget_class])
    idx_train = np.where(mask_train)[0]
    ds_train = fm.FashionMNIST_truncated(root=args.dir_data, train=True, transform=transform, download=False, dataidxs=idx_train)
    loader_train = fm.DataLoader(ds_train, batch_size=args.batch_size, shuffle=True)

    # Forget Test Set
    full_test = fm.FashionMNIST_truncated(root=args.dir_data, train=False, transform=transform, download=True)
    mask_test = np.isin(full_test.target, [forget_class])
    idx_test = np.where(mask_test)[0]
    ds_test = fm.FashionMNIST_truncated(root=args.dir_data, train=False, transform=transform, download=False, dataidxs=idx_test)
    loader_test = fm.DataLoader(ds_test, batch_size=args.batch_size, shuffle=False)

    return loader_train, loader_test

def relearning_attack(model, train_loader, test_loader, device, epochs=5):
    """執行重學習攻擊，計算 ReA"""
    attack_model = copy.deepcopy(model).to(device)
    functional.reset_net(attack_model)   # 初始化 SNN 膜电位状态，避免 shape 不匹配
    optimizer = torch.optim.SGD(attack_model.parameters(), lr=0.005, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    
    rea_scores = []
    print(f"\n>>> 🚀 Starting Relearning Attack for {epochs} epochs...")
    
    for epoch in range(epochs):
        attack_model.train()
        for img, label in train_loader:
            img, label = img.to(device), label.to(device)
            optimizer.zero_grad()
            out = attack_model(img)
            if out.dim() == 3: out = out.mean(0)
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
                if out.dim() == 3: out = out.mean(0)
                pred = out.argmax(dim=1)
                correct += (pred == label).sum().item()
                total += label.size(0)
                functional.reset_net(attack_model)
                
        rea_acc = (correct / total) * 100.0
        rea_scores.append(rea_acc)
        print(f"    [Relearning] Epoch {epoch+1}/{epochs} | ReA: {rea_acc:.2f}%")
        
    return rea_scores
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from option import parser as base_parser
from unlearning.unlearning_option import get_unlearning_parser

# Merge unlearning-specific args BEFORE parse_args() so they are recognized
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
    compute_adapter_resource_stats,
    get_peak_gpu_memory_mb,
    parse_forget_classes,
    sync_forget_class_args,
    print_adapter_resource_stats,
    reset_peak_gpu_memory,
)


# ─── Adapter Comm size calculator ──────────────────────────────────────────────
def compute_adapter_comm_mb(ul_agent, max_fraction=1.0):
    """
    Compute the size (MB) of a SINGLE client's adapter upload per round.
    This is the size of Af tensors for the max-fraction model.
    """
    total_mb = 0.0
    adapters = ul_agent.get_adapters_for_aggregation()
    for fb_name, Af in adapters.items():
        total_mb += Af.numel() * Af.element_size() / 1e6
    return total_mb


def main():
    device = torch.device('cpu' if args.cpu else 'cuda')

    print("=" * 60)
    print("SFedHIFI SNN — Unlearning Comm & Comp Measurement")
    print(f"  Forget class  : {getattr(args, 'forget_class', 'N/A')}")
    print(f"  Forget classes: {getattr(args, 'forget_classes', '') or '(single-class mode)'}")
    print(f"  Delete protocol: {getattr(args, 'delete_protocol', 'single')}")
    print(f"  FL checkpoint : epoch {args.resume or 'latest'}")
    print(f"  Unlearn rounds: {getattr(args, 'unlearn_rounds', 10)}")
    print(f"  Unlearn epochs: {getattr(args, 'unlearn_epochs', 10)}")
    print(f"  Adapter place : {getattr(args, 'adapter_placement', 'filterbank_core')}")
    print("=" * 60)

    # ── Setup ──────────────────────────────────────────────────────────────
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

    # ── Load FL checkpoint ─────────────────────────────────────────────────
    if args.resume:
        print(f"\n>>> Loading FL checkpoint from epoch {args.resume} ...")
        for agent in agent_list:
            agent.load_all(
                ckpt_model_dir,
                pretrained='',
                load='checkpoint',
                resume=args.resume,
                cpu=args.cpu
            )
        print("Checkpoint loaded.")

    # ── Backup pure original FL models for shadow training ─────────────────
    # Must save BEFORE Phase 1/2 modifies model_list in-place.
    # Each client's model is saved individually (CPU) so we can restore the
    # exact pre-unlearning state for MIA shadow models.
    print("\n>>> Backing up pure original FL models for MIA shadow training ...")
    pure_original_models = {
        cid: [copy.deepcopy(m).cpu()
              for m in agent_list[cid].model_list]
        for cid in range(args.n_agents)
    }
    print(f"    Saved {args.n_agents} clients × {len(pure_original_models[0])} model(s) each")

    ul_trainer = UnlearningTrainer(fl_trainer, args)

    forget_classes = parse_forget_classes(args)
    if not forget_classes:
        raise ValueError("Specify --forget_class 6 or --forget_classes 6,8,9.")
    sync_forget_class_args(args, forget_classes)
    forget_class = forget_classes[0]
    n_rounds = getattr(args, 'unlearn_rounds', 10)

    print(f"\n{'='*60}")
    print(f"  Federated Class Unlearning: forget_classes={forget_classes}")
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
        protocol_rounds = n_rounds * len(forget_classes)
        if protocol == 'both':
            protocol_rounds *= 2
        adapter_mb = resource_stats['adapter_size_dense_mb']
        comm_round_mb = adapter_mb * args.n_agents * 2
        comm_total_mb = comm_round_mb * protocol_rounds
        wall_clock_per_round = (
            protocol_time / protocol_rounds if protocol_rounds > 0 else 0.0
        )
        print("\n=== Delete Protocol Results ===")
        for key, value in results.items():
            if isinstance(value, (int, float)):
                print(f"  {key}: {value}")
        print("\n=== Resource / Efficiency Summary ===")
        print_adapter_resource_stats(resource_stats)
        print(f"  Comm/round:             {comm_round_mb:.4f} MB")
        print(f"  Total Comm approx:      {comm_total_mb:.4f} MB")
        print(f"  Wall-clock total:       {protocol_time:.2f} s")
        print(f"  Wall-clock/round approx:{wall_clock_per_round:.2f} s")
        print(f"  GPU memory peak:        {peak_gpu_mem_mb:.2f} MB")
        protocol_results_path = os.path.join(
            checkpoint.dir, 'unlearning_resource_protocol.txt'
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
        return

    # ═══════════════════════════════════════════════════════════════════════
    # Phase 1: Stage 1 + Stage 2 (once per client)
    # ═══════════════════════════════════════════════════════════════════════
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

    # Measure adapter size ONCE (fraction=1.0 client)
    # Use client 0 as reference (assuming all clients at same scale have same adapter size)
    ref_ul_agent = ul_trainer.ul_agents.get(0)
    adapter_mb = 0.0
    resource_stats = compute_adapter_resource_stats(ref_ul_agent)
    if ref_ul_agent:
        adapter_mb = resource_stats['adapter_size_dense_mb']
    # Comm is bidirectional: upload + download
    comm_per_round_mb = adapter_mb * 2

    print(f"\n  [Comm Reference] Adapter size (fraction=1.0): {adapter_mb:.4f} MB/round (bidirectional: {comm_per_round_mb:.4f} MB/round)")
    print("\n  [Resource Reference] Adapter / trainable parameter footprint")
    print_adapter_resource_stats(resource_stats)

    # ═══════════════════════════════════════════════════════════════════════
    # Phase 2: Stage 3 — R communication rounds with timing
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n=== Phase 2: {n_rounds} rounds of Stage 3 + aggregation ===")

    # ── Pre-compute the aggregated adapter size (from scale-wise FedAvg)
    # Comm per round = (aggregated_Af upload from clients → server)
    #                + (aggregated_Af download from server → clients)
    # aggregated_Af size = same as single client adapter (same shape)
    # Number of clients uploading = n_agents
    # Number of clients downloading = n_agents
    # So total comm per round = adapter_mb * n_agents * 2
    comm_upload_mb_per_round = adapter_mb * args.n_agents          # all clients upload
    comm_download_mb_per_round = adapter_mb * args.n_agents       # all clients download
    comm_total_mb_per_round = adapter_mb * args.n_agents * 2

    comp_per_round_s = []    # wall-clock per round (max across clients = parallel)
    comm_cumulative_mb = 0.0
    comp_cumulative_s = 0.0

    for round_idx in range(n_rounds):
        print(f"\n  Round {round_idx + 1}/{n_rounds}")
        round_start = time.time()

        # Step A: all clients train 1 epoch in parallel (we simulate sequential here
        # but report max as the true parallel wall-clock)
        client_times = []
        for client_id in range(args.n_agents):
            meta = ul_trainer._client_meta[client_id]
            ul_agent = ul_trainer.ul_agents[client_id]

            ep_start = time.time()
            metrics = ul_agent.run_stage3_one_epoch(
                retain_loader=meta['retain_loader'],
                forget_loader=meta['forget_loader'],
                epoch=round_idx,
            )
            ep_time = time.time() - ep_start
            client_times.append(ep_time)

            if meta['has_df']:
                fa, ra = ul_agent.eval_stage3(
                    meta['retain_loader'], meta['forget_loader']
                )
                print(f"    [Client {client_id}] ep_time={ep_time:.2f}s, "
                      f"D_f={fa:.2f}%, D_r={ra:.2f}%")
            else:
                print(f"    [Client {client_id}] ep_time={ep_time:.2f}s (pure defense)")

        round_comp_s = max(client_times)   # parallel wall-clock
        comp_per_round_s.append(round_comp_s)
        comp_cumulative_s += round_comp_s

        # Step B-D: aggregation (negligible comp, but comm is real)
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
            client_adapters_dict, budget_record
        )
        for client_id in range(args.n_agents):
            ul_agent = ul_trainer.ul_agents[client_id]
            client_budget = ul_trainer._client_meta[client_id]['budget']
            if client_budget in aggregated:
                ul_agent.inject_aggregated_af(aggregated[client_budget])
        agg_time = time.time() - agg_start

        comm_cumulative_mb += comm_total_mb_per_round

        round_total = time.time() - round_start
        print(f"    [Round Summary] Comp={round_comp_s:.3f}s (max of {args.n_agents} clients), "
              f"Agg={agg_time:.3f}s, "
              f"Comm={comm_total_mb_per_round:.4f} MB, "
              f"Total={round_total:.3f}s")

    # ═══════════════════════════════════════════════════════════════════════
    # Phase 3: Distribute to tester + evaluate
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n=== Phase 3: Distribute to tester ===")

    final_agg_start = time.time()
    client_adapters_dict = {
        cid: ul_trainer.ul_agents[cid].get_adapters_for_aggregation()
        for cid in range(args.n_agents)
    }
    budget_record = collections.defaultdict(list)
    for cid in range(args.n_agents):
        budget = ul_trainer._client_meta[cid]['budget']
        budget_record[budget].append(cid)

    aggregated = ul_trainer.scale_wise_adapter_fedavg(client_adapters_dict, budget_record)
    ul_trainer.distribute_aggregated_adapters(aggregated, fl_trainer.tester)

    for cid, ul_agent in ul_trainer.ul_agents.items():
        ul_agent.run_stage4_inference(mode='unlearned')

    eval_results = ul_trainer.global_evaluate_unlearning(forget_classes)
    final_agg_time = time.time() - final_agg_start
    peak_gpu_mem_mb = get_peak_gpu_memory_mb()

    # ── MIA Evaluation ─────────────────────────────────────────────────────
    if (getattr(args, 'eval_mia', False) or os.environ.get('RUN_MIA', '') == '1') and len(forget_classes) > 1:
        print("[MIA] Skipped: current MIA helper expects one forget class; "
              f"received {forget_classes}.")
        eval_results['MIA_Accuracy'] = None
    elif getattr(args, 'eval_mia', False) or os.environ.get('RUN_MIA', '') == '1':
        # Switch checkpoint.dir so MIA results go to test_unlearned/,
        # not over the original FL checkpoint.
        save_dir = os.path.join(args.dir_save, 'test_unlearned')
        os.makedirs(save_dir, exist_ok=True)
        checkpoint.dir = save_dir

        from unlearning.mia_evaluator import MIAEvaluator
        # Pass Phase 1 ul_agent so shadow models can reuse saliency + adapter (skip Stage 1+2)
        # Pass pure_original_models so shadow models start from clean FL weights (no data leak)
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
    else:
        eval_results['MIA_Accuracy'] = None
# 🚨🚨🚨 [新增] Phase 4: Relearning Attack (ReA) 🚨🚨🚨
    if (getattr(args, 'eval_mia', False) or os.environ.get('RUN_MIA', '') == '1') and len(forget_classes) > 1:
        print("[ReA] Skipped: current ReA helper expects one forget class; "
              f"received {forget_classes}.")
        eval_results['ReA_Scores'] = None
    elif getattr(args, 'eval_mia', False) or os.environ.get('RUN_MIA', '') == '1':
        print(f"\n{'='*60}")
        print(f"  Phase 4: Evaluating Relearning Accuracy (ReA)")
        print(f"{'='*60}")
        
        # 獲取遺忘後的全局目標模型
        target_model = tester.model_list[tester.budget_to_model(max(tester.fractions))]
        
        # 獲取 Class 6 的專屬訓練集與測試集
        fg_train_loader, fg_test_loader = get_global_forget_loaders(args, forget_class)
        
        # 跑 5 個 Epoch 的重學習微調
        rea_scores = relearning_attack(target_model, fg_train_loader, fg_test_loader, fl_trainer.device, epochs=5)
        eval_results['ReA_Scores'] = rea_scores
    # ═══════════════════════════════════════════════════════════════════════
    # Final Summary
    # ═══════════════════════════════════════════════════════════════════════
    stage23_time = sum(comp_per_round_s)
    total_comp = stage12_time + stage23_time + final_agg_time
    total_comm = comm_cumulative_mb
    wall_clock_avg_s = (
        sum(comp_per_round_s) / len(comp_per_round_s)
        if comp_per_round_s else 0.0
    )
    wall_clock_max_s = max(comp_per_round_s) if comp_per_round_s else 0.0

    print(f"\n{'='*60}")
    print(f"  Unlearning Comm & Comp Measurement Results")
    print(f"{'='*60}")
    print(f"  ── Resource Footprint ──")
    print_adapter_resource_stats(resource_stats)
    print(f"  GPU memory peak:        {peak_gpu_mem_mb:.2f} MB")
    print(f"  ── Computation (Comp) ──")
    print(f"  Stage 1+2 (all clients, sequential): {stage12_time:.2f} s")
    print(f"  Stage 3 per round (wall-clock max):  {comp_per_round_s}")
    print(f"  Wall-clock/round avg:   {wall_clock_avg_s:.2f} s")
    print(f"  Wall-clock/round max:   {wall_clock_max_s:.2f} s")
    print(f"  Stage 3 total (sum of max per round): {comp_cumulative_s:.2f} s")
    print(f"  Aggregation (server): {final_agg_time:.2f} s")
    print(f"  Total Comp: {total_comp:.2f} s")
    print(f"  ── Communication (Comm) ──")
    print(f"  Adapter size (fraction=1.0): {adapter_mb:.4f} MB")
    print(f"  Comm per round: {comm_total_mb_per_round:.4f} MB  "
          f"(upload: {comm_upload_mb_per_round:.4f} + download: {comm_download_mb_per_round:.4f})")
    print(f"  Total Comm ({n_rounds} rounds): {total_comm:.4f} MB")
    print(f"  ── Unlearning Quality ──")
    print(f"  FA (Forget Acc): {eval_results['FA']:.2f}%")
    print(f"  RA (Retain Acc): {eval_results['RA']:.2f}%")
    print(f"  Global Test Acc: {eval_results['Global_Test_Acc']:.2f}%")
    if eval_results['MIA_Accuracy'] is not None:
        print(f"  MIA Accuracy:   {eval_results['MIA_Accuracy']:.2f}%  (random: 50.00%)")
    print(f"{'='*60}")
    print(f"\n  Comp_Ulearn = {total_comp:.2f} s")
    print(f"  Comm_Ulearn = {total_comm:.4f} MB")

    # Save to file
    results_path = os.path.join(checkpoint.dir, 'unlearning_comm_comp.txt')
    with open(results_path, 'w') as f:
        f.write(f"Comp_Ulearn (s) = {total_comp:.4f}\n")
        f.write(f"Comm_Ulearn (MB) = {total_comm:.4f}\n")
        f.write(f"Stage12_time (s) = {stage12_time:.4f}\n")
        f.write(f"Comp_per_round (s) = {comp_per_round_s}\n")
        f.write(f"Wall_clock_per_round_avg (s) = {wall_clock_avg_s:.4f}\n")
        f.write(f"Wall_clock_per_round_max (s) = {wall_clock_max_s:.4f}\n")
        f.write(f"Comp_cumulative (s) = {comp_cumulative_s:.4f}\n")
        f.write(f"Aggregation_time (s) = {final_agg_time:.4f}\n")
        f.write(f"Adapter_mb_per_round (MB) = {comm_total_mb_per_round:.4f}\n")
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
    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
