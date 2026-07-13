"""
unlearning/mia_evaluator.py — Membership Inference Attack Evaluator for SFedHIFI.

Implements the Shadow Model Attack (Yeom et al. / Salem et al.), strictly following
the CVPR baseline protocol in utils.py.

Can be used as:
    from unlearning.mia_evaluator import MIAEvaluator
    mia = MIAEvaluator(fl_trainer, tester, loader, ul_trainer, args)
    mia_results = mia.run()
"""

import os
import copy
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from spikingjelly.activation_based import functional

from .unlearning_trainer import parse_forget_classes, sync_forget_class_args


# ──────────────────────────────────────────────────────────────────────────────
# Deepcopy helper: bypasses unpicklable attrs (file handles, modules, etc.)
# ──────────────────────────────────────────────────────────────────────────────

def _deepcopy_agent(agent):
    """Deepcopy an Agent, temporarily removing unpicklable attrs."""
    # These attrs cause "cannot pickle '...' object" errors
    attrs_to_restore = {
        'ckp': getattr(agent, 'ckp', None),
        'module': getattr(agent, 'module', None),
    }
    agent.ckp = None
    agent.module = None
    try:
        return copy.deepcopy(agent)
    finally:
        for k, v in attrs_to_restore.items():
            setattr(agent, k, v)


# ──────────────────────────────────────────────────────────────────────────────
# Attack model: FCNet
# ──────────────────────────────────────────────────────────────────────────────

class FCNet(nn.Module):
    """Binary membership classifier: model logits → member vs non-member."""

    def __init__(self, num_classes, dim_hidden=32, dim_out=2):
        super().__init__()
        self.fc1 = nn.Linear(num_classes, dim_hidden)
        self.fc2 = nn.Linear(dim_hidden, dim_hidden)
        self.fc3 = nn.Linear(dim_hidden, dim_out)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def get_model_outputs(model, loader, device):
    """
    Run model on loader and return all [num_classes] logits.
    Handles SNN time-steps natively via TET averaging.
    """
    model.eval()
    all_outputs = []
    all_labels = []

    if hasattr(model, 'model_list'):
        max_frac = max(model.fractions) if hasattr(model, 'fractions') else 1.0
        model_id = model.budget_to_model(max_frac) if hasattr(model, 'budget_to_model') else -1
        eval_model = model.model_list[model_id] if model_id >= 0 else model
    else:
        eval_model = model

    eval_model = eval_model.to(device)
    with torch.no_grad():
        for img, label in loader:
            img = img.to(device)
            functional.reset_net(eval_model)
            output = eval_model(img)          # [T, B, num_classes]
            # Safety guard for SNN: TET average only valid for 3D output [T, B, C]
            if output.dim() == 3:
                output = output.mean(dim=0)   # TET average → [B, num_classes]
            all_outputs.append(output.cpu())
            all_labels.append(label)

    return torch.cat(all_outputs, dim=0), torch.cat(all_labels, dim=0)


def reduce_majority(x, y, classes):
    """
    Balance dataset globally so that y=0 and y=1 are 1:1.
    Keeps the minority class fully, down-samples the majority to match.
    """
    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]

    if len(idx_0) == 0 or len(idx_1) == 0:
        return x, y, classes

    keep_idx = idx_0 if len(idx_0) <= len(idx_1) else idx_1
    drop_idx = idx_1 if len(idx_0) <= len(idx_1) else idx_0
    keep_idx = np.concatenate([
        keep_idx,
        np.random.choice(drop_idx, len(keep_idx), replace=False)
    ])

    perm = np.random.permutation(len(keep_idx))
    keep_idx = keep_idx[perm]
    return x[keep_idx], y[keep_idx], classes[keep_idx]


def train_attack_model(attack_model, train_x, train_y, device, n_epochs=30, batch_size=64):
    """Train the FCNet attack model."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        attack_model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4
    )

    train_ds = TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.long)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    attack_model.train()
    for epoch in range(n_epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = attack_model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    [Attack] Epoch {epoch+1}/{n_epochs}  loss={epoch_loss:.4f}")

    return attack_model


def evaluate_attack_model(attack_model, test_x, test_y, device):
    """Evaluate attack model. Returns accuracy."""
    attack_model.eval()
    with torch.no_grad():
        logits = attack_model(torch.tensor(test_x, dtype=torch.float32).to(device))
        pred = logits.argmax(dim=1).cpu().numpy()
    return accuracy_score(test_y, pred)


def train_one_shadow(agent, retain_loader, forget_loader, args, device,
                     reuse_ul_agent=None):
    """
    Train one shadow model on the same client data.

    If reuse_ul_agent is provided (from Phase 1), skip Stage 1+2 and reuse
    saliency masks. Creates fresh adapters on the shadow model so hooks are
    registered correctly and Af weights are trained in isolation.

    Returns the shadow unlearning agent with injected patch.
    """
    from unlearning.agent_unlearning import SFedHIFIUnlearningAgent
    from unlearning.sparse_adapter import freeze_model_backbone, FLANCFILTERBankAdapter

    budget = max(agent.fractions)
    ul_agent = SFedHIFIUnlearningAgent(agent, args)
    ul_agent.device = device

    if reuse_ul_agent is not None:
        # ── Reuse Stage 1 saliency only (Stage 2 adapters are rebuilt fresh) ──
        print("    [Shadow] Reusing saliency from Phase 1 (Stage 1 skipped)")

        ul_agent.saliency_masks = copy.deepcopy(reuse_ul_agent.saliency_masks)
        ul_agent.raw_fire_rates = copy.deepcopy(reuse_ul_agent.raw_fire_rates)
        ul_agent.param_masks = copy.deepcopy(reuse_ul_agent.param_masks)
        # Build adapters FRESH on the shadow agent's model (hooks register correctly)
        ul_agent.filterbank_adapters = {}

        # ✅ 先获取正确的目标模型（和 Phase 1 保持一致）
        model, model_id = ul_agent._get_model_for_client(None, budget)

        # ✅ 然后精准冻结这一个被选中的模型
        freeze_model_backbone(model)

        # ResNet: filter banks are nested inside submodules — use same traversal as run_stage2
        is_resnet = hasattr(args, 'model') and 'resnet' in args.model.lower()
        if is_resnet:
            def get_nested_attr(obj, attr_path):
                curr = obj
                for part in attr_path.split('.'):
                    curr = getattr(curr, part)
                return curr

            base_model = model
            while hasattr(base_model, 'module') or hasattr(base_model, 'model'):
                base_model = getattr(base_model, 'module', getattr(base_model, 'model', base_model))

            for fb_name, mask in ul_agent.param_masks.items():
                try:
                    fb_tensor = get_nested_attr(base_model, fb_name)
                    adapter = FLANCFILTERBankAdapter(
                        model=model,
                        filter_bank_name=fb_name,
                        saliency_mask=mask,
                        scale=1.0
                    )
                    ul_agent.filterbank_adapters[fb_name] = adapter
                    print(f"    [Shadow-ResNet] Injected clean adapter for {fb_name} "
                          f"(Af norm={adapter.Af.norm().item():.6f})")
                except AttributeError:
                    print(f"    [Shadow] Attribute {fb_name} not found in ResNet, skipping.")
        else:
            for fb_name, mask in ul_agent.param_masks.items():
                if hasattr(model, fb_name):
                    adapter = FLANCFILTERBankAdapter(
                        model=model,
                        filter_bank_name=fb_name,
                        saliency_mask=mask,
                        scale=1.0
                    )
                    ul_agent.filterbank_adapters[fb_name] = adapter
                    print(f"    [Shadow] Injected clean adapter for {fb_name} "
                          f"(Af norm={adapter.Af.norm().item():.6f})")

        # Store patch model ref and id for init_stage3
        model_id = ul_agent.base_agent.budget_model.get(budget, 0)
        ul_agent._patch_model = model
        ul_agent._patch_model_id = model_id

    else:
        # ── Full Stage 1+2 pipeline ────────────────────────────────────────
        if forget_loader is not None:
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
    # ✅ Bug 3 fix: 影子模型训练轮数与目标模型完全对齐
    n_rounds = getattr(args, 'unlearn_rounds', 10)
    print(f"    [Shadow] Running Stage 3 for {n_rounds} round(s) ...")
    for r in range(n_rounds):
        ul_agent.run_stage3_one_epoch(retain_loader, forget_loader, epoch=r)

    return ul_agent


# ──────────────────────────────────────────────────────────────────────────────
# Main Evaluator
# ──────────────────────────────────────────────────────────────────────────────

class MIAEvaluator:
    """
    Shadow Model Attack evaluator.

    Args:
        fl_trainer:     Trainer instance (holds agent_list)
        tester:         Agent instance at n_agents index (global model)
        loader:         Data instance (has loader_train and loader_test)
        ul_trainer:     UnlearningTrainer instance (for split data)
        args:           parsed args
        ul_agent:       Pre-computed SFedHIFIUnlearningAgent from Phase 1
                        (provides saliency masks and filterbank adapters to reuse)
        n_shadow:       number of shadow models (default 3)
        n_epochs_attack: attack model training epochs (default 30)
        client_id:      which client to use for forget/retain split (default 0)
    """

    def __init__(self, fl_trainer, tester, loader, ul_trainer, args,
                 ul_agent=None, original_models=None, n_shadow=3,
                 n_epochs_attack=30, client_id=0):
        self.fl_trainer = fl_trainer
        self.tester = tester
        self.loader = loader
        self.ul_trainer = ul_trainer
        self.args = args
        self.device = fl_trainer.device
        self.n_shadow = n_shadow
        self.n_epochs_attack = n_epochs_attack
        self.client_id = client_id
        # Pre-computed from Phase 1: reuse saliency + adapter for all shadow models
        self.ul_agent = ul_agent
        # Pure original FL models (saved before Phase 1/2 modifies model_list).
        # Shadow models MUST start from these, not the post-unlearning agent.
        self.original_models = original_models

    def run(self):
        args = self.args
        device = self.device
        forget_classes = parse_forget_classes(args)
        if not forget_classes:
            raise ValueError(
                "MIA requires a valid forget class; set --forget_class or --forget_classes."
            )
        sync_forget_class_args(args, forget_classes)
        forget_class = forget_classes[0]

        # ── Build target (attack test) dataset from unlearned model ─────────────
        print(f"\n{'='*50}")
        print(f"MIA Evaluation — Shadow Model Attack")
        print(f"  Forget class : {forget_class}")
        print(f"  n_shadow     : {self.n_shadow}")
        print(f"  n_epochs_attack: {self.n_epochs_attack}")
        print(f"{'='*50}")

        client_train_loader = self.loader.loaders_train[self.client_id]
        global_test_loader = self.loader.loader_test

        target_model = self.tester.model_list[
            self.tester.budget_to_model(max(self.tester.fractions))
        ].to(device)

        print("  Collecting target model outputs on ALL TRAIN data ...")
        out_train, labels_train = get_model_outputs(target_model, client_train_loader, device)
        print("  Collecting target model outputs on ALL TEST data ...")
        out_test, labels_test = get_model_outputs(target_model, global_test_loader, device)

        target_x = torch.cat([out_train, out_test], dim=0).numpy()
        target_classes = torch.cat([labels_train, labels_test], dim=0).numpy()
        # ── Attack label: y=0 forget class, y=1 retain class (matches utils.py) ───
        target_y = np.ones(len(target_classes))
        target_y[target_classes == forget_class] = 0

        print(f"  Target data: {len(target_x)} samples "
              f"(forget class {forget_class} / y=0: {(target_y==0).sum()}, "
              f"retain / y=1: {(target_y==1).sum()})")

        # ── Train shadow models & collect attack training data ──────────────────
        print(f"\n{'='*50}")
        print(f"Training {self.n_shadow} shadow model(s) ...")
        print(f"{'='*50}")

        D_f_idx, D_r_idx = self.ul_trainer._split_client_data(self.client_id)
        forget_loader = self.ul_trainer._make_subset_loader(self.client_id, D_f_idx)
        retain_loader = self.ul_trainer._make_subset_loader(self.client_id, D_r_idx)
        agent = self.fl_trainer.agent_list[self.client_id]

        attack_x_list, attack_y_list, attack_classes_list = [], [], []

        for s_idx in range(self.n_shadow):
            set_seed(42 + s_idx)
            print(f"\n--- Shadow model {s_idx+1}/{self.n_shadow} ---")

            # Deepcopy agent but avoid unpicklable file handles in ckp.log_file
            saved_log_file = agent.ckp.log_file
            agent.ckp.log_file = None
            shadow_agent = _deepcopy_agent(agent)
            agent.ckp.log_file = saved_log_file

            shadow_agent.device = device
            # Use pure original FL models, NOT the post-unlearning agent.model_list
            if self.original_models is not None:
                shadow_agent.model_list = [
                    copy.deepcopy(m).to(device) for m in self.original_models
                ]
            else:
                shadow_agent.model_list = [
                    copy.deepcopy(m).to(device) for m in agent.model_list
                ]
            for m in shadow_agent.model_list:
                m.to(device)

            ul_shadow_agent = train_one_shadow(
                shadow_agent, retain_loader, forget_loader, args, device,
                reuse_ul_agent=self.ul_agent
            )

            shadow_model = ul_shadow_agent.base_agent.model_list[
                shadow_agent.budget_to_model(max(shadow_agent.fractions))
            ].to(device)

            print("  Collecting shadow outputs on TRAIN data ...")
            s_out_train, s_lab_train = get_model_outputs(shadow_model, client_train_loader, device)
            print("  Collecting shadow outputs on TEST data ...")
            s_out_test, s_lab_test = get_model_outputs(shadow_model, global_test_loader, device)

            sx = torch.cat([s_out_train, s_out_test], dim=0).numpy()
            sc = torch.cat([s_lab_train, s_lab_test], dim=0).numpy()
            # ── Attack label: y=0 forget class, y=1 retain class (matches utils.py) ───
            sy = np.ones(len(sc))
            sy[sc == forget_class] = 0

            attack_x_list.append(sx)
            attack_y_list.append(sy)
            attack_classes_list.append(sc)

        attack_x = np.concatenate(attack_x_list, axis=0)
        attack_y = np.concatenate(attack_y_list, axis=0)
        attack_classes = np.concatenate(attack_classes_list, axis=0)

        # ── Balance & train attack model ──────────────────────────────────────
        print(f"\n{'='*50}")
        print("Balancing and training attack model ...")
        print(f"{'='*50}")

        num_classes = getattr(args, 'num_classes', None)
        if num_classes is None:
            num_classes = 100 if 'cifar100' in args.data_train.lower() else 10
        attack_model = FCNet(num_classes=num_classes, dim_hidden=32).to(device)

        attack_x_bal, attack_y_bal, _ = reduce_majority(attack_x, attack_y, attack_classes)
        print(f"  After balancing: {len(attack_x_bal)} attack training samples")

        attack_model = train_attack_model(
            attack_model, attack_x_bal, attack_y_bal, device,
            n_epochs=self.n_epochs_attack, batch_size=args.batch_size
        )

        # ── Evaluate on unlearned model ────────────────────────────────────────
        print(f"\n{'='*50}")
        print("Evaluating attack on unlearned model ...")
        print(f"{'='*50}")

        target_x_bal, target_y_bal, target_classes_bal = reduce_majority(
            target_x, target_y, target_classes
        )

        overall_acc = evaluate_attack_model(attack_model, target_x_bal, target_y_bal, device)
        print(f"\n  Overall Balanced MIA Accuracy: {overall_acc:.2%}  (random: 50.00%)")

        # Per-class breakdown (diagnostic: attack accuracy per original label)
        print(f"\n  Per-class MIA Accuracy (by original class label):")
        print(f"  {'Class':<8} {'N_bal':<8} {'MIA Acc':<10} {'Note'}")
        print(f"  {'-'*50}")

        per_class_results = []
        for c in range(num_classes):
            mask = (target_classes_bal == c)
            if mask.sum() == 0:
                print(f"  {c:<8} {'0':<8} {'N/A':<10}")
                continue
            cx, cy = target_x_bal[mask], target_y_bal[mask]
            acc_c = evaluate_attack_model(attack_model, cx, cy, device)
            note = "(forget / y=0)" if c == forget_class else "(retain / y=1)"
            print(f"  {c:<8} {cy.shape[0]:<8} {acc_c:>8.2%}   {note}")
            per_class_results.append({
                'class': c, 'n_samples_bal': int(cy.shape[0]),
                'mia_acc': acc_c, 'note': note
            })

        # ── Save results ────────────────────────────────────────────────────────
        save_dir = os.path.join(self.ul_trainer.fl_trainer.ckp.dir, 'MIA_results')
        os.makedirs(save_dir, exist_ok=True)

        df = pd.DataFrame(per_class_results)
        csv_path = os.path.join(save_dir, f'MIA_class{forget_class}.csv')
        df.to_csv(csv_path, index=False)

        with open(os.path.join(save_dir, f'MIA_summary_class{forget_class}.txt'), 'w') as f:
            f.write(f"MIA Results - forget_class={forget_class}\n")
            f.write(f"Overall MIA Accuracy: {overall_acc:.2%}  (random baseline: 50.00%)\n")
            f.write(f"n_shadow={self.n_shadow}, n_epochs_attack={self.n_epochs_attack}\n")

        print(f"\n  MIA results saved to {save_dir}/")
        print(f"{'='*50}")

        return {
            'MIA_Accuracy': overall_acc,
            'per_class': per_class_results,
            'csv_path': csv_path,
        }
