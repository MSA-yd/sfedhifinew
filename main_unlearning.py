"""
main_unlearning.py — Entry point for the SFedHIFI SNN Unlearning pipeline.

Usage:
    # Resume from a pre-trained FL checkpoint and run class unlearning
    python main_unlearning.py --resume 200 --forget_class 6 --unlearn_epochs 10

    # Evaluate after unlearning
    python main_unlearning.py --resume 200 --unlearn --forget_class 6 --eval_unlearned --eval_restored
"""

import os
import sys
import random

import torch
import numpy as np

# Add parent dir to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Parse base FL args first, then overlay unlearning args
from option import parser as base_parser
from unlearning.unlearning_option import get_unlearning_parser

# Merge: add unlearning-specific arguments onto the base parser,
# then parse everything together so no flags are lost.
# Skip actions already present in base_parser to avoid conflicts
# (e.g. --unlearn, --unlearn_lr are in both option.py and unlearning_option.py).
ul_parser = get_unlearning_parser()
base_option_strings = {a.option_strings[0] for a in base_parser._actions if a.option_strings}
for action in ul_parser._actions:
    if action.option_strings and action.option_strings[0] not in base_option_strings:
        base_parser._add_action(action)

args = base_parser.parse_args()

import template as _tmpl
_tmpl.set_template(args)

# Post-process: replicate option.py logic skipped during import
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

# ---------------------------------------------------------------------------
# Seed setup (must match main_FL.py for reproducibility)
# ---------------------------------------------------------------------------
random.seed(0)
torch.manual_seed(args.seed)
np.random.seed(0)
if not args.cpu:
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True

# ---------------------------------------------------------------------------
# Core infrastructure imports (same as main_FL.py)
# ---------------------------------------------------------------------------
import utility
from data import Data
import model as Model
from loss import Loss
from trainer_FL import Trainer
from model.agent_federation import Agent

# ---------------------------------------------------------------------------
# Unlearning-specific imports
# ---------------------------------------------------------------------------
from unlearning.unlearning_trainer import UnlearningTrainer, parse_forget_classes


def main():
    device = torch.device('cpu' if args.cpu else 'cuda')

    print("=" * 60)
    print("SFedHIFI SNN Federated Class Unlearning Pipeline")
    print(f"  Forget class : {getattr(args, 'forget_class', 'N/A')}")
    print(f"  Forget classes: {getattr(args, 'forget_classes', '') or '(single-class mode)'}")
    print(f"  Delete protocol: {getattr(args, 'delete_protocol', 'single')}")
    print(f"  Resume from   : epoch {args.resume or 'scratch'}")
    print(f"  Checkpoint dir: {args.ckpt_dir or '(default)'}")
    print(f"  Unlearn epochs: {args.unlearn_epochs}  (legacy, per-client epochs)")
    print(f"  Unlearn rounds: {getattr(args, 'unlearn_rounds', 10)}  (communication rounds, 1 ep/round)")
    print(f"  Retain ratio : {args.retain_ratio}")
    print(f"  topk_layer   : {args.topk_layer}")
    print(f"  eta          : {args.eta}")
    print(f"  Adapter place: {getattr(args, 'adapter_placement', 'filterbank_core')}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Set up FL infrastructure
    # ------------------------------------------------------------------
    # --ckpt_dir overrides dir_save so checkpoint.dir points to the right experiment
    # Key: checkpoint.dir = os.path.join(dir_save, load) when load != '',
    # so we set args.load (not dir_save) to bypass the auto-timestamp logic.
    if args.ckpt_dir:
        args.load = args.ckpt_dir
        args.save = ''     # not used when load is set

    checkpoint = utility.checkpoint(args)
    # checkpoint.dir is used for save/write_log; override it to the real path.
    # When --ckpt_dir is set, checkpoint.dir would be garbled by os.path.join;
    # fix it directly so save/log go to the right place.
    if args.ckpt_dir:
        checkpoint.dir = args.ckpt_dir
    ckpt_model_dir = args.ckpt_dir if args.ckpt_dir else checkpoint.dir
    checkpoint.write_log(str(args))

    loader = Data(args)
    print(f"Loaders: train={len(loader.loader_train.dataset)}, "
          f"test={len(loader.loader_test.dataset)}, "
          f"n_agents={args.n_agents}")

    # Build agent list — one per FL client + tester
    agent_list = [
        Agent(args, checkpoint, my_id)
        for my_id in range(args.n_agents)
    ]
    tester = Agent(args, checkpoint, args.n_agents)   # fixed-id tester
    agent_list.append(tester)

    # Attach losses and optimizers (needed before Trainer can use them)
    for agent in agent_list:
        agent.make_loss_all(Loss)
        tester.make_loss_all(Loss)

    # Trainer's __init__ calls make_optimizer_all which loads optimizer.pt from
    # the FL checkpoint — not needed for unlearning. Temporarily clear args.load
    # to skip it, then restore so Step 2's load_all() still works.
    _saved_load = args.load
    args.load = ''
    fl_trainer = Trainer(args, loader, agent_list, checkpoint)
    args.load = _saved_load

    # ------------------------------------------------------------------
    # Step 2: Load FL checkpoint if resuming
    # ------------------------------------------------------------------
    if args.resume:
        # checkpoint.dir is already dir_save/save (e.g. ./experiment/test/model).
        # When --ckpt_dir is set, checkpoint.dir auto-points to the right place.
        print(f"\n>>> Resuming FL from epoch {args.resume}, "
              f"loading from {ckpt_model_dir} ...")
        for agent in agent_list:
            agent.load_all(
                ckpt_model_dir,
                pretrained='',
                load='checkpoint',
                resume=args.resume,
                cpu=args.cpu
            )
        print("Checkpoint loaded.")

        # 🌟 探針 1：打印加載後的真實權重 Norm
        test_model = agent_list[0].model_list[0]
        fb_weight = getattr(test_model, 'filter_bank_1', None)
        if fb_weight is not None:
            print(f"\n[DEBUG 探針 1] Checkpoint 加載完畢！")
            print(f"[DEBUG 探針 1] Client 0 模型的 filter_bank_1 Norm: {fb_weight.norm().item():.4f}\n")

    # ------------------------------------------------------------------
    # Step 3: Run unlearning
    # ------------------------------------------------------------------
    ul_trainer = UnlearningTrainer(fl_trainer, args)

    if args.unlearn:
        forget_classes = parse_forget_classes(args)
        if not forget_classes:
            raise ValueError(
                "[main_unlearning] Specify --forget_class 6 or "
                "--forget_classes 6,8,9 for federated unlearning."
            )
        print(f"\n>>> Federated Class Unlearning: forget_classes = {forget_classes}")
        results = ul_trainer.federated_delete_requests(forget_classes)

        print("\n=== Final Results ===")
        print(f"  FA={results['FA']:.2f}%  RA={results['RA']:.2f}%  "
              f"Global={results['Global_Test_Acc']:.2f}%")

        # Save aggregated patch
        if args.save_patch:
            save_dir = os.path.dirname(args.save_patch)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            try:
                torch.save(results, args.save_patch)
                print(f"Results saved to {args.save_patch}")
            except Exception as e:
                print(f"Warning: could not save patch: {e}")
    # ------------------------------------------------------------------
    # Step 4: Evaluation
    # ------------------------------------------------------------------
    if args.eval_unlearned:
        if not ul_trainer.ul_agents:
            raise RuntimeError(
                "[main_unlearning] Cannot run evaluation: no unlearning agent found. "
                "Run with --unlearn first, or check --forget_class was specified correctly."
            )
        print("\n>>> Running unlearning evaluation ...")
        results = ul_trainer.evaluate_unlearning()
        print("\n=== Final Results ===")
        for k, v in results.items():
            print(f"  {k}: {v}")

    print("\nDone.")


if __name__ == '__main__':
    main()
