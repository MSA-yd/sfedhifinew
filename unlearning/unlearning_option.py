"""
Command-line argument parser for the SFedHIFI unlearning pipeline.

Adds unlearning-specific arguments on top of the base FL arguments.
"""

import argparse


def get_unlearning_parser():
    parser = argparse.ArgumentParser(
        description='SFedHIFI SNN Unlearning',
        add_help=False
    )

    # === Unlearning trigger ===
    ul_group = parser.add_argument_group('Unlearning Configuration')
    ul_group.add_argument('--unlearn', action='store_true',
                          help='Enable unlearning mode (run after FL training)')
    ul_group.add_argument('--resume', type=str, default='',
                          help='Resume FL training from this checkpoint epoch')
    ul_group.add_argument('--retain_ratio', type=float, default=0.8,
                          help='Fraction of client data to retain as D_r '
                               '(sample unlearning, 0-1, default: 0.8)')
    ul_group.add_argument('--forget_class', type=int, default=-1,
                          help='Class label to forget (class unlearning, -1 = disabled). '
                               'If specified, takes precedence over --retain_ratio')
    ul_group.add_argument('--forget_classes', type=str, default='',
                          help='Comma-separated class labels for multi-class deletion, '
                               'e.g. "6,8,9". Overrides --forget_class when set.')
    ul_group.add_argument('--delete_protocol', type=str, default='single',
                          choices=['single', 'multi_union', 'sequential_training',
                                   'sequential', 'patch_composition', 'both'],
                          help='Deletion request protocol. single uses --forget_class; '
                               'multi_union trains one patch on the union D_f; '
                               'sequential_training continues the same patch across '
                               'ordered requests; patch_composition trains independent '
                               'single-class patches and composes them.')
    ul_group.add_argument('--method', type=str, default='spikebypass',
                          choices=['spikebypass', 'full_model_ft', 'dense_fb_adapter',
                                   'random_mask_adapter', 'naive_channel_saliency',
                                   'local_mask_fedavg', 'mask_normalized_fedavg',
                                   'consensus_mask_fedavg'],
                          help='Unlearning method/baseline to run.')
    ul_group.add_argument('--mask_strategy', type=str, default='local',
                          choices=['local', 'consensus', 'random', 'dense',
                                   'naive_channel', 'basis_aligned'],
                          help='Saliency/mask construction strategy.')
    ul_group.add_argument('--aggregation', type=str, default='vanilla',
                          choices=['vanilla', 'mask_normalized'],
                          help='Federated adapter aggregation rule.')
    ul_group.add_argument('--objective', type=str, default='combined',
                          choices=['retain_only', 'forget_only', 'combined'],
                          help='Unlearning objective ablation.')
    ul_group.add_argument('--protocol', type=str, default='single',
                          choices=['single', 'multi_union', 'sequential',
                                   'sequential_training', 'patch_composition'],
                          help='Strong-submission protocol alias; runners mirror this to delete_protocol.')
    ul_group.add_argument('--model_scale', type=float, default=1.0,
                          choices=[0.25, 0.5, 0.75, 1.0],
                          help='Model scale selected for strong-submission sweeps.')
    ul_group.add_argument('--unlearning_seed', type=int, default=None,
                          help='Seed controlling only unlearning-stage randomness.')
    ul_group.add_argument('--results_root', type=str, default='results',
                          help='Root directory for unified strong-submission outputs.')
    ul_group.add_argument('--run_dir', type=str, default='',
                          help='Concrete output directory for one strong-submission run.')
    ul_group.add_argument('--skip_strict_unlearning_asserts', action='store_true',
                          help='Disable expensive unlearning invariant assertions.')
    ul_group.add_argument('--verbose_saliency', action='store_true',
                          help='Print per-layer fire-rate hook diagnostics.')
    ul_group.add_argument('--composition_rule', type=str, default='sum',
                          choices=['sum', 'mean', 'scaled_sum'],
                          help='Patch composition rule for future composition experiments.')
    ul_group.add_argument('--composition_scale', type=float, default=1.0,
                          help='Scale used when --composition_rule scaled_sum is enabled.')
    ul_group.add_argument('--sequential_forget_scope', type=str, default='all_seen',
                          choices=['current_only', 'all_seen'],
                          help='Sequential deletion scope. all_seen means each step should '
                               'retain all previously requested forget classes.')
    ul_group.add_argument('--multi_retain_scope', type=str, default='union',
                          choices=['union', 'current'],
                          help='Retain-set scope for multi-class deletion.')

    # === Stage 1: Saliency ===
    sal_group = parser.add_argument_group('Stage 1 — Saliency Computation')
    sal_group.add_argument('--topk_layer', type=int, default=4,
                           help='Number of top fire-rate layers to mask (default: 4)')
    sal_group.add_argument('--eta', type=float, default=0.99,
                           help='Firing-rate mass fraction threshold (0-1, default: 0.99). '
                                'Top eta fraction of channels per layer are selected.')
    sal_group.add_argument('--adapter_placement', type=str, default='filterbank_core',
                           choices=['filterbank_core', 'shallow_fb', 'deep_fb',
                                    'original', 'shallow', 'deep'],
                           help='Filter-bank adapter placement for ablation. '
                                'filterbank_core/original: filter_bank_1 + filter_bank_2; '
                                'shallow_fb/shallow: filter_bank_1 only; '
                                'deep_fb/deep: filter_bank_2 only.')

    # === Stage 3: BPTT Training ===
    bptt_group = parser.add_argument_group('Stage 3 — BPTT Training')
    bptt_group.add_argument('--unlearn_lr', type=float, default=1e-3,
                            help='Adapter learning rate (default: 1e-3)')
    bptt_group.add_argument('--unlearn_wd', type=float, default=1e-4,
                            help='Adapter weight decay (default: 1e-4)')
    bptt_group.add_argument('--surrogate_alpha', type=float, default=1.0,
                            help='ATan surrogate gradient alpha (default: 1.0, '
                                 'paper recommends 1.0 for early phase, 2.0 for late)')
    bptt_group.add_argument('--unlearn_alpha', type=float, default=3.0,
                            help='Forget-loss weight in total_loss = loss_retain + alpha * loss_forget '
                                 '(default: 3.0). Lower values (e.g. 0.05-0.1) protect D_r better.')
    bptt_group.add_argument('--unlearn_epochs', type=int, default=10,
                             help='Number of BPTT training epochs on D_r (default: 10)')
    bptt_group.add_argument('--unlearn_rounds', type=int, default=10,
                             help='Number of communication rounds for federated unlearning. '
                                  'In each round all clients train 1 epoch then aggregate. '
                                  '(default: 10)')

    # === Stage 4: Evaluation ===
    eval_group = parser.add_argument_group('Stage 4 — Evaluation')
    eval_group.add_argument('--eval_unlearned', action='store_true',
                             help='Evaluate in unlearned mode (patch active)')
    eval_group.add_argument('--eval_restored', action='store_true',
                             help='Evaluate in restored mode (patch zeroed)')
    eval_group.add_argument('--save_patch', type=str, default='',
                             help='Save adapter patch to this path after training')
    eval_group.add_argument('--plot_dir', type=str, default='',
                             help='Directory to save per-epoch D_f/D_r accuracy curves '
                                  '(default: project root)')

    # === MIA Evaluation ===
    mia_group = parser.add_argument_group('MIA — Membership Inference Attack')
    mia_group.add_argument('--eval_mia', action='store_true',
                          help='Run membership inference attack after unlearning')
    mia_group.add_argument('--n_shadow', type=int, default=3,
                          help='Number of shadow models for MIA (default: 3)')
    mia_group.add_argument('--n_epochs_attack', type=int, default=30,
                          help='Training epochs for attack model (default: 30)')
    mia_group.add_argument('--mia_client_id', type=int, default=0,
                          help='Client ID used for D_f / D_r split in MIA (default: 0)')

    # === Retrain Oracle Evaluation ===
    retrain_group = parser.add_argument_group('Retrain Oracle Evaluation')
    retrain_group.add_argument('--eval_retrain', action='store_true',
                              help='Evaluate the retrained oracle baseline '
                                   '(load --retrain_ckpt, measure DR/DF/MIA/ReA/DistRatio)')
    retrain_group.add_argument('--retrain_ckpt', type=str, default='',
                              help='Path to retrain experiment dir '
                                   '(e.g. ./experiment_retrain/fedavg_cifar10_retrain)')
    retrain_group.add_argument('--rea_epochs', type=int, default=20,
                              help='ReA fine-tuning epochs on retrain model (default: 20)')
    retrain_group.add_argument('--rea_lr', type=float, default=0.1,
                              help='ReA fine-tuning learning rate on retrain model (default: 0.1)')

    wandb_group = parser.add_argument_group('W&B Experiment Tracking')
    wandb_group.add_argument('--use_wandb', action='store_true',
                             help='Log metrics to Weights & Biases')
    wandb_group.add_argument('--wandb_project', type=str, default='SFedHIFI-Ablation',
                             help='W&B project name (default: SFedHIFI-Ablation)')
    wandb_group.add_argument('--wandb_entity', type=str, default='',
                             help='W&B entity/team (optional)')
    wandb_group.add_argument('--wandb_run_name', type=str, default='',
                             help='W&B run name (auto-generated if empty)')
    wandb_group.add_argument('--wandb_group', type=str, default='',
                             help='W&B run group, e.g. iid_cifar10_alpha')
    wandb_group.add_argument('--wandb_tags', type=str, default='',
                             help='Comma-separated W&B tags')
    wandb_group.add_argument('--wandb_mode', type=str, default='online',
                             choices=['online', 'offline', 'disabled'],
                             help='W&B mode (default: online)')

    return parser
