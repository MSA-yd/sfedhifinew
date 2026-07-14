import argparse
import template
import numpy as np

parser = argparse.ArgumentParser(description='Deep Kernel Clustering')


parser.add_argument('--T', type=int, default=10, help='simulating time-steps')
parser.add_argument('--alpha', type=float, default=0.3, help='dirichlet alpha (Non-IID; baseline uses 0.3/0.5/0.7)')
parser.add_argument('--tucker', action='store_true',
                    help='weather use tucker decomposition for anchors [FedFGA].')
parser.add_argument('--tucker_epochs', type=int, default=None, help='number of epochs for tucker aggregation.')
parser.add_argument('--merger_epoch', type=int, default=1, help='Tucker aggregation frequency: every [merger_epoch] epochs.')
parser.add_argument('--all_tucker', type=str, default=None,
                    help='use tucker decomposition for ablation')
parser.add_argument('--model_type', type=str, default='snn', help='[ann, snn] model type.')
parser.add_argument('--sn_type', type=str, default='lif', help='[LIF, IF] sn type.')
parser.add_argument('--classic', type=str, default=None, help='[fedavg, fedprox, fednova] classic FL method.')


# parser.add_argument('--gpus', nargs='+',default=None, type=str, help='gpus')

parser.add_argument('--debug', action='store_true',
                    help='Enables debug mode')
parser.add_argument('--template', default='',
                    help='You can set various templates in template.py')

# Hardware specifications
parser.add_argument('--n_threads', type=int, default=6,
                    help='number of threads for data loading')
parser.add_argument('--cpu', action='store_true',
                    help='disable CUDA training')
parser.add_argument('--n_GPUs', type=int, default=1,
                    help='number of GPUs')
parser.add_argument('--seed', type=int, default=1,
                    help='random seed')

parser.add_argument('--gpus', nargs='+',default=None, type=str, help='gpus')

# Data specifications
parser.add_argument('--dir_data', default='./data/',
                    help='dataset directory')
parser.add_argument('--data_train', default='CIFAR10',
                    help='train dataset name')
parser.add_argument('--data_test', default='CIFAR10',
                    help='test dataset name')
parser.add_argument('--dvs', action='store_true',
                    help='use dvs datasets.')
parser.add_argument('--n_colors', type=int, default=3,
                    help='number of color channels to use')
parser.add_argument('--no_flip', action='store_true',
                    help='disable flip augmentation')
parser.add_argument('--crop', type=int, default=1,
                    help='enables crop evaluation')

# Model specifications
parser.add_argument('--model', default='DenseNet',
                    help='model name')
parser.add_argument('--vgg_type', type=str, default='16',
                    help='VGG type')
parser.add_argument('--download', action='store_true',
                    help='download pre-trained model')
parser.add_argument('--base', default='',
                    help='base model')
parser.add_argument('--base_p', default='',
                    help='base model for parent')
parser.add_argument('--channel', type=int, default=1,
                    help='in_channel for 4-layer CNN.')

parser.add_argument('--resume_from', type=str, default='')
parser.add_argument('--act', default='relu',
                    help='activation function')
parser.add_argument('--pretrained', default='',
                    help='pre-trained model directory')
parser.add_argument('--extend', default='',
                    help='pre-trained model directory')

parser.add_argument('--depth', type=int, default=100,
                    help='number of convolution modules')
parser.add_argument('--in_channels', type=int, default=64,
                    help='number of feature maps')
parser.add_argument('--k', type=int, default=12,
                    help='DenseNet grownth rate')
parser.add_argument('--reduction', type=float, default=1,
                    help='DenseNet reduction rate')
parser.add_argument('--bottleneck', action='store_true',
                    help='ResNet/DenseNet bottleneck')

parser.add_argument('--kernel_size', type=int, default=3,
                    help='kernel size')
parser.add_argument('--no_bias', action='store_true',
                    help='do not use bias term for conv layer')
parser.add_argument('--precision', default='single',
                    help='model and data precision')

parser.add_argument('--multi', type=str, default='full-256',
                    help='multi clustering')
parser.add_argument('--n_init', type=int, default=1,
                    help='number of differnt k-means initialization')
parser.add_argument('--max_iter', type=int, default=4500,
                    help='maximum iterations for kernel clustering')
parser.add_argument('--symmetry', type=str, default='i',
                    help='clustering algorithm')
parser.add_argument('--init_seeds', type=str, default='random',
                    help='kmeans initialization method')
parser.add_argument('--scale_type', type=str, default='kernel_norm_train',
                    help='scale parameter configurations')
parser.add_argument('--n_bits', type=int, default=16,
                    help='number of bits for scale parameters')
parser.add_argument('--top', type=int, default=1, choices=[1, -1],
                    help='save model for top1 or top5 error. top1: 1, top5: -1.')

# Group
parser.add_argument('--group_size', type=int, default=16,
                    help='group size for the network of filter group approximation, ECCV 2018 paper.')

# DenseNet Basis
parser.add_argument('--n_group', type=int, default=1,
                    help='number of groups for the compression of densenet')
parser.add_argument('--k_size1', type=int, default=3,
                    help='kernel size 1')
parser.add_argument('--k_size2', type=int, default=3,
                    help='kernel size 2')
parser.add_argument('--inverse_index', action='store_true',
                    help='index the basis using inverse index')
parser.add_argument('--transition_group', type=int, default=6,
                    help='number of groups in the transition layer of DenseNet')

# ResNet Basis
parser.add_argument('--basis_size1', type=int, default=16,
                    help='basis size for the first res group in ResNet')
parser.add_argument('--basis_size2', type=int, default=32,
                    help='basis size for the second res group in ResNet')
parser.add_argument('--basis_size3', type=int, default=64,
                    help='basis size for the third res group in ResNet')
parser.add_argument('--n_basis1', type=int, default=24,
                    help='number of basis for the first res group in ResNet')
parser.add_argument('--n_basis2', type=int, default=48,
                    help='number of basis for the second res group in ResNet')
parser.add_argument('--n_basis3', type=int, default=84,
                    help='number of basis for the third res group in ResNet')

# more model specification
parser.add_argument('--vgg_decom_type', type=str, default='all',
                    help='vgg decomposition type, valid value all, select')
parser.add_argument('--basis_size_str', type=str, default='',
                    help='basis size')
parser.add_argument('--n_basis_str', type=str, default='',
                    help='number of basis')
parser.add_argument('--basis_size', type=int, default=128,
                    help='basis size')
parser.add_argument('--n_basis', type=float, default=1,
                    help='number of basis')
parser.add_argument('--pre_train_optim', type=str, default='.',
                    help='pre-trained weights directory')
parser.add_argument('--unique_basis', action='store_true',
                    help='whether to use the same basis for the two convs in the Residual Block')
parser.add_argument('--loss_orth', action='store_true',
                    help='whether to use default loss_norm')
parser.add_argument('--split', type=str, default='iid',
                    help='whether to use default loss_norm')
# Training specifications
parser.add_argument('--reset', action='store_true',
                    help='reset the training')
parser.add_argument('--test_every', type=int, default=1000,
                    help='do test per every N batches')
parser.add_argument('--test_only', action='store_true',
                    help='set this option to test the model')
parser.add_argument('--epochs', type=int, default=300,
                    help='number of epochs to train')
parser.add_argument('--resume', type=str, default='',
                    help='load the model from the specified epoch or checkpoint name (e.g. 500, latest, best)')
parser.add_argument('--batch_size', type=int, default=128,
                    help='input batch size for training')

# Optimization specifications
parser.add_argument('--linear', type=int, default=1,
                    help='linear scaling rule')
parser.add_argument('--lr', type=float, default=1e-1,
                    help='learning rate')
parser.add_argument('--decay', default='step-250-375',
                    help='learning rate decay type')
parser.add_argument('--gamma', type=float, default=0.1,
                    help='learning rate decay factor')

parser.add_argument('--optimizer', type=str, default='SGD',
                    help='optimizer to use')
parser.add_argument('--momentum', type=float, default=0.95,
                    help='SGD momentum')
parser.add_argument('--nesterov', action='store_true',
                    help='enable nesterov momentum')
parser.add_argument('--betas', type=tuple, default=(0.9, 0.999),
                    help='ADAM betas')
parser.add_argument('--epsilon', type=float, default=1e-8,
                    help='ADAM epsilon for numerical stability')
parser.add_argument('--weight_decay', type=float, default=1e-4,
                    help='weight decay parameter')
parser.add_argument('--basis_fraction',type=float,default=0.5)
parser.add_argument('--net_fraction',type=float,default=1)
parser.add_argument('--fraction_list',type=str,default='')
parser.add_argument('--sync',action='store_true')
parser.add_argument('--n_agents',type=int, default=-1,
                    help="num of agents in whole federations")
parser.add_argument('--n_joined',type=int, default=-1,
                    help="num of agents joined in a federation")
parser.add_argument('--local_epochs',type=int, default=1,
                    help="local training epochs of agents")
# Loss specifications
parser.add_argument('--loss', default='1*TET',
                    help='loss function configuration')
parser.add_argument('--no_loss_orth', action='store_true',
                    help='do not use orthogonal term in loss')
parser.add_argument('--lambdaR',type=float, default=10,
                    help='orthogonal loss parameter')
# Log specifications
parser.add_argument('--dir_save', default='./experiment',
                    help='the directory used to save')
parser.add_argument('--save', default='test',
                    help='file name to save')
parser.add_argument('--load', default='',
                    help='file name to load')
parser.add_argument('--print_every', type=int, default=100,
                    help='print intermediate status per N batches')
parser.add_argument('--save_models', action='store_true',
                    help='save all intermediate models')
parser.add_argument('--compare', type=str, default='',
                    help='experiments to compare with')
parser.add_argument('--project', type=str, default='')

parser.add_argument('--ckpt_dir', type=str, default='',
                    help='Override checkpoint directory to load FL models from. '
                         'Passing this overrides the model load path in unlearning.')
parser.add_argument('--save_partition', type=str, default='',
                    help='Save data partition to this path. e.g., --save_partition ./partition.pkl')

# ------------------------------------------------------------------
# SFedHIFI Unlearning flags (base flags, extended in unlearning_option.py)
# ------------------------------------------------------------------
parser.add_argument('--unlearn', action='store_true',
                    help='Enable unlearning mode after FL training')
parser.add_argument('--forget_client', type=int, default=0,
                    help='Client ID to perform unlearning on')
parser.add_argument('--retain_ratio', type=float, default=0.8,
                    help='Fraction of client data to retain (sample unlearning)')
parser.add_argument('--forget_class', type=int, default=-1,
                    help='Class label to forget (-1 = disabled)')
parser.add_argument('--forget_classes', type=str, default='',
                    help='Comma-separated class labels for multi-class deletion, '
                         'e.g. "6,8,9". Overrides --forget_class when set.')
parser.add_argument('--delete_protocol', type=str, default='single',
                    choices=['single', 'multi_union', 'sequential_training',
                             'sequential', 'patch_composition', 'both'],
                    help='Deletion request protocol. single uses --forget_class; '
                         'multi_union trains one patch on the union D_f; '
                         'sequential_training continues the same patch across '
                         'ordered requests; patch_composition trains independent '
                         'single-class patches and composes them.')
parser.add_argument('--method', type=str, default='spikebypass',
                    choices=['spikebypass', 'full_model_ft', 'dense_fb_adapter',
                             'random_mask_adapter', 'naive_channel_saliency',
                             'local_mask_fedavg', 'mask_normalized_fedavg',
                             'consensus_mask_fedavg'],
                    help='Unlearning method/baseline to run.')
parser.add_argument('--mask_strategy', type=str, default='local',
                    choices=['local', 'consensus', 'random', 'dense',
                             'naive_channel', 'basis_aligned'],
                    help='Saliency/mask construction strategy.')
parser.add_argument('--aggregation', type=str, default='vanilla',
                    choices=['vanilla', 'mask_normalized'],
                    help='Federated adapter aggregation rule.')
parser.add_argument('--objective', type=str, default='combined',
                    choices=['retain_only', 'forget_only', 'combined'],
                    help='Unlearning objective ablation.')
parser.add_argument('--protocol', type=str, default='single',
                    choices=['single', 'multi_union', 'sequential',
                             'sequential_training', 'patch_composition'],
                    help='Strong-submission protocol alias; mirrored to delete_protocol by runners.')
parser.add_argument('--model_scale', type=float, default=1.0,
                    choices=[0.25, 0.5, 0.75, 1.0],
                    help='Model scale selected for strong-submission sweeps.')
parser.add_argument('--unlearning_seed', type=int, default=None,
                    help='Seed controlling only unlearning-stage randomness.')
parser.add_argument('--results_root', type=str, default='results',
                    help='Root directory for unified strong-submission outputs.')
parser.add_argument('--run_dir', type=str, default='',
                    help='Concrete output directory for one strong-submission run.')
parser.add_argument('--skip_strict_unlearning_asserts', action='store_true',
                    help='Disable expensive unlearning invariant assertions.')
parser.add_argument('--verbose_saliency', action='store_true',
                    help='Print per-layer fire-rate hook diagnostics.')
parser.add_argument('--composition_rule', type=str, default='sum',
                    choices=['sum', 'mean', 'scaled_sum'],
                    help='Patch composition rule for future composition experiments.')
parser.add_argument('--composition_scale', type=float, default=1.0,
                    help='Scale used when --composition_rule scaled_sum is enabled.')
parser.add_argument('--sequential_forget_scope', type=str, default='all_seen',
                    choices=['current_only', 'all_seen'],
                    help='Sequential deletion scope. all_seen means each step should '
                         'retain all previously requested forget classes.')
parser.add_argument('--multi_retain_scope', type=str, default='union',
                    choices=['union', 'current'],
                    help='Retain-set scope for multi-class deletion.')
parser.add_argument('--unlearn_budget', type=float, default=None, 
                        help='Target model fraction budget for unlearning (e.g., 0.5 for m1, 1.0 for m3)')
parser.add_argument('--unlearn_epochs', type=int, default=10,
                    help='Number of BPTT training epochs on D_r (default: 50)')
parser.add_argument('--unlearn_rounds', type=int, default=10,
                    help='Number of federated unlearning communication rounds (default: 10)')
parser.add_argument('--unlearn_lr', type=float, default=1e-3,
                    help='Adapter learning rate (default: 1e-3)')
parser.add_argument('--unlearn_wd', type=float, default=1e-4,
                    help='Adapter weight decay (default: 1e-4)')
parser.add_argument('--surrogate_alpha', type=float, default=1.0,
                    help='ATan surrogate gradient alpha (default: 1.0)')
parser.add_argument('--eval_unlearned', action='store_true',
                    help='Evaluate in unlearned mode (patch active)')
parser.add_argument('--eval_restored', action='store_true',
                    help='Evaluate in restored mode (patch zeroed)')
parser.add_argument('--save_patch', type=str, default='',
                    help='Save adapter patch to this path after training')
parser.add_argument('--plot_dir', type=str, default='',
                    help='Directory to save per-epoch D_f/D_r accuracy curves')
parser.add_argument('--load_patch', type=str, default='',
                    help='Load pre-trained adapter patch')
parser.add_argument('--unlearn_batch_size', type=int, default=32,
                    help='Batch size for unlearning data loaders')
parser.add_argument('--unlearn_split_seed', type=int, default=42,
                    help='Random seed for forget/retain split')
parser.add_argument('--eta', type=float, default=0.99,
                    help='Firing-rate mass fraction threshold (default: 0.99)')
parser.add_argument('--eps', type=float, default=1e-4,
                    help='Noise floor threshold for saliency (default: 1e-4)')
parser.add_argument('--topk_layer', type=int, default=4,
                    help='Number of top fire-rate layers to mask (default: 4)')
parser.add_argument('--adapter_placement', type=str, default='filterbank_core',
                    choices=['filterbank_core', 'shallow_fb', 'deep_fb',
                             'original', 'shallow', 'deep'],
                    help='Filter-bank adapter placement for ablation. '
                         'filterbank_core/original: filter_bank_1 + filter_bank_2; '
                         'shallow_fb/shallow: filter_bank_1 only; '
                         'deep_fb/deep: filter_bank_2 only.')
parser.add_argument('--surrogate_beta', type=float, default=2.0,
                    help='ATan surrogate beta (default: 2.0)')
parser.add_argument('--skip_stage2', action='store_true',
                    help='Skip Stage 2 (sparse adapter injection)')
parser.add_argument('--skip_stage3', action='store_true',
                    help='Skip Stage 3 (BPTT training)')
parser.add_argument('--stage_only', type=int, default=None,
                    help='Run only a specific stage (1, 2, 3, or 4)')
parser.add_argument('--unlearn_inference_mode', type=str, default='unlearned',
                    help="Inference mode: 'unlearned' or 'normal'")
parser.add_argument('--unlearn_alpha', type=float, default=3.0,
                    help='Forget-loss weight in total_loss = loss_retain + alpha * loss_forget '
                         '(default: 3.0). Lower values (e.g. 0.05-0.1) protect D_r better.')
parser.add_argument('--eval_mia', action='store_true',
                    help='Run membership inference attack after unlearning')
parser.add_argument('--n_shadow', type=int, default=3,
                    help='Number of shadow models for MIA (default: 3)')
parser.add_argument('--n_epochs_attack', type=int, default=30,
                    help='Training epochs for attack model (default: 30)')
parser.add_argument('--mia_client_id', type=int, default=0,
                    help='Client ID used for D_f / D_r split in MIA (default: 0)')
parser.add_argument('--eval_retrain', action='store_true',
                    help='Evaluate the retrained oracle baseline')
parser.add_argument('--retrain_ckpt', type=str, default='',
                    help='Path to retrain experiment directory')
parser.add_argument('--rea_epochs', type=int, default=20,
                    help='Relearning attack fine-tuning epochs (default: 20)')
parser.add_argument('--rea_lr', type=float, default=0.1,
                    help='Relearning attack learning rate (default: 0.1)')
parser.add_argument('--use_wandb', action='store_true',
                    help='Log metrics to Weights & Biases')
parser.add_argument('--wandb_project', type=str, default='SFedHIFI-Ablation',
                    help='W&B project name')
parser.add_argument('--wandb_entity', type=str, default='',
                    help='W&B entity/team (optional)')
parser.add_argument('--wandb_run_name', type=str, default='',
                    help='W&B run name (auto-generated if empty)')
parser.add_argument('--wandb_group', type=str, default='',
                    help='W&B run group')
parser.add_argument('--wandb_tags', type=str, default='',
                    help='Comma-separated W&B tags')
parser.add_argument('--wandb_mode', type=str, default='online',
                    choices=['online', 'offline', 'disabled'],
                    help='W&B mode')

# Always parse args on module import (so main_FL.py can `from option import args`)
args = parser.parse_args()

if args.epochs == 0:
    args.epochs = 1e8

if args.pretrained and args.pretrained != 'download':
    args.n_init = 1
    args.max_iter = 1

if args.fraction_list:
    fracts = args.fraction_list.split(',')
    fracts = [float(f) for f in fracts]
    args.fraction_list = fracts

if getattr(args, 'unlearning_seed', None) is None:
    args.unlearning_seed = args.seed

if getattr(args, 'protocol', 'single') != 'single':
    args.delete_protocol = args.protocol

if args.delete_protocol == 'sequential':
    args.delete_protocol = 'sequential_training'

if args.method == 'dense_fb_adapter':
    args.mask_strategy = 'dense'
elif args.method == 'random_mask_adapter':
    args.mask_strategy = 'random'
elif args.method == 'naive_channel_saliency':
    args.mask_strategy = 'naive_channel'
elif args.method == 'mask_normalized_fedavg':
    args.aggregation = 'mask_normalized'
elif args.method == 'consensus_mask_fedavg':
    args.mask_strategy = 'consensus'
    args.aggregation = 'vanilla'

if args.tucker_epochs == None:
    args.tucker_epochs = int(np.round(0.45 * args.epochs))

if __name__ == '__main__':
    pass
