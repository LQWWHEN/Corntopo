"""Patient-level CV for image models and coupled FRONT / SIA flow matching."""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, default_collate
from tqdm import tqdm
from dataloader import (CornealTopoDataset, feature_stats, fit_image_stats,
                        validate_table, validate_maps, sia_target_columns)
from transforms import DataTransform
from power_augmentation import PairedSphericalShift, PRE_KMAX
from patient_cv import load_or_create_cv_splits, symmetric_residual_roles
from metrics import MetricAccumulator, axis_details
from visualization import save_visuals, visualization_spec
from model.encoder import ConditionEncoder
from model.unet import ConditionalUNet
from model.ema import EMA
from model.module_controls import ALL_CONTROLS, check_control
from model.fm_sia import JointFlowMatching, fixed_sia_noise
from clinical_features import prepare_clinical_features, PRE_VECTOR, EYE_SIGN
from task_balancing import (BALANCE_DEFAULTS, build_task_balancer,
                            gradnorm_shared_parameters)

PIPELINE_VERSION = 'front_fm_sia_v1'


def load_dataframe(path, conditions=()):
    frame = pd.read_csv(path) if Path(path).suffix.lower() == '.csv' else pd.read_excel(path)
    return prepare_clinical_features(frame, conditions)


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--excel_path', required=True)
    p.add_argument('--data_root', required=True)
    p.add_argument('--input_maps', nargs='+', default=['FRONT'])
    p.add_argument('--output_maps', nargs='+', default=['FRONT'])
    p.add_argument('--image_size', type=int, default=128)
    p.add_argument('--model', choices=['cddpm','bbdm','fm','fm_sia','fno','uno'], default='fm_sia')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--cpu_threads', type=int, default=2)
    p.add_argument('--time_steps', type=int, default=None)
    p.add_argument('--save_dir', default='./checkpoints')
    p.add_argument('--device', default='cuda')
    p.add_argument('--sampler', choices=['ddpm','ddim'], default='ddpm', help='CDDPM only')
    p.add_argument('--ode_solver', choices=['euler','heun','rk4'], default='euler')
    p.add_argument('--sample_steps', type=int, default=100)
    p.add_argument('--ddim_eta', type=float, default=0.0)
    p.add_argument('--k_folds', type=int, default=10)
    p.add_argument('--split_file', default=None)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--strict_determinism', action='store_true',
                   help='Require deterministic PyTorch/CUDA algorithms, including interpolation backward')
    p.add_argument('--eval_seed', type=int, default=2026)
    p.add_argument('--eval_samples', type=int, default=1, help='Fixed noise samples per input for FM-SIA')
    p.add_argument('--use_ema', action='store_true')
    p.add_argument('--ema_decay', type=float, default=0.995)
    p.add_argument('--objective', default='grad')
    p.add_argument('--conditions', nargs='+', default=[])
    p.add_argument('--clinical_keep_fields', nargs='+', default=None,
                   help='Retain these standardized clinical fields and clamp the other input slots to zero')
    p.add_argument('--targets', nargs='+', default=[], help='Legacy extra fields; SIA uses the selected mode-specific label columns')
    p.add_argument('--fusion_method', choices=['none','concat','add','self_attention','cross_attention','film','cross_attention_zero','radial_film','meridional_film','scale_exchange_film','parity_film','early_clinical_film'], default='none')
    p.add_argument('--clinical_embed_dim', type=int, default=128)
    p.add_argument('--sia_columns', nargs=2, default=['delta_front_X','delta_front_Y'])
    p.add_argument('--sia_mode', choices=['vector','scalar'], default='vector',
                   help='FM-SIA target: vector=DeltaX/DeltaY; scalar=direct magnitude in D')
    p.add_argument('--sia_prediction', choices=['flow','direct','axial_direct','polar_direct'], default='flow',
                   help='SIA flow, direct scalar, Cartesian spatial-moment or polar vector head')
    p.add_argument('--polar_ablation', choices=['none','mean_only','head_only','constant_clinical',
        'stable_components','all_directions','affine_periodic','neutral_radius','neutral_phase'], default='none',
        help='Fixed matched controls of the native polar readout')
    p.add_argument('--lambda_axis', type=float, default=1., help='Polar direct periodic phase loss weight')
    p.add_argument('--axis_loss_min_magnitude', type=float, default=.1,
                   help='Polar training axis loss: minimum GT magnitude in D; evaluation protocol is unchanged')
    p.add_argument('--image_harmonic_weight', type=float, default=0.,
                   help='Auxiliary annular angular-order 0–2 velocity-error energy; zero preserves the pixel objective')
    p.add_argument('--image_gradient_weight', type=float, default=0.,
                   help='Signed velocity-gradient MSE on valid adjacent pixel pairs; zero preserves the parent objective')
    p.add_argument('--sia_velocity_coupling', action='store_true',
                   help='Append preoperative-endpoint image-velocity descriptors to the polar SIA head')
    p.add_argument('--sia_spatial_conditioning', action='store_true',
                   help='Condition the image FNO on a preoperative-only predicted SIA quadrupole')
    p.add_argument('--endpoint_image_weight', type=float, default=.5,
                   help='Image loss fraction at preoperative t=0 when velocity coupling is enabled')
    p.add_argument('--sia_rank_weight', type=float, default=0.,
                   help='Physical SIA metric rank-contrast weight on the existing polar hidden features')
    p.add_argument('--sia_rank_temperature', type=float, default=.2,
                   help='Cosine-similarity temperature for SIA rank contrast')
    p.add_argument('--sia_feature_fusion', choices=['lab','preop_frame','clinical_spatial_pool','multiscale_axial','clinical_field_attention'], default='lab',
                   help='SIA feature readout in lab coordinates, the preoperative axis frame, with clinical-query spatial pooling, or with multiscale angular moments')
    p.add_argument('--image_loss_units', choices=['normalized','diopter'], default='normalized',
                   help='Axial direct FRONT velocity loss: normalized pixels or physical D / sia_ref')
    p.add_argument('--image_backbone', choices=['unet','fno','uno','fno_pyramid_control','axis_factorized_fno', 'cosine_operator','blur_unet', 'haar_detail_unet', 'pyramid_readout_unet', 'optical_mode_fno','half_turn_fno','moment_routed_fno', 'aperture_fno', 'power_change_fno','joint_function_flow','graph_flow','meridian_flow'], default=None,
                   help='Axial direct FM-SIA velocity network; historical models retain UNet')
    p.add_argument('--affine_function_flow', action='store_true',
                   help='Fit an affine latent field and report the transported conditional mean')
    p.add_argument('--supervised_function_basis', action='store_true',
                   help='Fit image directions explained by the preoperative features using ridge')
    p.add_argument('--mean_change_reference', action='store_true',
                   help='Integrate individual departures from the training-fold mean power change')
    p.add_argument('--tomography', choices=['none', 'full', 'rings', 'support'], default='none',
                   help='Preoperative posterior curvature and pachymetry conditioning')
    p.add_argument('--curvature_flow', choices=['none', 'local', 'pooled', 'source', 'exchange', 'projected', 'screened'],
                   default='none', help='Power evolution or a constant, projected or screened source')
    p.add_argument('--patient_ridge_readout', action='store_true',
                   help='Learn per-eye penalties for patient-excluded amplitude and axial regressions')
    p.add_argument('--paired_polar_loss', action='store_true',
                   help='Match SIA differences between training patients alongside individual targets')
    p.add_argument('--optical_neighbour_loss', action='store_true',
                   help='Use cross-patient optical neighbours for training-only polar supervision')
    p.add_argument('--module_control', choices=ALL_CONTROLS, default='none',
                   help='Fixed single or grouped control for the validation-selected models through 100')
    p.add_argument('--meridian_residual', action='store_true',
                   help='Regress a stable-axis residual in the preoperative double-angle frame')
    p.add_argument('--radius_cdf', action='store_true',
                   help='Recover the magnitude median from a patient-deleted threshold regression')
    p.add_argument('--aperture_moments', action='store_true',
                   help='Correct preoperative angular power moments for radial trends and incomplete rings')
    p.add_argument('--paired_shape_loss', action='store_true',
                   help='Penalize projected shape disagreement between same-side training eyes')
    p.add_argument('--joint_support_reweight', action='store_true',
                   help='Refit both split-kernel regressions once with shared polar residual weights')
    p.add_argument('--split_kernel_readout', action='store_true',
                   help='Learn separate nonlinear polar features with shared image modulation')
    p.add_argument('--polar_risk_readout', action='store_true',
                   help='Learn linear and circular probability scores for absolute-error decisions')
    p.add_argument('--case_context_flow', action='store_true',
                   help='Integrate image and SIA residuals around a same-fold patient context')
    p.add_argument('--symmetric_residual_flow', action='store_true',
                   help='Fit a deterministic FRONT/SIA center and an odd joint residual flow on separate training patients')
    p.add_argument('--shortcut_field_flow', action='store_true',
                   help='Fit a deterministic FRONT/SIA center and finite-time joint flow on all training eyes')
    p.add_argument('--masked_haar_endpoint', choices=['none', 'haar', 'dense'], default='none',
                   help='Fit a deterministic coarse FRONT/SIA endpoint with Haar or projected dense detail')
    p.add_argument('--transport_power_endpoint', choices=['none', 'transport', 'linear', 'additive'], default='none',
                   help='Fit a shared conditional FNO with one native transport, linear or additive power endpoint')
    p.add_argument('--graph_flow_endpoint', choices=['none', 'geodesic', 'flat'], default='none',
                   help='Fit a local conditional flow on matched geodesic or flat FRONT graphs')
    p.add_argument('--clinical_mixture_endpoint', action='store_true',
                   help='Fit a physical SIA mixture and analytically marginalize its FRONT image response')
    p.add_argument('--image_local_residual', action='store_true',
                   help='Add a preoperative-mask mean-free two-scale local CNN to conditional FNO velocity')
    p.add_argument('--sia_radial_contrast', action='store_true',
                   help='Add central/peripheral feature-moment contrasts to the polar SIA readout')
    p.add_argument('--eye_frame', choices=['native','right'], default='native',
                   help='Optional right-eye coordinates with explicit preoperative eye condition')
    p.add_argument('--geometry_only_eye', action='store_true',
                   help='Use laterality for reflection only, masking its standardized clinical token')
    p.add_argument('--readout_only_sia_gradients', action='store_true',
                   help='Restrict SIA loss gradients to the readout in the right-eye axial model')
    p.add_argument('--zero_induced_source', action='store_true',
                   help='Start the joint SIA flow at zero physical induced astigmatism')
    p.add_argument('--subtract_source_velocity', action='store_true',
                   help='Subtract the fixed starting draw from the learned SIA velocity output')
    p.add_argument('--transported_radius', action='store_true',
                   help='Integrate an additional radial velocity from zero alongside the two SIA components')
    p.add_argument('--optical_sia_velocity', action='store_true',
                   help='Add the central flat-axis cylinder change in image velocity to the learned SIA velocity')
    p.add_argument('--optical_sia_residual', action='store_true',
                   help='Transport the SIA residual after subtracting measured optical change from training labels')
    p.add_argument('--preop_vector_source', action='store_true',
                   help='Start joint SIA transport at a patient-specific preoperative vector reference')
    p.add_argument('--center_sia_by_eye', action='store_true',
                   help='Center physical vector endpoints on a fold-specific OS or OD training mean')
    p.add_argument('--zero_polar_bias', action='store_true',
                   help='Initialize both polar readout biases at zero')
    p.add_argument('--polar_component_objective', action='store_true',
                   help='Supervise decoded polar vectors with component Huber and radial L1')
    p.add_argument('--linearized_polar_decoder', action='store_true',
                   help='Use the affine first-order expansion of the component-supervised polar decoder')
    p.add_argument('--uncentered_aperture', action='store_true',
                   help='Keep measured-aperture weighting and omit angular basis centering')
    p.add_argument('--half_turn_aperture', action='store_true',
                   help='Average each SIA pooling kernel with its 180-degree rotation')
    p.add_argument('--sia_magnitude_column', default='front_SIA_D')
    p.add_argument('--sia_label_atol', type=float, default=1e-4)
    p.add_argument('--skip_sia_checks', action='store_true',
                   help='Skip sia_valid and vector/magnitude consistency checks; retain numeric target validity')
    p.add_argument('--sia_embed_dim', type=int, default=32)
    p.add_argument('--sia_num_heads', type=int, default=4)
    p.add_argument('--lambda_vector', type=float, default=1.0)
    p.add_argument('--lambda_scalar', type=float, default=1.0,
                   help='Scalar SIA loss weight: standardized velocity MSE (flow) or physical MAE/sia_ref (direct)')
    p.add_argument('--lambda_sia', type=float, default=0.1)
    p.add_argument('--loss_balance', choices=['fixed','gradnorm','dwa'], default='fixed',
                   help='FM-SIA training loss weighting; fixed preserves the original lambda weights')
    p.add_argument('--balance_tasks', choices=['branches','terms'], default='branches',
                   help='branches=image vs combined SIA; terms=image/state/magnitude independently')
    p.add_argument('--gradnorm_alpha', type=float, default=1.5,
                   help='GradNorm relative training-rate exponent; 0 balances gradient norms only')
    p.add_argument('--gradnorm_lr', type=float, default=1e-3,
                   help='Separate GradNorm weight optimizer learning rate')
    p.add_argument('--dwa_temperature', type=float, default=2.0,
                   help='DWA softmax temperature, using two completed training epochs')
    p.add_argument('--sia_ref', type=float, default=1.0, help='Physical reference scale in D')
    p.add_argument('--huber_delta', type=float, default=1.0)
    p.add_argument('--invalid_zero', action='store_true', help='Use only if raw zeros explicitly mean missing pixels')
    p.add_argument('--reconstruction_domain', choices=['valid','full'], default='valid',
                   help='Training image loss only: valid=common pre/post mask; full=all pixels including filled background')
    p.add_argument('--augmentation', choices=['none','d4','spherical_shift'], default='none')
    p.add_argument('--spherical_shift_D', type=float, default=.25,
                   help='Maximum absolute paired FRONT/Kmax shift in D; used only with spherical_shift training augmentation')
    p.add_argument('--best_metric', choices=['MAE','SIA_MAE'], default='MAE')
    p.add_argument('--eval_every', type=int, default=10)
    p.add_argument('--checkpoint_every', type=int, default=10)
    p.add_argument('--save_checkpoints', action='store_true', help='Write temporary training checkpoints for later test; finalize with checkpoint_lifecycle.py after result verification')
    p.add_argument('--resume', action='store_true', help='Resume last.pth separately within each fold')
    p.add_argument('--preflight_only', action='store_true')
    p.add_argument('--validation_only', action='store_true',
                   help='Development run: no test loader or test evaluation; report validation checkpoints only')
    p.add_argument('--validation_reference', default=None,
                   help='Frozen rerun: verify each fold against this prior validation run before evaluating test')
    p.add_argument('--save_predictions', action='store_true', help='Save all physical image predictions as .npy')
    p.add_argument('--visualize_n', type=int, default=5,
                   help='Legacy compatibility only: epoch=1, validation=5, test=all are fixed')
    p.add_argument('--visual_error_max', type=float, default=1.0,
                   help='Fixed error PNG color maximum in original map units (D for FRONT power)')
    p.add_argument('--fno_modes', type=int, nargs=2, default=[32,32])
    p.add_argument('--fno_hidden_channels', type=int, default=64)
    p.add_argument('--fno_layers', type=int, default=4)
    p.add_argument('--fno_in_channels', type=int, default=1)
    p.add_argument('--fno_out_channels', type=int, default=1)
    p.add_argument('--fno_domain_padding', type=float, default=0.05)
    p.add_argument('--sia_clinical_moments', action='store_true',
                   help='Clinical channel gains shared across SIA axial moments')
    p.add_argument('--sia_axis_gradient_projection', action='store_true',
                   help='Project conflicting axis gradients at the SIA hidden state')
    p.add_argument('--sia_split_hidden', action='store_true',
                   help='Separate magnitude and phase hidden layers with matched initialization')
    p.add_argument('--sia_learned_axis_concentration', action='store_true',
                   help='Input-dependent concentration in the doubled-phase von Mises objective')
    p.add_argument('--sia_axis_arc_distance', action='store_true',
                   help='Use normalized shortest doubled-phase arc distance for stable axes')
    p.add_argument('--sia_quartile_weight', type=float, default=0.,
                   help='Weight of ordered lower/upper magnitude quartile supervision')
    p.add_argument('--axis_reliability_scale', type=float, default=0.,
                   help='Saturation magnitude in D for squared stable-axis supervision weights')
    p.add_argument('--sia_aperture_moments', action='store_true',
                   help='Center quadrupole readout on each measured preoperative aperture')
    args = p.parse_args(argv)
    if args.image_backbone is None:
        args.image_backbone = 'graph_flow' if args.graph_flow_endpoint != 'none' else 'unet'
    check_args(args)
    return args


def check_args(a):
    check_control(a)
    case_context_flow = getattr(a, 'case_context_flow', False)
    symmetric_flow = getattr(a, 'symmetric_residual_flow', False)
    shortcut_flow = getattr(a, 'shortcut_field_flow', False)
    haar_endpoint = getattr(a, 'masked_haar_endpoint', 'none') != 'none'
    transport_endpoint = getattr(a, 'transport_power_endpoint', 'none') != 'none'
    graph_flow_endpoint = getattr(a, 'graph_flow_endpoint', 'none') != 'none'
    mixture_endpoint = getattr(a, 'clinical_mixture_endpoint', False)
    curvature_flow = getattr(a, 'curvature_flow', 'none') != 'none'
    if getattr(a, 'paired_polar_loss', False):
        if (a.curvature_flow != 'local' or a.eye_frame != 'native' or a.augmentation != 'none'
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.sia_mode != 'vector'
                or a.sia_feature_fusion != 'lab' or a.loss_balance != 'fixed' or a.preop_vector_source
                or a.patient_ridge_readout or a.split_kernel_readout or a.polar_risk_readout or case_context_flow):
            raise ValueError('Paired polar losses require the local power flow and native polar point head')
    if getattr(a, 'curvature_flow', 'none') == 'screened':
        if (a.augmentation != 'none' or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']
                or a.sia_mode != 'vector' or a.sia_feature_fusion != 'lab' or a.loss_balance != 'fixed'
                or a.preop_vector_source or case_context_flow):
            raise ValueError('Screened power requires the single-map native polar protocol')
    if getattr(a, 'optical_neighbour_loss', False):
        if (a.curvature_flow != 'source' or a.eye_frame != 'native' or a.augmentation != 'none'
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.sia_mode != 'vector'
                or a.sia_feature_fusion != 'lab' or a.loss_balance != 'fixed' or a.preop_vector_source
                or a.patient_ridge_readout or a.split_kernel_readout or a.polar_risk_readout
                or a.paired_polar_loss or case_context_flow):
            raise ValueError('Optical neighbours require the native source flow and direct polar readout')
    if getattr(a, 'polar_risk_readout', False):
        if (a.curvature_flow != 'source' or a.eye_frame != 'native' or a.augmentation != 'none'
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.sia_mode != 'vector'
                or a.sia_feature_fusion != 'lab' or a.loss_balance != 'fixed' or a.preop_vector_source
                or a.patient_ridge_readout or a.split_kernel_readout or case_context_flow):
            raise ValueError('Polar risk scores require the native source-only flow with fixed loss weights')
    if getattr(a, 'meridian_residual', False) and (
            not a.split_kernel_readout or a.joint_support_reweight or a.paired_shape_loss
            or a.aperture_moments or a.radius_cdf):
        raise ValueError('Meridian residuals require the original split kernel readout')
    if getattr(a, 'radius_cdf', False) and (
            not a.split_kernel_readout or a.joint_support_reweight or a.paired_shape_loss or a.aperture_moments):
        raise ValueError('Magnitude threshold regression requires the original split kernel readout')
    if getattr(a, 'aperture_moments', False) and (
            not a.split_kernel_readout or a.joint_support_reweight or a.paired_shape_loss):
        raise ValueError('Aperture moments require the original split kernel readout')
    if getattr(a, 'paired_shape_loss', False) and (not a.split_kernel_readout or a.joint_support_reweight):
        raise ValueError('Paired shape supervision requires the original split kernel readout')
    if getattr(a, 'joint_support_reweight', False) and not getattr(a, 'split_kernel_readout', False):
        raise ValueError('Joint support reweighting requires the split kernel readout')
    if getattr(a, 'split_kernel_readout', False):
        if (a.curvature_flow != 'source' or a.eye_frame != 'native' or a.augmentation != 'none'
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.sia_mode != 'vector'
                or a.sia_feature_fusion != 'lab' or a.loss_balance != 'fixed' or a.preop_vector_source
                or a.patient_ridge_readout or case_context_flow):
            raise ValueError('Split kernels require the native source-only power flow and fixed polar losses')
    if getattr(a, 'patient_ridge_readout', False):
        if (a.curvature_flow != 'local' or a.eye_frame != 'native' or a.augmentation != 'none'
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.sia_mode != 'vector'
                or a.sia_feature_fusion != 'lab' or a.loss_balance != 'fixed' or a.preop_vector_source):
            raise ValueError('Patient ridge uses the local native FRONT flow with fixed polar objectives')
    meridian_flow = a.image_backbone == 'meridian_flow'
    if meridian_flow:
        from case_context import CASE_FIELDS
        if (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct' or not a.mean_change_reference
                or a.conditions != CASE_FIELDS or a.fusion_method != 'film' or a.image_size != 128
                or a.eye_frame != 'native' or a.reconstruction_domain != 'valid' or a.image_loss_units != 'diopter'
                or a.ode_solver != 'euler' or a.sample_steps != 100 or a.eval_samples != 1 or a.use_ema
                or a.axis_loss_min_magnitude != .1 or a.sia_ref != 1 or a.best_metric != 'MAE'
                or a.polar_ablation != 'none' or a.polar_component_objective or a.zero_polar_bias
                or a.clinical_keep_fields is not None):
            raise ValueError('Meridian flow requires the native four-field polar 100-step mean-change protocol')
    if curvature_flow:
        from case_context import CASE_FIELDS
        if (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct' or a.image_backbone != 'power_change_fno'
                or not a.mean_change_reference or a.conditions != CASE_FIELDS or a.fusion_method != 'film'
                or a.image_loss_units != 'diopter' or a.image_size != 128 or a.reconstruction_domain != 'valid'
                or a.ode_solver != 'euler' or a.sample_steps != 100 or a.eval_samples != 1 or a.use_ema
                or a.axis_loss_min_magnitude != .1 or a.sia_ref != 1 or a.best_metric != 'MAE'
                or a.tomography != 'none' or a.polar_ablation != 'none' or a.polar_component_objective
                or a.zero_polar_bias or a.clinical_keep_fields is not None):
            raise ValueError('Power curvature flow requires the 100-step native four-field polar mean-change protocol')
    if getattr(a, 'tomography', 'none') != 'none':
        if (a.model != 'fm_sia' or a.sia_mode != 'vector' or a.sia_prediction != 'polar_direct'
                or a.image_backbone != 'power_change_fno' or not a.mean_change_reference
                or a.eye_frame != 'native' or a.image_size != 128 or a.reconstruction_domain != 'valid'
                or a.fusion_method != 'film' or a.loss_balance != 'fixed' or a.sia_aperture_moments):
            raise ValueError('Tomography requires the native individual-change polar flow')
    if mixture_endpoint:
        from case_context import CASE_FIELDS
        if (a.model != 'fm_sia' or a.sia_mode != 'vector' or a.sia_prediction != 'flow'
                or a.image_backbone != 'power_change_fno' or not a.mean_change_reference
                or any((case_context_flow, symmetric_flow, shortcut_flow, haar_endpoint, transport_endpoint,
                        graph_flow_endpoint, a.preop_vector_source, a.center_sia_by_eye, a.zero_induced_source,
                        a.transported_radius, a.subtract_source_velocity, a.optical_sia_velocity,
                        a.optical_sia_residual, a.sia_velocity_coupling, a.sia_spatial_conditioning,
                        a.image_gradient_weight, a.image_harmonic_weight, a.image_local_residual))
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.image_size != 128
                or a.eye_frame != 'native' or a.augmentation != 'none' or a.conditions != CASE_FIELDS
                or a.fusion_method != 'film' or a.sia_feature_fusion != 'lab' or a.image_loss_units != 'diopter'
                or a.reconstruction_domain != 'valid' or a.loss_balance != 'fixed' or a.ode_solver != 'euler'
                or a.eval_samples != 1 or a.sample_steps != 1 or a.use_ema or a.sia_ref != 1
                or a.axis_loss_min_magnitude != .1 or a.best_metric != 'MAE'
                or not math.isfinite(a.lambda_sia) or a.lambda_sia <= 0 or a.lambda_vector != 1
                or a.polar_ablation != 'none'):
            raise ValueError('Clinical mixture endpoint requires native four-field FRONT power-change FNO, '
                             'a full training-fold reference, physical losses and one MAE-selected point')
    if graph_flow_endpoint:
        from case_context import CASE_FIELDS
        if (a.model != 'fm_sia' or a.sia_mode != 'vector' or a.sia_prediction != 'flow'
                or a.image_backbone != 'graph_flow' or not a.mean_change_reference
                or case_context_flow or symmetric_flow or shortcut_flow or haar_endpoint or transport_endpoint
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.image_size != 128
                or a.eye_frame != 'native' or a.augmentation != 'none' or a.conditions != CASE_FIELDS
                or a.fusion_method != 'film' or a.sia_feature_fusion != 'lab' or a.image_loss_units != 'diopter'
                or a.reconstruction_domain != 'valid' or a.loss_balance != 'fixed' or a.ode_solver != 'euler'
                or a.eval_samples != 4 or a.sample_steps != 16 or a.use_ema or a.sia_ref != 1
                or a.axis_loss_min_magnitude != .1 or a.best_metric != 'MAE'
                or not math.isfinite(a.lambda_sia) or a.lambda_sia <= 0 or a.lambda_vector != 1
                or a.polar_ablation != 'none' or a.preop_vector_source or a.center_sia_by_eye
                or a.zero_induced_source or a.transported_radius or a.subtract_source_velocity
                or a.optical_sia_velocity or a.optical_sia_residual):
            raise ValueError('Graph flow requires native four-field FRONT, a full-training-fold mean-change '
                             'reference, physical point SIA, four 16-step Euler trajectories and MAE selection')
    elif a.image_backbone == 'graph_flow':
        raise ValueError('The graph_flow backbone requires a geodesic or flat graph flow endpoint')
    if symmetric_flow and shortcut_flow:
        raise ValueError('Symmetric residual flow and shortcut field flow are mutually exclusive')
    if symmetric_flow or shortcut_flow:
        from case_context import CASE_FIELDS
        if (a.model != 'fm_sia' or a.sia_mode != 'vector' or a.sia_prediction != 'flow'
                or a.image_backbone != 'power_change_fno' or not a.mean_change_reference or case_context_flow
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.image_size != 128
                or a.eye_frame != 'native' or a.augmentation != 'none' or a.conditions != CASE_FIELDS
                or a.fusion_method != 'film' or a.sia_feature_fusion != 'lab' or a.image_loss_units != 'normalized'
                or a.reconstruction_domain != 'valid' or a.loss_balance != 'fixed' or a.ode_solver != 'euler'
                or a.eval_samples != 1 or a.use_ema or a.sia_ref != 1 or a.axis_loss_min_magnitude != .1
                or not math.isfinite(a.lambda_sia) or a.lambda_sia <= 0 or a.lambda_vector != 1
                or a.polar_ablation != 'none'
                or a.preop_vector_source or a.center_sia_by_eye or a.zero_induced_source
                or a.transported_radius or a.subtract_source_velocity
                or a.optical_sia_velocity or a.optical_sia_residual):
            if symmetric_flow:
                raise ValueError('Symmetric residual flow requires native four-field FRONT power-change FNO, '
                                 'a center-only mean-change reference, joint vector losses and one center prediction')
            raise ValueError('Shortcut field flow requires native four-field FRONT power-change FNO, '
                             'a full-training-fold mean-change reference, fixed vector losses and one center prediction')
    if haar_endpoint:
        from case_context import CASE_FIELDS
        if (a.model != 'fm_sia' or a.sia_mode != 'vector' or a.sia_prediction != 'flow'
                or a.image_backbone != 'power_change_fno' or not a.mean_change_reference
                or case_context_flow or symmetric_flow or shortcut_flow
                or tuple(a.fno_modes) != (8, 8) or a.fno_hidden_channels != 32
                or a.fno_layers != 3 or a.fno_domain_padding != 0.
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.image_size != 128
                or a.eye_frame != 'native' or a.augmentation != 'none' or a.conditions != CASE_FIELDS
                or a.fusion_method != 'film' or a.sia_feature_fusion != 'lab' or a.image_loss_units != 'diopter'
                or a.reconstruction_domain != 'valid' or a.loss_balance != 'fixed' or a.ode_solver != 'euler'
                or a.eval_samples != 1 or a.sample_steps != 1 or a.use_ema or a.sia_ref != 1
                or a.axis_loss_min_magnitude != .1 or a.best_metric != 'MAE'
                or not math.isfinite(a.lambda_sia) or a.lambda_sia <= 0 or a.lambda_vector != 1
                or a.polar_ablation != 'none' or a.preop_vector_source or a.center_sia_by_eye
                or a.zero_induced_source or a.transported_radius or a.subtract_source_velocity
                or a.optical_sia_velocity or a.optical_sia_residual):
            raise ValueError('Masked Haar endpoint requires native four-field FRONT, a full training-fold '
                             'mean-change reference, fixed physical losses and one point prediction selected by MAE')
    if transport_endpoint:
        from case_context import CASE_FIELDS
        if (a.model != 'fm_sia' or a.sia_mode != 'vector' or a.sia_prediction != 'flow'
                or a.image_backbone != 'power_change_fno' or not a.mean_change_reference
                or case_context_flow or symmetric_flow or shortcut_flow or haar_endpoint
                or tuple(a.fno_modes) != (12, 12) or a.fno_hidden_channels != 16
                or a.fno_layers != 2 or a.fno_domain_padding != 0.
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.image_size != 128
                or a.eye_frame != 'native' or a.augmentation != 'none' or a.conditions != CASE_FIELDS
                or a.fusion_method != 'film' or a.sia_feature_fusion != 'lab' or a.image_loss_units != 'diopter'
                or a.reconstruction_domain != 'valid' or a.loss_balance != 'fixed' or a.ode_solver != 'euler'
                or a.eval_samples != 1 or a.sample_steps != 1 or a.use_ema or a.sia_ref != 1
                or a.axis_loss_min_magnitude != .1 or a.best_metric != 'MAE'
                or not math.isfinite(a.lambda_sia) or a.lambda_sia <= 0 or a.lambda_vector != 1
                or a.polar_ablation != 'none' or a.preop_vector_source or a.center_sia_by_eye
                or a.zero_induced_source or a.transported_radius or a.subtract_source_velocity
                or a.optical_sia_velocity or a.optical_sia_residual):
            raise ValueError('Transport power endpoint requires matched two-layer native four-field FRONT FNO, '
                             'a full training-fold mean-change reference, fixed physical losses and one MAE-selected point')
    if case_context_flow:
        from case_context import check_case_context_args
        check_case_context_args(a)
    if a.affine_function_flow and a.image_backbone != 'joint_function_flow':
        raise ValueError('Affine latent dynamics require the joint function flow backbone')
    if getattr(a, 'supervised_function_basis', False) and not a.affine_function_flow:
        raise ValueError('The supervised function basis requires the affine joint function flow')
    if a.image_backbone == 'joint_function_flow' and (
            a.model != 'fm_sia' or a.sia_prediction != 'flow' or a.sia_mode != 'vector'
            or a.image_size != 128 or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']
            or a.augmentation != 'none' or a.eye_frame != 'native' or a.ode_solver != 'euler'
            or a.reconstruction_domain != 'valid' or a.loss_balance != 'fixed' or a.fusion_method != 'concat'):
        raise ValueError('Joint function flow requires native FRONT, vector SIA, concat conditioning and fixed Euler flow')
    kept = getattr(a, 'clinical_keep_fields', None)
    if kept is not None:
        if (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct' or a.image_backbone != 'fno'
                or a.fusion_method != 'film' or a.eye_frame != 'native' or a.sia_feature_fusion != 'lab'
                or a.polar_ablation != 'none'):
            raise ValueError('Clinical field masking is defined for the native polar FNO with shared clinical FiLM')
        if len(set(kept)) != len(kept) or not set(kept).issubset(a.conditions):
            raise ValueError('Each kept clinical field must be a distinct configured condition')
    if a.fusion_method == 'cross_attention_zero' and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'
                                                       or a.image_backbone != 'fno'):
        raise ValueError('Zero-initialized clinical cross-attention requires a polar-direct conditional FNO')
    if a.uncentered_aperture and not a.sia_aperture_moments:
        raise ValueError('Uncentered coverage requires measured-aperture pooling')
    if a.half_turn_aperture and not a.sia_aperture_moments:
        raise ValueError('Half-turn aperture averaging requires measured-aperture pooling')
    if a.sia_aperture_moments and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'
            or a.image_backbone != 'fno' or a.eye_frame != 'native' or a.sia_feature_fusion != 'lab'
            or a.sia_rank_weight or a.sia_axis_gradient_projection or a.sia_learned_axis_concentration
            or a.sia_quartile_weight or a.sia_radial_contrast or a.sia_clinical_moments
            or a.sia_split_hidden or a.image_local_residual or a.sia_velocity_coupling
            or a.sia_spatial_conditioning or a.input_maps != ['FRONT']):
        raise ValueError('Aperture moments require the native polar FNO readout with one FRONT input')
    if not math.isfinite(a.axis_reliability_scale) or a.axis_reliability_scale < 0:
        raise ValueError('Axis reliability scale must be finite and nonnegative')
    if a.axis_reliability_scale and (a.sia_axis_arc_distance or a.sia_quartile_weight or
            a.sia_learned_axis_concentration or a.axis_reliability_scale <= a.axis_loss_min_magnitude):
        raise ValueError('Reliability weighting requires the parent objective and a scale above the stability cutoff')
    if not math.isfinite(a.sia_quartile_weight) or a.sia_quartile_weight < 0:
        raise ValueError('Magnitude quartile weight must be finite and nonnegative')
    if a.sia_quartile_weight and (a.sia_axis_arc_distance or a.sia_learned_axis_concentration):
        raise ValueError('The quartile experiment uses the parent cosine axis objective')
    if a.sia_axis_arc_distance and a.sia_learned_axis_concentration:
        raise ValueError('Choose a single axis objective')
    if (a.sia_learned_axis_concentration or a.sia_axis_arc_distance or a.sia_quartile_weight or a.axis_reliability_scale) and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'
            or a.image_backbone != 'fno' or a.eye_frame != 'native' or a.sia_feature_fusion != 'lab'
            or a.sia_split_hidden or a.sia_axis_gradient_projection or a.sia_clinical_moments
            or a.sia_radial_contrast or a.sia_velocity_coupling or a.sia_spatial_conditioning
            or a.sia_rank_weight or a.image_local_residual or a.image_gradient_weight
            or a.image_harmonic_weight or a.augmentation != 'none' or a.loss_balance != 'fixed'
            or a.image_loss_units != 'normalized' or a.reconstruction_domain != 'valid'
            or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('This axis objective requires the independent native polar FNO parent')
    if a.sia_split_hidden and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'
            or a.image_backbone != 'fno' or a.eye_frame != 'native' or a.sia_feature_fusion != 'lab'
            or a.sia_axis_gradient_projection or a.sia_clinical_moments or a.sia_radial_contrast
            or a.sia_velocity_coupling or a.sia_spatial_conditioning or a.sia_rank_weight
            or a.image_local_residual or a.image_gradient_weight or a.image_harmonic_weight
            or a.augmentation != 'none' or a.loss_balance != 'fixed' or a.image_loss_units != 'normalized'
            or a.reconstruction_domain != 'valid' or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('Split hidden readout requires the independent native polar FNO parent objective')
    if a.sia_axis_gradient_projection and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'
            or a.image_backbone != 'fno' or a.eye_frame != 'native' or a.sia_feature_fusion != 'lab'
            or a.sia_clinical_moments or a.sia_radial_contrast or a.sia_velocity_coupling
            or a.sia_spatial_conditioning or a.sia_rank_weight or a.image_local_residual
            or a.image_gradient_weight or a.image_harmonic_weight or a.augmentation != 'none'
            or a.loss_balance != 'fixed' or a.image_loss_units != 'normalized'
            or a.reconstruction_domain != 'valid' or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('Axis projection requires the independent native polar FNO parent objective')
    if a.sia_clinical_moments and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'
            or a.image_backbone != 'fno' or a.eye_frame != 'native' or a.sia_feature_fusion != 'lab'
            or not a.conditions or a.sia_radial_contrast or a.sia_velocity_coupling
            or a.sia_spatial_conditioning or a.sia_rank_weight or a.image_local_residual
            or a.image_gradient_weight or a.image_harmonic_weight or a.augmentation != 'none'
            or a.image_loss_units != 'normalized' or a.reconstruction_domain != 'valid'
            or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('Clinical moments require independent clinical native FRONT polar FNO')
    if a.sia_radial_contrast and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'
            or a.image_backbone != 'fno' or a.eye_frame != 'native' or a.sia_feature_fusion != 'lab'
            or a.sia_velocity_coupling or a.sia_spatial_conditioning or a.sia_rank_weight
            or a.image_local_residual or a.image_gradient_weight or a.image_harmonic_weight
            or a.augmentation != 'none' or a.reconstruction_domain != 'valid'
            or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('Radial readout requires independent native FRONT polar FNO and the parent objective')
    if a.image_local_residual and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'
            or a.image_backbone != 'fno' or a.eye_frame != 'native' or a.sia_velocity_coupling
            or a.sia_spatial_conditioning or a.sia_rank_weight or a.image_gradient_weight
            or a.image_harmonic_weight or a.augmentation != 'none' or a.reconstruction_domain != 'valid'
            or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('Local residual requires independent native FRONT polar FNO and the original objective')
    if not math.isfinite(a.image_gradient_weight) or a.image_gradient_weight < 0:
        raise ValueError('Invalid image gradient weight')
    if a.image_gradient_weight and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'
            or a.image_backbone != 'fno' or a.image_loss_units != 'normalized' or a.eye_frame != 'native'
            or a.sia_velocity_coupling or a.sia_spatial_conditioning or a.sia_rank_weight
            or a.image_harmonic_weight or a.augmentation != 'none' or a.reconstruction_domain != 'valid'
            or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('Gradient objective requires independent native normalized FRONT polar FNO on valid pixels')
    if a.resume and not a.save_checkpoints:
        raise ValueError("--resume requires explicit --save_checkpoints")
    if a.validation_reference and a.validation_only:
        raise ValueError('validation_reference is for a frozen test rerun, not validation_only')
    if a.zero_polar_bias and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'):
        raise ValueError('Zero polar bias requires a polar-direct readout')
    if a.linearized_polar_decoder and not a.polar_component_objective:
        raise ValueError('Linearized polar decoding requires physical component and magnitude supervision')
    if a.polar_component_objective and (
            a.model != 'fm_sia' or a.sia_prediction != 'polar_direct' or a.sia_axis_gradient_projection
            or a.sia_axis_arc_distance or a.axis_reliability_scale or a.sia_learned_axis_concentration):
        raise ValueError('Component supervision requires a polar head without a custom phase objective')
    if a.subtract_source_velocity and a.zero_induced_source:
        raise ValueError('Source subtraction requires the original Gaussian SIA source')
    if a.transported_radius and (not a.zero_induced_source or a.loss_balance != 'fixed'):
        raise ValueError('Transported radius requires fixed joint losses and the physical zero source')
    if a.optical_sia_residual and (a.optical_sia_velocity or a.zero_induced_source or a.reconstruction_domain != 'valid'):
        raise ValueError('Optical residual flow requires Gaussian SIA noise and paired valid-pixel supervision')
    if (a.optical_sia_velocity or a.optical_sia_residual) and (a.model != 'fm_sia' or a.sia_prediction != 'flow' or a.sia_mode != 'vector'
            or a.transported_radius or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('Optical SIA velocity requires FRONT-to-FRONT joint two-component flow')
    if a.center_sia_by_eye and (a.model != 'fm_sia' or a.sia_prediction != 'flow' or a.sia_mode != 'vector'
            or a.transported_radius or EYE_SIGN not in a.conditions or (len(a.conditions)==1 and a.fusion_method!='none')):
        raise ValueError('Eye-conditioned centering requires a vector flow and a separate preoperative eye field')
    if a.preop_vector_source and (
            a.model != 'fm_sia' or a.sia_prediction != 'flow' or a.sia_mode != 'vector' or a.image_backbone != 'unet'
            or a.augmentation != 'none' or a.conditions[-3:] != [EYE_SIGN,*PRE_VECTOR]
            or a.zero_induced_source or a.subtract_source_velocity or a.center_sia_by_eye or a.transported_radius
            or a.optical_sia_velocity or a.optical_sia_residual):
        raise ValueError('The clinical vector source requires native joint U-Net flow and final eye, pre-X, pre-Y fields')
    if (a.zero_induced_source or a.subtract_source_velocity) and (a.model != 'fm_sia' or a.sia_prediction != 'flow' or a.sia_mode != 'vector'):
        raise ValueError('SIA source changes require joint vector flow matching')
    if a.readout_only_sia_gradients and (a.eye_frame != 'right' or a.sia_prediction != 'axial_direct'):
        raise ValueError('Readout-only SIA gradients require the right-eye axial model')
    if a.geometry_only_eye and (a.eye_frame != 'right' or a.sia_prediction != 'axial_direct'):
        raise ValueError('Geometry-only laterality requires the right-frame axial direct model')
    if a.eye_frame == 'right':
        if a.model != 'fm_sia' or a.sia_prediction not in ('axial_direct','polar_direct') or EYE_SIGN not in a.conditions:
            raise ValueError('Right-eye frame requires axial/polar direct FM-SIA and pre_eye_sign')
        directional = [c for c in a.conditions if c != EYE_SIGN and
                       (c in PRE_VECTOR or any(w in c.lower() for w in ('axis','angle','meridian','location','eye','side','j0','j45')))]
        if directional or a.sia_feature_fusion != 'lab':
            raise ValueError('Right-eye frame currently supports scalar clinical fields plus pre_eye_sign')
    if not math.isfinite(a.image_harmonic_weight) or a.image_harmonic_weight < 0:
        raise ValueError('Invalid image harmonic weight')
    if a.image_harmonic_weight > 0 and (a.model != 'fm_sia' or a.sia_prediction != 'axial_direct'
            or a.image_loss_units != 'normalized' or a.loss_balance != 'fixed'
            or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('Harmonic objective requires normalized FRONT axial-direct FM-SIA with fixed balance')
    if a.sia_feature_fusion in ('clinical_spatial_pool', 'multiscale_axial', 'clinical_field_attention') and (a.sia_prediction != 'polar_direct'
            or a.image_backbone != 'fno' or a.fusion_method != 'film' or not a.conditions
            or a.sia_velocity_coupling or a.sia_spatial_conditioning or a.image_local_residual):
        raise ValueError(f'{a.sia_feature_fusion} requires a polar-direct FNO with clinical FiLM')
    if a.sia_prediction == 'polar_direct':
        if (a.model != 'fm_sia' or a.sia_mode != 'vector' or a.loss_balance != 'fixed'
                or a.sia_feature_fusion not in ('lab', 'clinical_spatial_pool', 'multiscale_axial', 'clinical_field_attention') or a.lambda_sia <= 0):
            raise ValueError('Polar direct requires vector FM-SIA, lab features, fixed balance and magnitude loss')
        if (not math.isfinite(a.lambda_axis) or a.lambda_axis <= 0
                or not math.isfinite(a.axis_loss_min_magnitude) or a.axis_loss_min_magnitude < 0):
            raise ValueError('Invalid polar axis objective')
    if a.sia_spatial_conditioning:
        if (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct' or a.image_backbone != 'fno'
                or a.eye_frame != 'native' or a.sia_velocity_coupling or a.sia_rank_weight
                or a.augmentation != 'none' or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
            raise ValueError('SIA spatial conditioning requires independent native polar FRONT FNO without augmentation')
    if a.sia_velocity_coupling:
        if (a.sia_prediction != 'polar_direct' or a.image_backbone != 'fno' or a.eye_frame != 'native'
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
            raise ValueError('Velocity coupling requires polar direct FRONT conditional-FNO FM-SIA')
        if not math.isfinite(a.endpoint_image_weight) or not 0 < a.endpoint_image_weight < 1:
            raise ValueError('Endpoint image weight must be strictly between zero and one')
    if not math.isfinite(a.sia_rank_weight) or a.sia_rank_weight < 0:
        raise ValueError('Invalid SIA rank-contrast weight')
    if a.sia_rank_weight:
        if (a.sia_prediction != 'polar_direct' or a.image_backbone != 'fno'
                or a.sia_velocity_coupling or a.eye_frame != 'native'):
            raise ValueError('SIA rank contrast requires the independent polar-direct conditional FNO')
        if not math.isfinite(a.sia_rank_temperature) or a.sia_rank_temperature <= 0:
            raise ValueError('Invalid SIA rank-contrast temperature')
    if a.image_backbone == 'fno' and (a.model != 'fm_sia' or a.sia_prediction not in ('axial_direct','polar_direct')):
        raise ValueError('Conditional FNO backbone requires a spatial-moment direct FM-SIA head')
    if a.fusion_method in ('meridional_film', 'scale_exchange_film','parity_film') and (a.image_backbone != 'fno' or a.sia_prediction != 'polar_direct'):
        raise ValueError(f'{a.fusion_method} requires the polar-direct conditional FNO')
    if a.fusion_method == 'early_clinical_film' and (a.image_backbone != 'fno' or a.sia_prediction != 'polar_direct' or a.image_local_residual):
        raise ValueError('Early clinical FiLM requires the polar-direct conditional FNO')
    if a.image_backbone == 'power_change_fno' and a.eye_frame != 'native':
        raise ValueError('The power change state uses the native preoperative map')
    if a.mean_change_reference and (a.image_backbone not in ('power_change_fno','graph_flow','meridian_flow') or a.augmentation != 'none'
            or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT'] or a.sia_feature_fusion != 'lab'):
        raise ValueError('Mean power change requires native unaugmented FRONT maps with a mean-change model')
    if a.image_backbone == 'aperture_fno' and a.eye_frame != 'native':
        raise ValueError('Aperture FNO uses the preoperative mask in the native image frame')
    if a.image_backbone == 'moment_routed_fno' and (a.sia_feature_fusion != 'lab' or a.eye_frame != 'native'
            or a.sia_aperture_moments or a.sia_radial_contrast):
        raise ValueError('Moment routing requires the native axial readout on the fixed circular aperture')
    if a.image_backbone == 'optical_mode_fno' and (a.fusion_method != 'film' or a.sia_feature_fusion != 'lab'
            or a.eye_frame != 'native' or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('The optical-mode split requires native FRONT maps and the polar FiLM readout')
    if a.image_backbone == 'uno' and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct' or a.fno_layers != 4):
        raise ValueError('Conditional U-shaped operator requires polar-direct FM-SIA and four operator layers')
    if a.image_backbone == 'fno_pyramid_control' and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'
            or a.eye_frame != 'native' or a.fno_layers != 4 or a.fusion_method != 'film'):
        raise ValueError('Pyramid control requires a four-layer native polar-direct FNO with clinical FiLM')
    polar_operator = (a.image_backbone in ('axis_factorized_fno', 'cosine_operator', 'blur_unet',
                       'haar_detail_unet', 'pyramid_readout_unet', 'optical_mode_fno', 'half_turn_fno',
                       'moment_routed_fno', 'aperture_fno')
                       or (a.image_backbone == 'power_change_fno'
                           and not (case_context_flow or symmetric_flow or shortcut_flow or haar_endpoint
                                    or transport_endpoint or mixture_endpoint)))
    if polar_operator and (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct'):
        raise ValueError(f'{a.image_backbone} requires polar-direct FM-SIA')
    if a.image_backbone in ('fno','uno','fno_pyramid_control','axis_factorized_fno', 'cosine_operator','blur_unet', 'haar_detail_unet', 'pyramid_readout_unet', 'optical_mode_fno', 'half_turn_fno', 'moment_routed_fno', 'aperture_fno', 'power_change_fno') and (min(*a.fno_modes,a.fno_hidden_channels,a.fno_layers)<1
                                     or not math.isfinite(a.fno_domain_padding) or a.fno_domain_padding<0):
        raise ValueError('Invalid conditional FNO dimensions or padding')
    if a.image_loss_units == 'diopter' and not (haar_endpoint or transport_endpoint or graph_flow_endpoint or mixture_endpoint or curvature_flow or meridian_flow) and (a.model != 'fm_sia' or a.sia_prediction != 'axial_direct'
                                           or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']):
        raise ValueError('Diopter image loss requires axial_direct FM-SIA with FRONT maps')
    if a.sia_feature_fusion == 'preop_frame' and (a.sia_prediction != 'axial_direct' or not set(PRE_VECTOR).issubset(a.conditions)):
        raise ValueError('Preoperative frame requires axial_direct and both pre_front_X/Y conditions')
    if a.sia_prediction == 'axial_direct' and (a.model != 'fm_sia' or a.sia_mode != 'vector'
                                              or a.loss_balance != 'fixed'):
        raise ValueError('Axial direct SIA requires fm_sia, vector mode and fixed balance')
    if a.sia_prediction == 'direct' and (a.model != 'fm_sia' or a.sia_mode != 'scalar'
                                       or a.loss_balance != 'fixed' or a.lambda_sia != 0):
        raise ValueError('Direct SIA requires fm_sia, scalar mode, fixed balance and lambda_sia=0')
    if a.loss_balance != 'fixed' and a.model != 'fm_sia':
        raise ValueError('Adaptive task balancing requires --model fm_sia')
    if (not all(math.isfinite(x) for x in (a.gradnorm_alpha, a.gradnorm_lr, a.dwa_temperature))
            or a.gradnorm_alpha < 0 or min(a.gradnorm_lr, a.dwa_temperature) <= 0):
        raise ValueError('Invalid GradNorm/DWA settings')
    if not math.isfinite(a.visual_error_max) or a.visual_error_max <= 0:
        raise ValueError('visual_error_max must be positive and finite')
    if len(a.input_maps) != 1 or len(a.output_maps) != 1:
        raise ValueError('Current encoder/UNet supports one input and one output map')
    if a.model in ('fm','fm_sia') and a.input_maps != a.output_maps:
        raise ValueError('Pre-to-post FM requires identical input/output map semantics')
    if a.image_size < 8 or a.image_size % 8:
        raise ValueError('image_size must be a multiple of 8 and >=8')
    if not 1 <= a.k_folds <= 10:
        raise ValueError('k_folds must be in [1,10]')
    if min(a.batch_size, a.epochs, a.sample_steps, a.eval_samples, a.eval_every, a.checkpoint_every, a.cpu_threads) < 1 or a.num_workers < 0 or not math.isfinite(a.lr) or a.lr <= 0:
        raise ValueError('Invalid training or sampling counts/lr')
    if len(set(a.conditions)) != len(a.conditions):
        raise ValueError('Duplicate clinical condition names')
    # Prevent the common leakage routes, even when clinical fusion is disabled.
    forbidden = [c for c in a.conditions if c == 'label_index' or c.lower().startswith(('post_', 'delta_'))
                 or 'sia' in c.lower() or c in a.sia_columns or c == a.sia_magnitude_column]
    if forbidden:
        raise ValueError(f'Outcome/identifier fields cannot be input conditions: {forbidden}')
    if a.fusion_method != 'none' and not a.conditions:
        raise ValueError('Clinical fusion requires --conditions')
    if a.fusion_method != 'none' and a.model in ('fno','uno'):
        raise ValueError('Neural operator clinical fusion is not implemented')
    if a.augmentation == 'd4' and any(c in PRE_VECTOR or any(w in c.lower() for w in ('axis','angle','meridian','location','eye','side','j0','j45')) for c in a.conditions):
        raise ValueError('D4 does not transform directional/eye-side clinical inputs; use --augmentation none')
    if a.augmentation == 'spherical_shift':
        if (a.model != 'fm_sia' or a.sia_prediction != 'polar_direct' or a.eye_frame != 'native'
                or a.input_maps != ['FRONT'] or a.output_maps != ['FRONT']
                or PRE_KMAX not in a.conditions or a.sia_velocity_coupling or a.sia_rank_weight
                or not set(a.conditions) <= {'pre_age_years','pre_GENERAL DATA_Cornea Front Astig',
                                             PRE_KMAX,'pre_GENERAL DATA_Pachy Min'}):
            raise ValueError('Spherical shift requires native polar FRONT FM-SIA with matched Kmax input')
        if not math.isfinite(a.spherical_shift_D) or a.spherical_shift_D <= 0:
            raise ValueError('Spherical shift magnitude must be positive and finite')
    if a.time_steps is None:
        a.time_steps = 1000 if a.model == 'cddpm' else 50000
    if a.sampler == 'ddim' and a.model != 'cddpm':
        raise ValueError('DDIM is CDDPM-only. For FM-SIA remove --sampler ddim; use --ode_solver euler')
    if a.model == 'cddpm' and (a.time_steps < 2 or (a.sampler == 'ddim' and a.sample_steps > a.time_steps)):
        raise ValueError('Invalid CDDPM/DDIM steps')
    if not 0 <= a.ddim_eta <= 1 or not 0 <= a.ema_decay < 1:
        raise ValueError('Invalid eta or EMA decay')
    if a.model != 'fm_sia' and a.best_metric == 'SIA_MAE':
        raise ValueError('SIA checkpoint selection requires fm_sia')
    if a.sia_mode != 'vector' and a.model != 'fm_sia':
        raise ValueError('--sia_mode scalar requires --model fm_sia')
    active_weight = a.lambda_vector if a.sia_mode == 'vector' else a.lambda_scalar
    values = [active_weight, a.lambda_sia, a.sia_ref, a.huber_delta, a.sia_label_atol]
    if not all(math.isfinite(x) for x in values) or active_weight <= 0 or a.lambda_sia < 0 or min(a.sia_ref, a.huber_delta, a.sia_label_atol) <= 0:
        raise ValueError('Invalid SIA loss settings')
    if a.sia_num_heads < 1 or a.sia_embed_dim < 1 or a.sia_embed_dim % a.sia_num_heads:
        raise ValueError('sia_embed_dim must be divisible by sia_num_heads')
    if len(set(a.sia_columns)) != 2:
        raise ValueError('Two distinct X/Y columns required')


def seed_everything(seed, strict=False):
    if strict:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(strict)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed); np.random.seed(seed)


def json_save(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def resolve_device(name, cpu_threads=2):
    if name.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA unavailable; using CPU')
        name = 'cpu'
    if name == 'cpu':
        torch.set_num_threads(cpu_threads)
    return torch.device(name)


def build_model(args, stats=None):
    if getattr(args, 'polar_risk_readout', False):
        from model.polar_risk import PolarRiskFlow
        return PolarRiskFlow(args, stats)
    if getattr(args, 'image_backbone', None) == 'meridian_flow':
        from model.meridian_flow import MeridianFlow
        return MeridianFlow(args, stats)
    if getattr(args, 'split_kernel_readout', False):
        from model.split_kernel import SplitKernelFlow
        return SplitKernelFlow(args, stats)
    if getattr(args, 'patient_ridge_readout', False):
        from model.patient_ridge import PatientRidgeFlow
        return PatientRidgeFlow(args, stats)
    if getattr(args, 'curvature_flow', 'none') == 'exchange':
        from model.exchange_flow import ExchangeFlow
        return ExchangeFlow(args, stats)
    if getattr(args, 'curvature_flow', 'none') == 'projected':
        from model.projected_power import ProjectedPowerFlow
        return ProjectedPowerFlow(args, stats)
    if getattr(args, 'curvature_flow', 'none') == 'screened':
        from model.screened_power import ScreenedPowerFlow
        return ScreenedPowerFlow(args, stats)
    if getattr(args, 'curvature_flow', 'none') != 'none':
        from model.curvature_flow import CurvatureFlow
        return CurvatureFlow(args, stats)
    if getattr(args, 'clinical_mixture_endpoint', False):
        from model.clinical_mixture_endpoint import ClinicalMixtureEndpoint
        return ClinicalMixtureEndpoint(args, stats)
    if getattr(args, 'graph_flow_endpoint', 'none') != 'none':
        from model.graph_flow_endpoint import GraphFlowEndpoint
        return GraphFlowEndpoint(args, stats)
    if getattr(args, 'symmetric_residual_flow', False):
        from model.symmetric_residual_flow import SymmetricResidualFlow
        return SymmetricResidualFlow(args, stats)
    if getattr(args, 'shortcut_field_flow', False):
        from model.shortcut_field_flow import ShortcutFieldFlow
        return ShortcutFieldFlow(args, stats)
    if getattr(args, 'masked_haar_endpoint', 'none') != 'none':
        from model.masked_haar_endpoint import MaskedHaarEndpoint
        return MaskedHaarEndpoint(args, stats)
    if getattr(args, 'transport_power_endpoint', 'none') != 'none':
        from model.transport_power_endpoint import TransportPowerEndpoint
        return TransportPowerEndpoint(args, stats)
    if getattr(args, 'image_backbone', None) == 'joint_function_flow':
        from model.joint_function_flow import AffineJointFunctionFlow, JointFunctionFlow
        flow = AffineJointFunctionFlow if getattr(args, 'affine_function_flow', False) else JointFunctionFlow
        return flow(args, stats)
    if args.model in ('fno','uno'):
        from model.no import FourierNeuralOperator, UnetNeuralOperator
        if args.model == 'fno':
            return FourierNeuralOperator(in_channels=args.fno_in_channels, out_channels=args.fno_out_channels,
                n_layers=args.fno_layers, hidden_channels=args.fno_hidden_channels, modes=args.fno_modes)
        return UnetNeuralOperator(in_channels=args.fno_in_channels, out_channels=args.fno_out_channels,
                                   hidden_channels=args.fno_hidden_channels)
    direct_sia = args.model == 'fm_sia' and getattr(args, 'sia_prediction', 'flow') in ('direct','axial_direct','polar_direct')
    if getattr(args, 'tomography', 'none') != 'none':
        from model.tomography import TomographyEncoder
        encoder = TomographyEncoder()
    else:
        encoder = ConditionEncoder()
    image_backbone = getattr(args, 'image_backbone', 'unet')
    if image_backbone in ('fno', 'uno', 'fno_pyramid_control', 'axis_factorized_fno', 'cosine_operator', 'blur_unet', 'haar_detail_unet', 'pyramid_readout_unet', 'optical_mode_fno', 'half_turn_fno', 'moment_routed_fno', 'aperture_fno', 'power_change_fno'):
        from model.conditional_fno import ConditionalFNO
        fno_class = ConditionalFNO
        fusion_method = args.fusion_method
        if fusion_method == 'early_clinical_film':
            from model.early_clinical_fno import EarlyClinicalFNO
            fno_class = EarlyClinicalFNO
            fusion_method = 'film'
        if image_backbone == 'aperture_fno':
            from model.aperture_fno import ApertureFNO
            fno_class = ApertureFNO
        if image_backbone == 'moment_routed_fno':
            from model.moment_routed_fno import MomentRoutedFNO
            fno_class = MomentRoutedFNO
        if image_backbone == 'half_turn_fno':
            from model.conditional_fno import HalfTurnFNO
            fno_class = HalfTurnFNO
        if image_backbone in ('blur_unet', 'haar_detail_unet', 'pyramid_readout_unet'):
            from model.blur_unet_velocity import ConditionedBlurUNet
            fno_class = ConditionedBlurUNet
        if image_backbone == 'cosine_operator':
            from model.cosine_operator import CosineVelocityOperator
            fno_class = CosineVelocityOperator
        if image_backbone == 'axis_factorized_fno':
            from model.axis_factorized_fno import AxisFactorizedFNO
            fno_class = AxisFactorizedFNO
        if image_backbone == 'fno_pyramid_control':
            from model.pyramid_control import PyramidControlledFNO
            fno_class = PyramidControlledFNO
        if getattr(args, 'image_local_residual', False):
            from model.local_fno import LocalResidualFNO
            fno_class = LocalResidualFNO
        unet = fno_class(clinical_dim=len(args.conditions),clinical_embed_dim=args.clinical_embed_dim,
            fusion_method=fusion_method,modes=args.fno_modes,hidden_channels=args.fno_hidden_channels,
            n_layers=args.fno_layers,domain_padding=args.fno_domain_padding,
            u_shaped=image_backbone == 'uno',
            **({'haar_details': True} if image_backbone == 'haar_detail_unet' else
               {'pyramid_readout': True} if image_backbone == 'pyramid_readout_unet' else {}))
    else:
        clinical_width = len(args.conditions) - int(getattr(args, 'center_sia_by_eye', False))
        if getattr(args, 'preop_vector_source', False):
            clinical_width -= 3
        unet = ConditionalUNet(discrete=args.model not in ('fm','fm_sia'), clinical_dim=clinical_width,
            clinical_embed_dim=args.clinical_embed_dim, fusion_method=args.fusion_method,
            sia_embed_dim=args.sia_embed_dim if args.model == 'fm_sia' and not direct_sia else None,
            sia_num_heads=args.sia_num_heads,
            sia_state_dim=3 if getattr(args, 'transported_radius', False) else
                          (1 if getattr(args, 'sia_mode', 'vector') == 'scalar' else 2))
    if args.model == 'fm_sia':
        if not stats or not stats.get('sia'):
            raise ValueError('FM-SIA requires saved/fitted training-fold SIA statistics')
        if getattr(args, 'case_context_flow', False):
            from model.case_context_flow import CaseContextFlow
            return CaseContextFlow(encoder, unet, args, stats)
        if getattr(args, 'sia_prediction', 'flow') == 'polar_direct':
            from model.polar_sia import PolarSIAFlowMatching
            kept = getattr(args, 'clinical_keep_fields', None)
            if kept is not None:
                unet.clinical_encoder.keep_fields = torch.tensor([name in kept for name in args.conditions])
            polar_class, coupling_args = PolarSIAFlowMatching, {}
            if getattr(args, 'sia_feature_fusion', 'lab') == 'clinical_spatial_pool':
                from model.clinical_spatial_pool import ClinicalSpatialPolarSIA
                polar_class = ClinicalSpatialPolarSIA
            if getattr(args, 'sia_feature_fusion', 'lab') == 'clinical_field_attention':
                from model.clinical_field_attention import ClinicalFieldPolarSIA
                polar_class = ClinicalFieldPolarSIA
            if getattr(args, 'sia_feature_fusion', 'lab') == 'multiscale_axial':
                from model.multiscale_axial_sia import MultiscaleAxialPolarSIA
                polar_class = MultiscaleAxialPolarSIA
            if image_backbone == 'power_change_fno':
                from model.polar_sia import PowerChangePolarSIA
                polar_class = PowerChangePolarSIA
                if getattr(args, 'mean_change_reference', False):
                    from model.polar_sia import IndividualChangePolarSIA
                    polar_class = IndividualChangePolarSIA
                    coupling_args['mean_change'] = stats['image']['mean_change']
            if image_backbone == 'optical_mode_fno':
                from model.optical_modes import OpticalModePolarSIA
                polar_class = OpticalModePolarSIA
                coupling_args['optical_image_scale'] = stats['image']['scale']
            if image_backbone in ('fno_pyramid_control', 'aperture_fno'):
                from model.polar_sia import MaskedImageConditionPolarSIA
                polar_class = MaskedImageConditionPolarSIA
            if getattr(args, 'sia_aperture_moments', False):
                from model.aperture_sia import AperturePolarSIAFlowMatching
                polar_class = AperturePolarSIAFlowMatching
                coupling_args['center_basis'] = not getattr(args, 'uncentered_aperture', False)
                coupling_args['half_turn_average'] = getattr(args, 'half_turn_aperture', False)
            if getattr(args, 'eye_frame', 'native') == 'right':
                from model.eye_polar import EyeFramePolarSIAFlowMatching
                polar_class = EyeFramePolarSIAFlowMatching
                eye_index = args.conditions.index(EYE_SIGN)
                coupling_args.update(eye_index=eye_index,
                    eye_mean=stats['clinical']['mean'][eye_index],
                    eye_std=stats['clinical']['std'][eye_index])
            if getattr(args, 'sia_velocity_coupling', False):
                from model.velocity_sia import VelocityPolarSIAFlowMatching
                polar_class = VelocityPolarSIAFlowMatching
                coupling_args.update(image_scale=stats['image']['scale'], endpoint_image_weight=args.endpoint_image_weight)
            if getattr(args, 'sia_spatial_conditioning', False):
                from model.sia_shape import ShapeConditionedPolarSIAFlowMatching
                polar_class = ShapeConditionedPolarSIAFlowMatching
            if getattr(args, 'image_local_residual', False):
                from model.local_fno import LocalResidualPolarSIAFlowMatching
                polar_class = LocalResidualPolarSIAFlowMatching
            if getattr(args, 'sia_radial_contrast', False):
                from model.radial_sia import RadialContrastPolarSIAFlowMatching
                polar_class = RadialContrastPolarSIAFlowMatching
            if getattr(args, 'sia_clinical_moments', False):
                from model.clinical_moments import ClinicalMomentPolarSIAFlowMatching
                polar_class = ClinicalMomentPolarSIAFlowMatching
            if getattr(args, 'sia_split_hidden', False):
                from model.split_polar import SplitPolarSIAFlowMatching
                polar_class = SplitPolarSIAFlowMatching
            ablation = getattr(args, 'polar_ablation', 'none')
            if ablation != 'none':
                if (polar_class is not PolarSIAFlowMatching or image_backbone != 'fno'
                        or args.fusion_method != 'film' or not args.conditions
                        or args.polar_component_objective != (ablation == 'stable_components')):
                    raise ValueError('Polar ablations require the matched native FNO and specified direction objective')
                coupling_args['ablation'] = ablation
            if getattr(args, 'linearized_polar_decoder', False) or ablation == 'affine_periodic':
                if polar_class is not PolarSIAFlowMatching:
                    raise ValueError('Linearized polar decoding uses the unsplit native polar readout')
                from model.polar_sia import LinearizedPolarSIA
                polar_class = LinearizedPolarSIA
            return polar_class(encoder, unet, stats['sia']['mean'], stats['sia']['std'],
                sample_steps=args.sample_steps, method=args.ode_solver, lambda_vector=args.lambda_vector,
                lambda_sia=args.lambda_sia, sia_ref=args.sia_ref, huber_delta=args.huber_delta,
                initial_magnitude=stats['sia']['polar_median_magnitude'],
                zero_polar_bias=getattr(args, 'zero_polar_bias', False),
                polar_component_objective=getattr(args, 'polar_component_objective', False),
                initial_phase=stats['sia']['polar_initial_phase'],lambda_axis=args.lambda_axis,
                axis_min_magnitude=args.axis_loss_min_magnitude,
                axis_gradient_projection=getattr(args, 'sia_axis_gradient_projection', False),
                learned_axis_concentration=getattr(args, 'sia_learned_axis_concentration', False),
                axis_arc_distance=getattr(args, 'sia_axis_arc_distance', False),
                quartile_weight=getattr(args, 'sia_quartile_weight', 0.),
                axis_reliability_scale=getattr(args, 'axis_reliability_scale', 0.),
                rank_weight=getattr(args, 'sia_rank_weight', 0.),
                image_gradient_weight=getattr(args, 'image_gradient_weight', 0.),
                rank_temperature=getattr(args, 'sia_rank_temperature', .2), **coupling_args)
        if getattr(args, 'sia_prediction', 'flow') == 'axial_direct':
            from model.axial_sia import AxialSIAFlowMatching
            frame = getattr(args, 'sia_feature_fusion', 'lab')
            frame_args = dict(feature_fusion=frame)
            model_class = AxialSIAFlowMatching
            if getattr(args, 'eye_frame', 'native') == 'right':
                from model.eye_frame import EyeFrameSIAFlowMatching
                model_class = EyeFrameSIAFlowMatching
                eye_index = args.conditions.index(EYE_SIGN)
                frame_args.update(eye_index=eye_index,
                    eye_mean=stats['clinical']['mean'][eye_index],
                    eye_std=stats['clinical']['std'][eye_index],
                    canonical_sia_mean=stats['sia']['canonical_mean'],
                    geometry_only_eye=getattr(args, 'geometry_only_eye', False),
                    readout_only_sia_gradients=getattr(args, 'readout_only_sia_gradients', False))
            if frame == 'preop_frame':
                indices = [args.conditions.index(name) for name in PRE_VECTOR]
                frame_args.update(clinical_vector_indices=indices,
                    clinical_vector_mean=[stats['clinical']['mean'][i] for i in indices],
                    clinical_vector_std=[stats['clinical']['std'][i] for i in indices])
            return model_class(encoder, unet, stats['sia']['mean'], stats['sia']['std'],
                sample_steps=args.sample_steps, method=args.ode_solver, lambda_vector=args.lambda_vector,
                lambda_sia=args.lambda_sia, sia_ref=args.sia_ref, huber_delta=args.huber_delta,
                image_loss_units=getattr(args, 'image_loss_units', 'normalized'),
                image_scale=stats['image']['scale'] if getattr(args, 'image_loss_units', 'normalized') == 'diopter' else 1.,
                image_harmonic_weight=getattr(args, 'image_harmonic_weight', 0.),
                **frame_args)
        if direct_sia:
            from model.direct_sia import DirectSIAFlowMatching
            return DirectSIAFlowMatching(encoder, unet, stats['sia']['mean'], stats['sia']['std'],
                initial_sia=stats['sia']['median'][0], sample_steps=args.sample_steps,
                method=args.ode_solver, lambda_scalar=args.lambda_scalar, sia_ref=args.sia_ref)
        joint_class, centering = JointFlowMatching, {}
        if getattr(args, 'preop_vector_source', False):
            from model.preop_vector_source import PreopVectorSourceFlow
            joint_class = PreopVectorSourceFlow
            centering = dict(clinical_stats=stats['clinical'], reference=stats['sia']['preop_reference'])
        elif getattr(args, 'center_sia_by_eye', False):
            from model.fm_sia import EyeCenteredJointFlow
            index = args.conditions.index(EYE_SIGN)
            joint_class = EyeCenteredJointFlow
            centering = dict(eye_index=index,eye_mean=stats['clinical']['mean'][index],
                             eye_std=stats['clinical']['std'][index],centers=stats['sia']['eye_centers'])
        optical_residual = getattr(args, 'optical_sia_residual', False)
        uses_optics = optical_residual or getattr(args, 'optical_sia_velocity', False)
        return joint_class(encoder, unet, stats['sia']['mean'], stats['sia']['std'],
            sample_steps=args.sample_steps, method=args.ode_solver, lambda_vector=args.lambda_vector,
            lambda_sia=args.lambda_sia, sia_ref=args.sia_ref, huber_delta=args.huber_delta,
            sia_mode=getattr(args, 'sia_mode', 'vector'), lambda_scalar=getattr(args, 'lambda_scalar', 1.0),
            zero_induced_source=getattr(args, 'zero_induced_source', False),
            subtract_source_velocity=getattr(args, 'subtract_source_velocity', False),
            transported_radius=getattr(args, 'transported_radius', False),
            image_to_sia_scale=stats['image']['scale'] if uses_optics else None,
            optical_residual=optical_residual,
            **centering)
    if args.model == 'fm':
        from model.fm import FlowMatching
        return FlowMatching(encoder, unet, method=args.ode_solver, sample_steps=args.sample_steps)
    if args.model == 'bbdm':
        from model.bbdm import BBDM
        return BBDM(encoder, unet, timesteps=args.time_steps, objective=args.objective, sample_steps=args.sample_steps)
    from model.cddpm import CDDPM
    return CDDPM(encoder, unet, timesteps=args.time_steps, sampler=args.sampler,
                 sample_steps=args.sample_steps, ddim_eta=args.ddim_eta)


def make_dataset(args, dataframe, labels, stats, training=False, references=None, center_roles=None):
    clinical = stats.get('clinical')
    expects_roles = training and getattr(args, 'symmetric_residual_flow', False)
    if expects_roles and (center_roles is None or set(center_roles) != set(labels)):
        raise ValueError('Symmetric residual training requires a role for every training eye')
    if not expects_roles and center_roles is not None:
        raise ValueError('Center and distribution roles are training-only')
    if training and getattr(args, 'preop_vector_source', False):
        from model.preop_vector_source import crossfit_references
        references = crossfit_references(dataframe[dataframe.label_index.isin(labels)], args.sia_columns)
    paired = None
    if getattr(args, 'tomography', 'none') != 'none':
        from model.tomography import AttachTomography
        paired = AttachTomography(args, stats['tomography'])
    if training and args.augmentation == 'spherical_shift':
        index = args.conditions.index(PRE_KMAX)
        paired = PairedSphericalShift(args.spherical_shift_D,stats['image']['scale'],index,clinical['std'][index])
    return CornealTopoDataset(args, args.excel_path, args.data_root, image_size=args.image_size,
        dataframe=dataframe, labels=labels, input_maps=args.input_maps, output_maps=args.output_maps,
        image_stats=stats['image'], clinical_mean=clinical['mean'] if clinical else None,
        clinical_std=clinical['std'] if clinical else None,
        transforms=DataTransform() if training and args.augmentation == 'd4' else None, paired_transform=paired,
        training_references=references, center_roles=center_roles)


def make_loader(dataset, args, device, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers,
        pin_memory=device.type == 'cuda', worker_init_fn=seed_worker, generator=generator)


def saved_config_value(config, key):
    """Recover historical defaults for checkpoints without newer options."""
    if key == 'module_control':
        return config.get(key, 'none')
    if key in ('polar_ablation', 'masked_haar_endpoint', 'transport_power_endpoint', 'graph_flow_endpoint'):
        return config.get(key, 'none')
    if key in ('sia_quartile_weight', 'axis_reliability_scale') and key not in config:
        return 0.
    if key in ('sia_learned_axis_concentration', 'sia_axis_arc_distance', 'sia_aperture_moments') and key not in config:
        return False
    if key == 'sia_split_hidden' and key not in config:
        return False
    if key == 'sia_axis_gradient_projection' and key not in config:
        return False
    if key == 'sia_clinical_moments' and key not in config:
        return False
    if key == 'sia_radial_contrast' and key not in config:
        return False
    if key in ('image_local_residual', 'mean_change_reference', 'affine_function_flow', 'supervised_function_basis',
               'case_context_flow', 'symmetric_residual_flow', 'shortcut_field_flow',
               'clinical_mixture_endpoint', 'patient_ridge_readout', 'split_kernel_readout',
               'polar_risk_readout', 'paired_polar_loss', 'optical_neighbour_loss',
               'joint_support_reweight', 'paired_shape_loss', 'aperture_moments',
               'radius_cdf', 'meridian_residual') and key not in config:
        return False
    if key in ('tomography', 'curvature_flow') and key not in config:
        return 'none'
    if key == 'image_gradient_weight' and key not in config:
        return 0.
    if key == 'sia_spatial_conditioning' and key not in config:
        return False
    if key == 'spherical_shift_D' and key not in config:
        return .25
    if key == 'save_checkpoints' and key not in config:
        return True
    if key == 'sia_prediction' and key not in config:
        return 'flow'
    if key not in config and key in ('lambda_axis','axis_loss_min_magnitude'):
        return {'lambda_axis':1.,'axis_loss_min_magnitude':.1}[key]
    if key == 'image_harmonic_weight' and key not in config:
        return 0.
    if key not in config and key in ('sia_velocity_coupling','endpoint_image_weight'):
        return {'sia_velocity_coupling':False,'endpoint_image_weight':.5}[key]
    if key not in config and key in ('sia_rank_weight','sia_rank_temperature'):
        return {'sia_rank_weight':0.,'sia_rank_temperature':.2}[key]
    if key == 'sia_feature_fusion' and key not in config:
        return 'lab'
    if key == 'image_loss_units' and key not in config:
        return 'normalized'
    if key == 'image_backbone' and key not in config:
        return 'unet'
    if key == 'strict_determinism' and key not in config:
        return False
    if key in ('geometry_only_eye', 'readout_only_sia_gradients', 'zero_induced_source', 'zero_polar_bias', 'uncentered_aperture',
               'subtract_source_velocity', 'polar_component_objective', 'transported_radius',
               'optical_sia_velocity', 'optical_sia_residual', 'linearized_polar_decoder', 'center_sia_by_eye',
               'preop_vector_source', 'half_turn_aperture') and key not in config:
        return False
    if key == 'eye_frame' and key not in config:
        return 'native'
    if key == 'validation_only' and key not in config:
        return False
    if key in BALANCE_DEFAULTS and key not in config:
        return BALANCE_DEFAULTS[key]
    if key == 'reconstruction_domain' and key not in config:
        return 'valid' if config.get('model') in ('fm', 'fm_sia') else 'full'
    if key not in config and key in ('sia_mode', 'lambda_scalar'):
        return {'sia_mode': 'vector', 'lambda_scalar': 1.0}[key]
    return config.get(key)


def forward_batch(model, batch, device, reconstruction_domain='valid'):
    if reconstruction_domain not in ('valid', 'full'):
        raise ValueError('reconstruction_domain must be valid or full')
    pre, post, clinical = [batch[k].to(device) for k in ('input','target','condition')]
    mask = ((batch['mask_pre']*batch['mask_post']).to(device)
            if reconstruction_domain == 'valid' else None)
    if isinstance(model, JointFlowMatching):
        if model.sia_mode == 'scalar':
            return model(pre, post, clinical=clinical, mask=mask,
                         sia_magnitude=batch['sia_magnitude'].to(device))
        pre_info = {'pre_mask':batch['mask_pre'].to(device)} if getattr(model, 'uses_preoperative_mask', False) else {}
        if 'tomography' in batch:
            pre_info['tomography'] = batch['tomography'].to(device)
        if 'training_reference' in batch:
            reference = batch['training_reference']
            pre_info['training_reference'] = (reference if getattr(model, 'uses_case_context', False)
                                              else reference.to(device))
        if getattr(model, 'uses_symmetric_residual_flow', False):
            if 'center_role' not in batch:
                raise ValueError('Symmetric residual training batch is missing its patient role')
            pre_info['center_role'] = batch['center_role'].to(device)
        return model(pre, post, batch['sia_vector'].to(device), clinical=clinical, mask=mask, **pre_info)
    from model.fm import FlowMatching
    if isinstance(model, FlowMatching):
        return model(pre, post, clinical=clinical, mask=mask)
    return (model(pre, post, clinical=clinical, mask=mask) if hasattr(model, 'sample')
            else model(pre, post, mask=mask))


def train_one_epoch(model, loader, optimizer, device, ema=None, reconstruction_domain='valid',
                    balancer=None):
    model.train(); totals = {}; n = 0
    role_counts = {}
    symmetric_flow = getattr(model, 'uses_symmetric_residual_flow', False)
    gradient_groups = ((tuple(model.center.parameters()), tuple(model.residual.parameters()))
                       if symmetric_flow else (tuple(model.parameters()),))
    shared = (gradnorm_shared_parameters(model)
              if balancer is not None and balancer.method == 'gradnorm' else ())
    for batch in tqdm(loader, desc='Train'):
        optimizer.zero_grad(set_to_none=True)
        output = forward_batch(model, batch, device, reconstruction_domain)
        loss = output['loss']
        balance_logs = {}
        if balancer is not None:
            loss, balance_logs = balancer.combine(output, shared)
            output['loss'] = loss
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
        for parameters in gradient_groups:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if balancer is not None:
            balancer.step()
        if ema is not None:
            ema.update(model)
        count = batch['input'].shape[0]; n += count
        if symmetric_flow:
            n_center = int(batch['center_role'].sum().item())
            role_batch_counts = {'loss_center': n_center, 'loss_residual': count - n_center}
        for key, value in output.items():
            if key.startswith(('loss', 'gradient_', 'axis_kappa_')):
                weight = count
                if symmetric_flow and key.startswith(('loss_center', 'loss_residual')):
                    role = '_'.join(key.split('_', 2)[:2])
                    weight = role_batch_counts[role]
                    role_counts[key] = role_counts.get(key, 0) + weight
                totals[key] = totals.get(key, 0.0) + value.detach().item()*weight
        for key, value in balance_logs.items():
            totals[key] = totals.get(key, 0.0) + value.detach().item()*count
    if n == 0:
        raise ValueError('Empty training loader')
    metrics = {k: v/max(role_counts.get(k, n), 1) for k, v in totals.items()}
    if balancer is not None:
        balancer.end_epoch(metrics)
    return metrics


@torch.no_grad()
def graph_flow_point(model, pre, clinical, pre_mask, labels, seed, samples):
    if samples != 4:
        raise ValueError('Graph flow uses exactly four fixed image sources')
    sources = [model.evaluation_source(labels, seed, index).to(pre) for index in range(samples)]
    outputs = model.sample_many(pre, clinical, pre_mask, sources)
    if len(outputs) != samples:
        raise ValueError('Graph flow did not return one image trajectory per source')
    q = outputs[0]['sia_vector']
    magnitude = q.norm(dim=-1)
    return dict(pred=torch.stack([out['pred'] for out in outputs]).mean(0), sia_vector=q, sia=magnitude,
                sia_samples=magnitude[None].expand(samples,-1), sia_vector_samples=q[None].expand(samples,-1,-1),
                sia_sample_std=torch.zeros_like(magnitude), sia_from_mean_vector=magnitude)


@torch.no_grad()
def sample_batch(model, batch, args, device, *, context_weights=None, reference_only=False):
    pre, clinical = batch['input'].to(device), batch['condition'].to(device)
    context_diagnostic = context_weights is not None or reference_only
    if context_diagnostic and not getattr(model, 'uses_case_context', False):
        raise ValueError('Context diagnostics require the case-context flow')
    if getattr(model, 'uses_graph_flow_endpoint', False):
        return graph_flow_point(model, pre, clinical, batch['mask_pre'].to(device), batch['label'],
                                args.eval_seed, args.eval_samples)
    if isinstance(model, JointFlowMatching):
        pre_info = {'pre_mask':batch['mask_pre'].to(device)} if getattr(model, 'uses_preoperative_mask', False) else {}
        if 'tomography' in batch:
            pre_info['tomography'] = batch['tomography'].to(device)
        if context_diagnostic:
            pre_info.update(context_weights=context_weights, reference_only=reference_only)
        outputs = [model.sample(pre, clinical=clinical, noise=model.evaluation_source(
            batch['label'], args.eval_seed, m).to(pre), **pre_info) for m in range(args.eval_samples)]
        if model.sia_mode == 'scalar':
            s = torch.stack([o['sia'] for o in outputs])
            raw = torch.stack([o['sia_unclipped'] for o in outputs])
            return dict(pred=torch.stack([o['pred'] for o in outputs]).mean(0), sia=s.mean(0),
                        sia_samples=s, sia_sample_std=s.std(0, unbiased=False),
                        sia_unclipped=raw.mean(0), sia_unclipped_samples=raw)
        # E[||q||] differs from ||E[q]||. Keep both explicitly for M>1.
        q = torch.stack([o['sia_vector'] for o in outputs])
        s = torch.stack([o['sia'] for o in outputs])
        result = dict(pred=torch.stack([o['pred'] for o in outputs]).mean(0), sia_vector=q.mean(0),
                    sia=s.mean(0), sia_samples=s, sia_vector_samples=q,
                    sia_sample_std=s.std(0, unbiased=False), sia_from_mean_vector=q.mean(0).norm(dim=-1))
        for key in ('pred_no_exchange', 'pred_isotropic', 'pred_no_screen'):
            if key in outputs[0]:
                result[key] = outputs[0][key]
        if 'fixed_ridge_vector' in outputs[0]:
            result['fixed_ridge_vector'] = outputs[0]['fixed_ridge_vector']
        if 'risk_masses' in outputs[0]:
            result.update(risk_masses=outputs[0]['risk_masses'], risk_mean_vector=outputs[0]['risk_mean_vector'])
        if 'optical_sia_vector' in outputs[0]:
            result['optical_sia_vector'] = torch.stack([o['optical_sia_vector'] for o in outputs]).mean(0)
            result['optical_resolved'] = outputs[0]['optical_resolved']
        return result
    pred = model.sample(pre, clinical=clinical) if hasattr(model, 'sample') else model(pre)['pred']
    return dict(pred=pred)


def labels_list(labels):
    return labels.detach().cpu().tolist() if torch.is_tensor(labels) else list(labels)


def save_batch_visuals(output_dir, stem, batch, pred, j, args, stats):
    save_visuals(output_dir, stem, batch['input'][j,0].detach().cpu().numpy(),
        batch['target'][j,0].detach().cpu().numpy(), pred[j,0].detach().cpu().numpy(),
        batch['mask_pre'][j,0].detach().cpu().numpy(), batch['mask_post'][j,0].detach().cpu().numpy(),
        stats['image'], error_max=getattr(args,'visual_error_max',1.0))


@torch.no_grad()
def visualize_epoch(model, dataset, device, args, stats, epoch, output_dir):
    """One fixed validation case, complete sampling, no effect on training RNG."""
    if not len(dataset):
        raise ValueError('Cannot visualize an empty validation set')
    was_training = model.training
    numpy_rng, python_rng = np.random.get_state(), random.getstate()
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        model.eval()
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(args.eval_seed)
            np.random.seed(args.eval_seed); random.seed(args.eval_seed)
            batch = default_collate([dataset[0]])
            out = sample_batch(model,batch,args,device)
            stem = f'epoch_{epoch:04d}'
            save_batch_visuals(output_dir,stem,batch,out['pred'],0,args,stats)
            label = labels_list(batch['label'])[0]
            json_save(Path(output_dir)/f'{stem}.json',dict(epoch=epoch,label_index=label,
                partition='val',selection='first validation sample, unchanged across epochs',
                eval_seed=args.eval_seed,eval_samples=args.eval_samples,stem=stem,
                visualization=visualization_spec(stats['image'],getattr(args,'visual_error_max',1.0))))
    finally:
        model.train(was_training)
        np.random.set_state(numpy_rng); random.setstate(python_rng)


@torch.no_grad()
def evaluate(model, loader, device, args, stats, output_dir=None, *, partition='test'):
    if partition not in ('val','test'):
        raise ValueError('Evaluation partition must be val or test')
    model.eval()
    acc = MetricAccumulator(stats['image']['scale'])
    rows, count, visual_count = [], 0, 0
    output_dir = Path(output_dir) if output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_save(output_dir/'visualization.json',dict(
            **visualization_spec(stats['image'],getattr(args,'visual_error_max',1.0)),
            partition=partition,sample_selection='first 5 samples' if partition=='val' else 'all samples'))
    # Isolate evaluation RNG from training. FM-SIA additionally uses per-label noise.
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(args.eval_seed)
        for batch in tqdm(loader, desc=partition.capitalize()):
            out = sample_batch(model, batch, args, device)
            target = batch['target'].to(device)
            mask = (batch['mask_pre']*batch['mask_post']).to(device)
            q_true = batch['sia_vector'].to(device) if 'sia_vector' in out else None
            s_true = (q_true.norm(dim=-1) if q_true is not None else
                      batch['sia_magnitude'].to(device) if 'sia' in out else None)
            acc.update(out['pred'], target, mask, out.get('sia_vector'), q_true, out.get('sia'), s_true)
            for j, label in enumerate(labels_list(batch['label'])):
                row = dict(label_index=label)
                if 'sia' in out:
                    st, sp = s_true[j].item(), out['sia'][j].item()
                    row.update(sia_mode=getattr(model, 'sia_mode', 'vector'), true_SIA_D=st,
                        pred_SIA_D=sp, SIA_error_D=sp-st, SIA_absolute_error_D=abs(sp-st),
                        SIA_sample_std_D=out['sia_sample_std'][j].item(), samples=args.eval_samples)
                    if q_true is not None:
                        qt, qp = q_true[j].cpu().numpy(), out['sia_vector'][j].cpu().numpy()
                        axes = axis_details(qp[None], qt[None])
                        row.update(true_delta_X=float(qt[0]), true_delta_Y=float(qt[1]),
                            pred_delta_X=float(qp[0]), pred_delta_Y=float(qp[1]),
                            SIA_from_mean_vector_D=out['sia_from_mean_vector'][j].item(),
                            true_axis_deg=float(axes['true'][0]), pred_axis_deg=float(axes['pred'][0]),
                            axis_error_deg=float(axes['error'][0]), axis_gt_ge_0p1D=bool(st >= .1))
                        if 'fixed_ridge_vector' in out:
                            x, y = out['fixed_ridge_vector'][j].tolist()
                            row.update(fixed_ridge_delta_X_D=x, fixed_ridge_delta_Y_D=y)
                        if 'risk_masses' in out:
                            x, y = out['risk_mean_vector'][j].tolist()
                            row.update(risk_mean_X_D=x, risk_mean_Y_D=y,
                                       risk_masses=json.dumps(out['risk_masses'][j].tolist(), allow_nan=False))
                        if 'optical_sia_vector' in out:
                            ox, oy = out['optical_sia_vector'][j].tolist()
                            row.update(optical_delta_X_D=ox, optical_delta_Y_D=oy,
                                       optical_resolved=bool(out['optical_resolved'][j]))
                    else:
                        row.update(pred_SIA_unclipped_D=out['sia_unclipped'][j].item(),
                            SIA_negative_sample_fraction=float((out['sia_unclipped_samples'][:, j] < 0).float().mean()))
                stem = f'{count:06d}'
                row.update(sample_index=count,png_stem='')
                if output_dir:
                    if args.save_predictions:
                        raw = out['pred'][j].cpu().numpy()*stats['image']['scale']+stats['image']['minimum']
                        # Inference uses pre validity only; never use target validity to generate predictions.
                        raw = np.where(batch['mask_pre'][j].numpy().astype(bool), raw, np.nan)
                        np.save(output_dir/f'{stem}_pred_raw.npy', raw[0])
                        for name in ('no_exchange', 'isotropic', 'no_screen'):
                            if 'pred_' + name not in out:
                                continue
                            control = out['pred_' + name][j].cpu().numpy() * stats['image']['scale']
                            control = np.where(batch['mask_pre'][j].numpy().astype(bool),
                                               control + stats['image']['minimum'], np.nan)
                            sidecar = output_dir/f'{stem}_{name}_raw.npy'
                            np.save(sidecar, control[0])
                            row[name + '_sha256'] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
                        if 'sia' in out:
                            samples = dict(s=out['sia_samples'][:, j].cpu().numpy())
                            if 'sia_vector_samples' in out:
                                samples['q'] = out['sia_vector_samples'][:, j].cpu().numpy()
                            else:
                                samples['s_unclipped'] = out['sia_unclipped_samples'][:, j].cpu().numpy()
                            np.savez(output_dir/f'{stem}_sia_samples.npz', **samples)
                    if partition=='test' or count < 5:
                        save_batch_visuals(output_dir,stem,batch,out['pred'],j,args,stats)
                        row['png_stem'] = stem
                        visual_count += 1
                rows.append(row)
                count += 1
    metrics = acc.compute()
    if output_dir:
        symmetric_flow = getattr(args, 'symmetric_residual_flow', False)
        shortcut_flow = getattr(args, 'shortcut_field_flow', False)
        haar_endpoint = getattr(args, 'masked_haar_endpoint', 'none')
        transport_endpoint = getattr(args, 'transport_power_endpoint', 'none')
        graph_flow_endpoint = getattr(args, 'graph_flow_endpoint', 'none')
        mixture_endpoint = getattr(model, 'uses_clinical_mixture_endpoint', False)
        fixed_endpoint = haar_endpoint != 'none' or transport_endpoint != 'none'
        fixed_center = symmetric_flow or shortcut_flow or fixed_endpoint
        point_protocol = dict(point_sampling='deterministic center', point_ode_steps=0) if fixed_center else {}
        if getattr(args, 'image_backbone', None) == 'meridian_flow':
            point_protocol.update(point_sampling='deterministic radial harmonic power flow',
                                  point_ode_steps=model.sample_steps)
        if getattr(args, 'curvature_flow', 'none') != 'none':
            point_protocol.update(curvature_flow=args.curvature_flow, point_sampling='deterministic power flow',
                                  point_ode_steps=0 if args.curvature_flow in ('source', 'projected', 'screened') else model.sample_steps)
        if symmetric_flow:
            point_protocol['symmetric_residual_flow'] = True
        if shortcut_flow:
            point_protocol['shortcut_field_flow'] = True
        if haar_endpoint != 'none':
            point_protocol.update(masked_haar_endpoint=haar_endpoint, point_sampling='deterministic endpoint')
        if transport_endpoint != 'none':
            point_protocol.update(transport_power_endpoint=transport_endpoint, point_sampling='deterministic endpoint',
                                  spatial_transport_steps=model.spatial_transport_steps)
        if graph_flow_endpoint != 'none':
            point_protocol.update(graph_flow_endpoint=graph_flow_endpoint,
                                  point_sampling='mean of four label-seeded image trajectories',
                                  point_ode_steps=model.sample_steps, sia_sample_semantics='repeated physical point vector')
        if mixture_endpoint:
            from model.clinical_mixture_endpoint import IMAGE_POINT_RULE, SIA_POINT_RULE
            point_protocol.update(clinical_mixture_endpoint=True, point_sampling=IMAGE_POINT_RULE,
                                  point_ode_steps=0, sia_sample_semantics='one deterministic physical point vector')
        pd.DataFrame(rows).to_csv(output_dir/'predictions.csv', index=False, encoding='utf-8-sig')
        json_save(output_dir/'metrics.json', metrics)
        json_save(output_dir/'evaluation.json', dict(samples=count, ssim_valid_images=acc.ssim_count,
            partition=partition,visualized_samples=visual_count,visualization_files=4*visual_count,
            ssim_full_images=acc.full_ssim_count,
            valid_pixels=acc.pixels, full_pixels=acc.full_pixels,
            metric_reporting_version='full_and_valid_v1',
            reconstruction_domain=saved_config_value(vars(args), 'reconstruction_domain'),
            pixel_domains=dict(valid='common finite pre/post region',
                full='all pixels in the supplied image tensor, including normalized zero-filled invalid targets'),
            metric_aliases='unsuffixed image metrics are valid-region aliases; raw denotes original units',
            psnr_data_range=1.0, psnr_aggregation='pooled pixel MSE per domain; floor 1e-12',
            ssim_aggregation='equal mean over image-channel scores with eligible windows',
            eval_seed=args.eval_seed, eval_samples=args.eval_samples, steps=args.sample_steps,
            solver=args.ode_solver, pixel_domain='common finite pre/post region',
            image_scale=stats['image'], sia_mode=getattr(args, 'sia_mode', 'vector'),
            sia_prediction=getattr(args, 'sia_prediction', 'flow'),
            sia_spatial_conditioning=getattr(args, 'sia_spatial_conditioning', False),
            image_gradient_weight=getattr(args, 'image_gradient_weight', 0.),
            image_local_residual=getattr(args, 'image_local_residual', False),
            sia_radial_contrast=getattr(args, 'sia_radial_contrast', False),
            sia_aperture_moments=getattr(args, 'sia_aperture_moments', False),
            sia_clinical_moments=getattr(args, 'sia_clinical_moments', False),
            sia_axis_gradient_projection=getattr(args, 'sia_axis_gradient_projection', False),
            sia_split_hidden=getattr(args, 'sia_split_hidden', False),
            sia_learned_axis_concentration=getattr(args, 'sia_learned_axis_concentration', False),
            sia_axis_arc_distance=getattr(args, 'sia_axis_arc_distance', False),
            sia_quartile_weight=getattr(args, 'sia_quartile_weight', 0.),
            axis_reliability_scale=getattr(args, 'axis_reliability_scale', 0.),
            axis_protocol=dict(period_degrees=180, zero_epsilon_D=1e-8, stable_gt_threshold_D=.1,
                undefined_prediction_penalty_degrees=90, vector_for_axis='mean predicted physical vector'),
            SIA_point_estimator=(SIA_POINT_RULE if mixture_endpoint
                                 else 'norm and axis of the preoperative physical vector head' if graph_flow_endpoint != 'none'
                                 else 'norm and axis of the deterministic endpoint vector' if fixed_endpoint
                                 else 'norm and axis of the deterministic center vector' if fixed_center
                                 else 'norm and axis of the affine flow conditional mean vector' if getattr(args, 'affine_function_flow', False)
                                 else 'deterministic preoperative-velocity-coupled magnitude/phase vector head' if getattr(args, 'sia_velocity_coupling', False)
                                 else 'linear and circular medians with mean controls' if getattr(args, 'polar_risk_readout', False)
                                 else 'joint polar refit with uniform support control' if getattr(args, 'joint_support_reweight', False)
                                 else 'magnitude CDF with matched scalar ridge control' if getattr(args, 'radius_cdf', False)
                                 else 'split kernel intervention: '+args.module_control if getattr(args, 'module_control', 'none') != 'none'
                                 else 'meridian residual with isotropic control' if getattr(args, 'meridian_residual', False)
                                 else 'split feature kernels with identity control' if getattr(args, 'split_kernel_readout', False)
                                 else 'query-conditioned patient ridge with fixed-penalty control' if getattr(args, 'patient_ridge_readout', False)
                                 else 'deterministic preoperative-only magnitude/phase physical vector head' if getattr(args, 'sia_prediction', 'flow') == 'polar_direct'
                                 else 'deterministic preoperative-only spatial-moment vector head' if getattr(args, 'sia_prediction', 'flow') == 'axial_direct'
                                 else 'deterministic preoperative-only magnitude head' if getattr(args, 'sia_prediction', 'flow') == 'direct'
                                 else 'mean of nonnegative projected scalar samples' if getattr(args, 'sia_mode', 'vector') == 'scalar'
                                 else 'mean of per-sample norms'),
            sample_std_is_calibrated_uncertainty=False, **point_protocol))
    return metrics


def run_config(args):
    config = vars(args).copy()
    if config.get('module_control') == 'none':
        del config['module_control']
    if config.get('curvature_flow') == 'none':
        del config['curvature_flow']
    if config.get('tomography') == 'none':
        del config['tomography']
    if config.get('graph_flow_endpoint') == 'none':
        del config['graph_flow_endpoint']
    if not config.get('clinical_mixture_endpoint'):
        config.pop('clinical_mixture_endpoint', None)
    if not config.get('meridian_residual'):
        config.pop('meridian_residual', None)
    if not config.get('radius_cdf'):
        config.pop('radius_cdf', None)
    if not config.get('aperture_moments'):
        config.pop('aperture_moments', None)
    if not config.get('paired_shape_loss'):
        config.pop('paired_shape_loss', None)
    if not config.get('joint_support_reweight'):
        config.pop('joint_support_reweight', None)
    if not config.get('split_kernel_readout'):
        config.pop('split_kernel_readout', None)
    if not config.get('polar_risk_readout'):
        config.pop('polar_risk_readout', None)
    if not config.get('patient_ridge_readout'):
        config.pop('patient_ridge_readout', None)
    if not config.get('paired_polar_loss'):
        config.pop('paired_polar_loss', None)
    if not config.get('optical_neighbour_loss'):
        config.pop('optical_neighbour_loss', None)
    return config


def checkpoint_payload(args, fold, stats, model, ema, optimizer, scheduler, epoch, best, generator,
                       balancer=None):
    return dict(pipeline_version=PIPELINE_VERSION, config=run_config(args), model_type=args.model,
        fold=fold, stats=stats, epoch=epoch, model=model.state_dict(),
        ema=ema.ema_model.state_dict() if ema else None, optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(), best=best.copy(),
        task_balancer=balancer.state_dict() if balancer is not None else None,
        rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                 cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 loader=generator.get_state()))


def torch_save_atomic(payload, path):
    path = Path(path); temporary = path.with_name(path.name+'.tmp')
    torch.save(payload, temporary); os.replace(temporary, path)


def cpu_weight_snapshot(model):
    """Detached in-memory weights; preserve state_dict version metadata."""
    state = model.state_dict()
    for key, value in state.items():
        state[key] = value.detach().to(device='cpu', copy=True)
    return state


def checkpoint_link(source, destination):
    temporary = destination.with_name(destination.name+'.linktmp')
    if temporary.exists(): temporary.unlink()
    os.link(source, temporary)
    os.replace(temporary, destination)


def restore_rng(rng, generator):
    torch.set_rng_state(rng['torch']); np.random.set_state(rng['numpy']); random.setstate(rng['python'])
    generator.set_state(rng['loader'])
    if rng['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng['cuda'])


def fit_sia_stats(args, df, labels):
    if args.model != 'fm_sia':
        return None
    columns = sia_target_columns(args)
    stats = feature_stats(df, labels, columns)
    if getattr(args, 'preop_vector_source', False):
        from model.preop_vector_source import fit_reference, training_arrays
        training = df[df.label_index.isin(labels)]
        stats['preop_reference'] = fit_reference(*training_arrays(training, columns))
    if getattr(args, 'center_sia_by_eye', False):
        training = df[df.label_index.isin(labels)]
        groups = [training.loc[training[EYE_SIGN]==sign,columns] for sign in (-1.,1.)]
        stats['eye_counts'] = [len(group) for group in groups]
        stats['eye_centers'] = [group.mean().tolist() if len(group) else stats['mean'] for group in groups]
    if getattr(args, 'sia_prediction', 'flow') == 'polar_direct':
        training = df[df.label_index.isin(labels)]
        vector = training[columns].to_numpy(copy=True)
        if getattr(args, 'eye_frame', 'native') == 'right':
            vector[:, 1] *= training[EYE_SIGN].to_numpy()
        magnitude = np.linalg.norm(vector, axis=1)
        valid = (magnitude >= args.axis_loss_min_magnitude) & (magnitude > 1e-8)
        direction = (vector[valid]/magnitude[valid,None]).mean(0) if valid.any() else np.zeros(2)
        phase = float(np.arctan2(direction[1],direction[0])) if np.linalg.norm(direction)>1e-12 else 0.
        stats.update(polar_median_magnitude=float(np.median(magnitude)),polar_initial_phase=phase,
                     polar_axis_training_count=int(valid.sum()))
        if getattr(args, 'polar_risk_readout', False):
            from model.polar_risk import fit_bins
            stats['risk_bins'] = fit_bins(magnitude, vector[valid], phase)
    if getattr(args, 'sia_prediction', 'flow') == 'direct':
        stats['median'] = df[df.label_index.isin(labels)][columns].median().tolist()
    if getattr(args, 'eye_frame', 'native') == 'right':
        training = df[df.label_index.isin(labels)]
        vector = training[columns].to_numpy(copy=True)
        vector[:, 1] *= training[EYE_SIGN].to_numpy()
        stats['canonical_mean'] = vector.mean(0).tolist()
    return stats


def normalization_record(stats):
    """Record fold statistics without embedding large fitted arrays in JSON receipts."""
    if 'patient_ridge' in stats:
        raw = json.dumps(stats['patient_ridge'], separators=(',', ':'), allow_nan=False).encode()
        return {**stats, 'patient_ridge': {'sha256': hashlib.sha256(raw).hexdigest()}}
    if 'case_context' in stats:
        from case_context import case_context_record
        return {**stats, 'case_context': case_context_record(stats['case_context'])}
    if 'function_flow' not in stats:
        return stats
    fit = stats['function_flow']
    digest = hashlib.sha256(json.dumps(fit, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    record = {'sha256': digest, 'rank': fit['rank'], 'training_energy_fraction': fit['training_energy_fraction']}
    for key in ('basis_kind', 'supervised_ridge_per_case', 'supervised_ridge_penalty', 'supervised_singular_values'):
        if key in fit:
            record[key] = fit[key]
    return {**stats, 'function_flow': record}


def fit_symmetric_residual_reference(args, df, train_labels, stats, *, resume=False):
    """Fit the center-only paired mean using the unchanged outer training scale."""
    from dataloader import fit_mean_power_change

    roles, receipt = symmetric_residual_roles(df, train_labels)
    if resume and stats.get('symmetric_residual_roles') != receipt:
        raise ValueError('Rebuilt center/distribution membership differs from the checkpoint')
    center_labels = [label for label in train_labels if roles[label]]
    mean_change = fit_mean_power_change(args, center_labels, stats['image']['scale'])
    if resume:
        if stats['image'].get('mean_change') != mean_change:
            raise ValueError('Rebuilt center training mean change differs from the checkpoint')
    else:
        stats['image']['mean_change'] = mean_change
        stats['symmetric_residual_roles'] = receipt
    return roles


def verify_frozen_validation(reference, number, args, stats, history):
    """Compare a frozen rerun before any test batch is evaluated in this fold."""
    reference = Path(reference)
    config = json.loads((reference/'config.json').read_text(encoding='utf-8'))
    operational = {'save_dir','validation_only','validation_reference','preflight_only','resume'}
    changed = [key for key,value in vars(args).items()
               if key not in operational and saved_config_value(config,key) != value]
    if changed:
        raise ValueError(f'Frozen rerun configuration differs: {changed}')
    folder = reference/f'fold_{number:02d}'
    if json.loads((folder/'normalization.json').read_text(encoding='utf-8')) != normalization_record(stats):
        raise ValueError('Frozen rerun normalization differs')
    expected = json.loads((folder/'history.json').read_text(encoding='utf-8'))
    expected = [(row['epoch'],row['validation']) for row in expected if 'validation' in row]
    actual = [(row['epoch'],row['validation']) for row in history if 'validation' in row]
    if not expected or [e for e,_ in expected] != [e for e,_ in actual]:
        raise ValueError('Frozen rerun validation epochs differ')
    maximum = 0.; comparisons = 0
    for (epoch,want),(_,got) in zip(expected,actual):
        if want.keys() != got.keys():
            raise ValueError('Frozen rerun validation metric schema differs')
        for key,value in want.items():
            other = got[key]
            if value is None or other is None:
                if value != other:
                    raise ValueError(f'Frozen validation differs at epoch {epoch}: {key}')
                continue
            if not math.isclose(value,other,rel_tol=1e-6,abs_tol=1e-7):
                raise ValueError(f'Frozen validation differs at epoch {epoch}: {key}')
            maximum = max(maximum,abs(value-other)); comparisons += 1
    selected = min(actual,key=lambda row:row[1][args.best_metric])[0]
    if selected != min(expected,key=lambda row:row[1][args.best_metric])[0]:
        raise ValueError('Frozen rerun selected epoch differs')
    return dict(status='PASS',fold=number,validation_epochs=[e for e,_ in actual],
                metrics_compared=comparisons,max_absolute_metric_difference=maximum,
                selected_epoch=selected,relative_tolerance=1e-6,absolute_tolerance=1e-7)


def run_fold(args, df, fold, device):
    fold_started = time.perf_counter()
    number = fold['fold']; folder = Path(args.save_dir)/f'fold_{number:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed+number,strict=args.strict_determinism)
    generator = torch.Generator().manual_seed(args.seed+number)
    last = folder/'last.pth'
    if (folder/'history.json').exists() and not args.resume:
        raise FileExistsError('Experiment history already exists; choose a new save_dir')
    if args.resume and not last.exists():
        raise FileNotFoundError('Cannot resume without last.pth; checkpoint-free runs must restart in a new directory')
    ckpt = None
    memory_best = None
    symmetric_flow = getattr(args, 'symmetric_residual_flow', False)
    if args.resume and last.exists():
        ckpt = torch.load(last, map_location='cpu', weights_only=False)
        if ckpt['pipeline_version'] != PIPELINE_VERSION or ckpt['fold'] != fold:
            raise ValueError('Checkpoint pipeline/fold does not match')
        allowed = {'resume','device','num_workers','cpu_threads','save_dir','visualize_n','visual_error_max','save_predictions','k_folds','preflight_only','skip_sia_checks'}
        changed = [k for k,v in vars(args).items() if k not in allowed and saved_config_value(ckpt['config'], k) != v]
        if changed:
            raise ValueError(f'Resume configuration changed: {changed}; use a new save_dir')
        stats = ckpt['stats']
    else:
        if any(folder.glob('*.pth')):
            raise FileExistsError(f'{folder} already contains checkpoints; use --resume or a new save_dir')
        stats = dict(image=fit_image_stats(args, fold['train']),
                     clinical=feature_stats(df, fold['train'], args.conditions),
                     sia=fit_sia_stats(args, df, fold['train']))
        if getattr(args, 'mean_change_reference', False) and not symmetric_flow:
            from dataloader import fit_mean_power_change
            stats['image']['mean_change'] = fit_mean_power_change(args, fold['train'], stats['image']['scale'])
        if getattr(args, 'tomography', 'none') != 'none':
            from model.tomography import fit_tomography
            stats['tomography'] = fit_tomography(args, fold['train'])
        if getattr(args, 'clinical_mixture_endpoint', False):
            from model.clinical_mixture_endpoint import fit_sia_rbf_mean
            stats['sia_rbf_mean'] = fit_sia_rbf_mean(df, fold['train'], args.sia_columns)
        if args.image_backbone == 'joint_function_flow':
            from model.joint_function_flow import fit_function_stats
            stats['function_flow'] = fit_function_stats(args, fold['train'], stats['image'],
                                                        dataframe=df, clinical_stats=stats['clinical'])
    center_roles = (fit_symmetric_residual_reference(args, df, fold['train'], stats, resume=ckpt is not None)
                    if symmetric_flow else None)
    training_support = None
    training_kwargs = {'center_roles': center_roles} if symmetric_flow else {}
    if getattr(args, 'case_context_flow', False):
        from case_context import case_context_record, fit_case_context
        compiled, training_support = fit_case_context(args, df, fold['train'], stats['image'], stats['clinical'])
        if ckpt and case_context_record(compiled) != case_context_record(stats['case_context']):
            raise ValueError('Rebuilt context differs from the saved training fold')
        if not ckpt:
            stats['case_context'] = compiled
        training_kwargs['references'] = training_support.references
    if getattr(args, 'paired_polar_loss', False):
        from model.paired_polar import training_groups
        training_kwargs['references'] = training_groups(df, fold['train'])
    if getattr(args, 'optical_neighbour_loss', False):
        from model.optical_neighbours import optical_supervision
        references, summary = optical_supervision(args, df, fold['train'])
        training_kwargs['references'] = references
        json_save(folder/'training_neighbour_diagnostic.json', summary)
    if getattr(args, 'patient_ridge_readout', False):
        from model.patient_ridge import fit_patient_ridge
        fitted, references = fit_patient_ridge(args, df, fold['train'], stats['image'], stats['clinical'])
        if ckpt and fitted != stats['patient_ridge']:
            raise ValueError('Patient ridge statistics changed on resume')
        stats['patient_ridge'] = fitted
        training_kwargs['references'] = references
    if getattr(args, 'split_kernel_readout', False):
        from model.split_kernel import fit_split_kernel
        fitted, references, training_support = fit_split_kernel(
            args, df, fold['train'], stats['image'], stats['clinical'], device)
        if ckpt and fitted != stats['split_kernel']:
            raise ValueError('Split kernel support changed on resume')
        stats['split_kernel'] = fitted
        training_kwargs['references'] = references
    json_save(folder/'normalization.json', normalization_record(stats))
    partitions = ('train','val') if args.validation_only else ('train','val','test')
    datasets = {part: make_dataset(args, df, fold[part], stats, training=part == 'train',
                                  **(training_kwargs if part == 'train' else {}))
                for part in partitions}
    loaders = {part: make_loader(ds, args, device, shuffle=part=='train', generator=generator if part=='train' else None)
               for part,ds in datasets.items()}
    model = build_model(args, stats).to(device)
    if training_support is not None:
        model.training_support = training_support
    balancer = build_task_balancer(args, model, device)
    ema = EMA(model, args.ema_decay) if args.use_ema else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best = dict(MAE=float('inf'))
    if args.model == 'fm_sia': best['SIA_MAE'] = float('inf')
    start = 0
    if ckpt:
        model.load_state_dict(ckpt['model'])
        if ema: ema.ema_model.load_state_dict(ckpt['ema'])
        optimizer.load_state_dict(ckpt['optimizer']); scheduler.load_state_dict(ckpt['scheduler'])
        if balancer is not None:
            if ckpt.get('task_balancer') is not None:
                balancer.load_state_dict(ckpt['task_balancer'])
            elif balancer.method != 'fixed':
                raise ValueError('Adaptive balancing state is missing; use a new save_dir')
        best, start = ckpt['best'], ckpt['epoch']+1
        restore_rng(ckpt['rng'], generator)
        del ckpt
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(folder/'runs'))
    history_path = folder/'history.json'
    history = json.loads(history_path.read_text(encoding='utf-8')) if start and history_path.exists() else []
    history = [h for h in history if h['epoch'] <= start]
    print(f'Fold {number}: '+', '.join(f'{p}={len(fold[p])}' for p in ('train','val','test')))
    try:
        for epoch in range(start, args.epochs):
            if device.type == 'cuda': torch.cuda.synchronize(device)
            train_started = time.perf_counter()
            losses = train_one_epoch(model, loaders['train'], optimizer, device, ema,
                                     reconstruction_domain=args.reconstruction_domain, balancer=balancer)
            if device.type == 'cuda': torch.cuda.synchronize(device)
            train_seconds = time.perf_counter() - train_started
            scheduler.step()
            for k,v in losses.items(): writer.add_scalar(f'train/{k}', v, epoch+1)
            entry = dict(epoch=epoch+1, train=losses, train_seconds=train_seconds)
            eval_model = ema.ema_model if ema else model
            if epoch == 0 or (epoch+1) % args.eval_every == 0 or epoch+1 == args.epochs:
                if getattr(args, 'split_kernel_readout', False):
                    eval_model.compile_support()
                visualize_epoch(eval_model,datasets['val'],device,args,stats,epoch+1,folder/'visual')
                metrics = evaluate(eval_model, loaders['val'], device, args, stats,
                    folder/'val_results'/f'epoch_{epoch+1:04d}',partition='val')
                entry['validation'] = metrics
                for k,v in metrics.items():
                    if v is not None: writer.add_scalar(f'validation/{k}', v, epoch+1)
                improved = [k for k in best if metrics[k] < best[k]]
                for k in improved: best[k] = metrics[k]
                if args.save_checkpoints:
                    payload = checkpoint_payload(args, fold, stats, model, ema, optimizer, scheduler, epoch, best, generator, balancer)
                    for k in improved:
                        torch_save_atomic(payload, folder/('best_image.pth' if k=='MAE' else 'best_sia.pth'))
                    del payload
                elif args.best_metric in improved:
                    memory_best = (cpu_weight_snapshot(eval_model), epoch+1)
                print(f'Fold {number} epoch {epoch+1}: {losses}; validation={metrics}')
            history.append(entry); json_save(history_path, history)
            if args.save_checkpoints and ((epoch+1) % args.checkpoint_every == 0 or epoch+1 == args.epochs or 'validation' in entry):
                torch_save_atomic(checkpoint_payload(args, fold, stats, model, ema, optimizer, scheduler, epoch, best, generator, balancer), last)
    finally:
        writer.close()
    if args.save_checkpoints:
        checkpoint_link(last, folder/'final.pth')
        checkpoint_link(folder/('best_image.pth' if args.best_metric=='MAE' else 'best_sia.pth'), folder/'best.pth')
    else:
        memory_final = (cpu_weight_snapshot(ema.ema_model if ema else model), args.epochs)
    if args.validation_reference:
        verification = verify_frozen_validation(args.validation_reference,number,args,stats,history)
        json_save(folder/'frozen_validation_verification.json',verification)
    # Evaluate only a predeclared primary checkpoint plus final, never select on test data.
    results = {}
    del optimizer, scheduler, ema
    for name in ('best','final'):
        if args.save_checkpoints:
            state = torch.load(folder/f'{name}.pth', map_location='cpu', weights_only=False)
            weights = state['ema'] if args.use_ema else state['model']
            model.load_state_dict(weights); selected_epoch = state['epoch']+1
            del state, weights
        else:
            weights, selected_epoch = memory_best if name == 'best' else memory_final
            model.load_state_dict(weights)
        json_save(folder/f'{name}_selection.json', dict(epoch=selected_epoch,
            metric=args.best_metric if name == 'best' else None, persisted=args.save_checkpoints))
        partition = 'val' if args.validation_only else 'test'
        result_dir = folder/('validation_results' if args.validation_only else 'test_results')
        metrics = evaluate(model, loaders[partition], device, args, stats, result_dir/name,partition=partition)
        results[name] = metrics
        json_save(result_dir/f'{name}.json', metrics)
        print(f'Fold {number} {name} epoch {selected_epoch}: {metrics}')
    timing = dict(train_seconds=sum(h.get('train_seconds',0) for h in history),
        fold_wall_seconds=time.perf_counter()-fold_started, timed_epochs=sum('train_seconds' in h for h in history),
        definition='train_seconds includes data loading, forward/backward, optimizer, EMA; excludes validation, plots, checkpoints and test; fold wall includes all')
    json_save(folder/'timing.json',timing)
    return dict(fold=number, sizes={p:len(fold[p]) for p in ('train','val','test')}, timing=timing, **results)


def write_summary(results, path, args, split_file):
    aggregate = {}
    for name in ('best','final'):
        aggregate[name] = {}
        for metric in results[0][name]:
            values = [r[name][metric] for r in results if r[name][metric] is not None]
            aggregate[name][metric] = dict(mean=float(np.mean(values)) if values else None,
                std=float(np.std(values)) if values else None, n=len(values))
    summary = dict(pipeline_version=PIPELINE_VERSION, model=args.model, split_file=str(split_file),
        reporting_partition='val' if args.validation_only else 'test',
        sia_mode=getattr(args, 'sia_mode', 'vector'),
        sia_prediction=getattr(args, 'sia_prediction', 'flow'),
        reconstruction_domain=saved_config_value(vars(args), 'reconstruction_domain'),
        best_metric=args.best_metric, fusion_method=args.fusion_method, clinical_features=args.conditions,
        clinical_embed_dim=args.clinical_embed_dim, sample_steps=args.sample_steps, sampler=args.sampler,
        time_steps=args.time_steps, ddim_eta=args.ddim_eta, config=run_config(args),
        requested_folds=args.k_folds, completed_folds=len(results), fold_results=results, aggregate=aggregate)
    json_save(path, summary)
    return summary


def main():
    args = get_args()
    seed_everything(args.seed,strict=args.strict_determinism)
    device = resolve_device(args.device, args.cpu_threads)
    df = load_dataframe(args.excel_path, args.conditions)
    report = validate_table(df, args)
    validate_maps(df, args)
    # Byte fingerprint prevents silent resume after changing labels/clinical values.
    args.excel_sha256 = hashlib.sha256(Path(args.excel_path).read_bytes()).hexdigest()
    split_file = Path(args.split_file) if args.split_file else Path(args.data_root)/'patient_10fold_splits.json'
    folds = load_or_create_cv_splits(df, split_file, seed=args.seed)
    folder = Path(args.save_dir); folder.mkdir(parents=True, exist_ok=True)
    if not args.preflight_only and not args.resume and any(folder.glob('fold_*/history.json')):
        raise FileExistsError('Experiment history already exists; choose a new save_dir')
    if not args.preflight_only and any(folder.glob('fold_*/*.pth')):
        if not args.resume:
            raise FileExistsError(f'{folder} already contains checkpoints; use --resume or a new save_dir')
        if (folder/'config.json').exists():
            old_config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
            allowed = {'resume','device','num_workers','cpu_threads','save_dir','visualize_n','visual_error_max',
                       'save_predictions','k_folds','preflight_only','skip_sia_checks'}
            changed = [k for k,v in vars(args).items() if k not in allowed and saved_config_value(old_config, k) != v]
            if changed:
                raise ValueError(f'Resume configuration changed: {changed}; original results preserved')
    report.update(pipeline_version=PIPELINE_VERSION, input_maps=args.input_maps, output_maps=args.output_maps,
                  reconstruction_domain=args.reconstruction_domain,
                  augmentation=args.augmentation, excel_sha256=args.excel_sha256)
    json_save(folder/'preflight.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.preflight_only:
        print('Preflight passed; no model training performed'); return
    json_save(folder/'config.json', run_config(args))
    results = []
    for fold in folds[:args.k_folds]:
        results.append(run_fold(args, df, fold, device))
        write_summary(results, folder/'cv_summary.json', args, split_file)
    print(f'Completed {len(results)} folds: {folder / "cv_summary.json"}')


if __name__ == '__main__':
    main()



