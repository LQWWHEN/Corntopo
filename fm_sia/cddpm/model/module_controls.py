"""Registered single and grouped interventions on the frozen split-kernel models."""

CONTROLS = (
    'none', 'without_residual', 'fixed_frame', 'without_mean',
    'without_bridge', 'without_detail', 'native_moments', 'without_smoothing',
    'without_spectral', 'without_spatial', 'without_film', 'linear_readout',
    'without_clinical', 'without_coverage', 'without_power', 'without_direct_power',
)

# Bits indicate *retained* groups. The unmodified 111 cell is the archived parent.
_GROUPS = (
    ('without_spatial', 'without_detail'),
    ('without_coverage', 'without_power', 'without_residual'),
    ('linear_readout', 'without_bridge'),
)
GROUPED = {
    f'group_{bits:03b}': frozenset(name for bit, group in zip(f'{bits:03b}', _GROUPS)
                                    if bit == '0' for name in group)
    for bits in range(7)
}
GROUPED['no_power_path'] = frozenset(('without_power', 'without_residual'))
GROUPED['radius_also_power'] = frozenset()
GROUPED['direct_change'] = frozenset(('without_mean', 'without_smoothing'))
GROUPED['direct_change_unshared'] = GROUPED['direct_change'] | GROUPED['group_110']
ALL_CONTROLS = CONTROLS + tuple(GROUPED) + ('observed_pre_coverage',)


def removes(mode, name):
    return mode == name or name in GROUPED.get(mode, ())


def check_control(args):
    mode = getattr(args, 'module_control', 'none')
    if mode == 'none':
        return
    if (mode not in ALL_CONTROLS or not args.split_kernel_readout or args.paired_shape_loss
            or args.joint_support_reweight or args.radius_cdf):
        raise ValueError('A fixed intervention requires a registered split-kernel parent')
    if (mode in GROUPED or mode == 'observed_pre_coverage') and (
            not args.meridian_residual or args.aperture_moments):
        raise ValueError('Grouped controls require the native meridian parent')
    if mode == 'observed_pre_coverage' and args.augmentation != 'none':
        raise ValueError('The registered preoperative coverage control uses fixed device coordinates')
    if mode in ('fixed_frame', 'without_residual') and not args.meridian_residual:
        raise ValueError('Direction residual control requires a meridian residual')
    if mode == 'native_moments' and not args.aperture_moments:
        raise ValueError('Uncorrected moments require an aperture-corrected parent')
    if mode == 'without_power' and args.meridian_residual:
        raise ValueError('Use without_direct_power to preserve the meridian frame')
    if mode == 'without_direct_power' and not args.meridian_residual:
        raise ValueError('Separate direct power removal requires a meridian frame')


def feature_control(x, mode):
    """Zero the same standardized coordinates in the support bank and queries."""
    if removes(mode, 'without_power'):
        omit = slice(4 if removes(mode, 'without_coverage') else 19, 34)
    elif mode == 'without_coverage':
        omit = slice(4, 19)
    elif mode == 'without_clinical':
        omit = slice(0, 4)
    else:
        return x
    kept = x.clone()
    kept[:, omit] = 0.
    return kept


def aperture_active(args):
    return getattr(args, 'aperture_moments', False) and getattr(args, 'module_control', 'none') != 'native_moments'


def silence_spectral_branch(layer, inputs, output):
    """Leave the operator's skip paths and pointwise channel MLPs intact."""
    return output.new_zeros(output.shape)
