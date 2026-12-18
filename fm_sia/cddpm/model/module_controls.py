"""One optional intervention on one of the three validation-selected split-kernel models."""

CONTROLS = (
    'none', 'without_residual', 'fixed_frame', 'without_mean',
    'without_bridge', 'without_detail', 'native_moments', 'without_smoothing',
    'without_spectral', 'without_spatial', 'without_film', 'linear_readout',
    'without_clinical', 'without_coverage', 'without_power', 'without_direct_power',
)


def check_control(args):
    mode = getattr(args, 'module_control', 'none')
    if mode == 'none':
        return
    if (mode not in CONTROLS or not args.split_kernel_readout or args.paired_shape_loss
            or args.joint_support_reweight or args.radius_cdf):
        raise ValueError('A fixed intervention requires a registered split-kernel parent')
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
    omit = {'without_clinical': slice(0, 4), 'without_coverage': slice(4, 19),
            'without_power': slice(19, 34)}.get(mode)
    if omit is None:
        return x
    kept = x.clone()
    kept[:, omit] = 0.
    return kept


def aperture_active(args):
    return getattr(args, 'aperture_moments', False) and getattr(args, 'module_control', 'none') != 'native_moments'


def silence_spectral_branch(layer, inputs, output):
    """Leave the operator's skip paths and pointwise channel MLPs intact."""
    return output.new_zeros(output.shape)
