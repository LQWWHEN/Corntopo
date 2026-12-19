"""Fixed direct-change controls. Positive contrasts favor the indicated removal."""
from grouped_effects import paired_contrasts


def design(study):
    if study['cell_order'] != ['00', '10', '01', '11'] or study['selection'] or study['tuning']:
        raise ValueError('Expected the fixed removal design')
    image = study['two_by_two']['mean_then_smoothing_given_sharing']
    sharing = study['two_by_two']['image_priors_then_sharing']
    if (image[3] != study['parent'] or sharing[3] != image[3] or image[0] != sharing[2]
            or len(set(image + sharing)) != 6):
        raise ValueError('Incompatible rows of the two removal panels')
    # Entries index retained components. Each contrast toggles them from on to off.
    direct, mean_only, smooth_only, full = image
    simple, unshared, _, _ = sharing

    def change(after, before):
        return {after: 1, before: -1}

    return {
        'drop_mean': change(smooth_only, full),
        'drop_smoothing': change(mean_only, full),
        'drop_mean_no_smoothing': change(direct, mean_only),
        'drop_smoothing_no_mean': change(direct, smooth_only),
        'drop_both': change(direct, full),
        'interaction_mean_smoothing': {direct: 1, mean_only: -1, smooth_only: -1, full: 1},
        'drop_sharing': change(unshared, full),
        'drop_both_unshared': change(simple, unshared),
        'drop_sharing_direct': change(simple, direct),
        'drop_all_three': change(simple, full),
        'interaction_priors_sharing': {simple: 1, unshared: -1, direct: -1, full: 1},
    }


def analyze(folds, names, study):
    return paired_contrasts(folds, names, design(study))
