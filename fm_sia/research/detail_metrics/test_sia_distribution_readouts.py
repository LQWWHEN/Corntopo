import numpy as np

from sia_distribution_readouts import circular_l1_median, point_readouts


def test_circular_l1_uses_wrap_and_resolves_a_flat_minimum():
    angles = np.deg2rad([350, 10])
    np.testing.assert_allclose(np.rad2deg(circular_l1_median(angles, np.deg2rad(2))), 2)
    np.testing.assert_allclose(np.rad2deg(circular_l1_median(angles, np.deg2rad(30))), 10)
    assert circular_l1_median([0., np.pi]) == 0.
    assert circular_l1_median([0., np.pi], np.pi / 2) == np.pi / 2


def test_point_readouts_handle_undefined_center_and_members():
    stable = point_readouts([0, 0], [[0, 1], [0, 2], [0, 3]])
    np.testing.assert_allclose(stable['vectors']['median_radius_circular_median'], [0, 2], atol=1e-12)
    assert stable['stable_members'] == 3 and not stable['center_has_direction']
    for key in ('mean_radius_center_direction', 'median_radius_center_direction'):
        np.testing.assert_array_equal(stable['vectors'][key], [0, 0])
    fallback = point_readouts([-1, 0], [[.04, 0], [0, .06]])
    assert fallback['used_center_fallback'] and not fallback['stable_members']
    np.testing.assert_allclose(fallback['vectors']['median_radius_circular_median'], [-.05, 0], atol=1e-12)
    tiny = point_readouts([1e-10, 0], [[0, 0], [0, 0]])
    np.testing.assert_array_equal(tiny['vectors']['median_radius_circular_median'], [0, 0])
    np.testing.assert_array_equal(tiny['vectors']['center'], [1e-10, 0])
