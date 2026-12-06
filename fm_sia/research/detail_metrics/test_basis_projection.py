import numpy as np

from basis_projection import project_masked_basis


def test_rank_deficient_projection_preserves_signed_off_basis_error():
    columns = [[1, 1], [0, 0], [0, 0]]
    audit = project_masked_basis([2, 3, 0], [1, 1, 1], columns)
    expected = dict(true_residual=13, represented_residual=4, actual=6, truncation=9,
                    within_basis=1, off_basis=2, cross=-6)
    np.testing.assert_allclose([audit['energies_D2'][k] for k in expected], list(expected.values()), atol=1e-12)
    assert (audit['rank'], audit['condition']) == (1, 1.)
    zero = project_masked_basis([0, 0], [1, 0], np.zeros((2, 16)))
    assert zero['rank'] == 0 and zero['condition'] is None and zero['energies_D2']['actual'] == 1.
