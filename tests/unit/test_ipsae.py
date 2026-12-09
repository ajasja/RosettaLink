"""ipSAE, which runs without pyrosetta because it is plain arithmetic over
a predicted aligned error matrix."""

import numpy as np
import pytest

from rosettalink.utils import IPSAE_PAE_CUTOFF
from rosettalink.utils import _ipsae_d0
from rosettalink.utils import ipsae
from rosettalink.utils import ipsae_asym


def block_matrix(size, value):
    """A square matrix of one value, with a zero diagonal."""
    matrix = np.full((size, size), float(value))
    np.fill_diagonal(matrix, 0.0)
    return matrix


def test_d0_is_floored_at_one():
    # Below 26 contacts the Yang and Skolnick d0 would fall under 1.0, and
    # under 15 it would take a cube root of a negative number.
    assert _ipsae_d0(0) == pytest.approx(1.0)
    assert _ipsae_d0(26) == pytest.approx(1.0)
    assert float(_ipsae_d0(100)) > 1.0


def test_d0_grows_with_the_number_of_contacts():
    growing = [float(_ipsae_d0(n)) for n in (30, 60, 120, 240)]
    assert growing == sorted(growing)
    assert len(set(growing)) == len(growing)


def test_a_two_by_two_interface_is_the_plain_ptm_term():
    # Two residues a side puts d0 on its floor of 1.0, so every pair scores
    # 1 / (1 + pae**2) and the mean over the two partners is the same.
    pae = block_matrix(4, 5.0)
    assert ipsae_asym(pae, [0, 1], [2, 3]) == pytest.approx(1.0 / 26.0)


def test_nothing_under_the_cutoff_scores_zero():
    pae = block_matrix(4, IPSAE_PAE_CUTOFF + 1.0)
    assert ipsae_asym(pae, [0, 1], [2, 3]) == 0.0
    assert ipsae(pae, [0, 1], [2, 3]) == 0.0


def test_the_cutoff_excludes_the_value_it_names():
    pae = block_matrix(4, 8.0)
    assert ipsae_asym(pae, [0, 1], [2, 3], pae_cutoff=8.0) == 0.0
    assert ipsae_asym(pae, [0, 1], [2, 3], pae_cutoff=8.5) > 0.0


def test_an_empty_side_scores_zero():
    pae = block_matrix(4, 2.0)
    assert ipsae_asym(pae, [], [2, 3]) == 0.0
    assert ipsae_asym(pae, [0, 1], []) == 0.0
    assert ipsae(pae, [], []) == 0.0


def test_the_two_directions_differ_and_ipsae_takes_the_larger():
    pae = block_matrix(4, 12.0)
    # One residue of the second side is confident about the first side,
    # which only the direction reading those rows can see.
    pae[2, 0] = 0.5
    pae[2, 1] = 0.5

    forwards = ipsae_asym(pae, [0, 1], [2, 3])
    backwards = ipsae_asym(pae, [2, 3], [0, 1])
    assert backwards > forwards
    assert ipsae(pae, [0, 1], [2, 3]) == pytest.approx(backwards)
    assert ipsae(pae, [2, 3], [0, 1]) == pytest.approx(backwards)


def test_one_confident_residue_carries_the_score():
    # The value is the best any single aligned residue reaches, not an
    # average over the side.
    pae = block_matrix(6, 14.0)
    pae[0, 3:] = 0.1

    assert ipsae_asym(pae, [0], [3, 4, 5]) == pytest.approx(
        ipsae_asym(pae, [0, 1, 2], [3, 4, 5]))


def test_a_list_of_lists_is_accepted():
    pae = block_matrix(4, 5.0)
    assert ipsae_asym(pae.tolist(), [0, 1], [2, 3]) == pytest.approx(1.0 / 26.0)


def test_a_leading_batch_axis_is_dropped():
    plain = [[0.0, 1.0], [1.0, 0.0]]
    assert ipsae(plain, [0], [1]) == ipsae([plain], [0], [1])


def test_a_per_residue_vector_is_refused():
    with pytest.raises(ValueError):
        ipsae([1.0, 2.0, 3.0], [0], [1])


def test_a_non_square_matrix_is_refused():
    with pytest.raises(ValueError):
        ipsae([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], [0], [1])
