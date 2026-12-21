"""The singles-doubles density functions the generator writes (generated/spin_orbital/sd_density_terms.py) are the
full generated densities with their triples terms left out.

The full routines (`ee_density.rho_*`, `ee_density.rho_star_*`, `d1_blocks.d1_*`) and the singles-doubles functions
come from the same pdaggerq terms. With the triples arrays zero, a term that holds one adds an exact zero, so the two
must agree to the bit on every block of the two EOM densities (`d1_blocks` is an older emission with a plain numpy
einsum and coefficients to 14 digits, so the ground-state density agrees to round-off); the spin-block evaluation (`sd_density_blocks`) must agree with the spin-orbital
oracle (tests/sd_density.py) to round-off. The file itself must name no triples array. That the committed file is
what the generator writes today is checked with the other generated files (tests/test_generated_committed.py).
"""
import os
import re
import types

import numpy as np
import pytest

from src.SingleReference.CC.ccsdt.density import d1_blocks, sd_density_blocks as sb
from src.SingleReference.CC.ccsdt.generated.spin_orbital import ee_density, sd_density_terms as sd
from tests import sd_density as oracle

NV, NO = 5, 3
BLOCKS = ('oo', 'vv', 'ov', 'vo')


def _amps(rng):
    return types.SimpleNamespace(
        t1a=rng.normal(size=(NV, NO)), t1b=rng.normal(size=(NV, NO)), t2aa=rng.normal(size=(NV, NV, NO, NO)),
        t2ab=rng.normal(size=(NV, NV, NO, NO)), t2bb=rng.normal(size=(NV, NV, NO, NO)))


@pytest.fixture(scope='module')
def spin_orbital_amplitudes():
    rng = np.random.default_rng(11)
    t, lam, r, left = _amps(rng), _amps(rng), _amps(rng), _amps(rng)
    return (t, lam, r, left), (oracle.spin_orbital(t, True), oracle.spin_orbital(lam, False),
                               oracle.spin_orbital(r, True), oracle.spin_orbital(left, False))


def _slices(t1):
    nv, no = t1.shape
    return np.eye(no + nv), slice(0, no), slice(no, no + nv)


def _zeros(no, nv):
    """(vvvooo, ooovvv): the generated layouts of a ket's and a bra's triples."""
    return np.zeros((nv,) * 3 + (no,) * 3), np.zeros((no,) * 3 + (nv,) * 3)


def test_emitted_equals_full_routines_with_zero_triples(spin_orbital_amplitudes):
    _, ((t1, t2), (l1, l2), (r1, r2), (m1, m2)) = spin_orbital_amplitudes
    kd, o, v = _slices(t1)
    ket3, bra3 = _zeros(NO * 2, NV * 2)
    from src.Base.utils.cached_einsum import einsum
    from src.SingleReference.CC.parallel_accum import pacc
    for k in BLOCKS:
        full = getattr(ee_density, f'rho_{k}')(l1, l2, bra3, r1, r2, ket3, t1, t2, ket3, kd, o, v)
        assert np.array_equal(full, getattr(sd, f'rho_{k}')(l1, l2, r1, r2, t1, t2, kd, o, v, einsum, pacc)), k
        full = getattr(ee_density, f'rho_star_{k}')(m1, m2, bra3, t1, t2, ket3, kd, o, v)
        assert np.array_equal(full, getattr(sd, f'rho_star_{k}')(m1, m2, t1, t2, kd, o, v, einsum, pacc)), k
        full = getattr(d1_blocks, f'd1_{k}')(t1, t2, ket3, l1, l2, bra3, kd, o, v)
        # d1_blocks is an older emission (plain numpy einsum, coefficients to 14 digits): equal to round-off only
        np.testing.assert_allclose(getattr(sd, f'd1_{k}')(t1, t2, l1, l2, kd, o, v, einsum, pacc), full,
                                   rtol=0, atol=1e-12, err_msg=k)


def test_spin_block_densities_equal_the_spin_orbital_oracle(spin_orbital_amplitudes):
    """spins='both' (the closed-shell shortcut needs singlet amplitudes: tests/test_cc2_coupling_transport.py)."""
    (t, lam, r, left), ((t1, t2), (l1, l2), (r1, r2), (m1, m2)) = spin_orbital_amplitudes
    spins = 'both'
    tb, lb, rb, mb = (sb.amplitude_blocks(t), sb.amplitude_blocks(lam, False), sb.amplitude_blocks(r),
                      sb.amplitude_blocks(left, False))
    for got, want in (
            (sb.transition_density(*lb, *rb, *tb, spins=spins), oracle.transition_density(l1, l2, r1, r2, t1, t2)),
            (sb.ground_density(*tb, *lb, spins=spins), oracle.ground_density(t1, t2, l1, l2)),
            (sb.left_transition_density(*mb, *tb, spins=spins), oracle.left_transition_density(m1, m2, t1, t2))):
        assert np.abs(got - want).max() < 1e-12


def test_emitted_file_names_no_triples_array():
    text = open(sd.__file__).read()
    assert not re.search(r'\b(lam3|r3|t3|l3)\b', text)
    assert text.startswith('# GENERATED CODE -- do not edit by hand.\n# Produced by src/CodeGeneration/')
    assert os.path.exists(sd.__file__)
