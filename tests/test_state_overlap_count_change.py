"""A state is followed across two geometries whose orbital counts differ.

A basis cut to a count of overlap eigenvectors can keep another number of
virtual orbitals at the next geometry of a walk. The followed state is then
matched in the orbital space the two geometries share, through the
rectangular MO overlap (`state_identity.state_overlap`), with a warning; the
Davidson's warm start is carried the same way. Where the counts agree nothing
changes, bit for bit.

Formaldehyde/6-31G Hartree-Fock and its Tamm-Dancoff roots, at a reference
geometry and at one displaced by 0.02 Bohr; there the basis is solved in all
but its smallest overlap eigenvector, one virtual orbital fewer.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto, scf, tdscf

from src.Base.factorization.isdf_jk import span_confined
from src.Base.numerical_flags import collecting
from src.SingleReference.LinearResponse.davidson import DavidsonWarmStart
from src.gradients.state_identity import (body_overlap, follow_state,
                                          relative_overlap, state_overlap,
                                          transported_overlap)
from src.gradients.gwbse.state_following import StateFollower

ATOM = 'C 0 0 -0.5296; O 0 0 0.6742; H 0 0.9429 -1.1123; H 0 -0.9429 -1.1123'
NROOTS = 4


def tda_roots(mf):
    td = tdscf.TDA(mf)
    td.nstates = NROOTS
    td.kernel()
    nocc = int((mf.mo_occ > 0).sum())
    x = np.array([np.asarray(xy[0]).ravel() * np.sqrt(2.0) for xy in td.xy]).T
    return nocc, x


def solved(mol, cut_one=False):
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    if cut_one:
        w = np.linalg.eigvalsh(mol.intor_symmetric('int1e_ovlp'))
        mf = span_confined(mf, len(w) - 1, cut=float(np.sqrt(w[0] * w[1])))
    mf.kernel()
    nocc, x = tda_roots(mf)
    return mf, nocc, x


@pytest.fixture(scope='module')
def geometries():
    mol_a = gto.M(atom=ATOM, basis='6-31g', verbose=0)
    coords = mol_a.atom_coords()
    coords[0, 2] += 0.02
    mol_b = mol_a.set_geom_(coords, unit='Bohr', inplace=False)
    full_a = solved(mol_a)
    full_b = solved(mol_b)
    cut_b = solved(mol_b, cut_one=True)
    return mol_a, mol_b, full_a, full_b, cut_b


def old_state_overlap(t, nocc, x_a, y_a, x_b, y_b):
    """The square-only form the walk used before, for the bitwise check."""
    from src.Base.numerics.constants import (EXCITED_SPIN_FACTOR,
                                             GROUND_SPIN_FACTOR)
    nvir = t.shape[0] - nocc
    n_a, n_b = x_a.shape[1], x_b.shape[1]
    xa, ya = x_a.reshape(nocc, nvir, n_a), y_a.reshape(nocc, nvir, n_a)
    xb, yb = x_b.reshape(nocc, nvir, n_b), y_b.reshape(nocc, nvir, n_b)
    t_oo, t_ov = t[:nocc, :nocc], t[:nocc, nocc:]
    t_vo, t_vv = t[nocc:, :nocc], t[nocc:, nocc:]
    inv_oo = np.linalg.inv(t_oo)
    det2 = np.linalg.det(t_oo) ** 2
    out = np.zeros((n_a + 1, n_b + 1))
    out[0, 0] = det2
    out[0, 1:] = GROUND_SPIN_FACTOR * det2 * np.einsum(
        'jbJ,jb->J', xb - yb, inv_oo @ t_ov, optimize=True)
    out[1:, 0] = GROUND_SPIN_FACTOR * det2 * np.einsum(
        'iaI,ai->I', xa - ya, t_vo @ inv_oo, optimize=True)
    for u, v in ((xa, xb), (ya, yb)):
        moved = np.einsum('iaI,ji,ab->jbI', u, inv_oo, t_vv, optimize=True)
        block = det2 * np.einsum('jbI,jbJ->IJ', moved, v, optimize=True)
        out[1:, 1:] += EXCITED_SPIN_FACTOR * (block if u is xa else -block)
    return out


def test_the_cut_geometry_has_one_virtual_fewer(geometries):
    _, _, (mf_a, _, _), (mf_b, _, _), (cut, _, x_cut) = geometries
    assert mf_a.mo_coeff.shape[1] == mf_b.mo_coeff.shape[1]
    assert cut.mo_coeff.shape[1] == mf_b.mo_coeff.shape[1] - 1
    nocc = int((cut.mo_occ > 0).sum())
    assert x_cut.shape[0] == nocc * (cut.mo_coeff.shape[1] - nocc)


def test_the_same_count_is_bitwise_unchanged(geometries):
    mol_a, mol_b, (mf_a, nocc, x_a), (mf_b, _, x_b), _ = geometries
    t = body_overlap(mol_a, mf_a.mo_coeff, mol_b, mf_b.mo_coeff)
    y_a, y_b = np.zeros_like(x_a), np.zeros_like(x_b)
    got = state_overlap(t, nocc, x_a, y_a, x_b, y_b)
    want = old_state_overlap(t, nocc, x_a, y_a, x_b, y_b)
    assert np.array_equal(got, want)


@pytest.mark.parametrize('cut_side', ['here', 'followed'])
def test_each_state_is_matched_across_the_count_change(geometries, cut_side):
    """Every root is matched to the same state it is matched to in the full
    count, whichever side has the cut, with an overlap above 0.9.
    The cut solve at B can order its roots otherwise than the full one: each
    full root's twin among the cut roots is the one it overlaps at B."""
    mol_a, mol_b, (mf_a, nocc, x_a), (mf_b, _, x_b), (cut, _, x_c) = \
        geometries
    full_b, cut_b = (mol_b, mf_b.mo_coeff), (mol_b, cut.mo_coeff)
    twins = transported_overlap(full_b, cut_b, nocc, x_b, None, x_c, None)
    twin = {k: follow_state(twins, k)[0] for k in range(NROOTS)}
    assert sorted(twin.values()) == list(range(NROOTS))
    a = (mol_a, mf_a.mo_coeff)
    for state in range(NROOTS):
        if cut_side == 'here':
            # the state at A, followed to B in the full and in the cut count
            want = follow_state(transported_overlap(
                a, full_b, nocc, x_a, None, x_b, None), state)
            got = follow_state(transported_overlap(
                a, cut_b, nocc, x_a, None, x_c, None), state)
            assert got[0] == twin[want[0]]
        else:
            # the full root `state` at B, and its cut twin, followed to A
            want = follow_state(transported_overlap(
                full_b, a, nocc, x_b, None, x_a, None), state)
            got = follow_state(transported_overlap(
                cut_b, a, nocc, x_c, None, x_a, None), twin[state])
            assert got[0] == want[0]
        # the cut here drops a real 6-31G direction (not a near-null one),
        # which carries part of one state: its overlap falls to about 0.94
        assert got[1] > 0.9 and want[1] > 0.99


def test_vectors_of_other_orbitals_are_refused(geometries):
    mol_a, mol_b, (mf_a, nocc, x_a), _, (cut, _, x_c) = geometries
    t = body_overlap(mol_a, mf_a.mo_coeff, mol_b, cut.mo_coeff)
    with pytest.raises(ValueError, match='other orbitals'):
        state_overlap(t, nocc, x_a, None, x_a, None)


class Chain:
    """What `StateFollower._orbital_count_change` reads of a chain."""

    def __init__(self, followed):
        self.followed = followed


def test_a_count_change_is_warned_about_and_flagged(geometries):
    mol_a, mol_b, (mf_a, _, x_a), _, (cut, _, _) = geometries
    follower = StateFollower.__new__(StateFollower)
    follower.chain = Chain((mol_a, mf_a.mo_coeff, x_a, None))
    assert follower._orbital_count_change((mol_a, mf_a.mo_coeff)) is None
    flags = []
    with collecting(flags), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        got = follower._orbital_count_change((mol_b, cut.mo_coeff))
    n = mf_a.mo_coeff.shape[1]
    assert got == [n, n - 1]
    assert [f['flag'] for f in flags] == ['orbital_count_changed']
    assert any(issubclass(w.category, RuntimeWarning) for w in seen)


def test_the_warm_start_is_carried_into_the_cut_count(geometries):
    mol_a, mol_b, (mf_a, nocc, x_a), _, (cut, _, x_c) = geometries
    holder = DavidsonWarmStart()
    holder.keep(mol_a, mf_a.mo_coeff, nocc, 'singlet', x_a,
                np.zeros_like(x_a))
    gx, gy = holder.guess(mol_b, cut.mo_coeff, nocc, 'singlet')
    assert gx.shape == x_c.shape and not gy.any()
    # each carried root overlaps its own root at the cut geometry most, and
    # by more than 0.9 (the cut drops a direction of 6-31G, not a null one)
    s = np.abs(gx.T @ x_c)
    assert np.array_equal(np.argmax(s, axis=1), np.arange(s.shape[0]))
    assert np.all(np.diag(s) > 0.9)
    assert (holder.used, holder.declined) == (1, 0)


def test_relative_overlap_is_unchanged():
    s = np.array([[2.0, 0.1], [0.2, 1.8]])
    assert np.array_equal(relative_overlap(s), s / 2.0)
