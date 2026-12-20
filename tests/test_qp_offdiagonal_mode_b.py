"""Mode B of the off-diagonal quasiparticle elements
(`QPNumerics.offdiagonal_at` 'mu'): Re Sigma^c_pq at the mean field's
mid-gap mu instead of at each unit's own roots, for the off-diagonal window
(`qp.offdiagonal`) and for the switched pairs (`qp.switch`).

Pinned on formaldehyde/cc-pVDZ with C 0.1 Bohr out of plane, as
`test_qp_offdiagonal_window` and `test_qp_switch`:
  - each element is <p|Sigma_x - v_xc|q> + 1/2 [S_U(mu)_pq + S_V(mu)_qp]
    on the units' own poles and amplitudes, unbroadened; no group is
    solved, every unit is one orbital and the diagonal is the diagonal
    scheme's roots;
  - the force is the derivative of the energy, window and switched pairs,
    Hartree-Fock and PBE0 (mu moves with eps_HOMO and eps_LUMO);
  - mode B is the default and mode A ('roots') is refused as an input; a
    record without the field resumes in mode A (QP_MODE_A_RESUMED) on its own
    identity, elements at the roots and the force its derivative; without
    off-diagonal elements the mode leaves the identity alone.
"""
import copy
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import QP_MODE_A_RESUMED
from src.Base.numerics.numerics import Numerics, qp_scheme_name
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.qp_window import mid_gap
from src.gradients.rpa.chain_settings import with_setting
from tests.isdf_test_grid import g1_numerics
from tests.test_qp_hamiltonian import (BASIS, COORDINATES, FD_STEP, FD_TOL,
                                       FORMALDEHYDE, displaced, pbe0, rhf)

#: the set and the window (Ha) of `test_qp_offdiagonal_window`'s grouped case
SET = list(range(3, 18))
WINDOW = 0.85
#: Ha: an element against its closed form on the same poles
ELEMENT_TOL = 1e-12
#: the switched pairs' region (Ha), as production
REGION = (0.03, 0.1)


def chain(factory=rhf, at='mu', offdiagonal=WINDOW, switched=None,
          hamiltonian=True):
    warnings.simplefilter('ignore')
    mol = gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0)
    numerics = Numerics()
    for field, value in (('qp.window', SET), ('qp.residue_route', 'sop'),
                         ('qp.hamiltonian', hamiltonian),
                         ('qp.offdiagonal', offdiagonal),
                         ('qp.switch', switched),
                         ('qp.offdiagonal_at', at),
                         ('bse.solver', 'dense')):
        numerics = with_setting(numerics, field, value)
    return ExcitedStateChain(mol, factory, mf=factory(mol),
                             numerics=g1_numerics(mol, numerics))


def shared(ch):
    return ch.shared_forward(ch.mol0, ch.mf0)


def assert_fd(ch):
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES:
        fd = (ch.excitation(displaced(ch.mol0, atom, axis, FD_STEP))
              - ch.excitation(displaced(ch.mol0, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


def closed_form(u, mu):
    """S_U(mu)[a, b] = sum_x A_x[a, b] / (mu - d_x), the unit's columns
    whole (one rank)."""
    return np.einsum('xab,x->ab', u.amp, 1.0 / (mu - u.d))


def test_the_elements_are_sigma_at_mid_gap_and_the_diagonal_is_d():
    b = chain(at='mu')
    d = chain(at='mu', offdiagonal=None, hamiltonian=False)
    sb, sd = shared(b), shared(d)
    window = sb.qp_h.window
    mu = mid_gap(sb.eps, b.nocc)
    assert window.mu == mu
    # no group is solved: every unit is one orbital on its own root
    assert not sb.qp_h.groups
    assert all(len(u.orbitals) == 1 for u in window.units)
    side = {}
    for u in window.units:
        s = closed_form(u, mu)
        for i, p in enumerate(u.orbitals):
            for j, q in enumerate(u.partners):
                side[(p, q)] = s[i, j]
    # Hartree-Fock: <p|Sigma_x - v_xc|q> is not added off the diagonal; a
    # Kohn-Sham near-degenerate pair is taken at its mean root instead
    # (`qp_ks_block`, its own tests)
    block = sb.qp_h.ks_block
    ruled = set() if block is None else {(pr.p, pr.q) for pr in block.pairs}
    for _, _, p, q in window.pairs:
        if (min(p, q), max(p, q)) in ruled:
            continue
        want = 0.5 * (side[(p, q)] + side[(q, p)])
        assert abs(sb.qp_h.h[p, q] - want) < ELEMENT_TOL, (p, q)
        assert sb.qp_h.h[p, q] == sb.qp_h.h[q, p]
    # the diagonal is the diagonal scheme's roots
    assert np.array_equal(sb.eps_qp, sd.eps_qp)


@pytest.mark.parametrize('factory', [rhf, pbe0], ids=['hf', 'pbe0'])
def test_the_window_force_is_the_derivative(factory):
    assert_fd(chain(factory))


@pytest.mark.parametrize('factory', [rhf, pbe0], ids=['hf', 'pbe0'])
def test_the_switched_force_is_the_derivative(factory):
    ch = chain(factory, offdiagonal=None, switched=REGION)
    assert shared(ch).qp_h.switch is not None
    assert shared(ch).qp_h.window.mu is not None
    assert_fd(ch)


def test_mode_a_is_refused_as_an_input():
    with pytest.raises(ValueError, match='retired'):
        Numerics(qp={'offdiagonal_at': 'roots'})
    with pytest.raises(ValueError, match='offdiagonal_at'):
        Numerics(qp={'offdiagonal_at': 'fermi'})
    assert Numerics().qp.offdiagonal_at == 'mu'


def test_a_record_without_the_mode_resumes_in_mode_a():
    """A record written before the mode existed reads mode A, keeps the
    identity it was written with through a derivation, and its chain takes
    the elements at the roots with the force its derivative."""
    record = Numerics(qp={'window': SET, 'residue_route': 'sop',
                          'hamiltonian': True, 'offdiagonal': WINDOW,
                          'switch': None},
                      bse={'solver': 'dense'}).to_record()
    del record['qp']['offdiagonal_at']
    older = Numerics.from_record(record)
    assert older.qp.offdiagonal_at == QP_MODE_A_RESUMED
    assert 'mode A' in qp_scheme_name(older.qp)
    derived = older.derive('a tighter BSE', bse={'conv_tol': 1e-10})
    assert derived.qp.offdiagonal_at == QP_MODE_A_RESUMED
    mol = gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0)
    ch = ExcitedStateChain(mol, rhf, mf=rhf(mol),
                           numerics=g1_numerics(mol, older))
    assert shared(ch).qp_h.window.mu is None
    assert shared(ch).qp_h.groups
    b = shared(chain(at='mu')).qp_h.h
    assert not np.allclose(shared(ch).qp_h.h, b)
    assert_fd(ch)


def test_the_groups_alone_are_refused_in_mode_b():
    mol = gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0)
    with pytest.raises(ValueError, match='groups alone'):
        ExcitedStateChain(mol, rhf, mf=rhf(mol), numerics=g1_numerics(
            mol, Numerics(qp={'window': SET, 'residue_route': 'sop',
                              'hamiltonian': True, 'switch': None})))


def test_without_elements_the_mode_is_moot():
    for qp in ({'hamiltonian': False, 'switch': None}, {'switch': None}):
        assert (Numerics(qp={**qp, 'offdiagonal_at': QP_MODE_A_RESUMED}).identity()
                == Numerics(qp=qp).identity())


#: Ha: S1 of a rotated degenerate pair against the unrotated one. The mode B
#: elements and the shared correction of a degenerate block are covariant;
#: each member's own pole fit is nonlinear in its data, and moves S1 by up
#: to 2e-8 Ha (ammonia/cc-pVDZ, Hartree-Fock)
ROTATION_TOL = 1e-7


def ammonia():
    """NH3 in C3v to the last digit, so its e pairs are degenerate."""
    r, z = 0.94, -0.30
    h = [(r * np.cos(a), r * np.sin(a), z)
         for a in (0.0, 2 * np.pi / 3, 4 * np.pi / 3)]
    return gto.M(atom='N 0 0 0.08; ' + '; '.join(
        f'H {x:.12f} {y:.12f} {zz}' for x, y, zz in h),
        basis='cc-pvdz', verbose=0)


def test_a_degenerate_pair_rotated_keeps_s1():
    """Mode B is not invariant to rotation inside a near-degenerate pair (its
    members keep their own roots), but a symmetry-degenerate pair shares one
    correction and its elements at mid-gap rotate with it: the default A_sw
    gives the same lowest singlet whichever way the pair's orbitals rotate
    into each other."""
    warnings.simplefilter('ignore')
    mol = ammonia()
    mf = rhf(mol)
    numerics = g1_numerics(mol, Numerics(qp={'residue_route': 'sop'},
                                         bse={'solver': 'dense'}))
    ch = ExcitedStateChain(mol, rhf, mf=mf, numerics=numerics)
    s1 = ch.excitation()
    key = [int(p) for p in ch.conventions.qp_set]
    e = mf.mo_energy
    pairs = [p for p in key[:-1] if p + 1 in key and abs(e[p + 1] - e[p]) < 1e-8]
    assert len(pairs) >= 2
    for p in pairs:
        rotated = copy.copy(mf)
        c = mf.mo_coeff.copy()
        a, b = c[:, p].copy(), c[:, p + 1].copy()
        c[:, p], c[:, p + 1] = (np.cos(0.9) * a + np.sin(0.9) * b,
                                np.cos(0.9) * b - np.sin(0.9) * a)
        rotated.mo_coeff = c
        again = ExcitedStateChain(mol, rhf, mf=rotated, numerics=numerics)
        assert abs(again.excitation() - s1) < ROTATION_TOL, p
