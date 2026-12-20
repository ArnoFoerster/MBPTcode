"""The dense quasi-boson surface's orbitals without a quasiparticle at the
reference: each carries its reference root as a shift on its mean-field
energy (`DenseBSESurface.qp_frozen_shift`, `BSEqb`'s `frozen`).

Water/cc-pVDZ's virtuals 16-23 have roots of pole strength 0.13 to 0.38 at
the reference. The tests check that:
  - each is recorded with its Z and flagged, and its BSE diagonal is
    eps_p(R) + (root - eps_p)(R0) at another geometry, with no root solved;
  - none takes part in the Kohn-Sham pair rule, though two of them lie
    within the rule's Delta2 in the mean field;
  - the force is the derivative of the energy in the diagonal mode (the
    coupled modes' FD tests, `test_qb_ks_block`, `test_qb_offdiagonal`,
    run on the same set);
  - a set decided by pole strength (`filter_z`) holds no such orbital.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import QB_QP_ROOT_TOL, QP_WINDOW_Z_MIN
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.dense_surfaces import DenseBSESurface
from tests.molecules import WATER_C1

BASIS = 'cc-pvdz'
#: Ha: the pair rule's (Delta1, Delta2), wide enough to reach the frozen
#: virtuals' gaps
WIDE = (0.02, 0.12)
STEP = 2e-5
FD_TOL = 1e-6
#: Bohr: the displacement the frozen shift is checked at
MOVE = 0.05


def rhf(mol):
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mf


def water():
    return gto.M(atom=WATER_C1, basis=BASIS, verbose=0)


def surface(mol, mode, **kw):
    return DenseBSESurface(mol, 'BSEtda@GW', 0, qp_orbs=range(mol.nao),
                           scf=rhf, numerics=Numerics(), qp_mode=mode, **kw)


def moved(mol, dx):
    c = mol.atom_coords().copy()
    c[1, 2] += dx
    return mol.set_geom_(c, unit='Bohr', inplace=False)


def test_an_orbital_without_a_quasiparticle_carries_its_reference_shift():
    mol = water()
    with pytest.warns(RuntimeWarning, match=r'virtual \[16, .*shift on its '
                      r'mean-field energy'):
        s = surface(mol, 'diagonal')
    warnings.simplefilter('ignore')
    frozen = s.qp_frozen
    assert sorted(frozen) == [r['orbital'] for r in s.qp_frozen_shift]
    assert len(frozen) >= 2, s.qp_frozen_shift
    assert all(r['z'] <= QP_WINDOW_Z_MIN for r in s.qp_frozen_shift)
    nocc = mol.nelectron // 2
    assert all(r['side'] == ('occupied' if r['orbital'] < nocc else 'virtual')
               for r in s.qp_frozen_shift)
    assert all(z > QP_WINDOW_Z_MIN for p, z in s.qp_z.items()
               if p not in frozen)
    # at the reference the shift returns the root itself
    mf0 = rhf(mol)
    b0 = s._solve(mol, mf0)[0]
    for p in frozen:
        assert abs(b0.eps_qp[p] - s.seeds[p]) <= QB_QP_ROOT_TOL
    # elsewhere the mean-field energy moves and the shift does not
    m = moved(mol, MOVE)
    mf = rhf(m)
    b = s._solve(m, mf)[0]
    for p, shift in frozen.items():
        assert p not in b.qp_roots
        assert b.eps_qp[p] == mf.mo_energy[p] + shift
    _, _, diag = s.total_gradient()
    assert diag['qp_frozen_shift'] == s.qp_frozen_shift


def test_frozen_orbitals_take_no_part_in_the_pair_rule():
    warnings.simplefilter('ignore')
    mol = water()
    s = surface(mol, 'full', qp_ks_block=WIDE)
    s.total_energy()
    frozen = set(s.qp_frozen)
    eps = rhf(mol).mo_energy
    # two frozen virtuals the rule would take, their mean-field gap within
    # Delta2
    near = [(p, q) for p in frozen for q in frozen
            if p < q and eps[q] - eps[p] < WIDE[1]]
    assert near, sorted(frozen)
    pairs = s.qp_ks_block_pairs
    assert pairs, 'the rule takes pairs outside the frozen set'
    assert not any(set(r['pair']) & frozen for r in pairs), pairs


def test_the_diagonal_force_is_the_derivative_with_frozen_orbitals():
    warnings.simplefilter('ignore')
    mol = water()
    s = surface(mol, 'diagonal')
    assert s.qp_frozen
    grad, _, _ = s.total_gradient()
    for atom, axis in ((0, 2), (1, 1), (2, 0)):
        e = []
        for sign in (1, -1):
            c = mol.atom_coords().copy()
            c[atom, axis] += sign * STEP
            e.append(s.total_energy(mol.set_geom_(c, unit='Bohr',
                                                  inplace=False)))
        fd = (e[0] - e[1]) / (2 * STEP)
        assert abs(grad[atom, axis] - fd) < FD_TOL, (atom, axis,
                                                    grad[atom, axis], fd)


def test_a_set_decided_by_pole_strength_holds_no_frozen_orbital():
    warnings.simplefilter('ignore')
    s = surface(water(), 'diagonal', filter_z=True)
    assert s.qp_frozen == {} and s.qp_frozen_shift == []
