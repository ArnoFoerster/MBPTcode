"""A quasiparticle surface takes the level the BSE reads.

`ExcitedStateChain.quasiparticle` (and its gradient, the IP and EA surfaces)
gives one orbital's level. The BSE of the same chain reads the one-body
operator diag(eps_qp) + the quasiparticle Hamiltonian's elements, and under
the switch (A_sw, the default) a bent molecule's LUMO can couple to another
virtual: on acetylene cc-pVDZ PBE0 with both hydrogens moved 0.05 Angstrom
off the axis, the LUMO (orbital 7) couples to orbital 9 by about 185 meV and
the eigenvalue of that block lies about 141 meV below the LUMO's own root.

  * there the LUMO's surface is that eigenvalue, the one the BSE reads, and
    its gradient matches a finite difference of it;
  * the HOMO of the same chain, uncoupled, is its own root as before;
  * on the linear molecule every row's couplings are a few 1e-4 meV or less
    and the LUMO's level is the BSE's diagonal;
  * a path on one chain through the linear geometry, where the LUMO and
    LUMO+1 tie, stays on the coupled level, and its gradient matches the
    level on either side of the cusp the tie makes;
  * the equilibrium-solvent shift of a coupled level is refused by name
    (`CoupledLevelEquilibrium`): Eq. (18) is per orbital, and the level is an
    eigenvalue of the coupled block.
"""
import numpy as np
import pytest
from pyscf import gto

from src.gradients.gwbse.excited_state import (CoupledLevelEquilibrium,
                                               ExcitedStateChain)
from tests.isdf_test_grid import g1_numerics
from tests.test_excited_state import ks_scf_factory

LINEAR = 'C 0 0 0.6015; C 0 0 -0.6015; H 0 0 1.6665; H 0 0 -1.6665'
BENT = 'C 0 0 0.6015; C 0 0 -0.6015; H 0 0.05 1.6655; H 0 0.05 -1.6655'
MIRRORED = 'C 0 0 0.6015; C 0 0 -0.6015; H 0 -0.034 1.6655; H 0 -0.034 -1.6655'


def chain_of(atom):
    mol = gto.M(atom=atom, basis='cc-pvdz', verbose=0)
    mf = ks_scf_factory(mol)
    return ExcitedStateChain(mol, ks_scf_factory, spin='singlet',
                             bse_tda=True, mf=mf,
                             numerics=g1_numerics(mol)), mol, mf


def displaced(mol, ia, x, step):
    dsp = np.zeros((mol.natm, 3))
    dsp[ia, x] = step
    m = mol.copy()
    m.set_geom_(mol.atom_coords() + dsp, unit='Bohr')
    m.build(False, False)
    return m


def test_a_coupled_lumo_is_the_block_eigenvalue_the_bse_reads():
    ch, mol, mf = chain_of(BENT)
    lumo = ch.quasiparticle(1, mol, mf)
    shared = ch.shared_forward(mol, mf)
    h = np.asarray(shared.qp_h.h, float)
    assert abs(h[7, 9]) > 0.1 / 27.211386
    members = [7, 9]
    w = np.linalg.eigvalsh(np.diag(shared.eps_qp[members])
                           + h[np.ix_(members, members)])
    assert abs(lumo - w[0]) < 1e-10
    assert float(shared.eps_qp[7]) - lumo > 0.1 / 27.211386
    # the HOMO, uncoupled, is its own root: the BSE's diagonal
    homo = ch.quasiparticle(0, mol, mf)
    assert abs(homo - float(shared.eps_qp[ch.nocc - 1])) < 1e-10


def test_the_coupled_lumo_gradient_vs_finite_difference():
    """Two Cartesian components: a hydrogen off the axis, which moves the
    coupling, and a carbon along it. Each finite difference is four
    Kohn-Sham SCFs; the residual floor is the exchange-correlation quadrature
    (`test_excited_state`'s PBE0 gate), hence 1e-5."""
    ch, mol, mf = chain_of(BENT)
    g, d = ch.quasiparticle_gradient(1, mol, mf)
    assert d['qp_route'] == 'coupled_level'
    assert {7, 9} <= set(d['qp_level_members'])
    h = 1e-4
    for ia, x in ((2, 1), (0, 2)):
        v = [ch.quasiparticle(1, displaced(mol, ia, x, k * h))
             for k in (-2, -1, 1, 2)]
        fd = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * h)
        assert abs(fd - g[ia, x]) / np.abs(g).max() < 1e-5, (ia, x, fd, g[ia, x])


def test_the_linear_lumo_is_the_bse_diagonal():
    ch, mol, mf = chain_of(LINEAR)
    one = ch.quasiparticle(1, mol, mf)
    shared = ch.shared_forward(mol, mf)
    assert abs(one - float(shared.eps_qp[ch.nocc])) < 1e-10


def test_a_path_through_the_linear_tie_integrates_its_gradient():
    """Seven geometries on one chain (the bent molecule its reference), the
    hydrogens moved in a straight line from 0.05 Angstrom off the axis on one
    side to 0.034 Angstrom on the other: the path passes through the linear
    geometry, where the LUMO and LUMO+1 tie, at none of its points (the
    nearest is 0.006 Angstrom off; at the tie itself the orbital multipliers
    refuse the degenerate pair). Every point is on the coupled level, and
    the gradient along the path (dlambda/ds = g . dR/ds) matches the level on
    either side of the tie (`check_path`); measured, the slope turns from
    +0.0122 to -0.0122 Ha per unit s there and the two sides meet to 3e-6 Ha."""
    ch, mol, mf = chain_of(BENT)
    end = gto.M(atom=MIRRORED, basis='cc-pvdz', verbose=0).atom_coords()
    start = mol.atom_coords()
    n = 7
    values, slopes, routes = [], [], []
    for s in np.linspace(0.0, 1.0, n):
        m = mol.copy()
        m.set_geom_(start + s * (end - start), unit='Bohr')
        m.build(False, False)
        g, d = ch.quasiparticle_gradient(1, m)
        values.append(ch.quasiparticle(1, m))
        slopes.append(float(np.sum(np.asarray(g) * (end - start))))
        routes.append(d.get('qp_route'))
        print(f'path s={s:.3f} level={values[-1]:.10f} slope={slopes[-1]:+.6e} '
              f'route={routes[-1]} members={d.get("qp_level_members")}')
    assert start[2, 1] > 0 > end[2, 1]
    assert all(r == 'coupled_level' for r in routes), routes
    check_path(np.linspace(0.0, 1.0, n), values, slopes,
               start[2, 1] / (start[2, 1] - end[2, 1]))


def check_path(grid, values, slopes, tie):
    """The level along the path is the lowest of two levels that tie at s =
    `tie` (a cusp there, its slope turning sign): on every segment that does
    not hold the tie the trapezoid of the slopes gives the level's change,
    and the straight lines through the points on either side of the tie meet
    at it."""
    ds = np.diff(grid)
    for k in range(len(ds)):
        if grid[k] < tie < grid[k + 1]:
            continue
        change = values[k + 1] - values[k]
        trapezoid = 0.5 * (slopes[k] + slopes[k + 1]) * ds[k]
        assert abs(trapezoid - change) < 1e-6 + 0.01 * abs(change), (
            k, trapezoid, change)
    left = int(np.searchsorted(grid, tie)) - 1
    meet_left = values[left] + slopes[left] * (tie - grid[left])
    meet_right = values[left + 1] + slopes[left + 1] * (tie - grid[left + 1])
    assert abs(meet_left - meet_right) < 2e-5, (meet_left, meet_right)


def test_the_equilibrium_shift_of_a_coupled_level_is_refused(monkeypatch):
    ch, mol, mf = chain_of(BENT)
    # the refusal reads the forward alone; the shift's own pieces stand aside
    monkeypatch.setattr(ch, '_equilibrium_pieces', lambda *a: (None,) * 10)
    with pytest.raises(CoupledLevelEquilibrium, match='orbital 7 is coupled'):
        ch.equilibrium_shift(1, mol, mf)
    with pytest.raises(CoupledLevelEquilibrium, match='orbital 7 is coupled'):
        ch.equilibrium_shift_gradient(1, mol, mf)
    assert ch._refuse_coupled_equilibrium(ch.nocc - 1, mol, mf) is None
