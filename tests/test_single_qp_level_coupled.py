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
  * the electron-attachment force on E_0^dRPA + eps^QP takes the ground
    state's adjoints along with a coupled level's as with a single root's;
    it is the sum of the two halves' forces, for either sign of the level, and
    the finite difference of the surface's energy;
  * a level outside the explicit set (water O 1s) is solved on a quadrature
    of its own, whatever was solved before it, and with its root frozen at
    the reference geometry;
  * the equilibrium-solvent shift of a coupled level is refused by name
    (`CoupledLevelEquilibrium`): Eq. (18) is per orbital, and the level is an
    eigenvalue of the coupled block.
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import (CD_NFREQ, CD_NFREQ_SOP,
                                         QP_SINGLE_LEVEL_BLOCK_TOL)
from src.gradients.gwbse.excited_state import (CoupledLevelEquilibrium,
                                               ExcitedStateChain)
from src.gradients.gwbse.rpa_bse_surface import RPAQPSurface
from src.gradients.rpa.chain_settings import with_setting
from tests.isdf_test_grid import g1_numerics
from tests.molecules import WATER_ROUNDED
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
    homo = ch.nocc - 1
    assert ch._refuse_coupled_equilibrium(homo, mol, mf) == homo


def test_the_coupled_attachment_force_is_one_lagrangian():
    mol = gto.M(atom=BENT, basis='cc-pvdz', verbose=0)
    s = RPAQPSurface(mol, ks_scf_factory, state=1, numerics=g1_numerics(mol))
    mol, mf = s.ground.mean_field(mol)
    e = s.total_energy(mol, mf)
    g, e_g, d = s.total_gradient(mol, mf)
    assert d['single_lagrangian'] is True
    assert d['qp_route'] == 'coupled_level'
    assert abs(e_g - e) < 1e-8
    ground = np.asarray(s.ground.total_gradient(mol, mf)[0])
    level = np.asarray(s.excited.quasiparticle_gradient(1, mol, mf)[0])
    assert np.abs(np.asarray(g) - ground - level).max() < 1e-8
    # d(eps^QP + E_c / sign)/dR: the mean of both signs is the level's own
    both = [np.asarray(s.excited.quasiparticle_gradient(
        1, mol, mf, riding=s.ground.correlation_adjoints(mol, mf),
        sign=sign)[0]) for sign in (1.0, -1.0)]
    assert np.abs(0.5 * (both[0] + both[1]) - level).max() < 1e-8


def test_the_coupled_attachment_force_vs_finite_difference():
    """The one-Lagrangian force against the surface's own total energy, a
    hydrogen off the axis and a carbon along it, where the level is coupled:
    the bar is the level's own (`test_the_coupled_lumo_gradient...`)."""
    mol = gto.M(atom=BENT, basis='cc-pvdz', verbose=0)
    s = RPAQPSurface(mol, ks_scf_factory, state=1, numerics=g1_numerics(mol))
    mol, mf = s.ground.mean_field(mol)
    shared = s.excited.shared_forward(mol, mf)
    h = np.asarray(shared.qp_h.h, float)
    assert abs(h[7, 9]) > QP_SINGLE_LEVEL_BLOCK_TOL
    members, value, _ = shared.qp_h.level(7, shared.eps_qp, s.nocc)
    assert {7, 9} <= {int(p) for p in members}
    assert abs(value - float(shared.eps_qp[7])) > QP_SINGLE_LEVEL_BLOCK_TOL
    shared.release()
    g, _, d = s.total_gradient(mol, mf)
    assert d['qp_route'] == 'coupled_level'
    step = 1e-4
    for ia, x in ((2, 1), (0, 2)):
        v = [s.total_energy(displaced(mol, ia, x, k * step))
             for k in (-2, -1, 1, 2)]
        fd = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * step)
        assert abs(fd - g[ia, x]) / np.abs(g).max() < 1e-5, (ia, x, fd, g[ia, x])


def water_chain(water):
    mol, mf = water
    return ExcitedStateChain(mol, ks_scf_factory, spin='singlet',
                             bse_tda=True, mf=mf, numerics=g1_numerics(mol))


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER_ROUNDED, basis='cc-pvdz', verbose=0)
    return mol, ks_scf_factory(mol)


def test_a_level_outside_the_set_is_solved_on_its_own_quadrature(water):
    """The set's pole model needs fewer points than the 1s, which is
    integrated on the contour: its root is the one a chain with the larger
    quadrature everywhere gives, before and after a forward of the set, and
    the set keeps its quadrature."""
    mol, mf = water
    deep = 1 - water_chain(water).nocc
    first, after = water_chain(water), water_chain(water)
    fine = ExcitedStateChain(
        mol, ks_scf_factory, spin='singlet', bse_tda=True, mf=mf,
        numerics=with_setting(g1_numerics(mol), 'quadrature.nfreq_cd',
                              CD_NFREQ))
    after.shared_forward(mol, mf).release()
    # the premise: the pole model carries the set, which leaves the 1s out
    assert 0 not in [int(p) for p in after.conventions.qp_set]
    levels = [ch.quasiparticle(deep, mol, mf) for ch in (first, after, fine)]
    assert abs(levels[0] - levels[1]) < 1e-10
    assert abs(levels[0] - levels[2]) < 1e-8
    assert first.conventions.nfreq_cd == CD_NFREQ_SOP
    assert after.conventions.nfreq_cd == CD_NFREQ_SOP


def test_a_level_outside_the_set_keeps_the_root_of_the_reference(water):
    """Asked for first at a displaced geometry, on a fresh chain and on one
    whose set has been solved."""
    mol, mf = water
    at_reference = water_chain(water)
    deep = 1 - at_reference.nocc
    at_reference.quasiparticle(deep, mol, mf)
    fresh, solved = water_chain(water), water_chain(water)
    solved.shared_forward(mol, mf).release()
    for ch in (fresh, solved):
        ch.quasiparticle(deep, displaced(mol, 1, 2, 0.1))
        assert abs(ch.conventions.qp_seeds[0]
                   - at_reference.conventions.qp_seeds[0]) < 1e-7
        # the set's own roots are the reference's too
        want, got = at_reference.conventions.qp_seeds, ch.conventions.qp_seeds
        assert set(want) == set(got)
        assert max(abs(want[p] - got[p]) for p in want) < 1e-7


def test_the_force_of_a_level_outside_the_set_vs_finite_difference(water):
    """Energy and reverse pass read one quadrature, the level's own."""
    mol, mf = water
    ch = water_chain(water)
    deep = 1 - ch.nocc
    g = ch.quasiparticle_gradient(deep, mol, mf)[0]
    step = 1e-3
    v = [ch.quasiparticle(deep, displaced(mol, 0, 2, k * step))
         for k in (-2, -1, 1, 2)]
    fd = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * step)
    assert abs(fd - g[0, 2]) < 2e-6, (fd, g[0, 2])
