"""The points file and the restart of the grid-subspace route's linearized
density: both carry quantities in the orbital gauge of the run that wrote
them, and a new SCF may flip signs or rotate degenerate orbitals.

- Benzene cc-pVDZ (ratio 6): a points file read in another gauge reproduces
  the run that wrote it. Odd orbital signs flipped: HOMO, LUMO and the lowest
  exciton of the diagonal route to 1e-8 eV (the rotation is a snapped signed
  permutation). In addition every degenerate pair (|de| < 1e-6 Ha) rotated
  by 0.4 rad: the lowest exciton to 1e-8 eV and the window problem's
  energies (('none', 'dlin'), invariant under a rotation within the window)
  to 1e-5 eV (the pairs are split by the SCF convergence, and the rotation
  drops an off-diagonal Fock term of that order). The diagonal energy of a
  rotated degenerate orbital is not invariant: a subspace of drawn points
  breaks the pair's symmetry, and it moves by about 1 meV. Without the
  rotation a read was off by 0.1-0.4 eV.
- A points file of another geometry is refused.
- Water (complete span, ('none', 'dlin'), many row blocks): a density stopped
  after two row blocks and resumed in a sign-flipped gauge, with any new fit
  of the exponential-sum nodes made to fail, equals the uninterrupted run in
  that gauge to 1e-9 eV and the electron count to 1e-12, and the run in the
  writer's gauge to 1e-8 eV; it prints its progress line. A resume that mixed
  gauges lost 0.006 electrons and moved IPs by 39 meV on dodecane, one that
  refitted the nodes 12-38 meV. A checkpoint of another run is refused.
- Over two ranks (simulated) rank 0 alone fits the nodes, every rank writes
  its own checkpoint at the block rank 0 chooses, a stopped pair resumes to
  the uninterrupted density, a resume where some ranks have none is refused,
  and a fit that fails on rank 0 is raised on every rank (no rank waits).
- A checkpoint written at another geometry is refused.
- The gauge rotation U = C_old^T S C snaps a signed permutation to exact
  0/+-1 (unsnapped, its 1e-16 noise moved a resumed butane IP by 5e-8 eV
  through the window Newton) and refuses another orbital space, and a
  rotation that mixes orbitals of different energy.

Run: python tests/test_space_time_oneshot_restart.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.Base.orbital_spaces import gauge_rotation
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW import space_time_vertex
from src.SingleReference.GW.qp_energy import calc_qp_energy, subspace_spectrum_setup
from src.SingleReference.GW.space_time_vertex import LaplaceDensity, VertexFactors
from tests.molecules import WATER_AT_ORIGIN

BENZENE = ('C 0.000000 1.396792 0.000000; C 1.209657 0.698396 0.000000; '
           'C 1.209657 -0.698396 0.000000; C 0.000000 -1.396792 0.000000; '
           'C -1.209657 -0.698396 0.000000; C -1.209657 0.698396 0.000000; '
           'H 0.000000 2.484212 0.000000; H 2.151390 1.242106 0.000000; '
           'H 2.151390 -1.242106 0.000000; H 0.000000 -2.484212 0.000000; '
           'H -2.151390 -1.242106 0.000000; H -2.151390 1.242106 0.000000')
TOL_SIGN_EV, TOL_ROTATE_EV = 1e-8, 1e-5


def rhf(atom):
    mol = gto.M(atom=atom, basis='cc-pvdz', verbose=0)
    return scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)


def regauge(mf, angle=0.0, split=1e-6):
    """A copy of mf in another orbital gauge: every second orbital's sign
    flipped and each degenerate pair (|de| < split, within the occupied or the
    virtual space) rotated by `angle`; and the number of pairs rotated."""
    n, nocc = mf.mo_coeff.shape[1], mf.mol.nelectron // 2
    e = mf.mo_energy
    Q = np.diag(np.where(np.arange(n) % 2 == 1, -1.0, 1.0))
    pairs, k = 0, 0
    while k < n - 1:
        if angle and (k + 1 < nocc or k >= nocc) and abs(e[k + 1] - e[k]) < split:
            G = np.eye(n)
            G[k, k] = G[k + 1, k + 1] = np.cos(angle)
            G[k, k + 1], G[k + 1, k] = -np.sin(angle), np.sin(angle)
            Q = Q @ G
            pairs += 1
            k += 2
        else:
            k += 1
    other = mf.copy()
    other.mo_coeff = mf.mo_coeff @ Q
    return other, pairs


def diagonal(mf, numerics, points):
    nocc = mf.mol.nelectron // 2
    out = {}
    qp = calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time',
                        state=[nocc - 1, nocc], numerics=numerics, out=out,
                        subspace_points=points)
    return np.array(qp + [out['space_time_subspace']['omega1_eV']]), out


def test_points_file_read_in_another_gauge_reproduces_the_writer(tmp_path):
    mf = rhf(BENZENE)
    numerics = Numerics(isdf={'level': 'G2', 'subspace': {'ratio': 6.0}})
    points = str(tmp_path / 'points.npz')
    fresh, _ = diagonal(mf, numerics, None)
    wrote, _ = diagonal(mf, numerics, points)
    assert os.path.exists(points)
    flipped, _ = regauge(mf)
    rotated, pairs = regauge(mf, angle=0.4)
    assert pairs >= 2                     # the gauge really rotates degenerate pairs
    sign, out = diagonal(flipped, numerics, points)
    assert out['space_time_subspace']['read']
    rot, _ = diagonal(rotated, numerics, points)
    assert np.abs(wrote - fresh).max() < TOL_SIGN_EV
    assert np.abs(sign - wrote).max() < TOL_SIGN_EV
    assert abs(rot[-1] - wrote[-1]) < TOL_SIGN_EV
    dlin = numerics.derive('the window problem', qp={'static_update': 'dlin'})
    nocc = mf.mol.nelectron // 2
    states = [nocc - 3, nocc - 2, nocc - 1, nocc, nocc + 1]
    window = [np.array(calc_qp_energy(m, 'GWGammaInf', 'BSE', mode='space-time',
                                      state=states, numerics=dlin,
                                      subspace_points=points))
              for m in (mf, rotated)]
    assert np.abs(window[1] - window[0]).max() < TOL_ROTATE_EV


def test_points_file_of_another_geometry_is_refused(tmp_path):
    numerics = Numerics(isdf={'level': 'G2', 'subspace': {'ratio': 4.0}})
    points = str(tmp_path / 'points.npz')
    diagonal(rhf(WATER_AT_ORIGIN), numerics, points)
    moved = rhf(WATER_AT_ORIGIN.replace('0.757 0.587', '0.767 0.587', 1))
    with pytest.raises(ValueError, match='another geometry'):
        diagonal(moved, numerics, points)


#: water at every grid point, D_lin of ('none', 'dlin'), in row blocks of two
DLIN = Numerics(isdf={'level': 'G2', 'subspace': {'ratio': None}},
                qp={'static_update': 'dlin'}, layout={'tile_gb': 1e-4})
NOCC = 5
STATES = [NOCC - 2, NOCC - 1, NOCC, NOCC + 1]


class Stop(Exception):
    pass


def oneshot(mf, points, checkpoint=None, numerics=DLIN):
    out = {}
    qp = calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time', state=STATES,
                        numerics=numerics, out=out, subspace_points=points,
                        dlin_checkpoint=checkpoint)
    return np.array(qp + [out['fov_mode']['nelec']]), out


@pytest.fixture(scope='module')
def water():
    return rhf(WATER_AT_ORIGIN)


def test_dlin_resume_equals_the_uninterrupted_run(water, tmp_path, monkeypatch, capsys):
    points, ck = str(tmp_path / 'points.npz'), str(tmp_path / 'dlin')
    full, out = oneshot(water, points)
    assert out['space_time_subspace']['dlin']['row_blocks'] > 4
    monkeypatch.setattr(space_time_vertex, 'DLIN_CHECKPOINT_S', 0.0)
    monkeypatch.setattr(space_time_vertex, 'DLIN_PROGRESS_S', 0.0)
    accumulate = LaplaceDensity._accumulate
    done = []

    def stop_after_two(self, p0, p1):
        if len(done) == 2:
            raise Stop()
        done.append(p0)
        accumulate(self, p0, p1)

    monkeypatch.setattr(LaplaceDensity, '_accumulate', stop_after_two)
    with pytest.raises(Stop):
        oneshot(water, points, ck)
    with np.load(ck + '.r0.npz') as f:
        assert int(f['next_block']) == 2
    monkeypatch.setattr(LaplaceDensity, '_accumulate', accumulate)

    def refit(*args, **kwargs):
        raise AssertionError('a resumed density fitted its nodes again')

    monkeypatch.setattr(space_time_vertex, 'exponential_sum_fit', refit)
    flipped, _ = regauge(water)
    resumed, out = oneshot(flipped, points, ck)
    assert out['space_time_subspace']['dlin']['resumed_at_block'] == 2
    assert 'linearized density: row block' in capsys.readouterr().out
    monkeypatch.undo()
    same, _ = oneshot(flipped, points)
    assert np.abs(resumed[:-1] - same[:-1]).max() < 1e-9
    assert abs(resumed[-1] - same[-1]) < 1e-12
    assert np.abs(resumed - full).max() < 1e-8
    other = DLIN.derive('other nodes', isdf={'subspace': {'laplace_nodes': 10}})
    with pytest.raises(ValueError, match='checkpoint of another run'):
        oneshot(water, points, ck, numerics=other)


@pytest.fixture(scope='module')
def factors(water):
    setup, spectrum, _ = subspace_spectrum_setup(water, water.mol, 'GWGammaInf', 'BSE',
                                                 DLIN)
    return (VertexFactors(setup['df_coeff'], setup['w_aux'], NOCC, spectrum, DLIN),
            np.asarray(setup['eps']))


def ranks_density(water, factors, ck, size=2, coords=None):
    vf, eps = factors
    S = water.mol.intor_symmetric('int1e_ovlp')
    coords = water.mol.atom_coords() if coords is None else coords

    def rank(comm):
        density = LaplaceDensity(vf, eps, True, checkpoint=ck, mo_coeff=water.mo_coeff,
                                 overlap=S, coords=coords, comm=comm)
        return density.density(), density.s, density.record

    return run_simulated(rank, size)


def test_rank_zero_fits_and_every_rank_checkpoints(water, factors, tmp_path, monkeypatch):
    fit = space_time_vertex.exponential_sum_fit
    calls = []

    def counted(*args):
        calls.append(args)
        return fit(*args)

    monkeypatch.setattr(space_time_vertex, 'exponential_sum_fit', counted)
    ck = str(tmp_path / 'dlin')
    (d0, s0, _), (d1, s1, _) = ranks_density(water, factors, ck)
    assert len(calls) == 1
    assert np.array_equal(s0, s1) and np.array_equal(d0, d1)
    assert os.path.exists(ck + '.r0.npz') and os.path.exists(ck + '.r1.npz')
    moved = water.mol.atom_coords() + 1e-6
    with pytest.raises(ValueError, match='another geometry'):
        ranks_density(water, factors, ck, coords=moved)
    os.remove(ck + '.r1.npz')
    with pytest.raises(ValueError, match='checkpoints of ranks'):
        ranks_density(water, factors, ck)

    def broken(*args):
        raise ValueError('no node set')

    monkeypatch.setattr(space_time_vertex, 'exponential_sum_fit', broken)
    with pytest.raises(ValueError, match='rank 0: ValueError: no node set'):
        ranks_density(water, factors, str(tmp_path / 'other'))


def test_two_ranks_stop_and_resume(water, factors, tmp_path, monkeypatch):
    (full, _, _), _ = ranks_density(water, factors, str(tmp_path / 'full'))
    ck = str(tmp_path / 'dlin')
    monkeypatch.setattr(space_time_vertex, 'DLIN_CHECKPOINT_S', 0.0)
    accumulate = LaplaceDensity._accumulate
    seen = {}

    def stop_after_three(self, p0, p1):
        n = seen.setdefault(self.rank, [])
        if len(n) == 3:
            raise Stop()
        n.append(p0)
        accumulate(self, p0, p1)

    monkeypatch.setattr(LaplaceDensity, '_accumulate', stop_after_three)
    with pytest.raises(Stop):
        ranks_density(water, factors, ck)
    monkeypatch.setattr(LaplaceDensity, '_accumulate', accumulate)
    (d0, _, rec0), (d1, _, rec1) = ranks_density(water, factors, ck)
    assert rec0['resumed_at_block'] == rec1['resumed_at_block'] == 3
    assert np.array_equal(d0, d1) and np.array_equal(d0, full)


def test_gauge_rotation():
    rng = np.random.default_rng(5)
    n, nocc = 8, 3
    S = np.eye(n)
    C = np.linalg.qr(rng.standard_normal((n, n)))[0]
    flipped = C * np.where(np.arange(n) % 2, -1.0, 1.0)
    u_oo, u_vv = gauge_rotation(C, flipped, S, nocc, 'test')
    assert set(np.unique(u_oo)) <= {-1.0, 0.0, 1.0}            # snapped exactly
    assert np.array_equal(np.abs(u_vv), np.eye(n - nocc))
    G = np.eye(n)
    G[0, 0] = G[1, 1] = np.cos(0.4)
    G[0, 1], G[1, 0] = -np.sin(0.4), np.sin(0.4)
    u_oo, _ = gauge_rotation(C, C @ G, S, nocc, 'test')
    assert np.allclose(u_oo, G[:nocc, :nocc], atol=1e-14)
    mixed = C.copy()
    mixed[:, [0, nocc]] = mixed[:, [nocc, 0]]                   # another occupied space
    with pytest.raises(ValueError, match='orbital spaces differ'):
        gauge_rotation(C, mixed, S, nocc, 'test')
    e = np.array([-1.0, -1.0, -0.5, 0.3, 0.5, 0.8, 1.0, 1.4])
    gauge_rotation(C, C @ G, S, nocc, 'test', energies=e)       # a degenerate pair
    G2 = np.eye(n)
    G2[1, 1] = G2[2, 2] = np.cos(0.4)
    G2[1, 2], G2[2, 1] = -np.sin(0.4), np.sin(0.4)
    with pytest.raises(ValueError, match='different energy'):
        gauge_rotation(C, C @ G2, S, nocc, 'test', energies=e)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
