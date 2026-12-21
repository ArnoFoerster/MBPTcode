"""The space-time pass fits a degenerate block's pole model once, on the
members' contractions summed, whatever the rank count.

The pole model of a degenerate block is one `PoleSupport` (poles and active
sets) fitted to the members' contractions summed, so it rotates with the
block's orbitals (`sum_over_poles.degenerate_state_blocks`). Pass 1 of the
space-time route fits in rounds of one block a rank (`pole_fit_rounds`). A
round of one STATE a rank fits each member on its own contraction alone,
which serially is every member: the partners get other poles and other
active sets, the energy depends on how the mean field rotates them, and the
force misses the surface along any displacement that splits the block.
Benzene S1 (BHandHLYP/def2-TZVPP, ISDF 1e-6, A_sw): 2.6e-6 Ha/bohr against
a Richardson difference, flat in the step.

NH3 at an exact C3v structure (HF, cc-pVDZ, ISDF factors, a 24-point
contour grid): its e pairs are degenerate to rounding.
"""
import os
import sys
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.declaration import QPStates
from src.Base.numerics.constants import SOP_FIT_BLOCK_TOL
from src.Base.utils.grids.grids import gauss_legendre_grid
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW.qp_states import resolve_qp_states
from src.SingleReference.GW.space_time import separable_factors
from src.SingleReference.GW.sum_over_poles import sop_from_wc
from src.gradients.gwbse.qp_space_time import pole_fit_rounds, qp_set_gradient
from tests.isdf_test_grid import g1
from tests.threads_helper import one_blas_thread


def c3v_ammonia(r=1.012, theta=106.7):
    """NH3 with N on the C3 axis and the H atoms 120 degrees apart (r in
    Angstrom, theta the H-N-H angle in degrees)."""
    t = np.radians(theta)
    # the angle beta of each N-H bond to the axis: cos t = (3 cos^2 b - 1)/2
    b = np.arccos(np.sqrt((2.0 * np.cos(t) + 1.0) / 3.0))
    atoms = ['N 0 0 0']
    for k in range(3):
        phi = 2.0 * np.pi * k / 3.0
        atoms.append('H %.12f %.12f %.12f' % (r * np.sin(b) * np.cos(phi),
                                             r * np.sin(b) * np.sin(phi),
                                             -r * np.cos(b)))
    return '; '.join(atoms)


@pytest.fixture(autouse=True)
def _one_blas_thread():
    """Serial and ranks at one BLAS thread (`one_blas_thread`)."""
    with one_blas_thread():
        yield


@pytest.fixture(scope='module')
def ammonia():
    warnings.simplefilter('ignore')
    mol = gto.M(atom=c3v_ammonia(), basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri')
    mf.conv_tol = 1e-12
    mf.kernel()
    nocc = mol.nelectron // 2
    X_mo, D = separable_factors(mf, mol, auxbasis='cc-pvdz-ri',
                                counts=g1(mol))[:2]
    eps = np.asarray(mf.mo_energy, float)
    gap = eps[nocc] - eps[nocc - 1]
    nu, wt = gauss_legendre_grid(24, w0=gap)
    grid = TimeFrequencyGrid.minimax_split(8, 0.5 * gap, eps[-1] - eps[0],
                                           nu, wt, with_sine=False,
                                           with_inverse=False)
    states = np.array(resolve_qp_states(QPStates(), eps, nocc,
                                        degeneracy_tol=1e-6).explicit)
    pairs = [(int(a), int(b)) for a, b in zip(states[:-1], states[1:])
             if eps[b] - eps[a] <= SOP_FIT_BLOCK_TOL]
    return dict(X=X_mo, D=D, eps=eps, nocc=nocc, grid=grid, nu=nu, wt=wt,
                mu=0.5 * (eps[nocc - 1] + eps[nocc]), states=states,
                pairs=pairs)


def solve(w, comm=None):
    route_out = {}
    qp_set_gradient(w['X'], w['D'], w['eps'], w['nocc'], w['grid'], w['nu'],
                    w['wt'], w['states'], np.zeros(len(w['states'])),
                    mu=w['mu'], residue_route='sop', route_out=route_out,
                    comm=comm)
    return route_out


def test_the_set_has_degenerate_pairs_on_the_pole_model(ammonia):
    """The gates below have pairs to share a support: at least two e pairs
    in the set, every member on the pole model."""
    assert len(ammonia['pairs']) >= 2, ammonia['pairs']
    routes = solve(ammonia)['routes']
    assert all(routes[p] == 'sop' for pair in ammonia['pairs'] for p in pair)


@pytest.mark.parametrize('nranks', [1, 2, 3])
def test_a_round_never_splits_a_block(nranks):
    """Rounds of up to `nranks` blocks: each block's positions in one round,
    every position in exactly one."""
    eps = np.array([-1.0, -0.5, -0.5 + 1e-7, 0.2, 0.3, 0.3, 0.3 + 2e-7, 0.9])
    states = np.arange(len(eps))
    rounds = pole_fit_rounds(list(range(len(eps))), states, eps, nranks)
    assert sorted(rounds) == list(range(len(eps)))
    for block in ([1, 2], [4, 5, 6]):
        assert all(rounds[si] is rounds[block[0]] for si in block)
    distinct = {id(r): r for r in rounds.values()}.values()
    assert sorted(si for r in distinct for si in r) == list(range(len(eps)))
    assert all(len(r) <= nranks * 3 for r in distinct)


@pytest.mark.parametrize('size', [1, 2, 3])
def test_degenerate_partners_share_one_support(ammonia, size):
    """Serially and over ranks, the members of each e pair carry the same
    poles and active sets: those of the fit to their contractions summed."""
    outs = ([solve(ammonia)] if size == 1 else
            run_simulated(lambda comm: solve(ammonia, comm=comm), size))
    states = [int(p) for p in ammonia['states']]
    for route_out in outs:
        supports, wcs = route_out['sop_poles'], route_out['tape'].wcs
        for a, b in ammonia['pairs']:
            sa, sb = supports[a], supports[b]
            assert np.array_equal(sa.poles, sb.poles), (a, b)
            assert sa.active is not None and sb.active is not None
            assert np.array_equal(sa.active, sb.active), (a, b)
            want = sop_from_wc(wcs[states.index(a)] + wcs[states.index(b)],
                               ammonia['nu'], ammonia['eps'],
                               ammonia['nocc'])[0]
            assert np.array_equal(sa.poles, want.poles), (a, b)
            assert np.array_equal(sa.active, want.active), (a, b)
