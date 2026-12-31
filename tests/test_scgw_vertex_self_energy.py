"""The GWGammaInf self-energy of a dressed G, static and dynamical (GW.scgw_vertex).

At a mean-field G the static vertex is the pole sum of the Casida route (`SelfEnergySolver`),
which shares no code with it. The two solvers, dense and tau, are compared with each other, the
truncations with their limits, ranks with the serial result, and the dynamical vertex with the
numbers of an independent dense pair-space program.

Run: python tests/test_scgw_vertex_self_energy.py
"""
import os
import sys
import warnings
from functools import partial

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.numerics import ScGWVertexNumerics as Settings
from src.Base.numerical_flags import collecting, gathered
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW.dyson import build_G_from_F, density_matrix_ir
from src.SingleReference.GW.scgw_sigma import calc_new_sigma
from src.SingleReference.GW.scgw_correction import (CorrectionBuild, correction_change,
                                                    three_index_from_isdf)
from src.SingleReference.GW.scgw_vertex import ScGWVertex, _natural_space, vertex_self_energy
from src.SingleReference.GW import scgw_vertex, scgw_vertex_bse, scgw_vertex_dynamic
from src.SingleReference.GW.scgw_vertex_bse import (TauBSE, l0_matsubara,
                                                    pair_space_self_energy,
                                                    pair_space_self_energy_tau, product_pivots)
from src.SingleReference.GW.self_energy import SelfEnergySolver
from src.SingleReference.GW.space_time import separable_factors
from src.SingleReference.LinearResponse.casida import CasidaSolver
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver
from tests.isdf_test_grid import TEST_GRID_LEVEL
from tests.scgw_vertex_systems import AUX, mean_field, mean_field_g, midgap, ri_tensor

DENSE = Settings(solver='dense')


class Case:
    """A mean field's G with its RI factors and RPA screening."""

    def __init__(self, name, beta, factor=3.0, fitted=False):
        self.mf = mean_field(name, fitted=fitted)
        self.B = ri_tensor(self.mf)
        self.grids, self.ir, self.G, self.G_tau = mean_field_g(self.mf, beta, factor)
        _, _, W, self.gw = calc_new_sigma(self.G, *self.grids, B=self.B, method='RI',
                                          return_all=True)
        self.W0 = 0.5 * (W[0] + W[0].T)
        self.W_iw = W - np.eye(len(self.B))

    def sigma(self, vertex=ScGWVertex(), settings=Settings(), **kw):
        kw = {'W0': self.W0, 'W_iw': self.W_iw, **kw}
        return vertex_self_energy(self.ir, self.G_tau, self.B, vertex, settings, **kw)[0]


@pytest.fixture(scope='module')
def h2():
    return Case('h2', 100.0)


@pytest.fixture(scope='module')
def h2_hot():
    return Case('h2', 50.0)


@pytest.fixture(scope='module')
def h2_fitted():
    return Case('h2', 50.0, fitted=True)


@pytest.fixture(scope='module')
def water():
    return Case('water', 300.0)


@pytest.fixture(scope='module')
def h2_isdf(h2):
    X, D, _, _ = separable_factors(h2.mf, h2.mf.mol, auxbasis=AUX,
                                   grid_accuracy=TEST_GRID_LEVEL)
    return X, D


def test_ir_pair_transforms_a_mean_field_g(h2):
    """The adapter against closed forms: both directions, tau -> beta - tau, G(beta), the
    continuation to negative times, and a resampling from more Matsubara points."""
    ir, G, G_tau = h2.ir, h2.G, h2.G_tau
    assert np.abs(ir.to_tau(G, 'fermion') - G_tau).max() < 1e-7
    assert np.abs(ir.to_matsubara(G_tau, 'fermion') - G).max() < 1e-7
    assert np.abs(-ir.at_beta(G_tau) - density_matrix_ir(G, h2.grids[0])).max() < 1e-7
    occupied = np.arange(G.shape[-1]) < 1
    assert np.abs(-ir.at_beta(G_tau) - np.diag(occupied)).max() < 1e-7
    minus = ir.tau_map(-ir.tau, 'fermion') @ G_tau.reshape(ir.ntau, -1)
    assert np.abs(minus.reshape(G_tau.shape) + ir.reflect(G_tau)).max() < 1e-9
    n = np.union1d(ir.n['fermion'], np.arange(10))
    denser = 0.5 * ir.beta * np.tensordot(
        ir.basis['fermion'].uhat(n).T @ ir._fit_tau, G_tau, axes=1)
    assert np.abs(ir.resample(n, denser, 'fermion') - G).max() < 1e-7
    assert ir.resample(ir.n['fermion'], G, 'fermion') is G


@pytest.mark.parametrize('kernel', ['static', 'bare'])
@pytest.mark.parametrize('solver', ['dense', 'tau'])
def test_static_vertex_is_the_casida_route_at_the_mean_field(water, kernel, solver):
    """BSE (or TDHF) excitations with Sigma_pp = 2 sum chi_a (chi_a - chi_b / 2) /
    (z - e_r +- Omega_S) as a pole sum at z = mu + i w_n."""
    mf, B, ir = water.mf, water.B, water.ir
    e, nocc = mf.mo_energy, mf.mol.nelectron // 2
    sigma = water.sigma(ScGWVertex(kernel=kernel), Settings(solver=solver))
    diag = np.einsum('wpp->wp', ir.to_matsubara(sigma, 'fermion'))

    lr = LinearResponseSolver(e, coeff_df=B, spin_mode='restricted')
    W0 = lr.static_screening_aux(nocc) if kernel == 'static' else np.eye(len(B))
    A, Bm = lr.build_casida_matrices(nocc, lBSE=True, W_aux=W0, triplet=False)
    omega, X, Y = CasidaSolver(A, Bm).solve(tda=False)
    se = SelfEnergySolver(e, df_coeff=B, spin_mode='restricted')
    chi_a = se.get_chi_a(nocc, X, Y)
    chi_b = se.get_chi_b_vertex(nocc, X, Y, eri_w=W0)
    z = 1j * ir.iw['fermion'] + 0.5 * (e[nocc - 1] + e[nocc])
    sign = np.where(np.arange(len(e)) < nocc, 1.0, -1.0)
    den = 1.0 / (z[:, None, None] - e[None, None, :] + sign * omega[None, :, None])
    oracle = 2.0 * np.einsum('Srp,Srp,wSr->wp', chi_a, chi_a - 0.5 * chi_b, den)
    assert np.abs(diag - oracle).max() < 1e-9


def test_correction_vanishes_with_the_vertex(h2):
    """Without the vertex the pair-space self-energy is the GW one of the scGW cycle, so the
    correction the cycle holds is the vertex alone."""
    rpa = pair_space_self_energy(h2.ir, h2.G_tau, h2.B, h2.W0, False)
    assert np.abs(h2.ir.to_matsubara(rpa, 'fermion') - h2.gw).max() < 1e-7


@pytest.mark.parametrize('vertex', [ScGWVertex(), ScGWVertex(kernel='bare'),
                                    ScGWVertex(screening='bse'), ScGWVertex(mirror=True),
                                    ScGWVertex(kernel='bare', mirror=True),
                                    ScGWVertex(screening='bse', mirror=True),
                                    ScGWVertex(parts='rung'), ScGWVertex(parts='closing')],
                         ids=repr)
def test_tau_solver_is_the_dense_one(h2, vertex):
    dense = h2.sigma(vertex, DENSE)
    assert np.abs(h2.sigma(vertex) - dense).max() < 1e-9
    if vertex != ScGWVertex():
        assert np.abs(dense - h2.sigma(settings=DENSE)).max() > 1e-7


def test_mirror_and_bse_screening_orders_in_the_interaction(h2_hot):
    """Expanded in the coupling (B -> x^1/2 B): the mirror diagrams start at third order and
    the BSE screening moves Sigma first at fourth."""
    c, n = h2_hot, h2_hot.B.shape[1]
    Bf = c.B.reshape(len(c.B), -1)
    L0 = l0_matsubara(c.ir.to_iw['boson'][0], c.G_tau, -c.ir.reflect(c.G_tau)).real
    assert L0.shape == (n * n, n * n)
    settings = Settings(solver='dense', screening_tol=1e-15)

    def change(vertex, x):
        W0 = np.linalg.inv(np.eye(len(Bf)) - 2.0 * x * Bf @ L0 @ Bf.T)
        run = partial(vertex_self_energy, c.ir, c.G_tau, np.sqrt(x) * c.B,
                      settings=settings, W0=W0)
        return np.abs(run(vertex)[0] - run(ScGWVertex())[0]).max()

    for vertex, order in ((ScGWVertex(mirror=True), 3), (ScGWVertex(screening='bse'), 4)):
        slope = np.log2(change(vertex, 0.02) / change(vertex, 0.01))
        assert abs(slope - order) < 0.15, (vertex, slope)


def test_exchange_on_the_isdf_grid_is_the_three_index_one(h2, h2_isdf):
    """An identity on the full grid; the pivoted points at the default give it back."""
    X, D = h2_isdf
    B = three_index_from_isdf(X, D)
    assert np.abs(B - np.einsum('kp,kq,kP->Ppq', X, X, D)).max() < 1e-12
    run = partial(vertex_self_energy, h2.ir, h2.G_tau, B, ScGWVertex(), W0=calc_new_sigma(
        h2.G, *h2.grids, X_mo=X, D=D, return_W0=True)[1])
    three = run(Settings())[0]
    assert np.abs(run(Settings(exchange_tol=0.0), isdf=(X, D))[0] - three).max() < 1e-10
    assert np.abs(run(Settings(), isdf=(X, D))[0] - three).max() < 1e-6
    P, L = product_pivots(X, 1e-12)
    gram = (X[P] @ X.T) ** 2
    assert np.abs(L[P] @ L.T - gram).max() < 1e-11 * np.abs(gram).max()


def test_propagated_rows_are_the_dense_propagator(h2_hot):
    c, n = h2_hot, h2_hot.B.shape[1]
    bse = TauBSE(c.ir, c.G_tau, c.B, Settings(gmres_tol=1e-12))
    bse.screen(c.W0)
    Bf = c.B.reshape(len(c.B), -1)
    K = 2.0 * Bf.T @ Bf - np.einsum('Ppq,PQ,Qrs->prqs', c.B, c.W0, c.B,
                                    optimize=True).reshape(n * n, n * n)
    z = np.random.default_rng(3).standard_normal((4, n * n))
    for m in (0, 5):
        L0 = l0_matsubara(c.ir.to_iw['boson'][m], c.G_tau, -c.ir.reflect(c.G_tau))
        L = np.linalg.solve(np.eye(n * n) - L0 @ K, L0)
        assert np.abs(bse.propagate(z, m) - z @ L).max() < 1e-9


@pytest.mark.parametrize('screening,size,trace', [
    ('bse', 2.791511945296e-02, -1.573277863469e-02),
    ('rpa', 1.904459498107e-02, -1.220978225314e-02)])
def test_dynamical_vertex_is_the_dense_program(h2_fitted, screening, size, trace):
    """max |dSigma| over the AO elements and tau, and (1/beta) sum_n Tr[dSigma G], of
    H2/cc-pVDZ (density-fitted HF) at beta = 50 against the values of an independent dense pair-space program."""
    c, settings = h2_fitted, Settings(gmres_tol=1e-12)
    dyn = (c.sigma(ScGWVertex(screening=screening, dynamic=True), settings)
           - c.sigma(ScGWVertex(screening=screening), settings))
    SC = c.mf.get_ovlp() @ c.mf.mo_coeff
    ao = np.einsum('mp,kpq,nq->kmn', SC, dyn, SC, optimize=True)
    tr = np.einsum('wij,wji->w', c.ir.to_matsubara(dyn, 'fermion'), c.G)
    total = density_matrix_ir(tr[:, None, None], c.grids[0])[0, 0]
    print(f'{screening}: max {np.abs(ao).max():.12e}, trace {total:.12e}')
    assert abs(total - trace) < 2e-6 * abs(trace)
    assert abs(np.abs(ao).max() - size) < 2e-6 * size


def test_truncations_at_their_limits(h2):
    """A window of every orbital, every row exact and the complete screened line are the
    untruncated vertex; no row and no Born rung is the closing alone; no line is static."""
    tight = partial(Settings, gmres_tol=1e-12)
    naux, n = len(h2.B), h2.B.shape[1]
    full = h2.sigma(settings=tight())
    rpa = pair_space_self_energy(h2.ir, h2.G_tau, h2.B, h2.W0, False)
    for solver in ('dense', 'tau'):
        sigma, complete = vertex_self_energy(h2.ir, h2.G_tau, h2.B, ScGWVertex(),
                                             tight(window=n, solver=solver), W0=h2.W0)
        assert not complete
        assert np.abs(sigma + rpa - full).max() < 1e-9
    small = [h2.sigma(settings=tight(window=2, pair_tol=1e-3, solver=s))
             for s in ('dense', 'tau')]
    assert np.abs(small[0] - small[1]).max() < 1e-9
    assert np.abs(h2.sigma(settings=tight(rows=naux)) - full).max() < 1e-9
    closing = h2.sigma(ScGWVertex(parts='closing'), tight())
    assert np.abs(h2.sigma(settings=tight(rows=0, rows_born=False)) - closing).max() < 1e-9
    born = h2.sigma(settings=tight(rows=0))
    assert np.abs(born - full).max() < 0.5 * np.abs(closing - full).max()
    dynamic = ScGWVertex(dynamic=True)
    whole = h2.sigma(dynamic, tight())
    assert np.abs(h2.sigma(dynamic, tight(line_rank=naux, rows=naux)) - whole).max() < 1e-9
    assert np.abs(h2.sigma(dynamic, tight(line_rank=0)) - full).max() < 1e-9


@pytest.mark.parametrize('line_rank', [None, 6])
def test_dynamical_closing_on_the_isdf_grid_is_the_three_index_one(h2, h2_isdf, line_rank):
    """The dynamical part with every exchange on the interpolation points against the one
    through the three-index tensor of the same factors. closing='grid' is asked for: the
    automatic choice goes through the tensor at this size."""
    X, D = h2_isdf
    B = three_index_from_isdf(X, D)
    _, _, W, _ = calc_new_sigma(h2.G, *h2.grids, X_mo=X, D=D, return_all=True)
    W0, W_iw = 0.5 * (W[0] + W[0].T), W - np.eye(len(B))
    settings = Settings(gmres_tol=1e-12, exchange_tol=0.0, line_rank=line_rank)

    def dynamical(isdf, closing):
        bse = TauBSE(h2.ir, h2.G_tau, B, settings, isdf)
        _, Y = pair_space_self_energy_tau(bse, W0, True)
        return scgw_vertex_dynamic.first_order_vertex(bse, W0, Y, screening='rpa', W_iw=W_iw,
                                                      closing=closing)
    tensor = dynamical(None, 'aux')
    assert np.abs(tensor).max() > 1e-4
    assert np.abs(dynamical((X, D), 'grid') - tensor).max() < 1e-8


def test_partial_line_rank_on_either_branch_of_the_rung(h2_hot, monkeypatch):
    """A screened line of 6 < 2 n vectors leaves the pole weights outside the running
    integrals; folding them into the tensor, the branch of the complete line, is the same."""
    line_rank, original, folds = 6, scgw_vertex_dynamic._rung_rows, []
    assert 0 < line_rank < len(h2_hot.B) and line_rank <= 2 * h2_hot.B.shape[1]
    run = partial(h2_hot.sigma, ScGWVertex(dynamic=True))
    settings = Settings(gmres_tol=1e-12, line_rank=line_rank)
    unfolded = run(settings)

    def folded(grid, G, B, *args, **kw):
        folds.append(len(B))
        return original(grid, G, B, *args, fold=True, **kw)
    monkeypatch.setattr(scgw_vertex_dynamic, '_rung_rows', folded)
    assert np.abs(unfolded - run(settings)).max() < 1e-9
    assert folds == [line_rank]
    assert np.abs(unfolded - run(Settings(gmres_tol=1e-12))).max() > 1e-7


def test_a_cut_through_a_degenerate_set_is_flagged(h2_hot):
    """The pi pairs of H2: rows and line_rank between the two partners, window between two equal
    occupations on either side of the gap; no flag for a cut in a gap or for no cut."""
    lam = np.linalg.eigvalsh(h2_hot.W0)
    gaps = np.diff(lam)
    inside = int(np.flatnonzero(gaps < 1e-10)[0]) + 1
    between = int(np.flatnonzero(gaps > 1e-5)[0]) + 1

    def raised(call):
        flags = []
        with collecting(flags), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            call()
        return [f['message'].split()[0] for f in gathered(flags)
                if f['flag'] == 'scgw_vertex_degenerate_cut']

    def twice():
        for _ in range(2):
            h2_hot.sigma(settings=Settings(rows=inside))
    assert raised(twice) == ['scgw_vertex.rows']            # one entry in the record
    for rows in (0, between, len(lam)):
        assert raised(lambda: h2_hot.sigma(settings=Settings(rows=rows))) == []
    dynamic = ScGWVertex(dynamic=True)
    assert raised(lambda: h2_hot.sigma(dynamic, Settings(line_rank=inside))) == [
        'scgw_vertex.line_rank']
    assert raised(lambda: h2_hot.sigma(dynamic, Settings(line_rank=between))) == []

    n = h2_hot.B.shape[1]

    def window(k, *occupied):
        occ = np.zeros(n)
        occ[:len(occupied)] = occupied
        state = {'natural': (occ, np.eye(n))}
        return raised(lambda: _natural_space(h2_hot.ir, h2_hot.G_tau, h2_hot.B, None,
                                             Settings(window=k), state))
    assert window(2, 0.97, 0.02, 0.004, 0.004) == ['scgw_vertex.window']
    assert window(1, 0.97, 0.02, 0.004, 0.004) == []
    assert window(1, 0.99, 0.98, 0.98, 0.03, 0.02) == ['scgw_vertex.window']
    assert window(n, 0.97, 0.02, 0.004, 0.004) == []


def test_a_cut_through_a_pair_that_isdf_splits_is_flagged(monkeypatch):
    """NH3 on ISDF factors: the interpolation points split the E pairs of W0 by more than
    rounding; rows between the two partners is still flagged. The call ends before the BSE."""
    case = Case('ammonia', beta=50.0)
    X, D, _, _ = separable_factors(case.mf, case.mf.mol, auxbasis=AUX, grid_accuracy='G2')
    W0 = calc_new_sigma(case.G, *case.grids, X_mo=X, D=D, return_W0=True)[1]
    W0 = 0.5 * (W0 + W0.T)
    exact, split = np.linalg.eigvalsh(case.W0), np.linalg.eigvalsh(W0)
    gap = np.diff(exact)
    pair = next(c for c in range(1, len(gap) - 1)
                if gap[c] < 1e-8 and min(gap[c - 1], gap[c + 1]) > 1e-4)
    assert 1e-8 < split[pair + 1] - split[pair] < 1e-5

    def stop(*args, **kwargs):
        raise StopIteration
    monkeypatch.setattr(scgw_vertex, 'TauBSE', stop)
    flags = []
    with collecting(flags), warnings.catch_warnings(), pytest.raises(StopIteration):
        warnings.simplefilter('ignore')
        vertex_self_energy(case.ir, case.G_tau, three_index_from_isdf(X, D), ScGWVertex(),
                           Settings(rows=pair + 1), W0=W0, isdf=(X, D))
    assert 'scgw_vertex_degenerate_cut' in [f['flag'] for f in flags]


@pytest.mark.parametrize('vertex', [ScGWVertex(), ScGWVertex(screening='bse', dynamic=True)],
                         ids=['static', 'dynamical'])
def test_ranks_give_the_serial_correction(h2_hot, vertex):
    """The collective call over three ranks, of which only the first holds the grids."""
    c = h2_hot

    def delta(comm=None):
        first = comm is None or comm.Get_rank() == 0
        return CorrectionBuild(vertex, c.grids if first else None, Settings(), 'RI',
                               B=c.B)(c.G)[0]
    serial = delta()
    ranks = run_simulated(delta, 3)
    assert all(np.array_equal(r, ranks[0]) for r in ranks)
    assert np.abs(ranks[0] - serial).max() < 1e-10


def test_change_of_a_correction_ignores_mu_in_the_gap(h2):
    """Delta of one G described from two chemical potentials in the gap: different values at
    fixed i.omega, the same function of the physical energy."""
    dmu = 0.02
    e = np.diag(h2.mf.mo_energy - midgap(h2.mf))
    correction = CorrectionBuild(ScGWVertex(), h2.grids, Settings(), 'RI', B=h2.B)
    old = correction(h2.G)[0]
    new = correction(build_G_from_F(dmu, h2.ir.iw['fermion'], np.zeros_like(h2.G), e))[0]
    assert np.abs(new - old).max() > 1e-5
    assert correction_change(h2.ir, new, old, dmu) < 1e-7


def test_warm_start_changes_nothing(h2):
    state = {}
    vertex = ScGWVertex(screening='bse', dynamic=True)
    cold = h2.sigma(vertex, state=state)
    assert np.abs(h2.sigma(vertex, state=state) - cold).max() < 1e-8


def test_shortfalls_are_flagged(h2, monkeypatch):
    monkeypatch.setattr(scgw_vertex_bse, 'SCGW_VERTEX_GMRES_RESTART', 2)
    monkeypatch.setattr(scgw_vertex_bse, 'SCGW_VERTEX_GMRES_RESTARTS', 1)
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        h2.sigma(ScGWVertex(screening='bse'), Settings(solver='dense', screening_max_cycle=1))
        h2.sigma()
    assert {f['flag'] for f in flags} == {'scgw_bse_screening_unconverged',
                                          'scgw_vertex_gmres_unconverged'}


def test_meaningless_combinations_are_refused(h2):
    for bad in ({'kernel': 'bare', 'dynamic': True}, {'kernel': 'bare', 'screening': 'bse'},
                {'parts': 'rung', 'mirror': True}, {'dynamic': True, 'mirror': True},
                {'kernel': 'other'}):
        with pytest.raises(ValueError):
            ScGWVertex(**bad)
    for vertex, settings in ((ScGWVertex(dynamic=True), {'solver': 'dense'}),
                             (ScGWVertex(dynamic=True), {'window': 2}),
                             (ScGWVertex(mirror=True), {'rows': 0.5}),
                             (ScGWVertex(), {'line_rank': 3}),
                             (ScGWVertex(dynamic=True), {'line_rank': len(h2.B) + 1})):
        with pytest.raises(ValueError):
            h2.sigma(vertex, Settings(**settings))
    for bad in ({'solver': 'direct'}, {'rows': 1.5}, {'window': 0}, {'max_builds': 0},
                {'gmres_tol': 0.0}, {'quad_ratio': 1.0}):
        with pytest.raises(ValueError):
            Settings(**bad)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
