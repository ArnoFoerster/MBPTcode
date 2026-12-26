"""The mean-field skeleton derivatives in fixed tiles over the ranks
(`src/gradients/skeleton_tiles.py`), on water, ethylene and formaldehyde/cc-pVDZ
(C1-distorted, so no force component cancels by symmetry), PBE0 and
LRC-wPBEh, on density-fitted (cc-pVDZ-JKFIT) and ISDF-K (cc-pVDZ-RI)
references, at 1, 2, 3 and 8 simulated ranks:

  * the fitted Fock skeleton (`fock_partial_skeleton_df`) is the
    whole-tensor contraction to `ISDF_GRADIENT_FLOOR`: the tiles contract
    (mn|P) in another order and the exchange solves against the metric's
    Cholesky factor tile by tile where the whole form solves against the
    metric at once (an ill-conditioned metric:
    tests/test_fitted_exchange_conditioning.py);
  * the Coulomb half alone, contracted with its two factors, is the whole
    contraction too, and the Coulomb energy's skeleton it makes beside itself
    on request is `fitted_energy_skeleton`'s, at 1 and 3 ranks;
  * over the ranks every rank holds the serial skeleton to a few ulp: every
    tile's (natm, 3) addend added in tile order (`ordered_sum`);
  * planted: a rank dropping one of its tiles, a rank counting one twice --
    both break the bits and move the skeleton past the floor;
  * the interpolated exchange skeleton on the row fit is the same to a few
    ulp at every rank count, one rank included, for the mean-field force, the
    folded Fock partial and the Sigma_x - v_xc channels; planted, a rank
    skipping one streamed column tile moves it;
  * one sweep over several of them, some added up and some apart, makes the
    seeds each makes in a sweep of its own, added;
  * on water, where the pair screen keeps every pair, the row realization
    is the replicated one to the floor; on ethylene, where it drops 70, both
    are the derivative of the ISDF-K SCF energy, since both realize the
    SCF's estimator (the Gram matrix over every product pair): the rows to
    `FD_BAR` of a Richardson central difference, the whole form within
    FIT_REALIZATION_FORCE_TOL of the rows and of the difference beyond the
    rows' bar, two realizations of the one fit (measured 3.5e-12 apart, both
    9.0e-10 and 4.2e-10 from the difference; a 1e-6 relative defect of the
    whole form's D_bar puts them 3.4e-7 apart);
  * on a distributed ISDF-K SCF the skeleton reuses the SCF's own tiles
    (the refit at the same tiles to a few ulp) and never builds the whole
    ISDFJK;
  * no rank binds a (nao, nao, naux) array or one whole along the grid twice
    in any frame of either kernel (the `HeldCensus` of
    tests/test_mpi_routes.py), and the census finds both in the whole forms;
  * on a shape-sensitive BLAS (tests/test_force_serial_shaped.py's
    stand-in, a subprocess) the row kernel stays the same to a few ulp
    across rank counts and every fitted partial its own addends' sum; a
    rank-shaped product (planted) moves the bits.
"""
import importlib
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.df import incore

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.gradients import skeleton_tiles  # noqa: E402
from src.Base.factorization import separable_ri  # noqa: E402
from src.Base.numerics.constants import (FIT_REALIZATION_FORCE_TOL,  # noqa: E402
                                         ISDF_GRADIENT_FLOOR)
from src.Base.factorization.distributed_df import distributed_mean_field  # noqa: E402
from src.Base.factorization.distributed_isdf_jk import distributed_isdf_jk  # noqa: E402
from src.Base.factorization.isdf_jk import isdf_grid
from src.gradients.isdf_mean_field import isdf_jk_with_force  # noqa: E402
from src.Base.numerics.numerics import Numerics
from src.Base.factorization.separable_ri import RowFit, screened_layout  # noqa: E402
from src.gradients.isdf_fit_adjoint import RowFitAdjoint  # noqa: E402
from src.gradients.skeleton_tiles import (ExchangeRequest,  # noqa: E402
                                          FittedFockSkeleton,
                                          fitted_energy_skeleton,
                                          fitted_fock_skeleton,
                                          isdf_exchange_rows,
                                          isdf_exchange_seeds,
                                          isdf_exchange_sweep)
from src.Base.utils.parallel.mpi_grid import current_comm, distributed
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.isdf_derivatives import (isdf_exchange_skeleton, isdf_scf_handle,
                                            three_centre_adjoint)
from src.gradients.isdf_adjoint_pieces import two_centre_adjoint
from src.gradients.mean_field_response import (  # noqa: E402
    exchange_channel_skeleton, fock_partial_skeleton_df)
from src.gradients.isdf_mean_field import isdf_mean_field_gradient  # noqa
from src.Base.pyscf.pyscf_interface import auxmol_of, exchange_channels  # noqa: E402
from tests import test_force_serial_shaped as shaped  # noqa: E402
from tests.test_mpi_routes import HeldCensus  # noqa: E402
from tests.isdf_test_grid import g1
from tests.pins import RECORDING_BLAS, assert_same, isdf_gradient_bar, matches  # noqa: E402

GEOMS = {
    'water': 'O 0 0 0.1173; H 0 0.7872 -0.4692; H 0 -0.7572 -0.4492',
    'ethylene': ('C 0.02 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; '
                 'H 0 -0.9589 1.2321; H 0.03 0.9289 -1.2321; '
                 'H 0 -0.9289 -1.2021'),
    'formaldehyde': ('C 0 0 -0.5296; O 0 0.02 0.6763; H 0 0.9357 -1.1172; '
                     'H 0.02 -0.9557 -1.1172'),
}
XCS = ('pbe0', 'lrc-wpbeh')
SIZES = (2, 3, 8)
DF_AUX = 'cc-pvdz-jkfit'
ISDF_AUX = 'cc-pvdz-ri'
#: The row tile edge of the kernel gates: water's 444 points in 7 tiles.
ROW_BLOCK = 64
#: Central-difference steps (Bohr) of the Richardson gate.
FD_STEPS = (1e-3, 2e-3)
#: What the row realization may miss a Richardson difference of the ISDF-K
#: SCF energy by (Ha/Bohr).
FD_BAR = 5e-9
#: The row fit's working-set cap in the census (GB): one AO shell per block
#: of its three-centre pass, so a block is a small part of the AO range as on
#: a large system.
CENSUS_BLOCK_GB = 1e-4
#: The mean fields, converged once per case: {key: (mo_coeff, mo_occ, e)}.
SCF_ARRAYS = {}


def molecule(name, coords=None):
    """`name`/cc-pVDZ, at `coords` (Bohr) where given."""
    mol = gto.M(atom=GEOMS[name], basis='cc-pvdz', verbose=0, max_memory=8000)
    if coords is not None:
        mol.set_geom_(coords, unit='Bohr')
    return mol


def unrun(name, xc, route, coords=None):
    """A fresh, unconverged mean field: its own molecule and fit objects."""
    mol = molecule(name, coords)
    base = dft.RKS(mol, xc=xc) if xc != 'hf' else scf.RHF(mol)
    mf = (base.density_fit(auxbasis=DF_AUX) if route == 'df'
          else isdf_jk_with_force(base, auxbasis=ISDF_AUX, counts=g1(base)))
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 200
    return mf


def mean_field(name, xc, route):
    """A fresh mean field object holding the case's one converged SCF."""
    key = (name, xc, route)
    if key not in SCF_ARRAYS:
        mf = unrun(name, xc, route)
        mf.kernel()
        SCF_ARRAYS[key] = (mf.mo_coeff, mf.mo_occ, mf.mo_energy, mf.e_tot)
    mf = unrun(name, xc, route)
    mf.mo_coeff, mf.mo_occ, mf.mo_energy, mf.e_tot = SCF_ARRAYS[key]
    mf.converged = True
    return mf


def partial_of(mf, seed=7):
    """A symmetric MO partial, the stand-in of a relaxed density."""
    n = mf.mo_coeff.shape[1]
    r = np.random.default_rng(seed).standard_normal((n, n))
    return 0.5 * (r + r.T) / n


def channels_of(mf):
    """(the reference's channels, the Sigma_x - v_xc ones)."""
    chan = exchange_channels(mf)
    return chan, [(0.0, 1.0)] + [(o, -w) for o, w in chan]


def whole_fitted_skeleton(mf, auxmol, gamma, channels, coulomb=True):
    """The fitted skeleton on the whole (nao, nao, naux) tensors: the
    untiled reference contraction."""
    mol, C = mf.mol, mf.mo_coeff
    g = C @ (0.5 * (gamma + gamma.T)) @ C.T
    D = mf.make_rdm1()
    nao, naux = mol.nao_nr(), auxmol.nao_nr()
    J = incore.aux_e2(mol, auxmol, intor='int3c2e',
                      aosym='s1').reshape(nao, nao, naux)
    V = auxmol.intor('int2c2e', aosym='s1')
    grad = np.zeros((mol.natm, 3))
    if coulomb:
        Va = np.linalg.solve(V, np.einsum('ab,abP->P', g, J))
        Vb = np.linalg.solve(V, np.einsum('ab,abP->P', D, J))
        grad += three_centre_adjoint(mol, auxmol, g[:, :, None] * Vb
                                     + D[:, :, None] * Va)
        grad += two_centre_adjoint(auxmol, -np.outer(Va, Vb))
    for omega, weight in channels:
        if weight == 0.0:
            continue
        if omega != 0.0:
            grad += exchange_channel_skeleton(mf, g, D, omega, weight)
            continue
        K = np.linalg.solve(V, J.reshape(-1, naux).T).reshape(naux, nao, nao)
        GK = np.einsum('ab,Pbc,cd->Pad', g, K, D, optimize=True)
        # Vinv T Vinv, T_PQ = tr[g J^P D J^Q]
        VTV = np.einsum('Pad,Qda->PQ', GK, K, optimize=True)
        grad += weight * (three_centre_adjoint(mol, auxmol,
                                               -GK.transpose(1, 2, 0))
                          + two_centre_adjoint(auxmol, 0.5 * VTV))
    return grad


def fitted_addends(mf, gamma, channels, coulomb=True):
    """(one-rank skeleton, its tiles' (natm, 3) addends, the tile count) of
    `fitted_fock_skeleton` for the Fock partial `gamma`."""
    C, occ = mf.mo_coeff, mf.mo_occ
    g = C @ (0.5 * (gamma + gamma.T)) @ C.T
    full = sum(w for o, w in channels if o == 0.0)
    Cd = C[:, occ > 0] * np.sqrt(occ[occ > 0])
    args = (mf.mol, auxmol_of(mf), g, mf.make_rdm1())
    kw = dict(occ=Cd if full else None, coulomb=coulomb, exchange=full)
    sk = FittedFockSkeleton(*args, **kw)
    sk.prepare(range(len(sk.tiles)), None)
    addends = [sk.addend(t) for t in range(len(sk.tiles))]
    return fitted_fock_skeleton(*args, comm=None, **kw), addends, len(addends)


def fitted_over_ranks(case, size, plant=None):
    """Every rank's skeleton of the Fock partial of `case`, and the one
    rank's."""
    name, xc = case

    def rank(comm):
        mf = mean_field(name, xc, 'df')
        chan, _ = channels_of(mf)
        return fock_partial_skeleton_df(mf, auxmol_of(mf), partial_of(mf),
                                        0, channels=chan)

    if plant is None:
        return run_simulated(rank, size)
    original = FittedFockSkeleton.addend

    def planted(self, t):
        # rank 1's first tile dropped from its partial, or counted twice
        out = original(self, t)
        comm = current_comm()
        if comm is not None and comm.Get_rank() == 1 and t == 1:
            return 0.0 * out if plant == 'dropped' else 2.0 * out
        return out

    FittedFockSkeleton.addend = planted
    try:
        return run_simulated(rank, size)
    finally:
        FittedFockSkeleton.addend = original


def fitted_distances(case, size, plant=None):
    """(worst |distributed - one rank|, every rank the serial skeleton to a
    few ulp)."""
    name, xc = case
    mf = mean_field(name, xc, 'df')
    chan, _ = channels_of(mf)
    whole, _, _ = fitted_addends(mf, partial_of(mf), chan)
    with distributed(None):
        serial = fock_partial_skeleton_df(mf, auxmol_of(mf), partial_of(mf),
                                          0, channels=chan)
    res = fitted_over_ranks(case, size, plant)
    # the four-centre long-range channel rides beside the reduction
    four = sum((exchange_channel_skeleton(
        mf, mf.mo_coeff @ partial_of(mf) @ mf.mo_coeff.T, mf.make_rdm1(),
        o, w) for o, w in chan if o != 0.0), np.zeros_like(whole))
    one = whole + four
    worst = max(float(np.abs(g - one).max()) for g in res)
    same = all(matches(g, serial, RECORDING_BLAS, quantity='gradient')
               for g in res)
    return worst, same


CASES = [(name, xc) for name in GEOMS for xc in XCS]


@pytest.mark.parametrize('case', CASES, ids=['-'.join(c) for c in CASES])
def test_fitted_skeleton_is_the_whole_contraction(case):
    name, xc = case
    mf = mean_field(name, xc, 'df')
    auxmol, gamma = auxmol_of(mf), partial_of(mf)
    chan, delta = channels_of(mf)
    for label, kw in (('fock', dict(channels=chan)),
                      ('xc', dict(channels=delta, coulomb=False))):
        got = fock_partial_skeleton_df(mf, auxmol, gamma, 0, **kw)
        ref = whole_fitted_skeleton(mf, auxmol, gamma, **kw)
        d = float(np.abs(got - ref).max())
        print(f'{name} {xc} {label}: |tiled - whole| {d:.2e} of '
              f'{np.abs(ref).max():.2e}')
        assert d <= isdf_gradient_bar(), (label, d)


@pytest.mark.parametrize('size', (1, 3))
def test_the_coulomb_half_and_the_coulomb_energy_from_one_pass(size):
    """The Coulomb half alone is the whole-tensor contraction. Asked for the
    Coulomb energy's skeleton as well, the pass returns the same half, and
    beside it the skeleton `fitted_energy_skeleton` makes in a pass of its
    own; without a Coulomb half the energy's is refused."""
    def rank(comm):
        mf = mean_field('ethylene', 'pbe0', 'df')
        mol, aux, D = mf.mol, auxmol_of(mf), np.asarray(mf.make_rdm1())
        g = mf.mo_coeff @ partial_of(mf) @ mf.mo_coeff.T
        return (fitted_fock_skeleton(mol, aux, g, D),
                *fitted_fock_skeleton(mol, aux, g, D, coulomb_energy=True),
                fitted_energy_skeleton(mol, aux, D))

    mf = mean_field('ethylene', 'pbe0', 'df')
    whole = whole_fitted_skeleton(mf, auxmol_of(mf), partial_of(mf), ())
    for alone, half, energy, own in run_simulated(rank, size):
        assert np.abs(own).max() > 1e-3 and np.abs(alone).max() > 1e-3
        assert np.abs(alone - whole).max() <= isdf_gradient_bar()
        assert_same(half, alone, quantity='gradient', label='Coulomb half')
        assert_same(energy, own, quantity='gradient', label='Coulomb energy')
    with pytest.raises(ValueError, match='rides the Coulomb half'):
        FittedFockSkeleton(mf.mol, auxmol_of(mf), np.eye(1), np.eye(1),
                           coulomb=False, coulomb_energy=True)


@pytest.mark.parametrize('size', SIZES)
def test_fitted_skeleton_over_ranks(size):
    for case in CASES:
        worst, same = fitted_distances(case, size)
        print(f'{size} ranks {case}: |d| {worst:.2e}, every rank the serial '
              f'skeleton to a few ulp: {same}')
        assert same, f'{case}: a rank holds another skeleton than the serial'
        assert worst <= isdf_gradient_bar(), (case, worst)


@pytest.mark.parametrize('plant', ('dropped', 'doubled'))
def test_fitted_skeleton_planted_tiles_fail(plant):
    worst, same = fitted_distances(('ethylene', 'pbe0'), 3, plant)
    print(f'{plant}: |d| {worst:.2e}, the serial skeleton {same}')
    assert not same
    assert worst > ISDF_GRADIENT_FLOOR


def row_densities(mf):
    """The three exchange skeletons of an ISDF-K chain, as (dm, dm_other,
    prefactor, channels): the mean-field force, the folded Fock partial and
    the Sigma_x - v_xc correction."""
    C, D = mf.mo_coeff, mf.make_rdm1()
    chan, delta = channels_of(mf)
    g = C @ partial_of(mf) @ C.T
    w = np.diag(np.linspace(-1.0, 1.0, C.shape[1]))
    return {'mean field': (D, None, 1.0, chan),
            'fock partial': (g, D, 2.0, chan),
            'sigma_x - v_xc': (C @ w @ C.T, D, 2.0, delta)}


def rows_kernel(mf, dm, dm_other, prefactor, channels, block=ROW_BLOCK,
                numerics=None):
    """`isdf_exchange_rows` on the mean field's grid at `block`, flattened;
    `numerics` the fit's (its working set, `LayoutNumerics.fit_gb`)."""
    wd = mf.with_df
    if not wd._built:
        wd.build()
    layout = screened_layout(mf.mol, wd.coords, block=block)
    centre, points, _ = isdf_exchange_rows(
        mf.mol, auxmol_of(mf), wd.coords, layout, dm, dm_other=dm_other,
        prefactor=prefactor, channels=channels, block=block,
        numerics=numerics)
    return np.concatenate([centre.ravel(), points.ravel()])


@pytest.mark.parametrize('size', SIZES)
def test_row_exchange_skeleton_is_bitwise_over_ranks(size):
    for name in GEOMS:
        for xc in XCS:
            mf = mean_field(name, xc, 'isdf')
            one = {k: rows_kernel(mf, *v) for k, v in row_densities(mf).items()}

            def rank(comm):
                mine = mean_field(name, xc, 'isdf')
                return {k: rows_kernel(mine, *v)
                        for k, v in row_densities(mine).items()}

            res = run_simulated(rank, size)
            for k in one:
                ok = all(matches(r[k], one[k], RECORDING_BLAS,
                                 quantity='gradient') for r in res)
                assert ok, (f'{size} ranks {name} {xc} {k}: not the one-rank '
                            'numbers to a few ulp')


@pytest.mark.parametrize('size', (1, 3))
@pytest.mark.parametrize('xc', XCS)
def test_one_sweep_makes_every_requests_own_seeds(xc, size):
    """One sweep of three targets -- the two skeletons of an excitation force
    added, the mean field's apart, and a target of two requests that share
    neither density nor prefactor -- against each request swept alone and
    added: the seeds and the attenuated metrics' forces to 1e-11 of the
    largest element. The products per tile pair it plans for the first two
    targets are counted, those with X and those with M^T: five and three for
    a global hybrid, seven and five for two operators, where the three sweeps
    make ten and six."""
    def requests(mf):
        asked = {k: ExchangeRequest(*v) for k, v in row_densities(mf).items()}
        fock, static = asked['fock partial'], asked['sigma_x - v_xc']
        return [[static, fock], [asked['mean field']],
                [ExchangeRequest(fock.dm, static.dm, -4.0, ((0.0, 1.0),)),
                 asked['mean field']]]

    def rank(comm):
        mf = mean_field('water', xc, 'isdf')
        wd = mf.with_df
        if not wd._built:
            wd.build()
        args = (mf.mol, auxmol_of(mf), wd.coords,
                screened_layout(mf.mol, wd.coords, block=ROW_BLOCK))
        targets = requests(mf)
        swept, _ = isdf_exchange_sweep(*args, targets, block=ROW_BLOCK)
        gaps = []
        for target, (seeds, centre) in zip(targets, swept):
            alone = [isdf_exchange_seeds(*args, *r, block=ROW_BLOCK)
                     for r in target]
            pairs = [(centre, sum(c for _, c, _ in alone))]
            for t in seeds.mt_bar:
                pairs += [(seeds.mt_bar[t], sum(s.mt_bar[t] for s, _, _ in alone)),
                          (seeds.x_bar_ao[t],
                           sum(s.x_bar_ao[t] for s, _, _ in alone))]
            if comm is None or comm.Get_rank() == 0:
                pairs.append((seeds.metric_bar,
                              sum(s.metric_bar for s, _, _ in alone)))
            else:
                assert seeds.metric_bar is None
            gaps.append(max(float(np.abs(a - b).max()
                                  / max(np.abs(b).max(), 1e-3))
                            for a, b in pairs))
        return gaps

    for gaps in run_simulated(rank, size):
        print(f'{xc}, {size} ranks: one sweep against each alone {gaps}')
        assert max(gaps) <= 1e-11, gaps
    plan = skeleton_tiles._SweepPlan(requests(mean_field('water', xc, 'isdf'))[:2])
    operators = len(channels_of(mean_field('water', xc, 'isdf'))[0])
    # X: one W per density, one product per density and target it meets;
    # M^T: one Z per interaction, one product per interaction of a target
    on_x = len(plan.densities) + sum(len(s) for s in plan.sides)
    on_m = len(plan.interactions) + sum(len(p) for p in plan.products)
    assert (on_x, on_m) == {1: (5, 3), 2: (7, 5)}[operators]


def test_row_exchange_skeleton_planted_tile_fails():
    mf = mean_field('water', 'pbe0', 'isdf')
    dm, other, p, chan = row_densities(mf)['fock partial']
    one = rows_kernel(mf, dm, other, p, chan)
    original = skeleton_tiles.broadcast_rows
    seen = {}

    def planted(a, root, comm):
        out = original(a, root, comm)
        rank = 0 if comm is None else comm.Get_rank()
        count = seen[rank] = seen.get(rank, 0) + 1
        if rank == 1 and count == 3:
            out[...] = 0.0
        return out

    def rank(comm):
        return rows_kernel(mean_field('water', 'pbe0', 'isdf'), dm, other, p,
                           chan)

    skeleton_tiles.broadcast_rows = planted
    try:
        res = run_simulated(rank, 3)
    finally:
        skeleton_tiles.broadcast_rows = original
    assert not all(np.array_equal(r, one) for r in res)


def test_rows_is_replicated_where_every_pair_is_kept():
    mf = mean_field('water', 'pbe0', 'isdf')
    wd = mf.with_df
    wd.build()
    layout = separable_ri.fit_test_set_layout(mf.mol, wd.coords)
    assert len(layout[0]) == mf.mol.nao_nr() ** 2
    rows = isdf_mean_field_gradient(mf, fit='rows')
    whole = isdf_mean_field_gradient(mf, fit='replicated')
    d = float(np.abs(rows - whole).max())
    print(f'water PBE0 mean-field force, rows - replicated {d:.2e}')
    assert d <= isdf_gradient_bar()


def test_the_distributed_screen_is_the_whole_screen():
    for name in GEOMS:
        mf = mean_field(name, 'pbe0', 'isdf')
        mf.with_df.build()
        crd = mf.with_df.coords
        whole = separable_ri.fit_test_set_layout(mf.mol, crd)
        for size in (1, 3):
            got = run_simulated(
                lambda comm: screened_layout(mf.mol, crd, block=ROW_BLOCK),
                size)
            assert all(all(np.array_equal(a, b) for a, b in zip(g, whole))
                       for g in got), (name, size)


def test_both_skeletons_are_the_scf_energys_derivative():
    """Richardson central difference of the ISDF-K SCF energy of ethylene
    PBE0 against both realizations' mean-field force, at a carbon z and a
    hydrogen y: the row realization to `FD_BAR`, the whole form within
    FIT_REALIZATION_FORCE_TOL of the rows and of that bar."""
    mol0 = molecule('ethylene')
    R0 = mol0.atom_coords()
    mf = unrun('ethylene', 'pbe0', 'isdf')
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    mf.kernel()
    grad = {fit: isdf_mean_field_gradient(mf, fit=fit)
            for fit in ('rows', 'replicated')}
    apart = float(np.abs(grad['rows'] - grad['replicated']).max())
    print(f'rows - replicated {apart:.2e} = '
          f'{apart / FIT_REALIZATION_FORCE_TOL:.3f} of '
          f'FIT_REALIZATION_FORCE_TOL {FIT_REALIZATION_FORCE_TOL:.0e}')
    assert apart <= FIT_REALIZATION_FORCE_TOL
    for atom, x in ((0, 2), (2, 1)):
        diff = {}
        for h in FD_STEPS:
            e = []
            for s in (1, -1):
                R = R0.copy()
                R[atom, x] += s * h
                m = unrun('ethylene', 'pbe0', 'isdf', coords=R)
                m.conv_tol, m.conv_tol_grad = 1e-13, 1e-10
                e.append(m.kernel())
            diff[h] = (e[0] - e[1]) / (2 * h)
        fd = (4 * diff[FD_STEPS[0]] - diff[FD_STEPS[1]]) / 3
        miss = {fit: float(g[atom, x] - fd) for fit, g in grad.items()}
        print(f'atom {atom} x{x}: rows - fd {miss["rows"]:+.2e}, '
              f'replicated - fd {miss["replicated"]:+.2e}')
        assert abs(miss['rows']) <= FD_BAR
        assert abs(miss['replicated']) <= FD_BAR + FIT_REALIZATION_FORCE_TOL


@pytest.mark.parametrize('size', (2, 3))
def test_the_distributed_scf_tiles_are_reused(size):
    """On a distributed ISDF-K SCF (tiles of ROW_BLOCK points) the mean
    field's exchange skeleton takes the SCF's own M^T and collocation tiles,
    the row fit rebuilt at those tiles to a few ulp, and the whole ISDFJK is
    never built."""
    def rank(comm):
        mf = unrun('water', 'lrc-wpbeh', 'isdf')
        distributed_isdf_jk(mf, comm, tile=ROW_BLOCK)
        distributed_mean_field(mf)
        handle = isdf_scf_handle(mf)
        dm, _, _, chan = row_densities(mf)['mean field']
        force = isdf_exchange_skeleton(mf, dm=dm, channels=chan)
        wd = mf.with_df
        crd = isdf_grid(mf.mol, counts=wd.counts, radii=wd.radii,
                        auxbasis=wd.auxbasis, n_start=wd.n_start)
        layout = screened_layout(mf.mol, crd, block=ROW_BLOCK)
        runs = []
        for mt, X in ((handle.MT, handle.X), (None, None)):
            centre, points, _ = isdf_exchange_rows(
                mf.mol, auxmol_of(mf), crd, layout, dm, channels=chan,
                mt=mt, X=X, block=ROW_BLOCK)
            runs.append(np.concatenate([centre.ravel(), points.ravel()]))
        return (force, wd._built,
                matches(handle.coords, crd, RECORDING_BLAS, unit='1',
                        quantity='root'),
                matches(*runs, RECORDING_BLAS, quantity='gradient'))

    res = run_simulated(rank, size)
    for r in res:
        # each rank assembles its own force: rank 0's to a few ulp
        assert_same(r[0], res[0][0], quantity='gradient', label='rank force')
    assert not any(r[1] for r in res), 'the whole ISDFJK was built'
    assert all(r[2] for r in res), "the SCF's points are not the grid's"
    assert all(r[3] for r in res), "the SCF's tiles are not the refit's"


class SkeletonCensus(HeldCensus):
    """`HeldCensus` flagging the skeletons' whole shapes: any array whole
    along the grid twice, and any whose axes hold (nao, nao, naux)."""

    def visit(self, obj, found, depth=0):
        if depth < 3 and isinstance(obj, (FittedFockSkeleton, RowFit,
                                          RowFitAdjoint)):
            return super().visit(vars(obj), found, depth + 1)
        return super().visit(obj, found, depth)

    def kind(self, a):
        shape = a.shape
        if self.M and sum(n == self.M for n in shape) >= 2:
            return 'grid square'
        three = sorted((self.nao, self.nao, self.naux))
        if a.ndim >= 3 and sorted(shape[-3:]) == three:
            return 'three-index'
        if a.ndim == 2 and sorted(shape) == sorted((self.nao ** 2, self.naux)):
            return 'three-index'
        return None


def census_of(fn, root, M, naux, nao):
    """The census of fn() traced from `root`'s frame down."""
    census = SkeletonCensus(root, M, naux, nao)
    census.trace(fn)
    return census


@pytest.mark.parametrize('size', (1, 3))
def test_no_rank_holds_a_whole_skeleton_array(size):
    def rank(comm):
        out = {}
        mf = mean_field('water', 'pbe0', 'df')
        aux = auxmol_of(mf)
        chan, _ = channels_of(mf)
        dims = (0, aux.nao_nr(), mf.mol.nao_nr())
        out['fitted'] = census_of(
            lambda: fock_partial_skeleton_df(mf, aux, partial_of(mf), 0,
                                             channels=chan),
            fitted_fock_skeleton.__code__, *dims)
        out['fitted, whole'] = census_of(
            lambda: whole_fitted_skeleton(mf, aux, partial_of(mf), chan),
            whole_fitted_skeleton.__code__, *dims)
        mi = mean_field('water', 'pbe0', 'isdf')
        mi.with_df.build()
        dims = (len(mi.with_df.coords), auxmol_of(mi).nao_nr(),
                mi.mol.nao_nr())
        dm, other, p, chan = row_densities(mi)['fock partial']
        # one shell per block of the fit, so water's AO range is not one block
        out['rows'] = census_of(
            lambda: rows_kernel(mi, dm, other, p, chan,
                                numerics=Numerics(
                                    layout={'fit_gb': CENSUS_BLOCK_GB})),
            isdf_exchange_rows.__code__, *dims)
        out['rows, whole'] = census_of(
            lambda: isdf_exchange_skeleton(mi, dm=dm, dm_other=other,
                                           prefactor=p, channels=chan,
                                           fit='replicated'),
            isdf_exchange_skeleton.__code__, *dims)
        return {k: (sorted(c.flags), c.bytes) for k, c in out.items()}

    res = run_simulated(rank, size)
    for r, got in enumerate(res):
        print(f'rank {r}: ' + ', '.join(f'{k} {f} {b / 1e6:.1f} MB'
                                        for k, (f, b) in got.items()))
        assert got['fitted'][0] == [] and got['rows'][0] == [], (r, got)
        assert 'three-index' in got['fitted, whole'][0]
        assert 'grid square' in got['rows, whole'][0]
        assert 'three-index' in got['rows, whole'][0]


def rank_shaped_fit(row_fit):
    """`row_fit` whose M^T tiles pass through one product over all of this
    rank's tiles stacked, on the shape-sensitive BLAS: a GEMM whose shape is
    the rank's share, which the row kernel must not contain."""
    def fit(*args, **kwargs):
        out = row_fit(*args, **kwargs)
        if out.mt:
            order = sorted(out.mt)
            stacked = shaped.shape_mm(np.vstack([out.mt[t] for t in order]),
                                      np.eye(out.mt[order[0]].shape[1]))
            at = 0
            for t in order:
                n = len(out.mt[t])
                out.mt[t] = np.ascontiguousarray(stacked[at:at + n])
                at += n
        return out
    return fit


def shape_main(size, plant=False):
    """In a fresh interpreter: src imported on the shape-sensitive BLAS, the
    row kernel and the fitted skeleton's partials at one and `size` ranks;
    `plant` routes the row fit's M^T through a rank-shaped product."""
    shaped.import_src_on_the_shape_sensitive_blas()
    sim = importlib.import_module('src.Base.utils.parallel.simulated_comm')
    tiles = importlib.import_module('src.gradients.skeleton_tiles')
    sep = importlib.import_module('src.Base.factorization.separable_ri')
    if plant:
        tiles.row_fit = rank_shaped_fit(tiles.row_fit)
    ref = mean_field('ethylene', 'lrc-wpbeh', 'isdf')
    ref.with_df.build()
    crd, aux = ref.with_df.coords, auxmol_of(ref)
    dm, other, p, chan = row_densities(ref)['fock partial']
    dmf = mean_field('ethylene', 'pbe0', 'df')
    daux = auxmol_of(dmf)
    C, occ = dmf.mo_coeff, dmf.mo_occ
    g = C @ partial_of(dmf) @ C.T
    Cd = C[:, occ > 0] * np.sqrt(occ[occ > 0])
    full = sum(w for o, w in channels_of(dmf)[0] if o == 0.0)

    def rank(comm):
        layout = sep.screened_layout(ref.mol, crd, block=ROW_BLOCK)
        centre, points, _ = tiles.isdf_exchange_rows(
            ref.mol, aux, crd, layout, dm, dm_other=other, prefactor=p,
            channels=chan, block=ROW_BLOCK)
        size_, r = (1, 0) if comm is None else (comm.Get_size(),
                                                comm.Get_rank())
        sk = tiles.FittedFockSkeleton(dmf.mol, daux, g, dmf.make_rdm1(),
                                      occ=Cd, exchange=full)
        mine = [int(t) for t in tiles.partition(len(sk.tiles), r, size_)]
        sk.prepare(mine, comm)
        partial = np.zeros((dmf.mol.natm, 3))
        for t in mine:
            partial += sk.addend(t)
        return np.concatenate([centre.ravel(), points.ravel()]), partial, mine

    one = sim.run_simulated(rank, 1)[0]
    sk = tiles.FittedFockSkeleton(dmf.mol, daux, g, dmf.make_rdm1(), occ=Cd,
                                  exchange=full)
    sk.prepare(range(len(sk.tiles)), None)
    addends = [sk.addend(t) for t in range(len(sk.tiles))]
    res = sim.run_simulated(rank, size)
    partial_ok = []
    for got, partial, mine in res:
        want = np.zeros_like(partial)
        for t in mine:
            want += addends[t]
        partial_ok.append(matches(partial, want, RECORDING_BLAS,
                                  quantity='gradient'))
    return {'perturbed': shaped.SHAPE_STATE['perturbed'],
            'rows same': all(matches(r[0], one[0], RECORDING_BLAS,
                                     quantity='gradient') for r in res),
            'rows bitwise': all(np.array_equal(r[0], one[0]) for r in res),
            'partials': partial_ok}


def shape_run(size, plant=False):
    """`shape_main(size, plant)` in a fresh interpreter, its verdict."""
    env = dict(os.environ, MPI4PY_RC_INITIALIZE='0',
               PYTHONPATH=os.pathsep.join(
                   [str(REPO)] + [p for p in [os.environ.get('PYTHONPATH')]
                                  if p]))
    out = subprocess.run([sys.executable, os.path.abspath(__file__),
                          str(size)] + (['plant'] if plant else []), env=env,
                         cwd=REPO, capture_output=True, text=True,
                         timeout=1800)
    assert out.returncode == 0, out.stderr[-3000:]
    line = next(l for l in out.stdout.splitlines() if l.startswith('RESULT '))
    return json.loads(line[len('RESULT '):])


@pytest.mark.parametrize('size', (3, 8))
def test_on_the_shape_sensitive_blas(size):
    got = shape_run(size)
    print(f'{size} ranks: {got}')
    assert got['perturbed'] > 0, 'the shape-sensitive BLAS scaled nothing'
    assert got['rows same'], got
    assert all(got['partials']), got


def test_the_shape_sensitive_blas_sees_a_rank_shaped_product():
    got = shape_run(3, plant=True)
    print(f'planted, 3 ranks: {got}')
    assert not got['rows bitwise'], got


if __name__ == '__main__':
    if len(sys.argv) > 1:              # the child of `shape_run`
        print('RESULT ' + json.dumps(shape_main(int(sys.argv[1]),
                                                plant='plant' in sys.argv[2:])),
              flush=True)
    else:
        sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
