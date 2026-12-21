"""The (A-B) probe after the BSE Davidson, on the Davidson's own block action.

`solve_bse_isdf` builds one block action, runs the Davidson on it, and only
then probes min eig(A-B) on the same action, in tiers:

  (i)   Rayleigh-Ritz of (A - B) on the span of the converged roots' X - Y,
        one block action per root: the lowest Ritz value theta and its
        residual r prove an eigenvalue of (A - B) within r of theta, so
        theta - r > 0 (or theta + r < 0) certifies the sign -- of an
        eigenvalue the span reaches, not of the minimum over pair irreps
        no root lies in;
  (ii)  otherwise the symmetric Davidson started from the lowest root's X - Y plus
        PROBE_START_MIX of the cold start 1/d at 1e-2;
  (iii) otherwise the Davidson from 1/d, which has weight in every pair
        irrep, at escalating tolerances.

`probe=True` converges the Davidson from 1/d, the general probe, to a few ulp
the value it had before the probe moved. Nothing the probe computes reaches the
roots.

Gated here on cc-pVDZ Hartree-Fock, BSE@HF (`qp=False`), with the dense
(A - B) built from the fit's own three-index factor (`isdf_df_coefficients`)
as the oracle:

  * the certificate on water, ethylene and benzene: the roots' span proves
    the sign, `probe_matvecs` one per root and `probe_source` 'roots'; theta
    is at most the lowest root's own quotient omega / |X - Y|^2; the sign is
    the converged probe's and the dense minimum's; and the minimum lies
    within r of theta. On benzene the lowest root alone could not bracket
    it: its X - Y lies along the (A - B) eigenvector at 0.26695 Ha (overlap
    0.9998), in another irrep than the minimum at 0.23880, which only the
    fourth root reaches (overlap 0.9958);
  * `probe=True` converges from 1/d to the dense minimum within the
    probe's own tolerance, recorded 'davidson-cold', serially to a few ulp
    the standalone probe's value;
  * 90-degree twisted ethene, whose TDHF (A - B) is indefinite (-0.0053 Ha):
    refused by the Davidson's own breakdown at 1, 2 and 3 ranks, the
    breakdown's probe carrying the dense minimum; and with the BSE solved and
    the probe handed that TDHF (A - B), the span of the BSE roots does NOT
    certify, the warm pass proves the negative sign, and the driver
    refuses the roots on every rank (skipped, with the reason, where the
    near-degenerate RHF lands on a solution whose BSE is itself indefinite);
  * planted fall-throughs: a lowest root contaminated by the highest pair
    fails tier (i) and tier (ii) certifies, from exactly the warm start; a
    pass stalled at its first pass escalates to 1e-3 from 1/d; stalled at
    every pass, the sign is reported unproven;
  * the roots and vectors of the whole solve, those of the same solve with
    no probe to a few ulp, serially, 'sign' and True, water and ethylene; at
    2, 3 and 8 simulated ranks, where the Davidson's trial space is cut by
    pair rows and its reduced sums re-associate, within the Davidson's
    resolution of the one-rank roots; and the converged probe's value the
    standalone probe's, to a few ulp serially and within that resolution
    over ranks;
  * every rank returns rank 0's roots, vectors, value and probe record,
    bitwise, at 2, 3 and 8 ranks, and at 16 on a 12-point grid where four
    ranks own no grid row; and one rank's certificate planted to fail alone is
    handed rank 0's by the certificate's own lockstep -- the audit counts that
    one repair on that one rank -- where without it the ranks' collectives
    part and raise.
"""
import copy
import os
import sys
import threading
import warnings

import numpy as np
import pyscf
import pytest
from pyscf import gto, scf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.numerics.constants import PROBE_START_MIX, SEPARABLE_AUX_GAUGE
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.mpi_grid import distributed, lockstep_stats
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW.space_time import unrefused_separable_factors
from src.SingleReference.LinearResponse import (block_actions, davidson,
                                                trial_space)
from src.SingleReference.LinearResponse import probe as amb_probe
from src.SingleReference.LinearResponse.casida import CasidaInstability
from src.SingleReference.LinearResponse.davidson import solve_casida_davidson
from src.SingleReference.BSE.solve import (
    isdf_bse_factors, isdf_df_coefficients, solve_bse_isdf)
from src.SingleReference.LinearResponse.block_actions import isdf_block_action
from src.SingleReference.LinearResponse.probe import (lowest_amb_from_action,
                                                      lowest_amb_eigenvalue)
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver
from tests.test_distributed_fit_mpi import relative, roots_resolution
from tests.isdf_test_grid import g1, g1_kw, duchemin_blase
from tests.pins import RECORDING_BLAS, assert_same, bitwise, matches
from tests.molecules import WATER

ETHYLENE = ('C 0.0 0.0 0.667; C 0.0 0.0 -0.667; H 0.0 0.923 1.238; '
            'H 0.0 -0.923 1.238; H 0.0 0.923 -1.238; H 0.0 -0.923 -1.238')
BENZENE = ('C 1.396 0 0; C 0.698 1.209 0; C -0.698 1.209 0; C -1.396 0 0; '
           'C -0.698 -1.209 0; C 0.698 -1.209 0; H 2.479 0 0; '
           'H 1.240 2.147 0; H -1.240 2.147 0; H -2.479 0 0; '
           'H -1.240 -2.147 0; H 1.240 -2.147 0')
TWISTED_ETHENE = """C 0 0 0.669; C 0 0 -0.669;
                    H 0  0.923 1.238; H 0 -0.923 1.238;
                    H  0.923 0 -1.238; H -0.923 0 -1.238"""
#: (geometry, roots) of each molecule.
MOLECULES = {'water': (WATER, 3), 'ethylene': (ETHYLENE, 5),
             'benzene': (BENZENE, 12)}
SIZES = [2, 3, 8]
CONV_TOL = 1e-5
#: Ha: the probe's residual in `lowest_amb_eigenvalue`, serially and over
#: ranks alike, which bounds the converged value's distance from the
#: eigenvalue it found.
PROBE_TOL = 1e-6
#: Ha. The row split re-associates the action's reduced sums, which moves a
#: distributed root and the certificate from the serial ones in the last bits
#: (1e-13 measured, the bar of tests/test_davidson_lockstep.py).
ROOT_TOL = 1e-11
#: Ha. The dense (A - B) against the block action's, 1e-13 relative on these
#: systems; room for it in the comparisons of a Rayleigh quotient with the
#: dense minimum.
DENSE_TOL = 1e-10
#: Weight of the highest pair's unit vector planted on the lowest root's
#: normalized X - Y: the residual it adds, about 0.1 max(d), outgrows theta.
PLANT_WEIGHT = 0.1
#: Grid points water's fit is cut to, and the ranks that then leave two of
#: them without a row. Cuts of 12 and 13 points leave the fit rank-deficient on
#: the shipped radii, so the solve amplifies round-off to 1e-6.
CUT_POINTS, CUT_RANKS = 14, 16
PINNED = ('water', 'ethylene')
PINNED_PROBES = ('sign', True)
PINNED_SIZES = [1, 2, 3, 8]
#: The Davidson residual of the parent comparison, Ha: converged far enough
#: that two rank splits stop on the same roots (`roots_resolution`) and not
#: each at its own point within CONV_TOL (ethylene, bare: 5.1e-10 relative
#: apart over 2 to 8 ranks at 1e-5, against a resolution of 8.8e-12).
PARENT_CONV_TOL = 1e-10
#: Pair rows per tile of the Davidson's distributed trial space in the pins
#: over ranks: water's 95 pairs and ethylene's 320 fall into 12 and 40 tiles,
#: so every rank of every size here holds some.
SPLIT_TILE = 8
#: The vectors against the one-rank ones over ranks, each root's sign fixed.
VECTOR_TOL = 3e-10


def _system(geometry, nroots):
    """Mean field, fit and static W of one molecule, cc-pVDZ Hartree-Fock."""
    mol = gto.M(atom=geometry, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri')
    mf.kernel()
    nocc = mol.nelectron // 2
    # benzene's virtual 86 is missed by 0.12 on the default grid and the
    # factors would be refused; this gate is the solver's, not the fit's
    factors = unrefused_separable_factors(mf, mol, auxbasis='cc-pvdz-ri',
                                          counts=g1(mol), numerics=duchemin_blase())
    W_aux = isdf_bse_factors(mf, mol, nocc, factors=factors)[2]
    return dict(mol=mol, mf=mf, nocc=nocc, nroots=nroots, factors=factors,
                W_aux=W_aux, eps=np.asarray(mf.mo_energy, float))


@pytest.fixture(scope='module')
def systems():
    warnings.simplefilter('ignore')
    return {name: _system(*spec) for name, spec in MOLECULES.items()}


@pytest.fixture(scope='module')
def twisted():
    warnings.simplefilter('ignore')
    return _system(TWISTED_ETHENE, 3)


def dense_casida(s, W_aux):
    """(A, B), dense, from the fit's own three-index factor; W_aux None is
    TDHF."""
    X_mo, D = s['factors'][:2]
    lr = LinearResponseSolver(s['eps'], coeff_df=isdf_df_coefficients(X_mo, D),
                              spin_mode='restricted')
    return lr.build_casida_matrices(s['nocc'], lBSE=True, W_aux=W_aux)


def dense_amb(s, W_aux):
    """Every eigenvalue of (A - B), dense; W_aux None is TDHF."""
    A, B = dense_casida(s, W_aux)
    return np.linalg.eigvalsh(A - B)


def bse_is_stable_or_skip(s):
    """The premise of the twisted-ethene fall-through: the BSE (A - B) and
    (A + B) of the reference are positive, so the BSE converges and only the
    TDHF (A - B) handed to the probe is indefinite. The 90-degree twist leaves
    the RHF near-degenerate, and another pyscf or numpy can converge it to
    another solution, whose BSE is itself unstable; then the test skips and
    says so (the refusal of an indefinite BSE is test_twisted_ethene_tdhf_is_
    refused_by_the_davidson's claim, on TDHF)."""
    A, B = dense_casida(s, s['W_aux'])
    low = min(np.linalg.eigvalsh(A - B)[0], np.linalg.eigvalsh(A + B)[0])
    if low <= 0.0:
        pytest.skip(f'the reference SCF of twisted ethene gives an indefinite BSE here (lowest eigenvalue of '
                    f'(A - B) and (A + B) {low:.3e} Ha, pyscf {pyscf.__version__}, numpy {np.__version__}): the '
                    f'premise of the fall-through does not hold')


def rank_copy(s):
    """This rank's own mean field and factors: a distributed solve replicates
    rank 0's over them in place, and simulated ranks share one process."""
    mf = copy.copy(s['mf'])
    mf.mo_energy = np.asarray(s['mf'].mo_energy, float).copy()
    mf.mo_coeff = np.asarray(s['mf'].mo_coeff, float).copy()
    return mf, tuple(np.array(a, copy=True) for a in s['factors'])


def solve(s, comm=None, probe='sign', qp=False, preconditioner=None,
          conv_tol=CONV_TOL, **kw):
    """BSE@HF on this rank's own copies, over `comm` where one is given;
    `preconditioner` None is the Davidson's default."""
    mf, factors = rank_copy(s)
    kw.setdefault('factors', factors)
    bse = {'nroots': s['nroots'], 'conv_tol': conv_tol}
    if preconditioner is not None:
        bse['preconditioner'] = preconditioner
    return solve_bse_isdf(mf, s['mol'], s['nocc'], numerics=duchemin_blase(Numerics(bse=bse)), qp=qp,
                          probe=probe, progress=False,
                          distribute=comm is not None, comm=comm, **g1_kw(s['mol'], kw))


def action(s, comm=None, W_aux='bse'):
    """(apply_AB, diag_d): the BSE block action, or TDHF's for W_aux None."""
    lr = LinearResponseSolver(s['eps'].copy(), spin_mode='restricted')
    return isdf_block_action(lr, s['nocc'], True,
                             s['W_aux'] if W_aux == 'bse' else W_aux,
                             s['factors'], comm=comm)


def ranks(fn, size, *args):
    """fn(comm, *args) on every rank: serially with no comm for size 1."""
    if size == 1:
        with distributed(None):
            return [fn(None, *args)]
    return run_simulated(fn, size, *args)


def sign_fixed(X, Y):
    """(X, Y) with each root's sign taken from the largest component of X:
    the Davidson fixes no phase."""
    sign = np.sign(X[np.abs(X).argmax(axis=0), np.arange(X.shape[1])])
    return X * sign, Y * sign


def record(info):
    """The probe's record, its wall time taken out."""
    return {k: v for k, v in info['stats'].items()
            if k.startswith('probe') and k != 'probe_action_s'}


def planted_start(s, X, Y):
    """The lowest root's normalized X - Y with PLANT_WEIGHT of the highest
    pair's unit vector added."""
    start = X[:, 0] - Y[:, 0]
    start = start / np.linalg.norm(start)
    d = block_actions.bse_pair_diagonal(s['eps'], s['nocc']).ravel()
    start[np.argmax(d)] += PLANT_WEIGHT
    return start


def rayleigh(apply_AB, diag_d, z):
    """(theta, r) of (A - B) at the normalized z, by one block action."""
    z = z / np.linalg.norm(z)
    A, B = apply_AB(z.reshape(1, *diag_d.shape))
    w = (A - B).ravel()
    theta = float(z @ w)
    return theta, float(np.linalg.norm(w - theta * z))


@pytest.mark.parametrize('name', list(MOLECULES))
def test_the_roots_certify_the_sign(systems, name):
    s = systems[name]
    om, X, Y, info = solve(s)
    st = info['stats']
    theta, r = info['min_eig_amb'], st['probe_residual']
    assert st['probe_source'] == 'roots' and st['probe_matvecs'] == len(om)
    assert st['probe_sign_proven'] and st['probe_tol_used'] is None
    # The span's lowest Ritz value is at most the lowest root's own quotient,
    # omega / |X - Y|^2 up to the Casida residual, whose two halves differ by
    # at most sqrt(2) CONV_TOL.
    xmy = X[:, 0] - Y[:, 0]
    assert (theta <= (om[0] + np.sqrt(2.0) * CONV_TOL * np.linalg.norm(xmy))
            / (xmy @ xmy))
    lam = dense_amb(s, s['W_aux'])
    probe = float(lowest_amb_eigenvalue(
        LinearResponseSolver(s['eps'], spin_mode='restricted'), s['nocc'],
        'BSE', s['W_aux'], s['factors'])[0])
    assert abs(probe - lam[0]) <= PROBE_TOL + DENSE_TOL
    assert theta - r > 0.0 and probe > 0.0 and lam[0] > 0.0
    assert theta >= lam[0] - DENSE_TOL                 # a Rayleigh quotient
    assert theta - lam[0] <= r                         # the minimum bracketed


@pytest.mark.parametrize('size', [1, 2])
@pytest.mark.parametrize('name', list(MOLECULES))
def test_the_converged_probe_starts_cold(systems, name, size):
    """`probe=True` is the general probe, the Davidson from 1/d: the dense
    minimum within its own residual bound, serially and replicated, and
    serially the standalone probe's value to a few ulp, on an action of its
    own."""
    s = systems[name]
    _, _, _, info = ranks(lambda comm: solve(s, comm, probe=True), size)[0]
    lam = dense_amb(s, s['W_aux'])
    value = info['min_eig_amb']
    assert info['stats']['probe_source'] == 'davidson-cold'
    assert abs(value - lam[0]) <= PROBE_TOL + DENSE_TOL
    if size == 1:
        assert_same(value, float(lowest_amb_eigenvalue(
            LinearResponseSolver(s['eps'], spin_mode='restricted'),
            s['nocc'], 'BSE', s['W_aux'], s['factors'])[0]), quantity='root',
            label='the standalone probe')


@pytest.mark.parametrize('size', [1, 2, 3])
def test_twisted_ethene_tdhf_is_refused_by_the_davidson(twisted, size):
    """The TDHF Davidson breaks down on every rank, and the breakdown's probe
    names the reference: refused as the dense solver refuses it
    (CasidaInstability), at the dense minimum, rank 0's value everywhere."""
    s = twisted
    lam = dense_amb(s, None)[0]
    assert lam < 0.0

    def one_rank(comm):
        lr = LinearResponseSolver(s['eps'].copy(), spin_mode='restricted')
        try:
            solve_casida_davidson(lr, s['nocc'], numerics=Numerics(bse={'nroots': 3}),
                                  polarizability='TDHF',
                                  isdf_factors=rank_copy(s)[1], comm=comm)
        except CasidaInstability as exc:
            return str(exc), exc.min_eig_amb
        return None

    out = ranks(one_rank, size)
    for verdict in out:
        assert verdict is not None, 'the Davidson solved an unstable reference'
        message, amb = verdict
        assert 'singlet/triplet unstable' in message
        assert amb == out[0][1]
        assert abs(amb - lam) <= PROBE_TOL + DENSE_TOL


@pytest.mark.parametrize('size', [1, 2, 3])
def test_twisted_ethene_falls_through_and_is_refused(twisted, monkeypatch,
                                                    size):
    """The BSE of twisted ethene converges (its (A - B) is positive); its probe
    is handed the TDHF (A - B) of the same reference instead: the span of the
    BSE roots fails tier (i), the warm pass proves the sign negative, and
    the driver refuses the roots on every rank."""
    s = twisted
    bse_is_stable_or_skip(s)
    lam = dense_amb(s, None)[0]
    real = davidson.lowest_amb_from_action
    records = {}

    def on_tdhf(apply_AB, diag_d, **kwargs):
        # a Davidson breakdown calls the probe without a stats record: the
        # test then fails on the breakdown's own refusal, not on a KeyError here
        comm = kwargs.get('comm')
        records[0 if comm is None else comm.Get_rank()] = kwargs.get('stats')
        return real(*action(s, comm, W_aux=None), **kwargs)

    monkeypatch.setattr(davidson, 'lowest_amb_from_action', on_tdhf)

    def one_rank(comm):
        try:
            solve(s, comm)
        except RuntimeError as exc:
            return str(exc)
        return None

    out = ranks(one_rank, size)
    assert len(records) == size
    for rank, message in enumerate(out):
        assert message is not None, f'rank {rank} returned the roots'
        assert message.startswith('BSE refused before the solve'), message
        st = record({'stats': records[rank]})
        assert st == record({'stats': records[0]})
        assert st['probe_source'] == 'davidson-warm' and st['probe_sign_proven']
        assert st['probe_tol_used'] == 1e-2 and st['probe_matvecs'] > 2
    # the message prints the value to 1e-6 Ha
    value = float(out[0].split('min eig(A-B) = ')[1].split(' Ha')[0])
    assert value < 0.0
    assert abs(value - lam) <= records[0]['probe_residual'] + 1e-6


def cold_and_warm(s, start):
    """The start vectors the probe builds: 1/d, and `start` with
    PROBE_START_MIX of it, each normalized."""
    cold = 1.0 / block_actions.bse_pair_diagonal(s['eps'], s['nocc']).ravel()
    cold /= np.linalg.norm(cold)
    warm = start / np.linalg.norm(start) + PROBE_START_MIX * cold
    return cold, warm / np.linalg.norm(warm)


class _Probe:
    """The probe's Davidson (`solve_symmetric` as the probe calls it),
    recording each rank thread's start vectors, and on its first `stalls`
    calls returning the `stalled` vector as the Ritz pair instead."""

    def __init__(self, stalls=0, stalled=None):
        self.stalls, self.stalled = stalls, stalled
        self.local = threading.local()
        self.real = amb_probe.solve_symmetric

    def starts(self):
        """This rank thread's start vectors, in call order."""
        return getattr(self.local, 'starts', [])

    def solve_symmetric(self, op, diag, nroots=1, x0=None, **kwargs):
        v0 = np.asarray(x0).reshape(len(diag), -1)[:, 0]
        self.local.starts = self.starts() + [np.array(v0, copy=True)]
        if len(self.local.starts) > self.stalls:
            return self.real(op, diag, nroots=nroots, x0=x0, **kwargs)
        x = self.stalled / np.linalg.norm(self.stalled)
        return np.array([x @ op.matvec(x)]), x[:, None], np.array([True])


@pytest.mark.parametrize('size', [1, 2, 3])
def test_a_root_that_does_not_certify_falls_through(systems, monkeypatch,
                                                    size):
    """The lowest root planted with the highest pair: tier (i) fails, and the
    Davidson from exactly that root plus PROBE_START_MIX of 1/d certifies at
    its first tolerance."""
    s = systems['water']
    _, X, Y, _ = solve(s, probe=False)
    start = planted_start(s, X, Y)
    theta, r = rayleigh(*action(s), start)
    assert theta - r <= 0.0, 'the plant does not defeat tier (i)'
    lam = dense_amb(s, s['W_aux'])
    _, warm = cold_and_warm(s, start)
    stub = _Probe()
    monkeypatch.setattr(amb_probe, 'solve_symmetric', stub.solve_symmetric)

    def one_rank(comm):
        stats = {}
        value = lowest_amb_from_action(*action(s, comm), sign_only=True,
                                        stats=stats, comm=comm, start=start)
        return float(value[0]), stats, stub.starts()

    out = ranks(one_rank, size)
    for value, stats, starts in out:
        assert value == out[0][0]
        assert stats['probe_source'] == 'davidson-warm'
        assert stats['probe_sign_proven'] and stats['probe_tol_used'] == 1e-2
        assert stats['probe_matvecs'] > 2          # tier (i), Davidson, residual
        assert len(starts) == 1
        assert np.abs(starts[0] - warm).max() <= 1e-15
        resid = stats['probe_residual']
        assert value - resid > 0.0
        assert np.abs(lam - value).min() <= resid + DENSE_TOL


@pytest.mark.parametrize('size', [1, 2, 3])
@pytest.mark.parametrize('stalls', [1, 4])
def test_a_probe_pass_that_does_not_certify_escalates(systems, monkeypatch,
                                                   size, stalls):
    """Tier (i) planted to fail and the warm pass stalled on the planted
    vector: the Davidson from 1/d at the next tolerance, 1e-3, certifies.
    Stalled at all four passes, the sign is reported unproven at the probe's
    own tolerance."""
    s = systems['water']
    _, X, Y, _ = solve(s, probe=False)
    start = planted_start(s, X, Y)
    cold, warm = cold_and_warm(s, start)
    stub = _Probe(stalls, stalled=start)
    monkeypatch.setattr(amb_probe, 'solve_symmetric', stub.solve_symmetric)

    def one_rank(comm):
        stats = {}
        value = lowest_amb_from_action(*action(s, comm), sign_only=True,
                                        stats=stats, comm=comm, start=start)
        return float(value[0]), record({'stats': stats}), stub.starts()

    out = ranks(one_rank, size)
    for value, stats, starts in out:
        assert value == out[0][0] and stats == out[0][1]
        assert stats['probe_source'] == 'davidson-cold'
        assert len(starts) == (2 if stalls == 1 else 4)
        assert np.abs(starts[0] - warm).max() <= 1e-15
        assert all(matches(v0, cold, RECORDING_BLAS, unit='1', quantity='root')
                   for v0 in starts[1:])
        if stalls == 1:
            assert stats['probe_sign_proven']
            assert stats['probe_tol_used'] == 1e-3
        else:
            assert not stats['probe_sign_proven']
            assert stats['probe_tol_used'] == 1e-6
            assert value - stats['probe_residual'] <= 0.0


@pytest.fixture(scope='module')
def parents(systems):
    """Each pinned molecule's one-rank solve with no probe at all: the roots
    and vectors a probe behind the Davidson must leave as they are."""
    return {name: solve(systems[name], probe=False, preconditioner='bare',
                        conv_tol=PARENT_CONV_TOL)
            for name in PINNED}


@pytest.mark.parametrize('size', PINNED_SIZES)
@pytest.mark.parametrize('probe', PINNED_PROBES)
@pytest.mark.parametrize('name', PINNED)
def test_the_roots_are_bitwise_the_parents(systems, parents, name, probe,
                                           size, monkeypatch):
    """The probe runs behind the Davidson, on its action, and reaches no
    root: serially the roots and vectors of a solve with the probe are those
    of the same solve without it (`parents`) to a few ulp, and the converged
    probe is the standalone probe's value (from 1/d on an action of its own).

    Over ranks the roots are NOT pinned bitwise: the Davidson's trial space
    is cut by pair rows there (`trial_space.casida_rows`), and its sums over
    the pair index -- projected blocks, norms, overlaps -- are reduced over
    the ranks' tiles, which re-associates them with the rank count. On
    SPLIT_TILE tiles, which give every rank here pair rows of its own, the
    roots are held to the Davidson's resolution of the one-rank roots and
    the vectors to VECTOR_TOL of them. The probe's value, a Ritz value of
    (A - B) certified to the same residual floor, is held to that
    resolution of the one-rank value.

    The solves ask for preconditioner='bare', on which VECTOR_TOL was
    measured: the default screened diagonal takes another iteration path to
    the same roots, and over 3 ranks it left ethylene's vectors 3.6e-10 from
    the one-rank ones, within the solve's convergence to CONV_TOL but outside
    VECTOR_TOL.

    The parents were once an archived commit from before the probe moved
    behind the Davidson. Its grid (from before the radii table was recut) and
    its static W (from before W was built eta-free) are not this tree's, so it
    sat 7e-5 to 1.5e-4 Ha from these roots: a comparison of two grids, not of
    where the probe runs."""
    s = systems[name]
    if size > 1:
        monkeypatch.setattr(trial_space, 'DAVIDSON_PAIR_TILE', SPLIT_TILE)
    omega, X, Y, info = ranks(lambda comm: solve(s, comm, probe=probe,
                                                 preconditioner='bare',
                                                 conv_tol=PARENT_CONV_TOL),
                              size)[0]
    om_p, X_p, Y_p, _ = parents[name]
    if size == 1:
        assert_same(omega, om_p, quantity='root', label='omega')
        assert_same(X, X_p, unit='1', quantity='vector', label='X')
        assert_same(Y, Y_p, unit='1', quantity='vector', label='Y')
    else:
        assert relative(omega, om_p) <= roots_resolution(info['eps'],
                                                         s['nocc'], om_p)
        for got, want in zip(sign_fixed(X, Y), sign_fixed(X_p, Y_p)):
            assert np.abs(got - want).max() <= VECTOR_TOL
    if probe is True:
        standalone = float(lowest_amb_eigenvalue(
            LinearResponseSolver(s['eps'], spin_mode='restricted'), s['nocc'],
            'BSE', s['W_aux'], s['factors'])[0])
        if size == 1:
            assert_same(np.float64(info['min_eig_amb']), standalone,
                        quantity='root', label='min eig(A-B)')
        else:
            assert relative(info['min_eig_amb'], standalone) <= (
                roots_resolution(info['eps'], s['nocc'],
                                 np.atleast_1d(standalone)))


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('name', PINNED)
def test_every_rank_returns_rank_zeros_probe(systems, name, size):
    """Every rank's roots, vectors, value and probe record are rank 0's,
    bitwise; rank 0's within the row split's last bits of the serial ones."""
    s = systems[name]
    om_s, _, _, info_s = solve(s)
    out = ranks(lambda comm: solve(s, comm), size)
    om0, X0, Y0, info0 = out[0]
    assert np.abs(om0 - om_s).max() <= ROOT_TOL
    assert abs(info0['min_eig_amb'] - info_s['min_eig_amb']) <= ROOT_TOL
    for key in ('probe_source', 'probe_matvecs', 'probe_sign_proven',
                'probe_tol_used'):
        assert info0['stats'][key] == info_s['stats'][key], key
    for om, X, Y, info in out:
        assert bitwise(om, om0) and bitwise(X, X0) and bitwise(Y, Y0)
        assert info['min_eig_amb'] == info0['min_eig_amb']
        assert record(info) == record(info0)


def test_ranks_that_own_no_grid_row(systems):
    """Water's fit cut to CUT_POINTS grid points at CUT_RANKS ranks, so two
    ranks hold no row of Zt: rank 0's solve and certificate everywhere. The
    static W is the fixture's, built on these factors, so it is declared in
    their gauge, as the BSE asks of a handed W."""
    s = systems['water']
    cut = tuple(np.ascontiguousarray(a[:CUT_POINTS]) for a in s['factors'])
    assert CUT_RANKS > CUT_POINTS

    def one_rank(comm):
        return solve(s, comm, qp=s['eps'].copy(), W_aux=s['W_aux'].copy(),
                     W_aux_gauge=SEPARABLE_AUX_GAUGE,
                     factors=tuple(a.copy() for a in cut))

    om_s, _, _, info_s = solve(s, qp=s['eps'].copy(), W_aux=s['W_aux'],
                               W_aux_gauge=SEPARABLE_AUX_GAUGE, factors=cut)
    out = ranks(one_rank, CUT_RANKS)
    om0, X0, Y0, info0 = out[0]
    assert np.abs(om0 - om_s).max() <= ROOT_TOL
    assert info0['stats']['probe_source'] == 'roots'
    for om, X, Y, info in out:
        assert bitwise(om, om0) and bitwise(X, X0) and bitwise(Y, Y0)
        assert info['min_eig_amb'] == info0['min_eig_amb']
        assert record(info) == record(info0)


@pytest.mark.parametrize('size', SIZES)
def test_one_ranks_drifted_certificate_is_rank_zeros(systems, size):
    """The last rank's tier (i) action output moved by 1e3 Ha on one element
    that the lowest root hardly touches: alone it would not certify and would
    enter the Davidson while the others returned. The certificate's lockstep
    hands it rank 0's, so every rank certifies from the roots with rank 0's
    value, and the audit counts that one repair on that one rank."""
    s = systems['water']
    om, X, Y, _ = solve(s, probe=False)
    start = X - Y
    quiet = int(np.argmin(np.abs(start[:, 0])))
    target = size - 1

    def one_rank(comm):
        act, diag_d = action(s, comm)
        calls = [0]

        def drifted(z):
            A, B = act(z)
            calls[0] += 1
            if comm.Get_rank() == target and calls[0] == 1:
                A.reshape(-1)[quiet] += 1e3
            return A, B

        stats = {}
        with distributed(comm, audit=True):
            lockstep_stats(reset=True)
            value = lowest_amb_from_action(drifted, diag_d, sign_only=True,
                                            stats=stats, comm=comm,
                                            start=start)
            return float(value[0]), stats, lockstep_stats()

    out = run_simulated(one_rank, size)
    for rank, (value, stats, audit) in enumerate(out):
        assert value == out[0][0]
        assert stats['probe_source'] == 'roots'
        assert stats['probe_matvecs'] == len(om)
        assert audit['mismatched_calls'] == (1 if rank == target else 0)
        assert (audit['max_abs_diff'] > 1e2) == (rank == target)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
