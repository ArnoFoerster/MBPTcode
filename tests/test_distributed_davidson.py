"""The distributed non-symmetric Davidson (`src.Solvers.distributed_davidson`), on numpy and simulated ranks.

Gated:
  linear, one rank   the followed root of a small non-symmetric matrix equals pyscf davidson_nosym1's lowest root
                     and the dense eigenvalue, to the tolerance, through thick restarts (small max_space);
  EOM problem        the IP-EOM-CCSDT root of H2O/STO-3G (CC/ccsdt/eom/eom.py's generated sigma) following the HOMO
                     determinant equals EOMCC.kernel's (davidson_nosym1) root to the tolerance;
  ranks              2-4 simulated ranks give the 1-rank root (spread at rounding), both with the solver's own row
                     split and with caller LocalRows; the 'host' and 'device' (numpy) stores agree;
  nonlinear          an omega-polynomial operator A(w) = A0 + w B1 + w^2 B2 (matvec returns the per-order stack) and
                     a non-polynomial one (omega keyword + rebuild hook) give the root of the nonlinear eigenproblem
                     A(e) x = e x, equal to a dense scalar root search, with |A(e) x - e x| at the tolerance;
  flag               a root that cannot proceed is returned unconverged with 'distributed_davidson_not_converged'.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, lib, scf
from scipy.optimize import brentq

from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.collectives import collectives
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.Solvers.distributed_davidson import DistributedDavidson, LocalRows

TIGHT_EOM = Numerics().derive('a tight EOM eigenvalue', ccsdt={'eom_tol': 1e-12})

TOL_R = 1e-8          # residual norm
TOL_E = 1e-10         # Ha: root agreement with the references


def _toy(n=60, seed=7, coupling=0.02):
    rng = np.random.default_rng(seed)
    a = np.diag(np.arange(1.0, n + 1.0)) + coupling * rng.standard_normal((n, n))
    return a


def _dense_followed(a, target):
    w, v = np.linalg.eig(a)
    j = np.argmax(np.abs(v[target]) ** 2 / np.sum(np.abs(v) ** 2, axis=0))
    return float(w[j].real)


def _follow(comm, a, target, max_space=6, store='device'):
    c = collectives(comm)
    dav = DistributedDavidson(c, a.shape[0], lambda x: a @ x, np.diag(a).copy(), max_space=max_space, store=store)
    res = dav.follow(target, tol_residual=TOL_R)
    return res, dav


def test_linear_matches_davidson_nosym1_and_dense():
    a = _toy()
    res, dav = _follow(None, a, 0, max_space=6)
    assert res.converged and res.residual <= TOL_R
    assert dav.stats['restarts'] > 0                         # the restart rotation is exercised
    conv, e, _ = lib.davidson_nosym1(lambda xs: [a @ x for x in xs], [np.eye(a.shape[0])[0]],
                                     lambda r, e0, x0: r / (e0 - np.diag(a) + 1e-12), nroots=1, tol=1e-12,
                                     max_cycle=200, max_space=20)
    e = float(np.atleast_1d(e)[0])
    assert abs(res.e - e) < TOL_E
    assert abs(res.e - _dense_followed(a, 0)) < TOL_E


@pytest.mark.parametrize('size', [2, 3, 4])
def test_ranks_give_the_one_rank_root(size):
    a = _toy()
    ref, _ = _follow(None, a, 3)
    roots = run_simulated(lambda comm: _follow(comm, a, 3)[0].e, size)
    assert max(roots) - min(roots) == 0.0                     # every rank the same bits
    assert abs(roots[0] - ref.e) < TOL_E


def test_local_rows_and_stores_agree():
    a = _toy(n=50)
    n, size = a.shape[0], 3
    m = -(-n // size)

    def work(comm, store):
        c = collectives(comm)
        r = comm.Get_rank()
        lo, hi = r * m, min(n, (r + 1) * m)

        def mv(xfull):
            x = np.zeros(n)
            for q in range(size):                             # padded segments -> the n-vector
                q0, q1 = q * m, min(n, (q + 1) * m)
                x[q0:q1] = xfull[q * m:q * m + q1 - q0]
            out = np.zeros(m)
            out[:hi - lo] = (a @ x)[lo:hi]
            return out

        loc = LocalRows(m, hi - lo, np.diag(a)[lo:hi].copy(), mv, n_lead_local=5 if r == 0 else 0)
        dav = DistributedDavidson(c, n, local=loc, max_space=8, store=store)
        res = dav.follow(1, tol_residual=TOL_R)
        z, wt = dav.weights(res.x, 1, 5)
        return res.e, z, wt

    ref = _dense_followed(a, 1)
    dev = run_simulated(work, size, 'device')
    host = run_simulated(work, size, 'host')
    assert dev == host
    assert abs(dev[0][0] - ref) < TOL_E
    assert 0.0 < dev[0][2] <= dev[0][1] <= 1.0 + 1e-12


def _poly(n=40, seed=3):
    rng = np.random.default_rng(seed)
    # well separated diagonal, weak coupling: the followed root stays real in every subspace
    a0 = np.diag(np.linspace(0.5, 8.0, n)) + 0.01 * rng.standard_normal((n, n))
    b1 = 0.02 * rng.standard_normal((n, n))
    b2 = 0.01 * rng.standard_normal((n, n))
    return a0, b1, b2


def _nonlinear_reference(amat, target, lo, hi):
    """Root of e(w) - w = 0, e(w) the eigenvalue of amat(w) following `target`."""
    return brentq(lambda w: _dense_followed(amat(w), target) - w, lo, hi, xtol=1e-14)


@pytest.mark.parametrize('size', [1, 3])
def test_polynomial_operator(size):
    a0, b1, b2 = _poly()
    target = 0

    def work(comm):
        c = collectives(comm)
        dav = DistributedDavidson(c, a0.shape[0], lambda x: (a0 @ x, b1 @ x, b2 @ x), np.diag(a0).copy(),
                                  max_space=8)
        return dav.follow(target, tol_residual=TOL_R)

    res = run_simulated(work, size) if size > 1 else [work(None)]
    ref = _nonlinear_reference(lambda w: a0 + w * b1 + w * w * b2, target, 0.0, 1.5)
    assert res[0].converged
    assert abs(res[0].e - ref) < TOL_E
    if size == 1:
        e, x = res[0].e, res[0].x
        assert np.linalg.norm((a0 + e * b1 + e * e * b2) @ x - e * x) <= 10 * TOL_R


def test_rebuilt_operator():
    a0, b1, _ = _poly()
    target = 1
    state = {'w': None}                                       # the omega the caller's operator was built at

    def mv_kw(x, omega=None):
        if state['w'] is None:
            state['w'] = omega
        return (a0 + np.sin(state['w']) * b1) @ x

    def rebuild(omega):
        if abs(omega - state['w']) < 1e-14:
            return None
        state['w'] = omega
        return True

    dav = DistributedDavidson(collectives(None), a0.shape[0], mv_kw, np.diag(a0).copy(), max_space=8,
                              omega_keyword=True)
    res = dav.follow(target, tol_residual=TOL_R, rebuild=rebuild)
    ref = _nonlinear_reference(lambda w: a0 + np.sin(w) * b1, target, 0.2, 2.0)
    assert res.converged and dav.stats['dropped'] > 0
    assert abs(res.e - ref) < TOL_E


def test_unconverged_root_is_flagged():
    a = _toy(n=10)
    dav = DistributedDavidson(collectives(None), 10, lambda x: a @ x, np.diag(a).copy(), max_space=6)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        res = dav.follow(0, x0=np.zeros(10))
    assert not res.converged
    assert any('stopped at' in str(w.message) for w in caught)


@pytest.fixture(scope='module')
def eom_h2o():
    from src.SingleReference.CC.ccsdt.eom.eom import EOMCC
    mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    return EOMCC(mf)


def test_eom_ip_root_matches_eom_kernel(eom_h2o):
    eom = eom_h2o
    matvec, diag = eom.gen_matvec('ip')
    ref = eom.kernel(sector='ip', nroots=1, numerics=TIGHT_EOM)
    target = int(np.argmin(diag[:eom.nocc]))                  # the HOMO determinant of the 1h block
    dav = DistributedDavidson(collectives(None), diag.size, matvec, diag, max_space=12)
    res = dav.follow(target, tol_residual=TOL_R)
    assert res.converged
    assert abs((res.e - eom.e_cc) - ref.omega[0]) < TOL_E


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
