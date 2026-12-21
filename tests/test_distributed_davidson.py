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
  near tie / guess   a non-symmetric model matrix whose two lowest eigenvectors have equal weight on unit vector 0:
                     following target 0 flags 'distributed_davidson_follow_near_tie'; following a guess near either
                     eigenvector returns that root, unflagged, with weight near 1, on 1 to 3 simulated ranks with the
                     same bits on every rank (the gate runs the file at 1, 2 and 4 threads).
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


def _tie_model(n=40, seed=3):
    """(a, u1, u2, w1, w2): a non-symmetric a = V diag(w) V^-1 whose eigenvectors u1 and u2 (values w1 = 1.0 and
    w2 = 1.05) have equal weight on unit vector 0; the other eigenvalues are 2, 3, ... with near-unit eigenvectors."""
    rng = np.random.default_rng(seed)
    v = np.eye(n) + 0.02 * rng.standard_normal((n, n))
    v[:, 0] = 0.0
    v[:, 1] = 0.0
    v[0, 0], v[1, 0] = 1.0, 1.0
    v[0, 1], v[1, 1] = 1.0, -1.0
    v[2:, :2] = 0.05 * rng.standard_normal((n - 2, 2))
    v /= np.linalg.norm(v, axis=0)
    w = np.concatenate([[1.0, 1.05], 2.0 + np.arange(n - 2.0)])
    a = v @ np.diag(w) @ np.linalg.inv(v)
    return a, v[:, 0].copy(), v[:, 1].copy(), 1.0, 1.05


def _follow_tie(comm, a, target=None, guess=None):
    c = collectives(comm)
    dav = DistributedDavidson(c, a.shape[0], lambda x: a @ x, np.diag(a).copy(), max_space=10)
    g = None if guess is None else guess[dav.lo:dav.hi]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        res = dav.follow(target, tol_residual=TOL_R, guess=g)
    tie = any('does not pin' in str(w.message) for w in caught)
    return res.e, res.weight, res.competing_weight, tie, res.converged


def test_unit_target_on_a_tie_is_flagged():
    a, u1, u2, w1, w2 = _tie_model()
    e, weight, competing, tie, conv = _follow_tie(None, a, target=0)
    assert conv and tie and competing > 0.5 * weight
    assert min(abs(e - w1), abs(e - w2)) < TOL_E


@pytest.mark.parametrize('size', [1, 2, 3])
@pytest.mark.parametrize('which', [0, 1])
def test_guess_pins_the_root(size, which):
    a, u1, u2, w1, w2 = _tie_model()
    rng = np.random.default_rng(11)
    guess = (u1, u2)[which] + 0.1 * rng.standard_normal(a.shape[0]) / np.sqrt(a.shape[0])
    out = run_simulated(lambda comm: _follow_tie(comm, a, guess=guess), size) if size > 1 else \
        [_follow_tie(None, a, guess=guess)]
    e, weight, competing, tie, conv = out[0]
    assert all(o[0] == e for o in out)                       # every rank the same bits
    assert conv and not tie and weight > 0.9
    assert abs(e - (w1, w2)[which]) < TOL_E


def test_follow_needs_one_of_target_and_guess():
    a, u1, _, _, _ = _tie_model(n=10)
    dav = DistributedDavidson(collectives(None), 10, lambda x: a @ x, np.diag(a).copy(), max_space=6)
    for kw in ({}, {'target': 0, 'guess': u1}):
        with pytest.raises(ValueError, match='exactly one'):
            dav.follow(**kw)


@pytest.fixture(scope='module')
def eom_h2o():
    from src.SingleReference.CC.ccsdt.eom.eom import EOMCC
    mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    return EOMCC(mf, numerics=TIGHT_EOM)


def test_eom_ip_root_matches_eom_kernel(eom_h2o):
    eom = eom_h2o
    matvec, diag = eom.gen_matvec('ip')
    ref = eom.kernel(sector='ip', nroots=1)
    target = int(np.argmin(diag[:eom.nocc]))                  # the HOMO determinant of the 1h block
    dav = DistributedDavidson(collectives(None), diag.size, matvec, diag, max_space=12)
    res = dav.follow(target, tol_residual=TOL_R)
    assert res.converged
    assert abs((res.e - eom.e_cc) - ref.omega[0]) < TOL_E


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
