"""The orbital-response solve (src.Base.pyscf.cphf) reaches its true residual,
and the relaxed densities built on it reach the finite field.

  1. RHF, water 6-31G: the CPHF equation of a random right-hand side solved
     by cphf.solve to a true residual below 1e-12; pyscf's own
     scf.cphf.solve on the same equation stops above 1e-7 whatever tol it is
     given (the floor this replaces, so the check can fail).
  2. the relaxed MP2 density (compute_mp2_density_matrix_ao, relax=True):
     its correlation dipole Tr((P_MP2 - P_HF) z) equals the 5-point
     finite-field derivative of pyscf's MP2 correlation energy (h = 1e-3, SCF
     to an orbital gradient of 1e-12) to 1e-9 a.u.; with pyscf's
     scf.cphf.solve in its place it misses by more than 1e-8.
  3. UHF, NH2 6-31G: solve_cphf_relaxation_uhf of random blocks satisfies
     its equation to 1e-9, with and without the preconditioner's level shift,
     which leaves the solution unchanged to 1e-12 (both solved to 1e-14).
  4. a solve that cannot reach tol warns (CphfNotConverged) and flags
     'orbital_response_not_converged' inside numerical_flags.collecting (a numerical
     event is warned about, not refused).
  5. a solve handed no Numerics is refused (no defaults stand in for the
     run's).

Run: python tests/test_cphf_residual.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, mp, scf
from pyscf.scf import cphf as pyscf_cphf

from src.Base.numerics.numerics import Numerics
from src.Base import numerical_flags
from src.Base.pyscf import cphf
from src.SingleReference.DensityMatrix import density_matrix as dmm
from tests.adc_common import WATER_C2V, check, converge_newton


def tight_rhf(mol, h1=None, dm0=None):
    mf = scf.RHF(mol)
    if h1 is not None:
        mf.get_hcore = lambda *a, **k: h1
    return converge_newton(mf, dm0)


def rhf_equation(mf):
    """(fvind, e_ai, mo_occ) of the RHF CPHF equation of mf."""
    C, eps, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    Co, Cv = C[:, occ > 0], C[:, occ == 0]
    nv, no = Cv.shape[1], Co.shape[1]

    def fvind(x):
        x = np.asarray(x).reshape(-1, nv, no)
        out = []
        for z in x:
            dm = Cv @ z @ Co.T
            dm = dm + dm.T
            vj, vk = mf.get_jk(mf.mol, dm, hermi=1)
            out.append(Cv.T @ (2.0 * vj - vk) @ Co)
        return np.array(out).reshape(x.shape)

    return fvind, eps[occ == 0][:, None] - eps[occ > 0][None, :], occ


def check_rhf_residual():
    """Check 1."""
    mol = gto.M(atom=WATER_C2V, basis='6-31g', verbose=0)
    mf = tight_rhf(mol)
    fvind, e_ai, occ = rhf_equation(mf)
    rhs = np.random.default_rng(5).standard_normal(e_ai.shape) * 0.05

    def residual(x):
        return np.abs(rhs - e_ai * x - fvind(x).reshape(e_ai.shape)).max()

    x = cphf.solve(fvind, e_ai, rhs, numerics=Numerics(scf={'multiplier_tol': 1e-13}))
    ok = check(residual(x) < 1e-12, 'RHF: cphf.solve reaches its true residual',
               f'{residual(x):.1e}')
    worst = min(residual(pyscf_cphf.solve(fvind, mf.mo_energy, occ, -rhs, tol=t,
                                          max_cycle=200)[0]) for t in (1e-9, 1e-14))
    ok &= check(worst > 1e-7, "pyscf's scf.cphf.solve stops above 1e-7 at any tol",
                f'{worst:.1e}')
    return ok


def test_many_right_hand_sides_share_one_search_space():
    """solve_many against one solve each: the same solutions, every true
    residual at the tolerance, a zero right-hand side left at zero, and fewer
    response batches than one solve takes applications."""
    mf = tight_rhf(gto.M(atom=WATER_C2V, basis='6-31g', verbose=0))
    fvind, e_ai, _ = rhf_equation(mf)
    rhs = np.random.default_rng(6).standard_normal((9,) + e_ai.shape) * 0.05
    rhs[4] = 0.0
    numerics, calls = Numerics(), {'one': 0, 'many': 0}

    def counted(key):
        def f(x):
            calls[key] += 1
            return fvind(x)
        return f

    many = cphf.solve_many(counted('many'), e_ai, rhs, numerics)
    calls['one'] = 0
    one = cphf.solve(counted('one'), e_ai, rhs[0], numerics)
    single = [one] + [cphf.solve(fvind, e_ai, b, numerics) for b in rhs[1:]]
    miss = np.abs(rhs - e_ai * many - fvind(many)).max()
    print(f'\nblock solve: residual {miss:.1e}, from single solves '
          f'{np.abs(many - np.array(single)).max():.1e}, batches '
          f"{calls['many']} against {calls['one']} applications for one")
    assert miss < 2e-11
    assert np.abs(many - np.array(single)).max() < 1e-10
    assert not many[4].any()
    assert calls['many'] < calls['one']


def model_operator(n=300, k=3):
    """(diagonal, coupling matrix, k right-hand sides): 300 unknowns, so that
    60 batches of 3 directions do not span the space."""
    rng = np.random.default_rng(11)
    M = rng.standard_normal((n, n))
    M = M + M.T
    rhs = rng.standard_normal((k, n))
    return (np.linspace(0.5, 20.0, n), 0.2 * M / np.linalg.norm(M, 2),
            rhs / np.linalg.norm(rhs, axis=1)[:, None])


def test_a_block_solve_ends_at_its_round_off_floor():
    """A response rounded to 1e-10 stands for the round-off of a large
    density-fitted build: no solution reaches multiplier_tol (1e-11), and the
    solve stops where the true residual no longer falls."""
    d, M, rhs = model_operator()
    calls = [0]

    def coupling(x):
        calls[0] += 1
        assert calls[0] <= 60, 'the solve does not stop at its floor'
        return np.round((x @ M) / 1e-10) * 1e-10
    x = cphf.solve_many(coupling, d, rhs, Numerics())
    res = np.linalg.norm(rhs - d * x - x @ M, axis=1)
    print(f'\nfloor: residual {res.max():.1e} after {calls[0]} batches')
    assert res.max() < 1e-8


@pytest.mark.parametrize('seed, sizes', [
    (102, (7, 23, 31)), (111, (11, 19, 29, 41))])
def test_a_block_solve_whose_space_is_spanned(seed, sizes):
    """Uncoupled blocks, as the symmetries of a small molecule, under 8
    right-hand sides, with the round-off of a response: the space holds one
    block whole while the others are solved. A direction made of round-off
    taken for a new one would keep the solve going until it diverges."""
    rng = np.random.default_rng(seed)
    n, k = sum(sizes), 8
    d, M = 1.0 + 5.0 * rng.random(n) ** 2, np.zeros((n, n))
    rhs, start = np.zeros((k, n)), 0
    for i, m in enumerate(sizes):
        block, mine = slice(start, start + m), slice(i, None, len(sizes))
        a = rng.standard_normal((m, m))
        M[block, block] = 6.0 * (a + a.T) / np.linalg.norm(a + a.T, 2)
        rhs[mine, block] = rng.standard_normal((len(rhs[mine]), m))
        start += m
    calls = [0]

    def coupling(x):
        calls[0] += 1
        assert calls[0] <= 80, 'the solve goes on in round-off'
        y = x @ M
        return y + 1e-13 * np.abs(y).max() * rng.standard_normal(y.shape)
    x = cphf.solve_many(coupling, d, rhs, Numerics())
    assert np.linalg.norm(rhs - d * x - x @ M, axis=1).max() < 1e-9


def test_a_block_solve_restarts_from_its_true_residual():
    """The first five responses are off by a matrix of norm 1e-6, so the
    recursion ends on a solution whose true residual is far above it."""
    d, M, rhs = model_operator()
    rng = np.random.default_rng(12)
    off = rng.standard_normal(M.shape)
    off = 1e-6 * (off + off.T) / np.linalg.norm(off + off.T, 2)
    calls = [0]

    def coupling(x):
        calls[0] += 1
        return x @ (M + off if calls[0] <= 5 else M)
    x = cphf.solve_many(coupling, d, rhs, Numerics())
    res = np.linalg.norm(rhs - d * x - x @ M, axis=1)
    print(f'\nrestart: residual {res.max():.1e} after {calls[0]} batches')
    assert calls[0] > 5
    assert res.max() < 2e-11


def test_no_application_is_repeated(monkeypatch):
    """The operator is not called on the zero vector the solve starts from,
    nor again on the solution for its true residual; the answer is the one
    with every call made, to the bit."""
    rng = np.random.default_rng(7)
    n = 60
    a = rng.normal(size=(n, n))
    d = 1.0 + 3.0 * rng.random(n)
    a = np.diag(d) + 0.05 * (a + a.T)
    rhs = rng.normal(size=n)

    def solved():
        seen = []

        def apply(v):
            seen.append(np.array(v))
            return a @ v
        return seen, cphf.solve_operator(apply, rhs, d, Numerics())

    seen, (x, res, info) = solved()
    assert info == 0 and res < 1e-10
    assert all(v.any() for v in seen)
    assert not any(np.array_equal(v, w) for v, w in zip(seen, seen[1:]))
    monkeypatch.setattr(cphf, 'without_repeats', lambda apply: apply)
    every, (x_every, res_every, _) = solved()
    assert np.array_equal(x, x_every) and res == res_every
    assert sum(not v.any() for v in every) >= 1
    assert np.array_equal(every[-1], every[-2])
    assert len(seen) == len(every) - 1 - sum(not v.any() for v in every)


def test_an_unreachable_block_solve_is_flagged():
    d = np.array([1.0, 2.0])
    rhs = np.ones((3, 2))
    numerics = Numerics(scf={'multiplier_max_iter': 1})
    flags = []
    with pytest.warns(cphf.CphfNotConverged):
        cphf.solve_many(lambda x: 5.0 * x[:, ::-1], d, rhs, numerics,
                        flags=flags)
    assert flags


def check_mp2_dipole():
    """Check 2."""
    ok = True
    mol = gto.M(atom=WATER_C2V, basis='6-31g', verbose=0)
    z = mol.intor('int1e_r')[2]
    h0 = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
    mf = tight_rhf(mol)
    h = 1e-3
    e = {s: mp.MP2(tight_rhf(mol, h0 + s * h * z, mf.make_rdm1())).kernel()[0]
         for s in (-2, -1, 1, 2)}
    fd = (-e[2] + 8.0 * e[1] - 8.0 * e[-1] + e[-2]) / (12.0 * h)

    def dipole():
        P = dmm.compute_mp2_density_matrix_ao(mf, mol, relax=True, numerics=Numerics())
        return float(np.sum((P - mf.make_rdm1()) * z))

    an = dipole()
    ok &= check(abs(an - fd) < 1e-9, 'relaxed MP2 correlation dipole is the '
                'finite-field derivative', f'{an:+.12f} vs {fd:+.12f}, {an - fd:+.1e}')
    # the same with pyscf's solver in the shared solver's place
    keep = dmm.cphf_solve

    def pyscf_solve(fvind, diag, rhs, numerics=None, **kw):
        s = numerics.scf
        return pyscf_cphf.solve(fvind, mf.mo_energy, mf.mo_occ, -rhs,
                                max_cycle=s.multiplier_max_iter,
                                tol=s.multiplier_tol)[0]

    dmm.cphf_solve = pyscf_solve
    try:
        old = dipole()
    finally:
        dmm.cphf_solve = keep
    ok &= check(abs(old - fd) > 1e-8, "with pyscf's scf.cphf.solve it misses",
                f'{old - fd:+.1e}')
    return ok


def check_uhf():
    """Check 3."""
    ok = True
    # NH2, not OH: linear OH's degenerate pi orbitals make its orbital
    # Hessian singular (lowest eigenvalue -2.5e-10), and a random right-hand
    # side then has no solution; NH2's lowest eigenvalue is 0.08
    mol = gto.M(atom='N 0 0 0.149; H 0 0.799 -0.522; H 0 -0.799 -0.522',
                basis='6-31g', spin=1, verbose=0)
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    na, nb = mol.nelec
    nmo = mf.mo_coeff[0].shape[1]
    rng = np.random.default_rng(3)

    def sym(n):
        a = rng.standard_normal((n, n))
        return 1e-2 * (a + a.T)

    args = (sym(na), 1e-2 * rng.standard_normal((na, nmo - na)), sym(nmo - na),
            sym(nb), 1e-2 * rng.standard_normal((nb, nmo - nb)), sym(nmo - nb))
    # the equation as the function builds it, for its true residual
    seen = {}
    keep = dmm.cphf_solve

    def spy(coupling, diag, rhs, **kw):
        x = keep(coupling, diag, rhs, **kw)
        seen['res'] = np.abs(rhs - diag * x - coupling(x)).max()
        return x

    dmm.cphf_solve = spy
    try:
        # a tight tol, so the two solutions' difference is the shift's alone
        tight = Numerics(scf={'multiplier_tol': 1e-14, 'multiplier_max_iter': 100})
        a0, b0 = dmm.solve_cphf_relaxation_uhf(mf, na, nb, *args, tight)
        r0 = seen['res']
        # 1.0 lies above NH2's smallest gap (0.58), so it moves the preconditioner
        a1, b1 = dmm.solve_cphf_relaxation_uhf(mf, na, nb, *args, tight,
                                               level_shift=1.0)
        r1 = seen['res']
    finally:
        dmm.cphf_solve = keep
    ok &= check(max(r0, r1) < 1e-9, 'UHF: the solve satisfies its equation',
                f'{r0:.1e}, level shift 1.0: {r1:.1e}')
    d = max(np.abs(a0 - a1).max(), np.abs(b0 - b1).max())
    ok &= check(d < 1e-12, 'the preconditioner shift leaves the solution', f'{d:.1e}')
    return ok


def check_unreachable_tol():
    """Check 4."""
    mol = gto.M(atom=WATER_C2V, basis='6-31g', verbose=0)
    mf = tight_rhf(mol)
    fvind, e_ai, _ = rhf_equation(mf)
    flags = []
    with warnings.catch_warnings(record=True) as caught, numerical_flags.collecting(flags):
        warnings.simplefilter('always')
        x = cphf.solve(fvind, e_ai, np.ones_like(e_ai), numerics=Numerics(
            scf={'multiplier_tol': 1e-30, 'multiplier_max_iter': 2,
                 'multiplier_residual_tol': 1e-30}))
    warned = any(issubclass(w.category, cphf.CphfNotConverged) for w in caught)
    return check(warned and [f['flag'] for f in flags] == ['orbital_response_not_converged']
                 and np.isfinite(x).all(),
                 'an unreachable tol warns and flags orbital_response_not_converged',
                 str([f['flag'] for f in flags]))


def run():
    """Every check; True when all passed."""
    all_ok = True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        all_ok &= check_rhf_residual()
        all_ok &= check_mp2_dipole()
        all_ok &= check_uhf()
        all_ok &= check_unreachable_tol()
    return all_ok


def test_cphf_residual():
    assert run()


def test_a_solve_without_numerics_is_refused():
    """No defaults stand in for the run's Numerics: both entries refuse None."""
    d = np.array([1.0, 2.0])
    with pytest.raises(TypeError, match="cphf.solve_operator needs the run's Numerics"):
        cphf.solve_operator(lambda x: d * x, np.ones(2), d, None)
    with pytest.raises(TypeError, match="cphf.solve needs the run's Numerics"):
        cphf.solve(lambda x: 0.0 * x, d, np.ones(2), None)


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
