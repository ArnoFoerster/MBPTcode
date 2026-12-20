"""The line-wise Bloch decoupling of quasi-boson G0W0 and its static
quasiparticle Hamiltonian (`GW.steom_window`).

Water cc-pVDZ (cc-pVDZ-RI fit), HF, RPA screening, window HOMO-2..LUMO+2:
- on HF the static matrix is diag(eps);
- the window eigenvalues of each line are eigenvalues of that line's
  upfolded matrix (f on the window, its own satellites only), and with every
  satellite (sector None) of the full upfolded matrix, to 1e-10 Ha: the
  decoupling is exact; a one-orbital window with every satellite gives the
  diagonal quasi-boson G0W0 root of `QPqb`;
- Newton columns solved by GMRES (large windows) give the dense Newton's
  block;
- h^T is the opposite-ordering sum at the row energy, zero between occupied
  and virtual orbitals;
- the line Hamiltonian is the Bloch block on each line's window, f + W S
  with the amplitudes at mu (the midpoint of the hole line's highest and the
  particle line's lowest window energy) on its outside columns, the
  window-outside elements kept (dropped with couple=False), nothing between
  the lines; no denominator mu - d comes near zero;
- the kernel amplitudes are the Bloch ones on window columns (zero for the
  other line's satellites) and W / (+-Omega) elsewhere;
- grid-subspace bosons spanning the particle-hole space give the dense
  Hamiltonian to 1e-8 Ha; with fewer vectors (ratio 5), and with AB-G0W0
  bosons, the window QP error is at most twice the error the same bosons give
  the diagonal G0W0 roots, plus 1e-6 eV, and no element moves by more than
  0.1 eV;
- the smooth window (`SmoothWindow()`): weight 1 on the frontier orbitals,
  in [0, 1] and 0 beyond the buffer, its slope the central difference to
  1e-8; the weighted Bloch block solves X = M o (f_PP + W_P S_B) to 1e-10
  Ha with S_B the amplitudes of X, and mu lies between the lines;
- a bad sector, and mu at the gap midpoint with no window orbital on one
  line, are refused.

Run: python tests/test_steom_window.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
from src.SingleReference.GW import steom_window as sw
from src.SingleReference.GW.quasi_boson import QPqb
from src.SingleReference.LinearResponse.space_time_subspace import subspace_solution
from src.Solvers.qp_equation import largest_weight_root
from tests.molecules import WATER

NOCC = 5


@pytest.fixture(scope='module')
def system():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-12)
    B = get_density_fitting_coefficients(mol, mf)
    eri = np.einsum('Kpq,Krs->pqrs', B, B, optimize=True)
    F = sw.static_fock(mf, mol)
    qp = QPqb(mf.mo_energy, eri, NOCC, screening='rpa')
    dense = sw.ProjectedBosons.from_dense(qp, F)
    P = np.arange(NOCC - 3, NOCC + 3)
    return dict(mol=mol, mf=mf, B=B, F=F, qp=qp, dense=dense, P=P,
                line=sw.line_hamiltonian(dense, P))


def upfolded_spectrum(bos, P, ks, F):
    WP = bos.couplings(P, ks).reshape(P.size, -1)
    d = bos.satellites(ks).ravel()
    H = np.zeros((P.size + d.size,) * 2)
    H[:P.size, :P.size] = F[np.ix_(P, P)]
    H[:P.size, P.size:] = WP
    H[P.size:, :P.size] = WP.T
    H[np.arange(P.size, H.shape[0]), np.arange(P.size, H.shape[0])] = d
    return np.linalg.eigvals(H).real


def window_qp(line, P):
    qp = line.qp_energies()
    return np.array([qp[int(p)] for p in P])


def diagonal_roots(bosons, P):
    d = bosons.satellites(np.arange(bosons.norb)).ravel()
    return np.array([largest_weight_root((bosons.couplings([p])[0] ** 2).ravel(), d,
                                         bosons.F[p, p])[0] for p in P])


def test_static_matrix_vanishes_on_hf(system):
    assert np.abs(system['F'] - np.diag(system['mf'].mo_energy)).max() < 1e-10


@pytest.mark.parametrize('sector', ('hole', 'particle', None))
def test_decoupled_block_is_exact(system, sector):
    bos, line = system['dense'], system['line']
    if sector is None:
        F, P, bl = bos.F, system['P'], sw.bloch_window(bos, system['P'])
    else:
        F, bl = bos.F + line.hT, line.bloch[sector]
        P = bl.P
    spectrum = upfolded_spectrum(bos, P, sw.sector_orbitals(bos, sector), F)
    for lam in np.asarray(bl.lam).real:
        assert np.abs(spectrum - lam).min() < 1e-10
    assert bl.residual < 1e-9


@pytest.mark.parametrize('p', (NOCC - 1, NOCC))
def test_one_orbital_window_is_the_diagonal_root(system, p):
    bl = sw.bloch_window(system['dense'], [p])
    assert abs(float(np.real(bl.lam[0])) - system['qp'].solve_diag(p)[0]) < 1e-10


def test_iterative_newton_is_the_dense_newton(system, monkeypatch):
    """A 14-orbital window solved with GMRES Newton columns gives the dense
    Newton's block to 1e-10 Ha."""
    P = np.arange(1, 15)
    dense = sw.bloch_window(system['dense'], P)
    monkeypatch.setattr(sw, 'BLOCH_DENSE_NEWTON_MAX', 0)
    krylov = sw.bloch_window(system['dense'], P)
    assert np.abs(krylov.H - dense.H).max() < 1e-10
    assert krylov.residual < 1e-9


def test_opposite_ordering_term(system):
    bos, hT = system['dense'], system['line'].hT
    W, eps, om = system['qp'].Wnu, system['mf'].mo_energy, bos.omega
    o, v = slice(0, NOCC), slice(NOCC, bos.norb)
    want_vv = np.einsum('akn,kbn,akn->ab', W[v, o], W[o, v],
                        1.0 / (eps[v, None, None] - eps[None, o, None] + om))
    want_oo = np.einsum('icn,cjn,icn->ij', W[o, v], W[v, o],
                        1.0 / (eps[o, None, None] - eps[None, v, None] - om))
    assert np.abs(hT[v, v] - want_vv).max() < 1e-12
    assert np.abs(hT[o, o] - want_oo).max() < 1e-12
    assert np.abs(hT[o, v]).max() == 0.0 and np.abs(hT[v, o]).max() == 0.0


@pytest.mark.parametrize('couple', (True, False))
def test_line_hamiltonian(system, couple):
    bos, P = system['dense'], system['P']
    line = system['line'] if couple else sw.line_hamiltonian(bos, P, couple=False)
    f = bos.F + line.hT
    hole, part = line.bloch['hole'], line.bloch['particle']
    assert line.mu == pytest.approx(0.5 * (np.max(np.real(hole.lam))
                                           + np.min(np.real(part.lam))), abs=1e-14)
    o, v = np.arange(NOCC), np.arange(NOCC, bos.norb)
    assert np.abs(line.H[np.ix_(o, v)]).max() == 0.0
    assert np.abs(line.H[np.ix_(v, o)]).max() == 0.0
    for sector, bl, rows in (('hole', hole, o), ('particle', part, v)):
        Pw = bl.P
        out = np.setdiff1d(rows, Pw)
        assert np.abs(line.H[np.ix_(Pw, Pw)] - bl.H).max() == 0.0
        W = bos.couplings(rows, rows)                              # (r, k, S)
        d = bos.satellites(rows)
        cols = f[np.ix_(rows, out)] + np.einsum('rkS,qkS,kS->rq', W, bos.couplings(out, rows),
                                                1.0 / (line.mu - d))
        win = f[np.ix_(rows, Pw)] + np.einsum('rkS,kSm->rm', W, bl.S)
        loc = np.flatnonzero(np.isin(rows, Pw))
        if couple:
            assert np.abs(line.H[np.ix_(Pw, out)]).max() > 1e-5
        else:
            cols[loc] = 0.0
            win[np.flatnonzero(~np.isin(rows, Pw))] = 0.0
        win[loc] = bl.H
        assert np.abs(line.H[np.ix_(rows, out)] - cols).max() < 1e-12
        assert np.abs(line.H[np.ix_(rows, Pw)] - win).max() < 1e-10
        assert line.record['sectors'][sector]['min_abs_mu_minus_d'] > 0.2


def test_kernel_amplitudes(system):
    bos, line = system['dense'], system['line']
    n = bos.norb
    S = line.amplitudes(np.arange(n), np.arange(n))                # (k, S, q)
    sign = np.where(np.arange(n) < NOCC, 1.0, -1.0)
    w0 = system['qp'].Wnu.transpose(1, 2, 0) / (sign[:, None, None] * bos.omega[None, :, None])
    window = np.concatenate([bl.P for bl in line.bloch.values()])
    out = np.setdiff1d(np.arange(n), window)
    assert np.abs(S[:, :, out] - w0[:, :, out]).max() < 1e-14
    for bl in line.bloch.values():
        other = np.setdiff1d(np.arange(n), bl.ks)
        assert np.abs(S[np.ix_(bl.ks, np.arange(bos.nbos), bl.P)] - bl.S).max() == 0.0
        assert np.abs(S[np.ix_(other, np.arange(bos.nbos), bl.P)]).max() == 0.0


def test_complete_subspace_is_the_dense_hamiltonian(system):
    numerics = Numerics(isdf={'level': 'G2', 'subspace': {'ratio': None}})
    mf, mol = system['mf'], system['mol']
    sp = subspace_solution(mol, mf.mo_coeff, mf.mo_energy, NOCC, system['B'], None, numerics)
    bos = sw.ProjectedBosons.from_subspace(mf.mo_energy, NOCC, system['F'], system['B'], sp)
    assert bos.nbos == NOCC * 19
    line = sw.line_hamiltonian(bos, system['P'])
    P = system['P']
    dqp = (window_qp(line, P) - window_qp(system['line'], P)) * HARTREE_TO_EV
    assert np.abs(dqp).max() < 1e-8
    assert np.abs(line.H - system['line'].H).max() < 1e-8


@pytest.mark.parametrize('source', ('ratio5', 'auxiliary'))
def test_projection_error_is_the_boson_basis_error(system, source):
    mf, mol, B, F, P = system['mf'], system['mol'], system['B'], system['F'], system['P']
    if source == 'auxiliary':
        bos = sw.ProjectedBosons.from_auxiliary(mf.mo_energy, NOCC, F, B)
    else:
        numerics = Numerics(isdf={'level': 'G2', 'subspace': {'ratio': 5.0}})
        sp = subspace_solution(mol, mf.mo_coeff, mf.mo_energy, NOCC, B, None, numerics)
        bos = sw.ProjectedBosons.from_subspace(mf.mo_energy, NOCC, F, B, sp)
    assert bos.nbos < NOCC * 19
    line = sw.line_hamiltonian(bos, P)
    err_qp = np.abs(window_qp(line, P) - window_qp(system['line'], P))
    err_g0w0 = np.abs(diagonal_roots(bos, P) - diagonal_roots(system['dense'], P))
    assert err_g0w0.max() > 1e-6 / HARTREE_TO_EV                # the basis is incomplete
    assert err_qp.max() * HARTREE_TO_EV <= 2 * err_g0w0.max() * HARTREE_TO_EV + 1e-6
    assert np.abs(line.H - system['line'].H).max() * HARTREE_TO_EV < 0.1


def test_record(system):
    rec = system['line'].record
    lo, hi = rec['laplace_interval']
    eps = system['mf'].mo_energy
    assert lo == pytest.approx(eps[NOCC - 1] - system['dense'].omega.min())
    assert hi == pytest.approx(eps[NOCC] + system['dense'].omega.min())
    assert lo < rec['mu'] < hi
    assert rec['couple'] is True and set(rec['sectors']) == {'hole', 'particle'}


def test_smooth_window(system):
    bos, win = system['dense'], sw.SmoothWindow()
    eps = np.asarray(bos.eps)
    w, slope = win.weights(eps, NOCC)
    assert w[NOCC - 1] == w[NOCC] == 1.0
    assert np.all((w >= 0.0) & (w <= 1.0))
    assert np.all(w[win.distances(eps, NOCC) >= win.core + win.buffer] == 0.0)
    h = 1e-7
    for u in np.flatnonzero((w > 0) & (w < 1)):
        x = win.distances(eps, NOCC)[u]
        wp = sw.SmoothWindow(core=win.core - h).weights(eps, NOCC)[0][u]
        wm = sw.SmoothWindow(core=win.core + h).weights(eps, NOCC)[0][u]
        assert abs((wp - wm) / (2 * h) - slope[u]) < 1e-8, (u, x)
    line = sw.line_hamiltonian(bos, win)
    f = bos.F + line.hT
    for sector, bl in line.bloch.items():
        P = np.asarray(bl.P)
        wa = w[P]
        M = np.where(np.eye(P.size, dtype=bool), 1.0, wa[:, None] * np.ones(P.size))
        rows = sw.sector_orbitals(bos, sector)
        WP = bos.couplings(P, rows).reshape(P.size, -1)
        SB = bl.S.real.reshape(-1, P.size)
        X = bl.H.real
        assert np.abs(X - M * (f[np.ix_(P, P)] + WP @ SB)).max() < 1e-10
        d = bos.satellites(rows).ravel()
        assert np.abs(SB @ X - d[:, None] * SB - WP.T).max() < 1e-10
    assert max(line.bloch['hole'].lam.real) < line.mu < min(line.bloch['particle'].lam.real)


def test_refusals(system):
    with pytest.raises(ValueError, match='sector'):
        sw.bloch_window(system['dense'], system['P'], sector='both')
    with pytest.raises(ValueError, match='mu'):
        sw.line_hamiltonian(system['dense'], np.arange(NOCC - 2, NOCC))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
