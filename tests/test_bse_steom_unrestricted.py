"""BSE and STEOM-type G0W0 on an unrestricted (UHF/UKS) reference.

  1. Closed-shell limit: a PBE0 water carried as UKS gives, on the dense DF
     route at the mean field and at G0W0, the restricted singlets and triplets
     together in the conserving channel and the restricted triplets in each
     spin-flip channel, Tamm-Dancoff and full, to 1e-10 Ha.
  2. The same on the ISDF route (dense and Davidson), with the per-spin
     quasiparticle diagonals equal to the restricted one.
  3. The TDHF/CIS limit (kernel='bare', Hartree-Fock NH2 doublet) against
     pyscf: the conserving roots against tdscf.uhf, the Tamm-Dancoff spin-flip
     roots against the GHF TDA spectrum (conserving and both flips together),
     and the full spin-flip A and B blocks against GHF get_ab element by element.
  4. The matrix-free Davidson against the dense matrices on the NH2 doublet,
     every channel, screened kernel.
  5. <S^2> of every channel against pyscf's FCI spin_square of the same vector
     expanded in determinants.
  6. STEOM: the closed-shell limit (water, AB bosons) against the restricted
     kernel's singlets and triplets; on NH2 the Davidson against the dense
     matrix, and the dMs = +1 roots are quartets.
  7. The front end: an unrestricted mean field reaches the new route, and its
     restricted-only inputs are refused.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto, scf, tdscf
from pyscf.fci import cistring, spin_op

from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
from src.SingleReference.BSE.solve import solve_bse
from src.SingleReference.BSE.unrestricted import (PairSpace, dense_matrices,
                                                  noccs_of, spin_square,
                                                  unrestricted_bse)
from src.SingleReference.GW import steom_singles as ss
from src.SingleReference.GW import steom_unrestricted as su
from src.SingleReference.GW import steom_window as sw
from src.SingleReference.GW.qp_solve import static_exchange_mean_field_matrix
from src.SingleReference.GW.space_time import separable_factors
from tests.isdf_test_grid import g1

EV = 27.211386245988
WATER = 'O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467'
NH2 = 'N 0 0 0.149; H 0 0.802 -0.521; H 0 -0.802 -0.521'
WINDOW = sw.SmoothWindow(core=0.0, buffer=2.0 / EV, tau=0.25 / EV)
TOL = 1e-10


def every_root():
    return Numerics(bse={'nroots': None})


def roots(n, tol=1e-8):
    return Numerics(bse={'nroots': n, 'conv_tol': tol})


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    rks = dft.RKS(mol, xc='pbe0').density_fit(auxbasis='cc-pvdz-jkfit')
    rks.conv_tol = 1e-11
    rks.kernel()
    return mol, rks, scf.addons.convert_to_uhf(rks)


@pytest.fixture(scope='module')
def nh2_hf():
    mol = gto.M(atom=NH2, basis='cc-pvdz', spin=1, verbose=0)
    uhf = scf.UHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
    uhf.conv_tol = 1e-12
    uhf.kernel()
    return mol, uhf


@pytest.fixture(scope='module')
def nh2_ks():
    mol = gto.M(atom=NH2, basis='cc-pvdz', spin=1, verbose=0)
    uks = dft.UKS(mol, xc='pbe0').density_fit(auxbasis='cc-pvdz-jkfit')
    uks.conv_tol = 1e-11
    uks.kernel()
    return mol, uks


def restricted(rks, qp, spin, tda=False, **kw):
    return np.sort(solve_bse(rks, solver='dense', qp=qp, spin=spin, tda=tda,
                             numerics=every_root(), **kw)[0])


# ------------------------------------------------------------ 1, 2
@pytest.mark.parametrize('qp', [False, 'G0W0'])
def test_closed_shell_limit_df(water, qp):
    mol, rks, uks = water
    for tda in (True, False):
        trip = restricted(rks, qp, 'triplet', tda, integrals='df')
        both = np.sort(np.concatenate([restricted(rks, qp, 'singlet', tda, integrals='df'), trip]))
        got = solve_bse(uks, solver='dense', integrals='df', qp=qp, tda=tda,
                        numerics=every_root())[0]
        assert np.abs(np.sort(got) - both).max() < TOL
        for sp in ('flip_up', 'flip_down'):
            got = unrestricted_bse(uks, solver='dense', integrals='df', qp=qp,
                                   spin=sp, tda=tda, numerics=every_root())[0]
            assert np.abs(np.sort(got) - trip).max() < TOL


@pytest.mark.parametrize('qp', [False, 'G0W0'])
def test_closed_shell_limit_isdf(water, qp):
    mol, rks, uks = water
    fr = separable_factors(rks, mol, counts=g1(mol), auxbasis='cc-pvdz-ri')
    fu = separable_factors(uks, mol, counts=g1(mol), auxbasis='cc-pvdz-ri')
    r = {s: solve_bse(rks, solver='dense', integrals='isdf', qp=qp, spin=s,
                      numerics=every_root(), factors=fr) for s in ('singlet', 'triplet')}
    both = np.sort(np.concatenate([r[s][0] for s in r]))
    om, _, _, info = solve_bse(uks, solver='dense', integrals='isdf', qp=qp,
                               numerics=every_root(), factors=fu)
    assert np.abs(np.sort(om) - both).max() < TOL
    for s in range(2):
        assert np.abs(info['eps'][s] - r['singlet'][3]['eps']).max() < TOL
    dav = solve_bse(uks, solver='davidson', integrals='isdf', qp=qp,
                    numerics=roots(6), factors=fu)[0]
    assert np.abs(dav - both[:6]).max() < 1e-9


# ------------------------------------------------------------ 3
def test_tdhf_limit_conserving(nh2_hf):
    mol, uhf = nh2_hf
    for tda, cls in ((True, tdscf.uhf.TDA), (False, tdscf.uhf.TDHF)):
        td = cls(uhf)
        td.nstates, td.conv_tol = 8, 1e-11
        td.kernel()
        got = unrestricted_bse(uhf, solver='dense', integrals='df', qp=False,
                               kernel='bare', tda=tda, numerics=every_root())[0]
        assert np.abs(got[:8] - np.sort(td.e)).max() < 1e-9


def test_tdhf_limit_flip_tda_against_ghf(nh2_hf):
    mol, uhf = nh2_hf
    td = tdscf.ghf.TDA(scf.addons.convert_to_ghf(uhf))
    td.nstates, td.conv_tol = 30, 1e-11
    td.kernel()
    ours = np.sort(np.concatenate([
        unrestricted_bse(uhf, solver='dense', integrals='df', qp=False, kernel='bare',
                         spin=sp, tda=True, numerics=every_root())[0]
        for sp in ('conserving', 'flip_up', 'flip_down')]))
    assert np.abs(ours[:30] - np.sort(td.e)).max() < 1e-9


def _ghf_map(uhf, ghf):
    """For each GHF orbital: (spin, UHF index, sign)."""
    nao = uhf.mol.nao
    S = uhf.mol.intor_symmetric('int1e_ovlp')
    out = []
    for p in range(ghf.mo_coeff.shape[1]):
        c = ghf.mo_coeff[:, p]
        s = 0 if np.linalg.norm(c[:nao]) > np.linalg.norm(c[nao:]) else 1
        ov = uhf.mo_coeff[s].T @ S @ c[s * nao:(s + 1) * nao]
        q = int(np.argmax(np.abs(ov)))
        out.append((s, q, float(np.sign(ov[q]))))
    return out


def _exact_factors(mol, mo_coeff):
    """Three-index factors of the exact (pq|rs) of each spin: (pq|rs) =
    L_pq . L_rs from the eigendecomposition of the AO ERI matrix."""
    nao = mol.nao
    eri = mol.intor('int2e', aosym='s1').reshape(nao * nao, nao * nao)
    e, v = np.linalg.eigh(eri)
    keep = e > 1e-12 * e.max()
    L = (v[:, keep] * np.sqrt(e[keep])).T.reshape(-1, nao, nao)
    return tuple(np.einsum('Kmn,mp,nq->Kpq', L, c, c, optimize=True) for c in mo_coeff)


def test_full_flip_blocks_against_ghf():
    """A and B of the coupled flip space, bare exchange, element by element
    against pyscf's GHF get_ab (exact integrals on both sides)."""
    mol = gto.M(atom=NH2, basis='6-31g', spin=1, verbose=0)
    uhf = scf.UHF(mol)
    uhf.conv_tol = 1e-12
    uhf.kernel()
    ghf = scf.addons.convert_to_ghf(uhf)
    a, b = tdscf.ghf.TDHF(ghf).get_ab()
    nocc = noccs_of(uhf)
    n = uhf.mo_coeff[0].shape[1]
    space = PairSpace('flip_up', nocc, n)
    B = _exact_factors(mol, uhf.mo_coeff)
    A_ours, B_ours = dense_matrices(space, uhf.mo_energy, B, None, nocc)
    gmap = _ghf_map(uhf, ghf)
    no_g = int(np.count_nonzero(ghf.mo_occ > 0.5))
    # our pair index of every GHF (i, a) spin-flip pair
    index, sign = {}, {}
    for blk, (so, sv, o, v) in enumerate(space.blocks):
        for gi in range(no_g):
            si, qi, gi_sign = gmap[gi]
            if si != so:
                continue
            for ga in range(no_g, len(gmap)):
                sa, qa, ga_sign = gmap[ga]
                if sa != sv:
                    continue
                index[(gi, ga - no_g)] = space.offsets[blk] + qi * v + (qa - (n - v))
                sign[(gi, ga - no_g)] = gi_sign * ga_sign
    keys = list(index)
    assert len(keys) == space.size
    rows = np.array([index[k] for k in keys])
    sg = np.array([sign[k] for k in keys])
    ga = np.array([[a[i, x, j, y] for (j, y) in keys] for (i, x) in keys])
    gb = np.array([[b[i, x, j, y] for (j, y) in keys] for (i, x) in keys])
    ours_a = A_ours[np.ix_(rows, rows)] * np.outer(sg, sg)
    ours_b = B_ours[np.ix_(rows, rows)] * np.outer(sg, sg)
    assert np.abs(ours_a - ga).max() < 1e-9
    assert np.abs(ours_b - gb).max() < 1e-9


# ------------------------------------------------------------ 4
@pytest.mark.parametrize('spin', ['conserving', 'flip_up', 'flip_down'])
def test_davidson_matches_dense(nh2_ks, spin):
    mol, uks = nh2_ks
    # BSE@mean-field of this UKS doublet is Casida-unstable (A + B indefinite);
    # the full conserving problem runs at G0W0, where it is stable
    cases = ((True, False), (False, 'G0W0')) if spin == 'conserving' else ((True, False),)
    for tda, qp in cases:
        dense = unrestricted_bse(uks, solver='dense', integrals='df', qp=qp, spin=spin,
                                 tda=tda, numerics=every_root())
        dav = unrestricted_bse(uks, solver='davidson', integrals='df', qp=dense[3]['eps'],
                               spin=spin, tda=tda, numerics=roots(5))[0]
        dense = dense[0]
        assert np.abs(dav - dense[:5]).max() < 1e-9


def test_full_flip_refused_on_davidson(nh2_ks):
    mol, uks = nh2_ks
    with pytest.raises(NotImplementedError, match='non-Hermitian'):
        unrestricted_bse(uks, solver='davidson', integrals='df', qp=False,
                         spin='flip_up', tda=False, numerics=roots(3))


def test_full_flip_dense_quartets(nh2_ks):
    """The full dMs = +1 roots of the screened kernel are quartets, at or
    below the Tamm-Dancoff ones."""
    mol, uks = nh2_ks
    full = unrestricted_bse(uks, solver='dense', integrals='df', qp=False,
                            spin='flip_up', tda=False, numerics=roots(4))
    tda = unrestricted_bse(uks, solver='dense', integrals='df', qp=False,
                           spin='flip_up', tda=True, numerics=roots(4))
    assert np.all(full[0] <= tda[0] + 1e-10)
    assert np.all(np.abs(full[3]['s2'] - 3.75) < 0.05)
    assert np.all(full[3]['channel_weight'] > 0.9)


# ------------------------------------------------------------ 5
def _fci_s2(mf, vec, nelec):
    n = mf.mol.nao
    return spin_op.spin_square(vec, n, nelec, mo_coeff=mf.mo_coeff,
                               ovlp=mf.mol.intor('int1e_ovlp'))[0]


def _conserving_vector(n, nelec, xa, xb):
    c = np.zeros((cistring.num_strings(n, nelec[0]), cistring.num_strings(n, nelec[1])))
    for a, i, addr, sg in cistring.gen_linkstr_index(range(n), nelec[0])[0]:
        if a >= nelec[0] and i < nelec[0]:
            c[addr, 0] += sg * xa[i, a - nelec[0]]
    for a, i, addr, sg in cistring.gen_linkstr_index(range(n), nelec[1])[0]:
        if a >= nelec[1] and i < nelec[1]:
            c[0, addr] += sg * xb[i, a - nelec[1]]
    return c


def _flip_vector(n, nelec, up, x):
    """sum x_ia a+_a a_i |0>, a of the gaining spin, i of the losing one."""
    gain, lose = (nelec[0], nelec[1]) if up else (nelec[1], nelec[0])
    cre = cistring.gen_cre_str_index(range(n), gain)[0]
    des = cistring.gen_des_str_index(range(n), lose)[0]
    c = np.zeros((cistring.num_strings(n, gain + 1), cistring.num_strings(n, lose - 1)))
    for a, _, adda, sa in cre:
        if a < gain:
            continue
        for _, i, addi, si in des:
            c[adda, addi] += sa * si * x[i, a - gain]
    if up:
        return c, (nelec[0] + 1, nelec[1] - 1)
    return c.T, (nelec[0] - 1, nelec[1] + 1)


def test_spin_square_against_fci():
    mol = gto.M(atom=NH2, basis='6-31g', spin=1, verbose=0)
    uhf = scf.UHF(mol).density_fit(auxbasis='def2-universal-jkfit')
    uhf.kernel()
    n, (na, nb) = mol.nao, mol.nelec
    for spin in ('conserving', 'flip_up', 'flip_down'):
        om, X, Y, info = unrestricted_bse(uhf, solver='dense', integrals='df', qp=False,
                                          spin=spin, tda=True, numerics=roots(6))
        for r in range(6):
            x = X[:, r]
            if spin == 'conserving':
                va, vb = n - na, n - nb
                vec, nel = _conserving_vector(n, (na, nb), x[:na * va].reshape(na, va),
                                              x[na * va:].reshape(nb, vb)), (na, nb)
            else:
                up = spin == 'flip_up'
                vec, nel = _flip_vector(n, (na, nb), up, x.reshape(nb if up else na, -1))
            vec = vec / np.linalg.norm(vec)
            assert abs(_fci_s2(uhf, vec, nel) - info['s2'][r]) < 1e-10


def test_spin_square_closed_shell_limit(water):
    mol, rks, uks = water
    om, X, Y, info = unrestricted_bse(uks, solver='dense', integrals='df', qp=False,
                                      tda=True, numerics=roots(8))
    # every root is a singlet (0) or a triplet (2)
    assert np.all(np.minimum(np.abs(info['s2']), np.abs(info['s2'] - 2.0)) < 1e-8)


# ------------------------------------------------------------ 6
def test_steom_closed_shell_limit(water):
    mol, rks, uks = water
    no = mol.nelectron // 2
    B = np.asarray(get_density_fitting_coefficients(mol, rks, representation='spatial'))
    F = np.diag(rks.mo_energy) + static_exchange_mean_field_matrix(rks, mol)
    line = sw.line_hamiltonian(sw.ProjectedBosons.from_auxiliary(rks.mo_energy, no, F, B), WINDOW)
    ev = {s: np.sort(np.linalg.eigvals(ss.SinglesKernel(line, s).dense()).real)
          for s in ('singlet', 'triplet')}
    Bu = tuple(np.asarray(b) for b in get_density_fitting_coefficients(mol, uks, representation='spatial'))
    st = static_exchange_mean_field_matrix(uks, mol)
    Fu = [np.diag(uks.mo_energy[s]) + st[s] for s in range(2)]
    om, rho = su.auxiliary_bosons_unrestricted(uks.mo_energy, (no, no), Bu)
    lines = su.unrestricted_lines(su.spin_bosons(uks.mo_energy, (no, no), Fu, om, rho, Bu), WINDOW)
    for s in range(2):
        assert np.abs(lines[s].H - line.H).max() < TOL
    both = np.sort(np.concatenate([ev['singlet'], ev['triplet']]))
    got = np.sort(np.linalg.eigvals(su.UnrestrictedSinglesKernel(lines, 'conserving').dense()).real)
    assert np.abs(got - both).max() < TOL
    for sp in ('flip_up', 'flip_down'):
        got = np.sort(np.linalg.eigvals(su.UnrestrictedSinglesKernel(lines, sp).dense()).real)
        assert np.abs(got - ev['triplet']).max() < TOL


@pytest.mark.parametrize('spin', ['conserving', 'flip_up', 'flip_down'])
def test_steom_open_shell(nh2_ks, spin):
    mol, uks = nh2_ks
    r, lines = su.steom_unrestricted(uks, mol, WINDOW, spin=spin, numerics=roots(4),
                                     bosons='dense')
    k = su.UnrestrictedSinglesKernel(lines, spin)
    dense = np.sort(np.linalg.eigvals(k.dense()).real)
    assert np.abs(r.energies - dense[:4]).max() < 1e-8
    if spin == 'flip_up':
        s2 = spin_square(uks, mol, spin, r.vectors.T)
        assert np.all(np.abs(s2 - 3.75) < 0.05)


# ------------------------------------------------------------ 7
def test_front_end_refusals(nh2_ks):
    mol, uks = nh2_ks
    with pytest.raises(ValueError, match='conserving'):
        solve_bse(uks, solver='dense', integrals='df', qp=False, spin='singlet',
                  numerics=every_root())
    with pytest.raises(NotImplementedError, match='three-index'):
        solve_bse(uks, solver='dense', integrals='full', qp=False, numerics=every_root())
    with pytest.raises(ValueError, match='nocc'):
        solve_bse(uks, nocc=4, solver='dense', integrals='df', qp=False,
                  numerics=every_root())
    with pytest.raises(NotImplementedError, match='evGW'):
        solve_bse(uks, solver='dense', integrals='df', self_consistency='evGW',
                  numerics=every_root())
