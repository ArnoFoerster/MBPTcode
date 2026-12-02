"""Barbieri-style Faddeev-ADC(3) (FTDA / FRPA): coupling='bare'.

The self-energy of Barbieri, Van Neck and Dickhoff is Sigma(omega) =
M^T R(omega) M: M the ADC(3) coupling (first-order amplitudes in every
channel), R(omega) = (omega N - H)^{-1} the Faddeev-resummed satellite
propagator of the pair channels (H = K + C + dH, N = 1 + dN). What pins what:

1. The coupling is M. The pencil (H, S) of build_pencil carries the ADC(3)
   coupling block unchanged, with S = diag(1, N).
2. R is Barbieri's propagator. The Faddeev equations as published (kernels
   with forward RPA phonon poles and energy-independent backward terms,
   solved at fixed E in the product space of the three lines) give
   (E N - H)^{-1} in both sectors.
2b. The self-energy. Sigma(omega) downfolded from the symmetric supermatrix
   equals M^T (omega N - H)^{-1} M at several omega (the N^{-1/2} of the
   symmetric frame is the square root of R, not a change of M).
3. FTDA. TDA phonons (dH = dN = 0) give the ADC(3) supermatrix exactly, with
   the same static self-energy: none (Hartree-Fock) and a fixed nonzero
   static_correction, as the MP2-relaxed production setting passes.
4. Restricted against spin-orbital through the CSF isometry, and the
   matrix-free operator against the dense builder.
5. The order of agreement (gate 1). Under v -> lam v at fixed orbital
   energies, the FRPA IPs minus the ADC(3) IPs go as lam^4: equal through
   third order, different at fourth.
6. The public API (ADCSolver faddeev_coupling / faddeev_phonons) and its
   guards.

The Ne gate (gate 2, Barbieri et al. 2007, aug-cc-pVTZ, Cartesian) is
test_faddeev_barbieri_neon.py.

Run: python tests/test_faddeev_barbieri.py, or under pytest.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import scipy.linalg as la

from src.SingleReference.ADC import ADCSolver, ADCSolverRestricted
from src.SingleReference.ADC import adc_r_faddeev as FR
from src.SingleReference.ADC import adc_u_faddeev as FU
from tests.test_faddeev_adc3 import build, check, csf_isometry, homo_root


def ionization_roots(H, norb, nocc, wmin=0.3):
    """IPs (ascending binding) of the main ionization root of each occupied
    orbital: the root below zero with the largest weight on that orbital."""
    w, X = np.linalg.eigh(H)
    ips = []
    for i in range(nocc):
        wt = X[i] ** 2 * (w < 0)
        k = int(np.argmax(wt))
        assert wt[k] > wmin, (i, wt[k])
        ips.append(-w[k])
    return np.array(ips)


# ---------------------------------------------------------------------------
# the Faddeev equations as published, in the spin-orbital product space
# ---------------------------------------------------------------------------

def _metric_eig(M, nfirst, mu):
    """Solutions of M z = w eta z, eta = diag(1_nfirst, -1), for M - mu eta
    positive definite: eta z = lam (M - mu eta) z, w = mu + 1/lam,
    z^T eta z = sign(lam). Returns (w, Z, sign)."""
    eta = np.ones(len(M))
    eta[nfirst:] = -1
    lam, Z = la.eigh(np.diag(eta), M - mu * np.diag(eta))
    return mu + 1.0 / lam, Z / np.sqrt(np.abs(lam))[None, :], np.sign(lam)


class LiteralFaddeev:
    """The 2p1h and 2h1p Faddeev equations of Barbieri, Van Neck and
    Dickhoff (PRA 76, 052503, appendix) and de Groote, Van Neck and Barbieri
    (PRA 83, 042517, appendices A and B), solved at fixed E in the product
    space of the three lines, from RPA phonons built here from <pq||rs>:

      2p1h (lines a, b, hole k):
        pp (a,b | k): 1/2 [X+ (E - w+ + e_k)^-1 Delta+^T + Y- Y-^T]
        ph (b,k | a) and (a,k | b): X (E - e_a - w)^-1 Delta^T + Y Y^T
      2h1p (lines i, j, particle a):
        hh (i,j | a): 1/2 [X- (E - w- + e_a)^-1 Delta-^T + Y+ Y+^T]
        ph (j,a | i) and (i,a | j): -X (E - e_i + w)^-1 Delta^T + Y Y^T

    Delta = X (w - pair energy). The energy-independent Y Y^T terms are the
    backward phonons. R^(i) = K_i (Rfree + R^(j) + R^(k)), Rfree = G0 (1 - P),
    R = Rfree + sum_i R^(i); the antisymmetrized block is 1/2 C^T R C."""

    def __init__(self, eps, g, no):
        self.eps, self.no = eps, no
        nso = len(eps)
        self.nv = nv = nso - no
        o, v = np.arange(no), np.arange(no, nso)
        self.eo, self.ev = eo, ev = eps[o], eps[v]
        D = (ev[:, None] - eo[None, :]).ravel()                  # (b, k), b outer
        A = np.diag(D) + np.einsum('bKkB->bkBK', g[np.ix_(v, o, o, v)]).reshape(nv * no, -1)
        B = np.einsum('bBkK->bkBK', g[np.ix_(v, v, o, o)]).reshape(nv * no, -1)
        w, Z, sg = _metric_eig(np.block([[A, B], [B, A]]), nv * no, 0.0)
        self.w_ph, Z = w[sg > 0], Z[:, sg > 0]
        self.X_ph, self.Y_ph = Z[:nv * no], Z[nv * no:]
        self.Delta_ph = self.X_ph * (self.w_ph[None, :] - D[:, None])
        pv = np.array(np.triu_indices(nv, 1)).T
        po = np.array(np.triu_indices(no, 1)).T
        gvv = g[np.ix_(v, v, v, v)][pv[:, 0], pv[:, 1]][:, pv[:, 0], pv[:, 1]]
        goo = g[np.ix_(o, o, o, o)][po[:, 0], po[:, 1]][:, po[:, 0], po[:, 1]]
        App = np.diag(ev[pv[:, 0]] + ev[pv[:, 1]]) + gvv
        Cpp = np.diag(eo[po[:, 0]] + eo[po[:, 1]]) - goo
        Bpp = g[np.ix_(v, v, o, o)][pv[:, 0], pv[:, 1]][:, po[:, 0], po[:, 1]]
        npp = len(pv)
        w, Z, sg = _metric_eig(np.block([[App, Bpp], [Bpp.T, -Cpp]]), npp,
                               eo[-1] + ev[0])
        add = sg > 0

        def ordered(Zp, pairs, m):
            out = np.zeros((m, m, Zp.shape[1]))
            out[pairs[:, 0], pairs[:, 1]] = Zp
            out[pairs[:, 1], pairs[:, 0]] = -Zp
            return out.reshape(m * m, -1)
        self.wa, self.wr = w[add], w[~add]
        self.Xpp = ordered(Z[:npp, add], pv, nv)
        self.Ympp = ordered(Z[:npp, ~add], pv, nv)
        self.Xhh = ordered(Z[npp:, ~add], po, no)
        self.Yphh = ordered(Z[npp:, add], po, no)
        self.Dpp = self.Xpp * (self.wa[None, :] - (ev[:, None] + ev[None, :]).ravel()[:, None])
        self.Dhh = self.Xhh * (self.wr[None, :] - (eo[:, None] + eo[None, :]).ravel()[:, None])

    @staticmethod
    def _solve(K, G0):
        N = len(G0)
        P = np.eye(N).reshape(K[3]).transpose(1, 0, 2, 3, 4, 5).reshape(N, N)
        Rfree = G0[:, None] * (np.eye(N) - P)
        K = K[:3]
        I = np.eye(N)
        big = np.block([[I, -K[0], -K[0]], [-K[1], I, -K[1]], [-K[2], -K[2], I]])
        Ri = la.solve(big, np.vstack([k @ Rfree for k in K]))
        return Rfree + Ri[:N] + Ri[N:2 * N] + Ri[2 * N:]

    def r_2p1h(self, E):
        """1/2 C^T R C over the configs (k; a<b), k outer."""
        nv, no, ev, eo = self.nv, self.no, self.ev, self.eo
        G0 = (1.0 / (E - ev[:, None, None] - ev[None, :, None] + eo[None, None, :])).ravel()
        shape = (nv, nv, no, nv, nv, no)
        K1, K2, K3 = (np.zeros(shape) for _ in range(3))
        for k in range(no):
            K3[:, :, k, :, :, k] = (0.5 * ((self.Xpp / (E - self.wa + eo[k])) @ self.Dpp.T
                                           + self.Ympp @ self.Ympp.T)).reshape(nv, nv, nv, nv)
        for a in range(nv):
            kp = ((self.X_ph / (E - ev[a] - self.w_ph)) @ self.Delta_ph.T
                  + self.Y_ph @ self.Y_ph.T).reshape(nv, no, nv, no)
            K1[a, :, :, a, :, :] = kp
            K2[:, a, :, :, a, :] = kp
        N = len(G0)
        R = self._solve([x.reshape(N, N) for x in (K1, K2, K3)] + [shape], G0)
        au, bu = np.triu_indices(nv, 1)
        C = np.zeros((N, no * len(au)))
        cols = np.arange(no * len(au))
        k = np.repeat(np.arange(no), len(au))
        a, b = np.tile(au, no), np.tile(bu, no)
        C[(a * nv + b) * no + k, cols] = np.sqrt(0.5)
        C[(b * nv + a) * no + k, cols] = -np.sqrt(0.5)
        return 0.5 * C.T @ R @ C

    def r_2h1p(self, E):
        """1/2 C^T R C over the configs (i<j; a), pair outer."""
        nv, no, ev, eo = self.nv, self.no, self.ev, self.eo
        G0 = (1.0 / (E - eo[:, None, None] - eo[None, :, None] + ev[None, None, :])).ravel()
        shape = (no, no, nv, no, no, nv)
        K1, K2, K3 = (np.zeros(shape) for _ in range(3))
        for a in range(nv):
            K3[:, :, a, :, :, a] = (0.5 * ((self.Xhh / (E - self.wr + ev[a])) @ self.Dhh.T
                                           + self.Yphh @ self.Yphh.T)).reshape(no, no, no, no)
        for i in range(no):
            kp = (-(self.X_ph / (E - eo[i] + self.w_ph)) @ self.Delta_ph.T
                  + self.Y_ph @ self.Y_ph.T).reshape(nv, no, nv, no).transpose(1, 0, 3, 2)
            K1[i, :, :, i, :, :] = kp
            K2[:, i, :, :, i, :] = kp
        N = len(G0)
        R = self._solve([x.reshape(N, N) for x in (K1, K2, K3)] + [shape], G0)
        iu, ju = np.triu_indices(no, 1)
        C = np.zeros((N, len(iu) * nv))
        cols = np.arange(len(iu) * nv)
        i, j = np.repeat(iu, nv), np.repeat(ju, nv)
        a = np.tile(np.arange(nv), len(iu))
        C[(i * no + j) * nv + a, cols] = np.sqrt(0.5)
        C[(j * no + i) * nv + a, cols] = -np.sqrt(0.5)
        return 0.5 * C.T @ R @ C


def check_literal_faddeev(so, no):
    """Our satellite resolvent (E N - H)^{-1} against the published Faddeev
    equations, both sectors, at energies away from the poles."""
    H, S = FU.build_pencil(so, no, channels=FU.pair_channels(so.eps, so.g, no,
                                                             route='phonon'),
                           coupling='bare')
    lit = LiteralFaddeev(so.eps, so.g, no)
    d = so.dimensions(no)
    o1, o2 = so.norb, so.norb + d['n2h1p']
    dev = 0.0
    for E in (-3.7, -1.3, 0.21, 1.9):
        Rp = la.inv(E * S[o2:, o2:] - H[o2:, o2:])
        Rh = la.inv(E * S[o1:o2, o1:o2] - H[o1:o2, o1:o2])
        dev = max(dev, np.abs(lit.r_2p1h(E) - Rp).max() / np.abs(Rp).max(),
                  np.abs(lit.r_2h1p(E) - Rh).max() / np.abs(Rh).max())
    return check(dev < 1e-10, '(E N - H)^{-1} == the published Faddeev equations '
                 '(RPA phonons, both sectors)', f'rel. {dev:.1e}')


def check_coupling_and_sigma(sr, nocc):
    ok = True
    norb = sr.norb
    ch = FR.pair_channels(sr.eps, nocc, B_aa=sr.B_aa, route='phonon')
    H, S = FR.build_pencil(sr, nocc, channels=ch, coupling='bare')
    H3 = sr.build_supermatrix(nocc)
    d = np.abs(H[norb:, :norb] - H3[norb:, :norb]).max()
    ok &= check(d < 1e-12, 'bare pencil coupling == ADC(3) coupling M', f'{d:.1e}')
    d = np.abs(S[:norb] - np.eye(len(S))[:norb]).max()
    ok &= check(d == 0.0, 'pencil metric S = diag(1, N)')
    Hs = FR.build_supermatrix(sr, nocc, channels=ch, coupling='bare')
    M, Hsat, N = H[norb:, :norb], H[norb:, norb:], S[norb:, norb:]
    Ms, Hss = Hs[norb:, :norb], Hs[norb:, norb:]
    dev = 0.0
    for om in (-3.1, -0.9, 0.37, 2.2):
        sig_bar = M.T @ la.solve(om * N - Hsat, M)
        sig_sym = Ms.T @ la.solve(om * np.eye(len(Hss)) - Hss, Ms)
        dev = max(dev, np.abs(sig_bar - sig_sym).max())
    ok &= check(dev < 1e-9, 'Sigma(omega) == M^T (omega N - H)^{-1} M', f'{dev:.1e}')
    # the generalized-eigen and symmetric spectra coincide
    e_gen = la.eigh(H, S, eigvals_only=True)
    e_sym = np.linalg.eigvalsh(Hs)
    d = np.abs(e_gen - e_sym).max()
    ok &= check(d < 1e-9, 'eig(H, S) == eig(symmetric supermatrix)', f'{d:.1e}')
    # differs from the dressed Faddeev-ADC(3)
    Hd = FR.build_supermatrix(sr, nocc, channels=ch)
    d = abs(homo_root(Hd, nocc - 1)[0] - homo_root(Hs, nocc - 1)[0])
    ok &= check(d > 1e-6, 'bare differs from the dressed coupling', f'HOMO {d:.2e} Eh')
    return ok


def check_ftda_is_adc3(sr, nocc):
    ch = FR.first_order_channels(sr.eps, nocc, sr.B_aa)
    H = FR.build_supermatrix(sr, nocc, channels=ch, coupling='bare')
    d = np.abs(H - sr.build_supermatrix(nocc)).max()
    return check(d < 1e-12, 'FTDA (TDA phonons, bare M) == ADC(3) supermatrix',
                 f'{d:.1e}')


def check_restricted_against_spin_orbital(sr, so, nocc):
    W = csf_isometry(sr, so, nocc)
    ch_r = FR.pair_channels(sr.eps, nocc, B_aa=sr.B_aa, route='phonon')
    ch_s = FU.pair_channels(so.eps, so.g, 2 * nocc, route='phonon')
    Hr = FR.build_supermatrix(sr, nocc, channels=ch_r, coupling='bare')
    Hs = FU.build_supermatrix(so, 2 * nocc, channels=ch_s, coupling='bare')
    d = np.abs(W.T @ Hs @ W - Hr).max()
    return check(d < 1e-9, 'restricted bare FRPA == spin-orbital through W', f'{d:.1e}')


def check_matrix_free(sr, nocc):
    ok = True
    for route in ('phonon', 'riccati'):
        ch = FR.pair_channels(sr.eps, nocc, B_aa=sr.B_aa, route=route)
        H = FR.build_supermatrix(sr, nocc, channels=ch, coupling='bare')
        aop, _, d = FR.build_operator(sr, nocc, channels=ch, coupling='bare')
        X = np.random.default_rng(11).standard_normal((d['nH'], 3))
        dev = max(np.abs(aop(x) - H @ x).max() for x in X.T)
        ok &= check(dev < 1e-9, f'bare aop == dense builder ({route})', f'{dev:.1e}')
    return ok


def lambda_differences(eps, B, nocc, lams):
    """{lam: FRPA(bare) IPs - ADC(3) IPs} for v -> lam v (B -> sqrt(lam) B)."""
    out = {}
    for lam in lams:
        Bl = np.sqrt(lam) * B
        s = ADCSolverRestricted.from_arrays(eps, None, B_aa=Bl, nocc=nocc)
        ch = FR.pair_channels(eps, nocc, Bl, route='phonon')
        Hf = FR.build_supermatrix(s, nocc, channels=ch, coupling='bare')
        H3 = s.build_supermatrix(nocc)
        out[lam] = (ionization_roots(Hf, s.norb, nocc)
                    - ionization_roots(H3, s.norb, nocc))
    return out


def check_lambda_order(mf, sr, nocc):
    """Gate 1: FRPA - ADC(3) ~ lam^4 for every main IP."""
    lams = (0.1, 0.05, 0.025)
    diff = lambda_differences(mf.mo_energy, sr.B_aa, nocc, lams)
    ok = True
    for i in range(nocc):
        d = np.array([diff[l][i] for l in lams])
        slopes = np.log(np.abs(d[:-1] / d[1:])) / np.log(2.0)
        c4 = d / np.array(lams) ** 4
        ok &= check(np.all(np.abs(slopes - 4.0) < 0.15),
                    f'orbital {i}: FRPA - ADC(3) ~ lam^4',
                    'slopes ' + ', '.join(f'{x:.3f}' for x in slopes)
                    + '; d/lam^4 ' + ', '.join(f'{x:.4e}' for x in c4))
    return ok


def check_solver_api(mf, nocc):
    ok = True
    s = ADCSolver(mf, level='faddeev_adc3', df=True, faddeev_coupling='bare')
    e, _ = s.solve(nroots=1, homo_index=nocc - 1, tol=1e-8)
    ok &= check(bool(np.all(s.last_result['conv'])), 'Davidson converged (FRPA)')
    sd = ADCSolver(mf, level='faddeev_adc3', df=True, matrix_free=False,
                   faddeev_coupling='bare')
    ed, _ = sd.solve()
    d = np.min(np.abs(ed - e[0]))
    ok &= check(d < 1e-7, 'FRPA Davidson HOMO root == dense spectrum',
                f'IP {-e[0] * 27.211386245988:.6f} eV, dev {d:.1e}')
    st = ADCSolver(mf, level='faddeev_adc3', df=True, matrix_free=False,
                   faddeev_coupling='bare', faddeev_phonons='tda')
    s3 = ADCSolver(mf, level='adc3', df=True, matrix_free=False)
    d = np.abs(st.build_supermatrix(nocc) - s3.build_supermatrix(nocc)).max()
    ok &= check(d < 1e-12, 'API FTDA == ADC(3)', f'{d:.1e}')
    # The production setting: FTDA with a nonzero static self-energy (the
    # MP2-relaxed one in SupInf) is ADC(3) with the same static_correction,
    # dense and matrix-free.
    rng = np.random.default_rng(7)
    sc = 0.01 * rng.standard_normal((st.norb, st.norb))
    sc = sc + sc.T
    d = np.abs(st.build_supermatrix(nocc, static_correction=sc)
               - s3.build_supermatrix(nocc, static_correction=sc)).max()
    ok &= check(d < 1e-12, 'API FTDA == ADC(3), nonzero static_correction '
                '(supermatrix)', f'{d:.1e}')
    sf = ADCSolver(mf, level='faddeev_adc3', df=True, faddeev_coupling='bare',
                   faddeev_phonons='tda')
    sa = ADCSolver(mf, level='adc3', df=True)
    ef, _ = sf.solve(static_correction=sc, nroots=1, homo_index=nocc - 1,
                     tol=1e-8)
    ea, _ = sa.solve(static_correction=sc, nroots=1, homo_index=nocc - 1,
                     tol=1e-8)
    d = abs(ef[0] - ea[0])
    ok &= check(d < 1e-9, 'API FTDA == ADC(3), nonzero static_correction '
                '(Davidson HOMO)', f'{d:.1e}')
    for kw, label in (({'level': 'adc3', 'faddeev_coupling': 'bare'},
                       'faddeev_coupling on adc3 is refused'),
                      ({'level': 'faddeev_adc3', 'faddeev_coupling': 'naked'},
                       'an unknown faddeev_coupling is refused'),
                      ({'level': 'faddeev_adc3', 'faddeev_phonons': 'tda'},
                       "phonons='tda' with the dressed coupling is refused"),
                      ({'level': 'faddeev_adc3', 'faddeev_phonons': 'tda',
                        'faddeev_coupling': 'bare', 'pair_route': 'riccati'},
                       "phonons='tda' with a pair_route is refused"),
                      ({'level': 'faddeev_adc3', 'faddeev_phonons': 'gw'},
                       'an unknown faddeev_phonons is refused'),
                      ({'level': 'faddeev_adc3', 'faddeev_coupling': 'bare',
                        'eh_triplet': 'off'},
                       "bare with eh_triplet='off' is refused"),
                      ({'level': 'faddeev_adc3', 'faddeev_coupling': 'bare',
                        'eh_triplet': 'first_order'},
                       "bare with eh_triplet='first_order' is refused"),
                      ({'level': 'faddeev_adc3', 'faddeev_coupling': 'bare',
                        'eh_kernel': 'drpa'},
                       "bare with eh_kernel='drpa' is refused"),
                      ({'level': 'faddeev_adc3', 'faddeev_coupling': 'bare',
                        'pair_route': 'ccd'},
                       "bare with pair_route='ccd' is refused"),
                      ({'level': 'faddeev_adc3', 'faddeev_coupling': 'bare',
                        'spin': 'spinorbital', 'df': False,
                        'matrix_free': False},
                       'bare on the spin-orbital branch is refused (ValueError)')):
        try:
            ADCSolver(mf, **{'df': True, **kw})
            ok &= check(False, label)
        except ValueError:
            ok &= check(True, label)
    return ok


def run():
    warnings.simplefilter('ignore')
    all_ok = True
    for basis in ('sto-3g', '6-31g'):
        mol, mf, sr, so = build(basis)
        nocc = mol.nelectron // 2
        print(f'\n== H2O/{basis}')
        all_ok &= check_coupling_and_sigma(sr, nocc)
        all_ok &= check_ftda_is_adc3(sr, nocc)
        all_ok &= check_restricted_against_spin_orbital(sr, so, nocc)
        all_ok &= check_matrix_free(sr, nocc)
        if basis == 'sto-3g':
            all_ok &= check_literal_faddeev(so, 2 * nocc)
            print('-- gate 1: order of agreement with ADC(3)')
            all_ok &= check_lambda_order(mf, sr, nocc)
    print('\n-- public API (H2O/6-31G)')
    all_ok &= check_solver_api(mf, nocc)
    print('\nALL PASSED' if all_ok else '\nFAILURES DETECTED')
    return all_ok


def test_faddeev_barbieri():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
