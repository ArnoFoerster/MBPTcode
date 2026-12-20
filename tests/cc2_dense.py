"""The dense RI-CC2 route: the test oracle of the folded one (src.gradients.cc2).

It holds every doubles vector whole in the three spin blocks (tests/cc2_lagrangian.py: the explicit Lagrangian and
its hand-written reverse pass), solves the ground state with stored doubles, polishes every root in the full
singles-doubles space, and takes the Jacobian's second derivatives by a complex step t -> t + i h R of the reverse
pass (exact to O(h^2), no cancellation). The folded route must give its numbers to round-off.

    ref = DenseReference(mol, mf, frozen, auxbasis, numerics)      # a CC2Reference on the dense route
    S = ref.roots('singlet', 2)                                     # root dicts with R, L (cc2_lagrangian.Amplitudes)
    gamma, Gam, w = lagrangian_pieces(ref, [(1.0, S[0], S[0])])

Every function here is the production code of the dense route before the folded one replaced it.
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (CC2_BIORTHOGONAL_MIN, CC2_GMRES_RESTART, CC2_GROUND_TOL,
                                         CC2_MULTIPLIER_MAX_CYCLE)
from src.Base.numerics.numerics import required_numerics
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.ccsdt.density import sd_density_blocks as sb
from src.SingleReference.CC.dfbase.packing import SPIN_PARITY
from src.Solvers.folded_davidson import model_root, overlap
from src.Solvers.gmres import restarted_gmres
from src.gradients import df_correlation_force as dcf
from src.gradients.cc2.cc2_folded import CC2MultipliersNotConverged
from src.gradients.cc2.reference import CC2Reference, CC2RootWarning
from src.SingleReference.CC.cc3.space import EESpace
from tests import cc2_lagrangian as cl

COMPLEX_STEP = 1e-30
# singlet amplitudes count as spin-symmetric when alpha and beta singles differ by at most this x max |t1a|
SPIN_SYMMETRY_TOL = 1e-12


class DenseReference(CC2Reference):
    """A CC2Reference on the dense route: the ground state with stored doubles (cc2.model.CC2.ground), roots with
    their doubles polished in the full space (`polish_roots`), right and left vectors R, L in the block metric of
    cc2_lagrangian with <L|R> = 1. ri: the dense engine's RIFactors (made here if None); a folded CC2Reference
    given the same ri stands on the same factors b."""

    def __init__(self, mol, mf, frozen, auxbasis, numerics=None, ri=None):
        numerics = required_numerics(numerics, 'DenseReference')
        if ri is None:
            ri = dcf.RIFactors(mol, mf, auxbasis, numerics)
        super().__init__(mol, mf, frozen, auxbasis, numerics, ri)
        change = {}
        if numerics.cc3.ground_conv_tol > CC2_GROUND_TOL:
            change['ground_conv_tol'] = CC2_GROUND_TOL
        if numerics.cc3.cc2_route != 'dense':
            change['cc2_route'] = 'dense'
        self._kernel_numerics = numerics.derive('the dense CC2 oracle', cc3=change) if change else numerics
        self.t, self._t2ab = None, None

    def driver(self, spin='singlet'):
        if spin not in self._drivers:
            d = EESpace(self.h1, self.b, self.eps, self.no, spin, numerics=self._kernel_numerics)
            if self.t is not None:
                d.set_amplitudes(self._t1, self._t2ab, label='cc2')
            self._drivers[spin] = d
        return self._drivers[spin]

    def ground(self):
        if self.e_c is None:
            d = self.driver('singlet')
            CC2(d).ground()
            self._t1, self._t2ab = d.t1, d.t2ab
            for other in self._drivers.values():
                if other is not d:
                    other.set_amplitudes(d.t1, d.t2ab, label='cc2')
            self.t = cl.singlet(d.t1, d.t2ab)
            self.e_c = float(cl.energy(self.t, self.f, self.b, self.no))
        return self.e_c

    def release_dressed(self):
        pass

    def roots(self, spin, nstates, polish=True):
        self.ground()
        raw = [_wrap(r, spin) for r in CC2(self.driver(spin)).roots(nstates)]
        return polish_roots(self, spin, raw) if polish else raw


def _wrap(r, spin):
    s = SPIN_PARITY[spin]
    return dict(r, spin=spin, R=cl.from_ee_right(r['r1'], r['r2'], s), L=cl.from_ee_left(r['l1'], r['l2'], s),
                residual=np.nan, converged=False)


def jacobian_product(ref, R):
    """A R at the reference's ground state: the complex-step derivative of the residual along R (exact)."""
    h = COMPLEX_STEP
    tc = ref.t.map(lambda x: x.astype(complex)) + R.scale(1j * h)
    return cl.residual(tc, ref.f, ref.b, ref.no).imag.scale(1.0 / h)


def left_product(ref, L):
    """L A (projected on the antisymmetric same-spin doubles) at the reference's ground state."""
    return cl.reverse(ref.t, L, ref.f, ref.b, ref.no, energy_weight=0.0)[0].project()


def polish_roots(ref, spin, roots):
    """The ee-cc3 CC2 roots of one spin refined in the full singles-doubles space to the cc3 section's
    cc2_root_residual: the Davidson of Solvers.folded_davidson.model_root on A (right) and on A^T (left, at the right
    frequency); the left vector scaled to <L|R> = 1, omega the biorthogonal quotient <L|A|R>; lowest first."""
    tol, diis_dir = ref.numerics.cc3.cc2_root_residual, ref.numerics.cc3.diis_dir
    d1, d2 = ref.driver(spin).d1, ref.driver(spin).d2
    diag = cl.Amplitudes(d1, d1, d2, d2, d2).ravel()
    tmpl = roots[0]['R']

    def right(v):
        return jacobian_product(ref, tmpl.like(v)).ravel(), []

    def left(v):
        return left_product(ref, tmpl.like(v)).ravel(), []
    found, out = [], []
    for r in roots:
        w0, x0 = float(r['omega']), r['R'].ravel()
        wr, x, rr = model_root(right, w0, x0, diag, [], tol, diis_dir)
        if any(overlap(x, y) > 0.5 for y in found):
            wr, x, rr = model_root(right, w0, x0, diag, list(found), tol, diis_dir)
        found.append(x)
        wl, y, rl = model_root(left, wr, r['L'].ravel(), diag, [], tol, diis_dir)
        R, L = tmpl.like(x), tmpl.like(y)
        L = L.scale(1.0 / L.dot(R))
        w = float(L.dot(jacobian_product(ref, R)))
        e = max(rr, rl)
        unit = abs(L.dot(R)) / (np.linalg.norm(L.ravel()) * np.linalg.norm(R.ravel()))
        converged = e < tol and abs(wr - wl) < tol
        if not converged or unit < CC2_BIORTHOGONAL_MIN:
            flag('cc2_near_complex_root', f'CC2 {spin} root at {w:.10f} Ha (dense): residual {e:.1e}', CC2RootWarning)
        out.append(dict(omega=w, spin=spin, R=R, L=L, r1=R.t1a, l1=L.t1a, residual=float(e),
                        converged=bool(converged), biorthogonal=float(unit)))
    order = np.argsort([x['omega'] for x in out], kind='stable')
    return [out[k_] for k_ in order]


def denominators(ref):
    o, v = slice(0, ref.no), slice(ref.no, None)
    d1 = ref.eps[v][:, None] - ref.eps[o][None, :]
    d2 = d1[:, None, :, None] + d1[None, :, None, :]
    return d1, d2


def solve_cc2_multipliers(ref, source, flags=None, shift=0.0):
    """w with P(w A) + shift w = -source: restarted GMRES on the block vector, preconditioned by 1 / (D + shift)."""
    tol = ref.numerics.cc3.cc2_multiplier_tol
    d1, d2 = denominators(ref)
    D = cl.Amplitudes(d1, d1, d2, d2, d2).map(lambda d: d + shift).ravel()

    def apply(v):
        w = source.like(v)
        return (cl.reverse(ref.t, w, ref.f, ref.b, ref.no, energy_weight=0.0)[0].project().ravel() + shift * v)
    x, res = restarted_gmres(apply, -source.ravel(), D, tol, CC2_GMRES_RESTART, CC2_MULTIPLIER_MAX_CYCLE,
                             ref.numerics)
    if not res < tol:
        flag('cc2_multipliers_not_converged', f'dense CC2 multipliers (shift {shift:.6f}): residual {res:.1e}',
             CC2MultipliersNotConverged, into=flags)
    return source.like(x)


def transition_seed(ref, L, R):
    """(xi = d<L|A|R>/dt (projected), d<L|A|R>/df, d<L|A|R>/dB) at fixed L, R: the complex-step derivative of the
    reverse pass of L . Omega along R."""
    h = COMPLEX_STEP
    tc = ref.t.map(lambda x: x.astype(complex)) + R.scale(1j * h)
    out = cl.reverse(tc, L, ref.f, ref.b, ref.no, energy_weight=0.0)
    return out[0].imag.scale(1.0 / h).project(), out[1].imag / h, out[2].imag / h


def layout(ref, gf, gB):
    """(gamma (nmo, nmo) symmetrized, Gamma (nmo, nmo, naux)) of active dS/df, dS/dB [Q, p, q]."""
    nmo, nf = ref.ri.B.shape[0], ref.nf
    gamma = np.zeros((nmo, nmo))
    gamma[nf:, nf:] = 0.5 * (gf + gf.T)
    Gam = np.zeros(ref.ri.B.shape)
    Gam[nf:, nf:, :] = gB.transpose(1, 2, 0)
    return gamma, Gam


def lagrangian_pieces(ref, states=(), energy_weight=1.0, flags=None):
    """(gamma, Gamma, multipliers) of energy_weight E_c + sum_k c_k <L_k| A |R_k> over states = [(c_k, left root,
    right root)] in the full MO layout of the force engine."""
    ref.ground()
    source = cl.reverse(ref.t, ref.t.map(np.zeros_like), ref.f, ref.b, ref.no,
                        energy_weight=energy_weight)[0].project()
    gf, gB = np.zeros_like(ref.f), np.zeros_like(ref.b)
    for c, lroot, rroot in states:
        xi, xf, xB = transition_seed(ref, lroot['L'], rroot['R'])
        source = source + xi.scale(c)
        gf += c * xf
        gB += c * xB
    w = solve_cc2_multipliers(ref, source, flags)
    out = cl.reverse(ref.t, w, ref.f, ref.b, ref.no, energy_weight=energy_weight)
    return layout(ref, gf + out[1], gB + out[2]) + (w,)


def force(ref, spin=None, root=None, flags=None):
    """(dE/dR, gamma relaxed) of E_CC2 (spin None) or of a root dict of `spin` on the dense force engine."""
    from src.gradients.isdf_mean_field import mean_field_skeleton_force
    ref.ground()
    states = [] if spin is None else [(1.0, root, root)]
    gamma0, Gam, _ = lagrangian_pieces(ref, states, flags=flags)
    fc, gamma, _ = dcf.correlation_force(ref.mol, ref.mf, ref.ri, gamma0, Gam, ref.nf, None, ref.numerics, flags)
    return mean_field_skeleton_force(ref.mf, ref.numerics) + fc, gamma


# ---- the spectrum's transition densities (gradients.cc2.cc2_spectrum) ------------------------------------------

def ground_multipliers(ref, flags=None):
    """tbar of E_CC2 (Amplitudes), solved once and kept on ref."""
    if ref.tbar is None:
        ref.ground()
        eta = cl.reverse(ref.t, ref.t.map(np.zeros_like), ref.f, ref.b, ref.no, energy_weight=1.0)[0].project()
        ref.tbar = solve_cc2_multipliers(ref, eta, flags)
    return ref.tbar


def _complex_reverse(ref, R, w, energy_weight):
    h = COMPLEX_STEP
    tc = ref.t.map(lambda x: x.astype(complex)) + R.scale(1j * h)
    dt, (dfa, dfb), _ = cl.reverse(tc, w, (ref.f, ref.f), ref.b, ref.no, energy_weight=energy_weight)
    return dt.imag.scale(1.0 / h).project(), dfa.imag / h, dfb.imag / h


def right_ground_density(ref, L, R, omega, method='lr', flags=None):
    """(alpha, beta) of <0|X|f> = eta^X R_f + M_f xi^X ('lr') or eta^X R_f ('eom')."""
    tbar = ground_multipliers(ref, flags)
    FR, da, db = _complex_reverse(ref, R, tbar, 1.0)
    if method == 'lr':
        M = solve_cc2_multipliers(ref, FR, flags, shift=omega)
        _, (ma, mb), _ = cl.reverse(ref.t, M, (ref.f, ref.f), ref.b, ref.no, energy_weight=0.0)
        da, db = da + ma, db + mb
    return da, db


def left_ground_density(ref, L):
    """(alpha, beta) of <f|X|0> = L_f xi^X."""
    _, (da, db), _ = cl.reverse(ref.t, L, (ref.f, ref.f), ref.b, ref.no, energy_weight=0.0)
    return da, db


def excited_density(ref, Lm, Rn):
    """(alpha, beta) of <m|X|n> = L_m A^X R_n."""
    _, da, db = _complex_reverse(ref, Rn, Lm, 0.0)
    return da, db


def ground_coupling_seeds(ref, r, flags=None):
    """{'F_0n': (gamma, Gamma), 'F_n0': (gamma, Gamma)} of the CC2 ground-excited coupling seeds of a root r
    (gradients.cc2.cc2_spectrum.ground_coupling_seeds without the transition densities), LR right moment."""
    tbar = ground_multipliers(ref, flags)
    h = COMPLEX_STEP
    tc = ref.t.map(lambda x: x.astype(complex)) + r['R'].scale(1j * h)
    dt, gf, gB = cl.reverse(tc, tbar, ref.f, ref.b, ref.no, energy_weight=1.0)
    gf, gB = gf.imag / h, gB.imag / h
    M = solve_cc2_multipliers(ref, dt.imag.scale(1.0 / h).project(), flags, shift=r['omega'])
    _, mf_, mB = cl.reverse(ref.t, M, ref.f, ref.b, ref.no, energy_weight=0.0)
    return {'F_0n': layout(ref, gf + mf_, gB + mB), 'F_n0': left_seed(ref, r['L'])}


def left_seed(ref, L):
    _, lf, lB = cl.reverse(ref.t, L, ref.f, ref.b, ref.no, energy_weight=0.0)
    return layout(ref, lf, lB)


# ---- the ground-excited coupling (gradients.cc2.cc2_ground_coupling) ------------------------------------------

def _spins(*xs):
    ok = all(np.abs(x.t1a - x.t1b).max() <= SPIN_SYMMETRY_TOL * max(1.0, float(np.abs(x.t1a).max())) for x in xs)
    return 'closed' if ok else 'both'


def _charge(ref, g):
    no, nv = ref.no, len(ref.eps) - ref.no
    occ = (np.arange(no), no + np.arange(no))
    vir = (2 * no + np.arange(nv), 2 * no + nv + np.arange(nv))
    idx = [np.r_[occ[s], vir[s]] for s in (0, 1)]
    return g[np.ix_(idx[0], idx[0])] + g[np.ix_(idx[1], idx[1])]


def exact_transition_density(ref, tbar, R):
    """(n, n) charge density <Lambda_0| e^-T p^+ q e^T |R~>, R~ = (r0 + R) e^T|HF>, r0 = -tbar . R."""
    r0 = -float(tbar.dot(R))
    sp = _spins(ref.t, tbar, R)
    t, l, r = sb.amplitude_blocks(ref.t), sb.amplitude_blocks(tbar, False), sb.amplitude_blocks(R)
    g = sb.transition_density(*l, *r, *t, spins=sp) + r0 * sb.ground_density(*t, *l, spins=sp)
    return _charge(ref, g)


def exact_left_density(ref, L):
    """(n, n) charge density <L| e^-T p^+ q e^T |0>."""
    sp = _spins(ref.t, L)
    return _charge(ref, sb.left_transition_density(*sb.amplitude_blocks(L, False), *sb.amplitude_blocks(ref.t),
                                                    spins=sp))


def _product_gradient(tbar, R):
    ga = np.einsum('abij,bj->ai', tbar.t2ab, R.t1b) + 4.0 * np.einsum('abij,bj->ai', tbar.t2aa, R.t1a)
    gb = np.einsum('abij,ai->bj', tbar.t2ab, R.t1a) + 4.0 * np.einsum('baji,ai->bj', tbar.t2bb, R.t1b)
    z = np.zeros_like(tbar.t2ab)
    return cl.Amplitudes(ga, gb, z, z.copy(), z.copy())


def forward_pieces(ref, R, omega, flags=None):
    """(gamma (nmo, nmo) charge, g (nmo, nmo), Gam (nmo, nmo, naux)) of F_0n's seed."""
    tbar = ground_multipliers(ref, flags)
    r0 = -float(tbar.dot(R))
    h = COMPLEX_STEP
    tc = ref.t.map(lambda x: x.astype(complex)) + R.scale(1j * h)
    dt, gf, gB = cl.reverse(tc, tbar, ref.f, ref.b, ref.no, energy_weight=1.0)
    FR = dt.imag.scale(1.0 / h).project()
    df_dt = (tbar.scale(-r0) - _product_gradient(tbar, R)).project()
    kappa = solve_cc2_multipliers(ref, df_dt - FR.scale(1.0 / omega), flags)
    _, kf, kB = cl.reverse(ref.t, kappa, ref.f, ref.b, ref.no, energy_weight=0.0)
    g, Gam = layout(ref, -gf.imag / h / omega + kf, -gB.imag / h / omega + kB)
    nmo, nf = ref.ri.B.shape[0], ref.nf
    gamma = np.zeros((nmo, nmo))
    gamma[nf:, nf:] = exact_transition_density(ref, tbar, R)
    return gamma, g, Gam


# ---- the spin-vibronic remainder (properties.cc2_spin_vibronic) ----------------------------------------------

def element_pieces(ref, L, R, h_act, flags=None):
    """(gamma, Gamma) of the t response of V = L A^{h} R at fixed L, R: N A = -dV/dt by the complex step on the
    spin-dependent Fock pair (f + c h, f - c h)."""
    h = COMPLEX_STEP
    c = 1.0 / max(np.abs(h_act).max(), 1e-300)
    tc = ref.t.map(lambda x: x.astype(complex)) + R.scale(1j * h)

    def xi(fa, fb):
        return cl.reverse(tc, L, (fa, fb), ref.b, ref.no, energy_weight=0.0)[0].imag.scale(1.0 / h).project()
    source = (xi(ref.f + c * h_act, ref.f - c * h_act) - xi(ref.f, ref.f)).scale(1.0 / c)
    N = solve_cc2_multipliers(ref, source, flags)
    _, gf, gB = cl.reverse(ref.t, N, ref.f, ref.b, ref.no, energy_weight=0.0)
    return layout(ref, gf, gB)


def cc2_ground_coupling(ref, r, numerics=None, flags=None):
    """(F_0n, F_n0) of a singlet root dict r on the dense route through the method-general layer
    (gradients.cc2.cc2_ground_coupling.cc2_ground_coupling, dense)."""
    from src.gradients.ground_coupling import GroundCouplingSeed, ground_coupling
    w = float(r['omega'])
    tbar = ground_multipliers(ref, flags)
    gam0, g0, G0 = forward_pieces(ref, r['R'], w, flags)
    g1, G1 = left_seed(ref, r['L'])
    gam1 = np.zeros_like(g1)
    gam1[ref.nf:, ref.nf:] = exact_left_density(ref, r['L'])
    f0n = GroundCouplingSeed('cc2', gam0, float(tbar.dot(r['R'])), 'dense', (ref.ri, g0, G0), ref.nf, {},
                             ket=('singlet', 0), weight=-1.0)
    fn0 = GroundCouplingSeed('cc2', gam1, 0.0, 'dense', (ref.ri, g1, G1), ref.nf, {}, bra=('singlet', 0),
                             ket=('ground', 0), weight=-1.0 / w)
    numerics = ref.numerics if numerics is None else numerics
    return tuple(np.asarray(ground_coupling(ref.mol, ref.mf, s, numerics, flags)[0], float) for s in (f0n, fn0))


def align(roots, dense):
    """The folded root dicts `roots` with each root's r1 and l1 signed as the dense root's of the same index (a root's
    vectors carry one free common sign; transition elements between two roots depend on it)."""
    out = []
    for f, d in zip(roots, dense):
        s = float(np.sign(np.vdot(f['r1'], d['R'].t1a)))
        out.append(dict(f, r1=s * np.asarray(f['r1']), l1=s * np.asarray(f['l1'])))
    return out
