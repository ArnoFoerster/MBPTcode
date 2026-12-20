"""Nuclear forces of CC3 states on an RHF reference, dense: the ground state E_CC3 and an excited state
E_CC3 + omega, singlet or triplet (the Ms = 0 component), on the spin-orbital oracle Lagrangian
(SingleReference.CC.cc3.lagrangian_oracle). Small molecules only (whole triples arrays); the reference the multilevel
CC3 forces are checked against.

The Lagrangian over the unfolded manifold (singles, doubles, triples), as for CC2 (gradients.cc2.cc2_gradient):

    ground:   L_0 = E_c(t) + tbar . Omega(t),             tbar A = -eta,          eta = dE_c/dt;
    excited:  L_X = E_c(t) + <L| A(t) |R> + tbar_X . Omega(t),
              tbar_X A = -(eta + xi),   xi = d<L|A(t)|R>/dt,   <L|R> = 1 (singles, doubles and triples),

stationary in every amplitude and multiplier, so the force is the method-general engine's (df_correlation_force) on
gamma = sym(dL/df) and Gamma = dL/dB. The triples block of the Jacobian is A_33 = D3 (the bare canonical f), so the
triples of R, L and of every multiplier are explicit:

    R3 = A_3,SD R / (w - D3),   L3 = L A_SD,3 / (w - D3),   tbar3 = -(source3 + tbar_SD A_SD,3) / D3,

and the solves run on singles and doubles: the roots on the folded Jacobian A_eff(w) = A_SD,SD + A_SD,3 (w - D3)^-1
A_3,SD (right and left), the multipliers on A_SD,SD - A_SD,3 D3^-1 A_3,SD. Products are complex-step derivatives of
the oracle's residual (right) and its reverse pass (left). The CC3 ground state and roots come from the ee-cc3
solvers (cc3.model.CC3) and are polished on the oracle: the ground state to max |Omega| below the cc3 section's
cc2_ground_tol in at most its ground_max_cycle Jacobi steps, each root's right and left vectors to cc2_root_residual
(the frequency moved to the root at most omega_max_iter times). The multipliers converge to cc2_multiplier_tol by
GMRES (cc2_gmres_restart, cc2_multiplier_max_cycle). Products are exact: complex steps of CC3_ORACLE_COMPLEX_STEP.

The factors are the dense force engine's (df_correlation_force.RIFactors: b[Q, p, q] = B[nf + p, nf + q, Q]), so the
energy and its derivative pieces are one function of one set of factors. A reference, not a production path.
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import CC3_ORACLE_COMPLEX_STEP
from src.Base.numerics.numerics import required_numerics
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3 import lagrangian_oracle as c3
from src.SingleReference.CC.cc3.model import CC3
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.dfbase.packing import SPIN_PARITY
from src.SingleReference.CC.dfbase.space import core_hamiltonian
from src.Solvers.folded_davidson import model_root
from src.Solvers.gmres import restarted_gmres
from src.gradients import df_correlation_force as dcf
from src.gradients.isdf_mean_field import mean_field_skeleton_force

METHOD = 'cc3'


class CC3OracleNotConverged(RuntimeWarning):
    """A CC3 oracle solve (ground-state polish, root polish, multipliers) stopped short of its tolerance; the last
    iterate is kept."""


class CC3Reference:
    """CC3 on a density-fitted RHF mean field, on the oracle Lagrangian (module docstring). mf: converged,
    density-fitted; frozen: core orbitals left out; auxbasis: the correlation fit; numerics: the calculation's one
    Numerics, required (its cc3 section sets the ee-cc3 solvers and the oracle's tolerances)."""

    def __init__(self, mol, mf, frozen, auxbasis, numerics=None):
        dcf.jk_fit(mf)
        self.numerics = required_numerics(numerics, 'CC3Reference')
        self.mol, self.mf, self.nf, self.auxbasis = mol, mf, int(frozen), auxbasis
        self.ri = dcf.RIFactors(mol, mf, auxbasis, self.numerics)
        self.b = np.ascontiguousarray(self.ri.B[self.nf:, self.nf:, :].transpose(2, 0, 1))
        self.eps = np.asarray(mf.mo_energy, float)[self.nf:]
        self.f = np.diag(self.eps)
        self.no = mol.nelectron // 2 - self.nf
        self.h1 = core_hamiltonian(self.eps, self.b, self.no)
        # the canonical factors (the CC2 starts of the roots)
        self.canonical = (self.h1, self.b, self.eps)
        self.lay = c3.Layout(self.no, len(self.eps) - self.no)
        self._driver = None
        self.t = None
        self.e_c = None
        self.ground_residual = None
        self._roots = {}
        # the ee-cc3 CC3 frequencies of each spin before the oracle's polish
        self.ee_cc3_omegas = {}
        self._d = None

    @property
    def e_hf(self):
        return float(self.mf.e_tot)

    @property
    def e_cc3(self):
        return self.e_hf + self.ground()

    def denominators(self):
        """(D1, D2, {block: D3}) on the stored layout (orbital-energy differences, positive)."""
        if self._d is None:
            lay, eps = self.lay, self.eps
            e = eps[lay.spatial]
            ev, eo = e[lay.v], e[lay.o]
            d1 = ev[:, None] - eo[None, :]
            d2 = d1[:, None, :, None] + d1[None, :, None, :]
            eov, eoo = eps[self.no:], eps[:self.no]
            d3s = (eov[:, None, None] + eov[None, :, None] + eov[None, None, :])
            d3o = (eoo[:, None, None] + eoo[None, :, None] + eoo[None, None, :])
            d3 = d3s[:, :, :, None, None, None] - d3o[None, None, None]
            self._d = (d1, d2, {k: d3 for k in c3.TRIPLES})
        return self._d

    def space(self, spin='singlet'):
        """The ee-cc3 space of one spin (cc3.space.EESpace) on the reference's factors."""
        return EESpace(self.h1, self.b, self.eps, self.no, spin, numerics=self.numerics)

    def production(self, space):
        """The production model on a space of `space` (its ground state and roots)."""
        return CC3(space)

    def starts(self, spin, nstates):
        """[(omega, r1, r2)] of the lowest CC2 roots of one spin on the canonical factors: the roots' starts."""
        d = EESpace(*self.canonical, self.no, spin, numerics=self.numerics)
        CC2(d).ground()
        return [(r['omega'], r['r1'], r['r2']) for r in CC2(d).roots(nstates)]

    def back(self, gf, gB):
        """dL/df and dL/dB of the canonical factors from those of the reference's factors (the same here)."""
        return gf, gB

    # ---- the oracle on the reference's factors -------------------------------------------------------------------
    def residual(self, t):
        return c3.residual(t, self.f, self.b, self.no)

    def energy(self, t):
        return c3.energy(t, self.f, self.b, self.no)

    def triples_source(self, t):
        return c3.triples_source(t, self.f, self.b, self.no)

    def reverse(self, t, w, energy_weight=1.0):
        return c3.reverse(t, w, self.f, self.b, self.no, energy_weight=energy_weight)

    def ground(self):
        """E_c of CC3 on the oracle: the ee-cc3 ground state (cc3.model.CC3.ground), its T3 = -source / D3, and
        Jacobi polish steps on the oracle residual (D1, D2, T3 explicit) to max |Omega| below the cc3 section's
        cc2_ground_tol. Solved once."""
        if self.e_c is not None:
            return self.e_c
        d = self.space('singlet')
        self.production(d).ground()
        self._driver = d
        t = c3.from_closed_shell(d.t1, d.t2ab, self.lay)
        d1, d2, d3 = self.denominators()
        num = self.numerics.cc3
        res = np.inf
        for _ in range(num.ground_max_cycle):
            t = self._with_triples(t)
            r = self.residual(t)
            res = max(np.max(np.abs(r.t1)), np.max(np.abs(r.t2)))
            if res < num.cc2_ground_tol:
                break
            t = c3.Amplitudes(t.t1 - r.t1 / d1 * self.lay.mask1, t.t2 - r.t2 / d2 * self.lay.mask2, t.t3)
        else:
            flag('cc3_oracle_not_converged', f'CC3 oracle ground state: max|Omega| {res:.1e} after '
                 f'{num.ground_max_cycle} polish steps; the last iterate is kept', CC3OracleNotConverged)
        self.t = t
        self.ground_residual = float(res)
        self.e_c = float(self.energy(t))
        return self.e_c

    def _with_triples(self, t):
        """t with T3 = -<mu_3|[H^, T2]|0> / D3."""
        src = self.triples_source(t)
        d3 = self.denominators()[2]
        return c3.Amplitudes(t.t1, t.t2, {k: -src[k] / d3[k] for k in c3.TRIPLES})

    # ---- products ---------------------------------------------------------------------------------------------------
    def jacobian(self, x):
        """A x (every block, projected) at the ground state: the complex-step derivative of the residual along x."""
        h = CC3_ORACLE_COMPLEX_STEP
        tc = self.t.map(lambda a: a.astype(complex)) + x.scale(1j * h)
        return self.residual(tc).imag.scale(1.0 / h).project(self.lay)

    def left(self, y):
        """y A (every block, projected) at the ground state: the reverse pass of y . Omega."""
        return self.reverse(self.t, y, energy_weight=0.0)[0].project(self.lay)

    def right_triples(self, x, w):
        """R3 = A_3,SD x / (w - D3) of the singles and doubles of x."""
        a = self.jacobian(x.sd())
        d3 = self.denominators()[2]
        return {k: a.t3[k] / (w - d3[k]) for k in c3.TRIPLES}

    def left_triples(self, y, w):
        """L3 = y A_SD,3 / (w - D3) of the singles and doubles of y."""
        a = self.left(y.sd())
        d3 = self.denominators()[2]
        return {k: a.t3[k] / (w - d3[k]) for k in c3.TRIPLES}

    def folded_right(self, x, w):
        """A_eff(w) x on singles and doubles (triples of the result zero)."""
        full = c3.Amplitudes(x.t1, x.t2, self.right_triples(x, w))
        return self.jacobian(full).sd()

    def folded_left(self, y, w):
        full = c3.Amplitudes(y.t1, y.t2, self.left_triples(y, w))
        return self.left(full).sd()

    # ---- roots ------------------------------------------------------------------------------------------------------
    def roots(self, spin, nstates):
        """CC3 roots of one spin: [dict(omega, spin, R, L (unfolded, <L|R> = 1), residual)], lowest first. The ee-cc3
        roots (CC3.roots of SingleReference/CC/cc3/model.py, from the CC2 roots) polished on the oracle (`polish`)."""
        key = (spin, nstates)
        if key in self._roots:
            return self._roots[key]
        self.ground()
        starts = self.starts(spin, nstates)
        d = self.space(spin)
        d.share_ground_state(self._driver)
        raw = self.production(d).roots(starts)
        self.ee_cc3_omegas[spin] = [float(r['omega']) for r in raw]
        s = SPIN_PARITY[spin]
        out = []
        for r in raw:
            x = c3.from_ee_right(r['r1'], r['r2'], s, self.lay)
            out.append(self.polish(spin, (float(r['omega']), x)))
        out.sort(key=lambda r: r['omega'])
        self._roots[key] = out
        return out

    def polish(self, spin, start):
        """A CC3 root of the oracle from start = (omega, vector): the right vector by Davidson (Solvers.folded_davidson.model_root)
        on A_eff(wc) at fixed wc, wc updated to the root until it moves by less than the tolerance; the left vector at
        the right root's w the same way on the transposed product; both unfolded, scaled to <L|R> = 1, and omega the
        biorthogonal quotient <L|A|R>."""
        w0, x0 = start
        tol = self.numerics.cc3.cc2_root_residual
        d1, d2, _ = self.denominators()
        tmpl = x0.sd()
        sd_size = d1.size + d2.size

        def pack(a):
            return np.concatenate([a.t1.ravel(), a.t2.ravel()])

        def unpack(v):
            return c3.Amplitudes(v[:d1.size].reshape(d1.shape), v[d1.size:sd_size].reshape(d2.shape), tmpl.t3)
        dg = np.concatenate([d1.ravel(), d2.ravel()])
        w, x, res_r = w0, pack(x0.project(self.lay)), np.inf
        for _ in range(self.numerics.cc3.omega_max_iter):
            wc = w
            w, x, res_r = model_root(lambda v: (pack(self.folded_right(unpack(v), wc)), []), wc, x, dg, [], tol,
                                     numerics=self.numerics)
            if abs(w - wc) < tol:
                break
        R = unpack(x)
        R = c3.Amplitudes(R.t1, R.t2, self.right_triples(R, w))
        y, res_l = x, np.inf
        for _ in range(self.numerics.cc3.omega_max_iter):
            wl, y, res_l = model_root(lambda v: (pack(self.folded_left(unpack(v), w)), []), w, y, dg, [], tol,
                                     numerics=self.numerics)
            if abs(wl - w) < tol:
                break
        L = unpack(y)
        L = c3.Amplitudes(L.t1, L.t2, self.left_triples(L, w))
        L = L.scale(1.0 / L.dot(R))
        omega = float(L.dot(self.jacobian(R)))
        res = max(res_r, res_l)
        if not (res < tol and abs(wl - w) < tol):
            flag('cc3_oracle_not_converged', f'CC3 oracle {spin} root at {omega:.10f}: residual {res:.1e}, right - '
                 f'left {w - wl:.1e} Ha; kept', CC3OracleNotConverged)
        return dict(omega=omega, spin=spin, R=R, L=L, residual=float(res))


# ---- the Lagrangian -------------------------------------------------------------------------------------------------
def solve_multipliers(ref, source, flags=None):
    """tbar with P(tbar A) = -source over singles, doubles and triples: tbar3 = -(source3 + tbar_SD A_SD,3) / D3
    eliminated, restarted GMRES on singles and doubles preconditioned by D1, D2 to the cc3 section's
    cc2_multiplier_tol."""
    num = ref.numerics.cc3
    tol = num.cc2_multiplier_tol
    d1, d2, d3 = ref.denominators()
    n1 = d1.size
    tmpl = source.sd()

    def unpack(v):
        return c3.Amplitudes(v[:n1].reshape(d1.shape), v[n1:].reshape(d2.shape), tmpl.t3)

    def pack(a):
        return np.concatenate([a.t1.ravel(), a.t2.ravel()])

    def apply(v):
        y = unpack(v)
        a = ref.left(y)
        y3 = c3.Amplitudes(tmpl.t1 * 0, tmpl.t2 * 0, {k: -a.t3[k] / d3[k] for k in c3.TRIPLES})
        return pack(a) + pack(ref.left(y3))
    s3 = c3.Amplitudes(tmpl.t1 * 0, tmpl.t2 * 0, {k: source.t3[k] / d3[k] for k in c3.TRIPLES})
    rhs = -pack(source) + pack(ref.left(s3))
    x, res = restarted_gmres(apply, rhs, np.concatenate([d1.ravel(), d2.ravel()]), tol, num.cc2_gmres_restart,
                             num.cc2_multiplier_max_cycle, ref.numerics)
    if not res < tol:
        flag('cc3_oracle_not_converged', f'CC3 multipliers: residual {res:.1e} after {num.cc2_multiplier_max_cycle} '
             f'GMRES cycles; the last iterate is kept', CC3OracleNotConverged, into=flags)
    w = unpack(x)
    a = ref.left(w)
    return c3.Amplitudes(w.t1, w.t2, {k: -(source.t3[k] + a.t3[k]) / d3[k] for k in c3.TRIPLES})


def transition_seed(ref, L, R):
    """(xi = d<L|A|R>/dt (projected), d<L|A|R>/df, d<L|A|R>/dB): the complex-step derivative of the reverse pass of
    L . Omega along R."""
    h = CC3_ORACLE_COMPLEX_STEP
    tc = ref.t.map(lambda x: x.astype(complex)) + R.scale(1j * h)
    dt, df, dB = ref.reverse(tc, L, energy_weight=0.0)
    return dt.imag.scale(1.0 / h).project(ref.lay), df.imag / h, dB.imag / h


def lagrangian_pieces(ref, states=(), energy_weight=1.0, flags=None, source=None):
    """(gamma (nmo, nmo), Gamma (nmo, nmo, naux), multipliers) of energy_weight E_c + sum_k c_k <L_k| A |R_k> over
    states = [(c_k, left root, right root)] in the full MO layout of the force engine; source: the derivative of a
    further function of the ground amplitudes alone (Amplitudes, projected), added to the multipliers' source."""
    ref.ground()
    zero = ref.t.map(np.zeros_like)
    seed = ref.reverse(ref.t, zero, energy_weight=energy_weight)[0].project(ref.lay)
    source = seed if source is None else seed + source
    gf = np.zeros_like(ref.f)
    gB = np.zeros_like(ref.b)
    for c, lroot, rroot in states:
        xi, xf, xB = transition_seed(ref, lroot['L'], rroot['R'])
        source = source + xi.scale(c)
        gf += c * xf
        gB += c * xB
    w = solve_multipliers(ref, source, flags)
    _, df, dB = ref.reverse(ref.t, w, energy_weight=energy_weight)
    gf, gB = ref.back(gf + df, gB + dB)
    nmo, nf = ref.ri.B.shape[0], ref.nf
    gamma = np.zeros((nmo, nmo))
    gamma[nf:, nf:] = 0.5 * (gf + gf.T)
    Gam = np.zeros(ref.ri.B.shape)
    Gam[nf:, nf:, :] = gB.transpose(1, 2, 0)
    return gamma, Gam, w


def cc3_force(mol, mf, frozen, auxbasis, spin=None, root=0, nstates=None, numerics=None, flags=None, ref=None):
    """(dE/dR (natm, 3), info) of E_CC3 (spin None) or of CC3 root `root` of `spin` (E_CC3 + omega; nstates roots
    solved, root + 1 when None) on the dense engine. info: e_hf, e_c, omega, gamma (MO, relaxed), the root dict."""
    if ref is None:
        ref = CC3Reference(mol, mf, frozen, auxbasis, numerics)
    return force(ref, spin, root, nstates, flags)


def force(ref, spin=None, root=0, nstates=None, flags=None):
    """(dE/dR, info) as cc3_force on a reference (CC3Reference or a subclass on other factors)."""
    mol, mf = ref.mol, ref.mf
    ref.ground()
    states, info = [], dict(e_hf=ref.e_hf, e_c=ref.e_c, method=METHOD, ground_residual=ref.ground_residual)
    if spin is not None:
        r = ref.roots(spin, int(root) + 1 if nstates is None else nstates)[root]
        states = [(1.0, r, r)]
        info.update(omega=r['omega'], root=r)
    gamma0, Gam, _ = lagrangian_pieces(ref, states, flags=flags)
    fc, gamma, asym = dcf.correlation_force(mol, mf, ref.ri, gamma0, Gam, ref.nf, None, ref.numerics, flags)
    info.update(gamma=gamma, asym=asym)
    return mean_field_skeleton_force(mf, ref.numerics) + fc, info
