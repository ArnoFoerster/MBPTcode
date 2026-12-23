"""Forward tangent of Omega's partials with a quasiparticle Hamiltonian (modes
'A_sw' and 'full' of `quasi_boson_hamiltonian.QBHamiltonian`, mode B) on the
dense quasi-boson route: the target tangent of the analytic Hessian beyond
the diagonal mode.

With a Hamiltonian H over the quasiparticle set the BSE's one-body block is
A_ia,jb = delta_ij H_ab - delta_ab H_ij, so Omega reads H through
h_bar = dOmega/dH, and H is a function Phi(y) of a few intermediates: the
set's roots, the mean-field eps (in mu, the Kohn-Sham gaps and the pole
positions), the static block <a|Sigma_x - v_xc|b> and the Fock matrix's
off-diagonal beside it on a Kohn-Sham reference, and the exact pole sums

    P_ab(w, k) = sum_x W_ax W_bx / (w - d_x)^k
               = 2 sum_s u_as^T phi_s(S) u_bs,
    phi_s(x) = 1 / (sqrt x (w - eps_s + s_s sqrt x)^k),

in the plasmon frame of `quasi_boson_tangent`, at energies that are
themselves functions of y (mu, a Kohn-Sham pair's mean ebar, the roots).
Omega's partials through H are Phi'(y)^T h_bar and their tangent is

    Phi''(y)[dy]^T h_bar + Phi'(y)^T dh_bar.

Phi is rebuilt here on `Jet`s, second-order forward numbers that carry a
value, its tangent along the nuclear direction, the gradient over the
intermediates and that gradient's tangent: the same algebra as
`QBHamiltonian.build`, `KSBlockPair.forward`, `KSCluster.forward`,
`KSBlock.apply`,
`qp_switch.unit_switch`, `qp_window._edge_mean` and `qp_ks_block.pole_gate`,
written once more because those modules are not jet-generic. The tests pin
this H and its first derivative to theirs. Every ingredient is C2: the
quintic switches, the edge means, the normalizer, the 2x2 inverse and
square root in closed form, a cluster's M^-1/2 by Daleckii-Krein, and the
gate as a symmetric function of the two eigenvalues of M = 1 - Sigma'(ebar).

The pole sums' adjoints at fixed energy, and those adjoints' tangents, are
the Daleckii-Krein maps of stage one (`PlasmonPoleSums`), grouped by energy
and pole power so that every second-order map is taken once per (energy,
orbital s), not once per pair.
"""
import copy
from collections import defaultdict

import numpy as np

from src.Base.numerics.constants import QP_KS_BLOCK_POLE_GATE
from src.Base.utils.smoothstep import quintic_step
from src.gradients.gwbse.quasi_boson_tangent import (OmegaTangent,
                                                     divided_differences,
                                                     frechet2, pole_atoms)

#: A gate's two eigenvalues closer than this (relative) with the gate on its
#: ramp: the eigenvalue form of g has no derivative there.
GATE_ISOTROPIC_TOL = 1e-7


# ---------------------------------------------------------------------------
# second-order forward numbers
# ---------------------------------------------------------------------------

class Jet:
    """v, its tangent t along the nuclear direction, its gradient g over
    the intermediates ({slot: value}) and g's tangent gt."""

    __slots__ = ('v', 't', 'g', 'gt')

    def __init__(self, v, t=0.0, g=None, gt=None):
        self.v, self.t = float(v), float(t)
        self.g = {} if g is None else g
        self.gt = {} if gt is None else gt

    @classmethod
    def variable(cls, slot, v, t):
        return cls(v, t, {slot: 1.0}, {})

    @staticmethod
    def _lift(x):
        return x if isinstance(x, Jet) else Jet(x)

    def __add__(self, o):
        o = Jet._lift(o)
        return Jet(self.v + o.v, self.t + o.t, _axpy(self.g, 1.0, o.g),
                   _axpy(self.gt, 1.0, o.gt))

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.v, -self.t, _scale(self.g, -1.0),
                   _scale(self.gt, -1.0))

    def __sub__(self, o):
        return self + (-Jet._lift(o))

    def __rsub__(self, o):
        return Jet._lift(o) - self

    def __mul__(self, o):
        o = Jet._lift(o)
        g = _comb(self.g, o.v, o.g, self.v)
        gt = _comb(self.gt, o.v, o.gt, self.v)
        gt = _axpy(gt, o.t, self.g)
        gt = _axpy(gt, self.t, o.g)
        return Jet(self.v * o.v, self.t * o.v + self.v * o.t, g, gt)

    __rmul__ = __mul__

    def apply(self, f0, f1, f2):
        """f(self) from f, f' and f'' at self.v."""
        gt = _axpy(_scale(self.gt, f1), f2 * self.t, self.g)
        return Jet(f0, f1 * self.t, _scale(self.g, f1), gt)

    def reciprocal(self):
        r = 1.0 / self.v
        return self.apply(r, -r * r, 2.0 * r ** 3)

    def __truediv__(self, o):
        return self * Jet._lift(o).reciprocal()

    def __rtruediv__(self, o):
        return Jet._lift(o) * self.reciprocal()

    def sqrt(self):
        r = np.sqrt(self.v)
        return self.apply(r, 0.5 / r, -0.25 / (r * self.v))


def _scale(a, c):
    return {k: c * v for k, v in a.items()} if c != 0.0 else {}


def _axpy(a, c, b):
    """a + c b on sparse gradients."""
    if c == 0.0 or not b:
        return dict(a)
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0.0) + c * v
    return out


def _comb(a, ca, b, cb):
    """ca a + cb b on sparse gradients."""
    return _axpy(_scale(a, ca), cb, b)


def quintic(x, d1, d2):
    """(s, ds/dx, d2s/dx2) of the quintic smoothstep of `qp_switch.switch`:
    1 at or below d1, 0 at or above d2."""
    w = d2 - d1
    u = (float(x) - d1) / w
    if u <= 0.0 or u >= 1.0:
        return (1.0 if u <= 0.0 else 0.0), 0.0, 0.0
    rise, drise = quintic_step(u)
    s, ds = 1.0 - rise, -drise / w
    d2s = -60.0 * u * (1.0 - u) * (1.0 - 2.0 * u) / (w * w)
    return s, ds, d2s


def jswitch(x, d1, d2):
    """The switch of a jet."""
    return x.apply(*quintic(x.v, d1, d2))


def jabs(x):
    """|x| of a jet away from 0 (the switches are flat there)."""
    return x if x.v >= 0.0 else -x


def gate_factor(m, gate):
    """(f, f', f'') of one eigenvalue's factor of `pole_gate`: rising from
    0 at m0 to 1 at m1, falling from 1 at m2 to 0 at m3."""
    m0, m1, m2, m3 = gate
    lo, dlo, d2lo = quintic(m, m0, m1)
    hi, dhi, d2hi = quintic(m, m2, m3)
    f = (1.0 - lo) * hi
    df = -dlo * hi + (1.0 - lo) * dhi
    d2f = -d2lo * hi - 2.0 * dlo * dhi + (1.0 - lo) * d2hi
    return f, df, d2f


def jgate(m00, m01, m11, gate=QP_KS_BLOCK_POLE_GATE):
    """g = f(m_+) f(m_-) of the symmetric 2x2 M = 1 - Sigma'(ebar) on jets,
    m_+- = tr/2 +- r: constant (1 or 0) off the ramps, as `pole_gate`."""
    half = 0.5 * (m00 + m11)
    q = 0.25 * (m00 - m11) * (m00 - m11) + m01 * m01
    r = q.sqrt() if q.v > 0.0 else Jet(0.0)
    hi = gate_factor(half.v + r.v, gate)
    lo = gate_factor(half.v - r.v, gate)
    g = hi[0] * lo[0]
    flat = all(f[1] == 0.0 and f[2] == 0.0 for f in (hi, lo))
    if flat:
        return Jet(g)
    if r.v <= GATE_ISOTROPIC_TOL * max(1.0, abs(half.v)):
        raise NotImplementedError(
            f'a Kohn-Sham pair\'s pole gate is on its ramp with the two '
            f'eigenvalues of 1 - Sigma\' equal ({half.v:.6f}): its eigenvalue '
            f'form has no second derivative there')
    return (half + r).apply(*hi) * (half - r).apply(*lo)


def jsym_inverse(a, b, c):
    """(a', b', c') of the inverse of the symmetric [[a, b], [b, c]]."""
    det = a * c - b * b
    return c / det, -b / det, a / det


def jsym_sqrt(a, b, c):
    """(a', b', c') of the square root of the positive symmetric
    [[a, b], [b, c]]: (M + sqrt(det) 1) / sqrt(tr + 2 sqrt(det))."""
    sd = (a * c - b * b).sqrt()
    t = (a + c + 2.0 * sd).sqrt()
    return (a + sd) / t, b / t, (c + sd) / t


def jsym_inverse_sqrt(m):
    """M^-1/2 (n, n nested lists of jets) of the positive symmetric M of
    jets, by Daleckii-Krein in M's eigenbasis: the value, the first
    Frechet map on the tangent and on each gradient slot, and the second
    on (tangent, slot) for the gradient's tangent. None where M is not
    positive."""
    n = len(m)
    lift = [[Jet._lift(m[i][j]) for j in range(n)] for i in range(n)]
    m0 = np.array([[x.v for x in row] for row in lift])
    lam, v = np.linalg.eigh(0.5 * (m0 + m0.T))
    if not np.all(lam > 0.0):
        return None
    f1, f2, f3 = divided_differences([('inv', 0.0, 1.0)], np.sqrt(lam))

    def frame(get):
        e = np.array([[get(x) for x in row] for row in lift])
        return v.T @ (0.5 * (e + e.T)) @ v

    def first(et):
        return v @ (f2 * et) @ v.T
    slots = {k for row in lift for x in row for k in (*x.g, *x.gt)}
    tt = frame(lambda x: x.t)
    val = v @ np.diag(f1) @ v.T
    tan = first(tt)
    grad, gradt = {}, {}
    for k in slots:
        gk = frame(lambda x: x.g.get(k, 0.0))
        grad[k] = first(gk)
        gradt[k] = (first(frame(lambda x: x.gt.get(k, 0.0)))
                    + v @ frechet2(f3, tt, gk) @ v.T)
    return [[Jet(val[i, j], tan[i, j],
                 {k: float(grad[k][i, j]) for k in slots},
                 {k: float(gradt[k][i, j]) for k in slots})
             for j in range(n)] for i in range(n)]


def jmatmul(x, y):
    """Product of square nested lists of jets or numbers."""
    n = len(x)
    out = []
    for i in range(n):
        row = []
        for j in range(n):
            acc = x[i][0] * y[0][j]
            for k in range(1, n):
                acc = acc + x[i][k] * y[k][j]
            row.append(acc)
        out.append(row)
    return out


def jet_components(pairs):
    """The pairs grouped by the orbitals they chain, over the pairs whose
    block is formed with a weight (`qp_ks_block.linked_components`)."""
    root = {}

    def find(x):
        while root.setdefault(x, x) != x:
            x = root[x]
        return x
    linked = [pr for pr in pairs
              if pr['k'] is not None and pr['beta'].v > 0.0]
    for pr in linked:
        a, b = find(pr['p']), find(pr['q'])
        if a != b:
            root[max(a, b)] = min(a, b)
    groups = {}
    for pr in linked:
        groups.setdefault(find(pr['p']), []).append(pr)
    return list(groups.values())


# ---------------------------------------------------------------------------
# the exact pole sums in the plasmon frame
# ---------------------------------------------------------------------------

class PoleSums:
    """The pole sums a `HamiltonianJet` reads, P_ab(w, k) = sum_x A_x / (w -
    d_x)^k on whatever poles a realization holds: `value`, its tangent at a
    fixed energy, and from the two the sum as a jet."""

    def value(self, a, b, w, k):
        raise NotImplementedError

    def fixed_energy_tangent(self, a, b, w, k):
        raise NotImplementedError

    def jet(self, slot, a, b, k, energy):
        """P_ab(w, k) at the jet energy w: its own slot (the weight at fixed
        energy) plus w's dependence."""
        w = energy.v
        p0 = self.value(a, b, w, k)
        p1 = -k * self.value(a, b, w, k + 1)
        p2 = k * (k + 1) * self.value(a, b, w, k + 2)
        t0 = self.fixed_energy_tangent(a, b, w, k)
        t1 = -k * self.fixed_energy_tangent(a, b, w, k + 1)
        g = _axpy({slot: 1.0}, p1, energy.g)
        gt = _axpy(_axpy(_scale(energy.gt, p1), p2 * energy.t, energy.g),
                   t1, energy.g)
        return Jet(p0, t0 + p1 * energy.t, g, gt)


class PlasmonPoleSums(PoleSums):
    """P_ab(w, k) of one `OmegaTangent` frame: values, their tangents at a
    fixed energy, and the adjoints of weighted sums at fixed energy into
    (couplings, S, L, eps_s) with those adjoints' tangents.

    Adjoints are queued per energy (`add`) and taken in `flush`, one
    second-order map per (energy, power, orbital s)."""

    def __init__(self, omega, direction=None):
        self.o = omega
        self.dir = direction
        o, norb = omega.nocc, omega.norb
        V = omega._blocks(omega.eri)[0]                      # (norb, norb, nov)
        Sf, L = omega.Sf, omega.L
        self.V = V
        self.ut = np.einsum('xI,pqI->pqx', Sf.V.T @ L, V, optimize=True)
        self.dut = None
        if direction:
            dV = direction.dV
            self.dV = dV
            self.dut = np.einsum('xI,pqI->pqx', Sf.V.T @ direction.dL, V,
                                 optimize=True) + np.einsum(
                'xI,pqI->pqx', Sf.V.T @ L, dV, optimize=True)
        self.side = np.where(np.arange(norb) < o, 1.0, -1.0)
        self.queue = defaultdict(list)
        self._phi = {}

    def phi(self, w, k, s, order=1):
        """The divided differences of phi_s at (w, k). First order is kept
        for the sums to read again; second order carries an (n, n, n)
        tensor over the Sf grid, read once per (w, k, s) by `flush`, and is
        built afresh each time: kept, it held some 6 GB on water/cc-pVDZ."""
        key = (w, k, s, order)
        if key in self._phi:
            return self._phi[key]
        out = self.o.Sf.dd(pole_atoms(w - self.o.eps[s], self.side[s], k),
                           order=order)
        if order < 2:
            self._phi[key] = out
        return out

    def value(self, a, b, w, k):
        ut = self.ut
        return sum(2.0 * ut[a, s] @ (self.phi(w, k, s)[0] * ut[b, s])
                   for s in range(self.o.norb))

    def fixed_energy_tangent(self, a, b, w, k):
        """d P_ab(w, k) along the direction at fixed w."""
        if not self.dir:
            return 0.0
        ut, dut, Dt = self.ut, self.dut, self.dir.Dt
        deps = self.dir.deps
        out = 0.0
        for s in range(self.o.norb):
            f0, f1, _ = self.phi(w, k, s)
            fc = -k * self.phi(w, k + 1, s)[0]
            out += 2.0 * (dut[a, s] @ (f0 * ut[b, s])
                          + ut[a, s] @ (f0 * dut[b, s])
                          + ut[a, s] @ ((f1 * Dt) @ ut[b, s])
                          - ut[a, s] @ (fc * ut[b, s]) * deps[s])
        return out

    def add(self, a, b, k, energy, coef, dcoef):
        """Queue the adjoint of coef P_ab(w, k) at fixed w (and its tangent,
        dcoef the coefficient's own)."""
        self.queue[(id(energy), k)].append((energy, a, b, coef, dcoef))

    def flush(self, acc, dacc):
        """Take every queued adjoint into acc = (gammaF, Gamma4, St, Lbar)
        and their tangents into dacc (None without a direction)."""
        o, norb = self.o.nocc, self.o.norb
        gammaF, Gamma4, St, Lbar = acc
        L, Vb = self.o.L, self.o.Sf.V
        V, ut = self.V, self.ut
        want = dacc is not None
        if want:
            dgammaF, dGamma4, dSt, dLbar = dacc
            dut, dL, dV, Dt = self.dut, self.dir.dL, self.dV, self.dir.Dt
            deps = self.dir.deps
        for (_, k), items in self.queue.items():
            energy = items[0][0]
            w, tw = energy.v, energy.t
            for s in range(norb):
                f0, f1, f2 = self.phi(w, k, s, order=2 if want else 1)
                h0 = k * self.phi(w, k + 1, s)[0]           # d phi / d eps_s
                E = np.zeros_like(St)
                if want:
                    dE = np.zeros_like(St)
                    fc0, fc1, _ = self.phi(w, k + 1, s)
                    fc0, fc1 = -k * fc0, -k * fc1           # d phi / d c
                    hc0 = -(k + 1) * k * self.phi(w, k + 2, s)[0]
                    h1 = k * self.phi(w, k + 1, s)[1]
                    dcs = tw - deps[s]
                for _, a, b, coef, dcoef in items:
                    ua, ub = ut[a, s], ut[b, s]
                    gu_a, gu_b = Vb @ (f0 * ua), Vb @ (f0 * ub)
                    Gamma4[a, s, :o, o:] += (2.0 * coef * (L @ gu_b)).reshape(
                        o, -1)
                    Gamma4[b, s, :o, o:] += (2.0 * coef * (L @ gu_a)).reshape(
                        o, -1)
                    Lbar += 2.0 * coef * (np.outer(gu_b, V[a, s])
                                          + np.outer(gu_a, V[b, s]))
                    gammaF[s, s] += 2.0 * coef * (ua @ (h0 * ub))
                    E += coef * (np.outer(ua, ub) + np.outer(ub, ua))
                    if not want:
                        continue
                    dua, dub = dut[a, s], dut[b, s]
                    dgu_a = Vb @ ((f1 * Dt) @ ua + fc0 * ua * dcs + f0 * dua)
                    dgu_b = Vb @ ((f1 * Dt) @ ub + fc0 * ub * dcs + f0 * dub)
                    dGamma4[a, s, :o, o:] += (
                        2.0 * dcoef * (L @ gu_b)
                        + 2.0 * coef * (dL @ gu_b + L @ dgu_b)).reshape(o, -1)
                    dGamma4[b, s, :o, o:] += (
                        2.0 * dcoef * (L @ gu_a)
                        + 2.0 * coef * (dL @ gu_a + L @ dgu_a)).reshape(o, -1)
                    dLbar += (2.0 * dcoef * (np.outer(gu_b, V[a, s])
                                             + np.outer(gu_a, V[b, s]))
                              + 2.0 * coef * (np.outer(dgu_b, V[a, s])
                                              + np.outer(gu_b, dV[a, s])
                                              + np.outer(dgu_a, V[b, s])
                                              + np.outer(gu_a, dV[b, s])))
                    dgammaF[s, s] += 2.0 * (
                        dcoef * (ua @ (h0 * ub))
                        + coef * (dua @ (h0 * ub) + ua @ (h0 * dub)
                                  + ua @ ((h1 * Dt) @ ub)
                                  + ua @ (hc0 * ub) * dcs))
                    dE += (dcoef * (np.outer(ua, ub) + np.outer(ub, ua))
                           + coef * (np.outer(dua, ub) + np.outer(ua, dub)
                                     + np.outer(dub, ua) + np.outer(ub, dua)))
                St += f1 * E
                if want:
                    dSt += f1 * dE + frechet2(f2, E, Dt) + fc1 * E * dcs
        self.queue.clear()


# ---------------------------------------------------------------------------
# the Hamiltonian on jets
# ---------------------------------------------------------------------------

def edge_mean(eps, nocc, upper, rule):
    """`qp_window._edge_mean` on jets: the switched mean of the orbitals the
    Kohn-Sham switch ties to one edge of the gap."""
    norb = len(eps)
    edge = nocc if upper else nocc - 1
    idx = range(nocc, norb) if upper else range(nocc)
    num, den = Jet(0.0), Jet(0.0)
    for j in idx:
        gap = (eps[j] - eps[edge]) if upper else (eps[edge] - eps[j])
        w = jswitch(jabs(gap), *rule)
        num = num + w * eps[j]
        den = den + w
    return num / den


def mid_gap(eps, nocc, rule):
    """mu of `qp_window.mid_gap` on jets."""
    if rule is None:
        return 0.5 * (eps[nocc - 1] + eps[nocc])
    return 0.5 * (edge_mean(eps, nocc, False, rule)
                  + edge_mean(eps, nocc, True, rule))


class HamiltonianJet:
    """H of one `QBHamiltonian` evaluation rebuilt on jets: {(a, b): Jet}
    over the set, and the pole sums it read, each in its own slot."""

    def __init__(self, ham, sums, roots, eps, static, fock):
        """ham: the solve's `QBHamiltonian` (its settings and set); sums: a
        `PlasmonPoleSums`; roots {p: Jet} of every member (the frozen ones
        included); eps [Jet] (norb); static, fock: {(a, b): Jet}, a < b, on
        a Kohn-Sham reference, else None."""
        self.ham, self.sums = ham, sums
        self.pole_slots = []
        nocc = ham.nocc
        members = sorted(roots)
        self.mu = mid_gap(eps, nocc, ham.ks_rule)
        h = {(p, p): roots[p] for p in members}
        coupled = [p for p in members
                   if ham.coupled is None or p in ham.coupled]
        tilde = (self._blended(coupled, roots, eps)
                 if ham.mode == 'A_sw' else dict(roots))
        links = []
        for i, p in enumerate(coupled):
            for q in coupled[i + 1:]:
                if (p < nocc) != (q < nocc):
                    continue
                if ham.mode == 'full':
                    s = Jet(1.0)
                else:
                    s = jswitch(jabs(tilde[p] - tilde[q]), *ham.switch)
                    if s.v <= 0.0:
                        continue
                links.append((p, q, s))
        full = {}
        for p, q, s in links:
            h0 = self.pole(p, q, 1, self.mu)
            if static is not None:
                h0 = h0 + static[(p, q)] + fock[(p, q)]
            full[(p, q)] = h0
            h[(p, q)] = s * h0
        self._ks_block(h, links, full, roots, eps)
        self.h = h

    def _blended(self, coupled, roots, eps):
        """{p: the energy p shows the switch} (`qp_switch.KSEnergyBlend`):
        a Kohn-Sham near-degenerate set's weighted mean root, else p's own."""
        ham, nocc = self.ham, self.ham.nocc
        out = dict(roots)
        if ham.ks_rule is None:
            return out
        lone = [p for p in coupled if p not in ham.frozen]
        terms = {}
        for i, p in enumerate(lone):
            for q in lone[i + 1:]:
                if (p < nocc) != (q < nocc):
                    continue
                b = jswitch(jabs(eps[q] - eps[p]), *ham.ks_rule)
                if b.v <= 0.0:
                    continue
                terms.setdefault(p, []).append((q, b))
                terms.setdefault(q, []).append((p, b))
        for p, row in terms.items():
            num, den = roots[p], Jet(1.0)
            for q, b in row:
                num = num + b * roots[q]
                den = den + b
            out[p] = num / den
        return out

    def pole(self, a, b, k, energy):
        slot = ('pole', len(self.pole_slots))
        self.pole_slots.append((a, b, k, energy))
        return self.sums.jet(slot, a, b, k, energy)

    def _ks_block(self, h, links, full, roots, eps):
        ham = self.ham
        if ham.ks_rule is None:
            return
        pairs = []
        for p, q, s in links:
            if p in ham.frozen or q in ham.frozen:
                continue
            bw = jswitch(jabs(eps[q] - eps[p]), *ham.ks_rule)
            if bw.v <= 0.0:
                continue
            pairs.append(self._pair(p, q, s, bw, full[(p, q)], roots))
        clusters = [c for c in (self._cluster(links, roots)
                                for links in jet_components(pairs))
                    if c is not None]
        held = {id(pr) for c in clusters for pr in c['pairs']}
        in_cluster = {x for c in clusters for x in c['members']}
        pairs = [pr for pr in pairs if id(pr) not in held]
        members = sorted({x for pr in pairs for x in (pr['p'], pr['q'])}
                         - in_cluster)
        for c in clusters:
            for x, i in c['at'].items():
                h[(x, x)] = h[(x, x)] + c['omega'][i] * (
                    c['k'][i][i] - c['e'][i])
            for l, pr in enumerate(c['pairs']):
                i, j = c['at'][pr['p']], c['at'][pr['q']]
                s = pr['s']
                h[(pr['p'], pr['q'])] = s * pr['full'] + pr['beta'] * (
                    c['k'][i][j] - c['chi'][l] * s * pr['full'])
        for pr in pairs:
            p, q, s = pr['p'], pr['q'], pr['s']
            k = pr['k']
            if k is not None:
                h[(p, q)] = s * pr['full'] + pr['beta'] * (
                    k[0][1] - s * pr['full'])
        for x in members:
            held = [(pr, 0 if pr['p'] == x else 1) for pr in pairs
                    if x in (pr['p'], pr['q'])]
            betas = [pr['beta'] for pr, _ in held]
            keep = Jet(1.0)
            for b in betas:
                keep = keep * (1.0 - b)
            d = keep
            for b in betas:
                d = d + b
            num = Jet(0.0)
            for pr, slot in held:
                if pr['k'] is not None:
                    num = num + pr['beta'] * (pr['k'][slot][slot]
                                              - pr['e'][slot])
            h[(x, x)] = h[(x, x)] + num / d

    def _cluster(self, links, roots):
        """Pairs chaining three or more orbitals as one block
        (`qp_ks_block.KSCluster.forward`), or None for fewer, or where
        1 - S is not positive (the forward leaves them to their pairs)."""
        members = sorted({x for pr in links for x in (pr['p'], pr['q'])})
        if len(members) < 3:
            return None
        at = {x: i for i, x in enumerate(members)}
        n = len(members)
        e = [roots[x] for x in members]
        omega = []
        for x in members:
            keep = Jet(1.0)
            for pr in links:
                if x in (pr['p'], pr['q']):
                    keep = keep * (1.0 - pr['beta'])
            omega.append(1.0 - keep)
        num, den = list(e), [Jet(1.0) for _ in members]
        for pr in links:
            i, j = at[pr['p']], at[pr['q']]
            num[i] = num[i] + pr['beta'] / omega[i] * e[j]
            den[i] = den[i] + pr['beta'] / omega[i]
            num[j] = num[j] + pr['beta'] / omega[j] * e[i]
            den[j] = den[j] + pr['beta'] / omega[j]
        ebar = [num[i] / den[i] for i in range(n)]
        zero = Jet(0.0)
        a = [[zero] * n for _ in range(n)]
        m = [[zero] * n for _ in range(n)]
        for x in members:
            i = at[x]
            a[i][i] = (e[i] + self.pole(x, x, 1, ebar[i])
                       - self.pole(x, x, 1, e[i]) - ebar[i])
            m[i][i] = 1.0 + self.pole(x, x, 2, ebar[i])
        chis = []
        for pr in links:
            p, q = pr['p'], pr['q']
            i, j = at[p], at[q]
            chi = pr['beta'] * pr['beta'] / (omega[i] * omega[j])
            w = 0.5 * (ebar[i] + ebar[j])
            a[i][j] = a[j][i] = chi * (pr['full'] + self.pole(p, q, 1, w)
                                       - self.pole(p, q, 1, self.mu))
            m[i][j] = m[j][i] = chi * self.pole(p, q, 2, w)
            chis.append(chi)
        r = jsym_inverse_sqrt(m)
        if r is None:
            return None
        rar = jmatmul(jmatmul(r, a), r)
        k = [[0.5 * (rar[i][j] + rar[j][i]) + (ebar[i] if i == j else 0.0)
              for j in range(n)] for i in range(n)]
        return {'pairs': links, 'members': members, 'at': at, 'e': e,
                'omega': omega, 'chi': chis, 'k': k}

    def _pair(self, p, q, s, bw, full, roots):
        """One Kohn-Sham pair at its mean energy (`KSBlockPair.forward`)."""
        e = (roots[p], roots[q])
        eb = 0.5 * (e[0] + e[1])
        spp = -self.pole(p, p, 2, eb)
        spq = -self.pole(p, q, 2, eb)
        sqq = -self.pole(q, q, 2, eb)
        m00, m01, m11 = 1.0 - spp, -spq, 1.0 - sqq
        g = jgate(m00, m01, m11)
        out = {'p': p, 'q': q, 's': s, 'full': full, 'e': e,
               'beta': bw * s * g, 'k': None}
        if g.v == 0.0:
            return out
        hpp = e[0] + self.pole(p, p, 1, eb) - self.pole(p, p, 1, e[0])
        hqq = e[1] + self.pole(q, q, 1, eb) - self.pole(q, q, 1, e[1])
        hpq = full + self.pole(p, q, 1, eb) - self.pole(p, q, 1, self.mu)
        z = jsym_inverse(m00, m01, m11)
        zh = jsym_sqrt(*z)
        zm = [[zh[0], zh[1]], [zh[1], zh[2]]]
        a = [[hpp - eb, hpq], [hpq, hqq - eb]]
        k = jmatmul(jmatmul(zm, a), zm)
        off = 0.5 * (k[0][1] + k[1][0])
        out['k'] = [[eb + k[0][0], off], [off, eb + k[1][1]]]
        return out


# ---------------------------------------------------------------------------
# Omega's partials and their tangent with the Hamiltonian
# ---------------------------------------------------------------------------

class OmegaHamiltonianTangent(OmegaTangent):
    """`OmegaTangent` with the solve's quasiparticle Hamiltonian (A_sw or
    full, mode B): the one-body block is H, whose partials and tangent come
    from `HamiltonianJet` and `PlasmonPoleSums`. Shift weights are a
    symmetric (norb, norb) matrix on <p|Sigma_x - v_xc|q>; `tangent_with_shift`
    takes the shifts' change as that matrix."""

    def __init__(self, b, n, eri):
        if b.qp_coupling is None:
            raise ValueError('OmegaHamiltonianTangent: the solve has no '
                             'quasiparticle Hamiltonian; use OmegaTangent')
        coupling = b.qp_coupling
        b_diag = _without_coupling(b)
        super().__init__(b_diag, n, eri)
        self.ham = coupling
        self.frozen = dict(b.qp_frozen)
        self.static = coupling.static

    def tangent_with_shift(self, dF, deri, ddelta):
        ddelta = np.asarray(ddelta, float)
        out = self._run(self._diagonal(dF), deri, ddelta)
        return out[2], out[3], out[5]

    def _run(self, deps, deri, ddelta=None):
        if ddelta is not None and np.ndim(ddelta) == 2:
            self._ddelta_matrix = ddelta
            ddelta = np.diag(ddelta).copy()
        else:
            self._ddelta_matrix = None
        return super()._run(deps, deri, ddelta)

    # the hooks of `OmegaTangent._run`
    def _one_body(self, roots, dw, direction):
        norb = self.norb
        want = bool(direction)
        deps = direction.deps if want else np.zeros(norb)
        eps = [Jet.variable(('eps', p), self.eps[p], deps[p])
               for p in range(norb)]
        rj = {}
        for p in roots:
            rj[p] = Jet.variable(('root', p), self.roots[p],
                                 dw[p] if want else 0.0)
        for p, v in self.frozen.items():
            # the reference's root as a shift on eps_p
            rj[p] = Jet.variable(('root', p), v, deps[p])
        static = fock = None
        if self.static is not None:
            dd = (self._ddelta_matrix if want and
                  self._ddelta_matrix is not None
                  else np.zeros((norb, norb)))
            members = sorted(rj)
            static, fock = {}, {}
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    static[(a, b)] = Jet.variable(('static', a, b),
                                                  self.static[a, b], dd[a, b])
                    fock[(a, b)] = Jet.variable(('fock', a, b), 0.0, 0.0)
        self.sums = PlasmonPoleSums(self, direction if want else None)
        self.hj = HamiltonianJet(self.ham, self.sums, rj, eps, static, fock)
        self._want = want

    def _one_body_tangent(self, deps, dw, roots):
        o, v = self.nocc, self.nvirt
        d = np.diag(deps).astype(float)
        for (a, b), j in self.hj.h.items():
            d[a, b] = d[b, a] = j.t
        occ, virt = slice(0, o), slice(o, self.norb)
        out = np.diag((np.diag(d)[None, o:] - np.diag(d)[:o, None]).ravel())
        off = d - np.diag(np.diag(d))
        return out + (np.kron(np.eye(o), off[virt, virt])
                      - np.kron(off[occ, occ], np.eye(v)))

    @staticmethod
    def _h_bar(CA, o, v, norb):
        """dOmega/dH of the BSE's one-body block (diagonal included)."""
        CA4 = CA.reshape(o, v, o, v)
        h = np.zeros((norb, norb))
        h[o:, o:] = np.einsum('iaib->ab', CA4)
        h[:o, :o] = -np.einsum('iaja->ij', CA4)
        return h

    def _orbital_weights(self, CA, dCA):
        o, v, norb = self.nocc, self.nvirt, self.norb
        hb = self._h_bar(CA, o, v, norb)
        dhb = None if dCA is None else self._h_bar(dCA, o, v, norb)
        ybar, dybar = defaultdict(float), defaultdict(float)
        for (a, b), j in self.hj.h.items():
            w = hb[a, b] + (hb[b, a] if a != b else 0.0)
            for k, x in j.g.items():
                ybar[k] += w * x
            if dhb is not None:
                dwt = dhb[a, b] + (dhb[b, a] if a != b else 0.0)
                for k, x in j.g.items():
                    dybar[k] += dwt * x
                for k, x in j.gt.items():
                    dybar[k] += w * x
        self._ybar, self._dybar = ybar, (dybar if dhb is not None else None)
        c = np.diag(hb).copy()
        dc = None if dhb is None else np.diag(dhb).copy()
        for p in self.roots:
            c[p] = ybar.get(('root', p), 0.0)
            if dc is not None:
                dc[p] = dybar.get(('root', p), 0.0)
        for p in self.frozen:
            # its weight is on eps_p (the loop over orbitals off the roots)
            c[p] = ybar.get(('root', p), 0.0)
            if dc is not None:
                dc[p] = dybar.get(('root', p), 0.0)
        return c, dc

    def _more_adjoints(self, acc, dacc, shift_w, dshift_w):
        gammaF = acc[0]
        want = dacc is not None
        ybar, dybar = self._ybar, self._dybar
        W = np.diag(shift_w)
        dW = None if not want else np.diag(dshift_w)
        for key, val in ybar.items():
            kind = key[0]
            if kind == 'eps':
                gammaF[key[1], key[1]] += val
            elif kind in ('static', 'fock'):
                a, b = key[1], key[2]
                tgt = W if kind == 'static' else gammaF
                tgt[a, b] += 0.5 * val
                tgt[b, a] += 0.5 * val
        if want:
            dgammaF = dacc[0]
            for key, val in dybar.items():
                kind = key[0]
                if kind == 'eps':
                    dgammaF[key[1], key[1]] += val
                elif kind in ('static', 'fock'):
                    a, b = key[1], key[2]
                    tgt = dW if kind == 'static' else dgammaF
                    tgt[a, b] += 0.5 * val
                    tgt[b, a] += 0.5 * val
        for idx, (a, b, k, energy) in enumerate(self.hj.pole_slots):
            slot = ('pole', idx)
            coef = ybar.get(slot, 0.0)
            dcoef = dybar.get(slot, 0.0) if want else 0.0
            if coef != 0.0 or dcoef != 0.0:
                self.sums.add(a, b, k, energy, coef, dcoef)
        self.sums.flush(acc, dacc)
        if self.static is None:
            return np.diag(W).copy(), (None if not want else np.diag(dW).copy())
        return W, dW


def _without_coupling(b):
    """A view of the solve `b` with no quasiparticle Hamiltonian, for the
    parent's frame (its BSE matrices are b's own, H included)."""
    view = copy.copy(b)
    view.qp_coupling = None
    return view
