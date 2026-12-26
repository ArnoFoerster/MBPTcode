"""A Kohn-Sham near-degenerate pair of the quasiparticle Hamiltonian in mode B,
taken at one energy, and its backward (`QPNumerics.ks_block`).

Mode B places each element of the quasiparticle Hamiltonian as

    H_pq = <p|Sigma_x - v_xc|q> + (1 - delta_pq) 1/2 [Sigma^c_pq(mu) + Sigma^c_qp(mu)]
           + delta_pq Sigma^c_pp(eps_p),

eps_p the orbital's solved quasiparticle root (not its Kohn-Sham eigenvalue)
and mu the mean field's mid-gap. It is not invariant to how two Kohn-Sham
orbitals rotate into each other: the diagonal reads Sigma^c at each root, the
coupling at mu. Where two orbitals that the scheme couples come close in the
mean field (an avoided crossing of the Kohn-Sham orbitals) while their
quasiparticle corrections differ, the pair is a strong mixture of the two
characters and the block's eigenvalues follow the mixing angle, not the
physics: DMABN aug-cc-pVDZ, LRC-wPBEh, TDA, on the line between the S0 and S1
minima, virtuals 41/42 2.2 meV apart in the mean field and 0.37 eV apart as
quasiparticles split to 0.591 / 1.381 eV in mode B, where the neighbours and
the group solved at its roots give 0.711 / 1.25 eV, and S1 rises 98 meV off
its line.

Inside such a pair every element is taken at one energy, the mean of its two
roots ebar = (eps_p + eps_q) / 2, and Z-renormalized, solved once (no fixed
point):

    H(ebar)_pp = eps_p + Sigma^c_pp(ebar) - Sigma^c_pp(eps_p),
    H(ebar)_pq = <p|Sigma_x - v_xc|q> + 1/2 [Sigma^c_pq(ebar) + Sigma^c_qp(ebar)],
    Z = (1 - Sigma^c'(ebar))^-1 on the pair,
    K = ebar + Z^1/2 (H(ebar) - ebar) Z^1/2,

each Sigma^c on the orbitals' own frozen poles (the diagonal on the orbital's
pole model, the coupling on the two units' poles of the window; the dense
quasi-boson route takes the same pair on its exact poles,
`quasi_boson_hamiltonian`), and blended in
by a C2 smoothstep b of the pair's Kohn-Sham gap (QP_KS_BLOCK_SWITCH, 1 below
Delta1, 0 above Delta2) times the pair's own scale s (the switch's, 1 in the
window): with beta = b s,

    H_pq -> s H^B_pq + beta (K_pq - s H^B_pq),
    H_pp -> eps_p + beta (K_pp - eps_p),

H^B the mode B element. The linearization at ebar holds only away from the
pair's self-energy poles: beta also carries g(M), M = 1 - Sigma^c'(ebar) the
pair's 2x2 (`pole_gate`, QP_KS_BLOCK_POLE_GATE), 1 while each eigenvalue of M
lies in a quasiparticle range and 0 where one is small, negative or large (a
pole at ebar), so the pair falls back to its mode B elements, smoothly (C2),
and is flagged ('qp_ks_block_near_pole'); K is not formed where g = 0.
Uncoupled (H_pq -> 0) K gives back each root to first
order in ebar - eps_p, so the blend is step-free; on DMABN K's lower level is
0.711 eV at the crossing and at either side. Pairs that chain three or
more orbitals are taken as one block at one energy (`KSCluster`), each link
entering by its weight, so the cluster switches on link by link and splits
continuously into its pairs; taken pair by pair, the levels of such a group
would move as two of its orbitals rotate into each other. The diagonal
correction rides on H's diagonal (`QPHamiltonian.h`), beside each root on
the BSE's.

A coupled group of the quasiparticle Hamiltonian (two orbitals merged at a
tie, `QuasiparticleSet._solved_tied`) that has a third orbital inside the
rule's range joins that orbital's cluster whole (`KSGroupPair`, `GroupLink`):
the group alone keeps the H it was solved to, and as the third orbital's gap
closes the block of all of them goes over to one energy, like any cluster's.

A diagonal scheme (D) has no coupling to take at one energy: a pair of its set
inside the switch's range is where D is not invariant either; it is flagged
('qp_diagonal_ks_near_degenerate') and recorded with its gap.
"""
from dataclasses import dataclass, field

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import QP_KS_BLOCK_POLE_GATE
from src.gradients.gwbse.qp_space_time import PairAdjoint
from src.gradients.gwbse.qp_switch import switch
from src.SingleReference.GW.sum_over_poles import (pole_denominators,
                                                   support_of)


def ks_gap_weight(gap, d1, d2):
    """(b, db/dgap) of a Kohn-Sham gap |eps_q - eps_p| (Ha)."""
    return switch(abs(float(gap)), d1, d2)


def pole_gate(m, gate=None):
    """(g, dg/dM, eigenvalues) of the pair's M = 1 - Sigma^c'(ebar) (2, 2),
    symmetric: g = f(m_1) f(m_2) over M's eigenvalues, f rising by a quintic
    smoothstep from 0 at m0 to 1 at m1 and falling from 1 at m2 to 0 at m3.
    A symmetric C2 function of the eigenvalues, so C2 in M; dg/dM = V
    diag(f'(m_1) f(m_2), f(m_1) f'(m_2)) V^T, symmetric, each element read
    as its own variable."""
    m0, m1, m2, m3 = QP_KS_BLOCK_POLE_GATE if gate is None else gate
    w, v = np.linalg.eigh(0.5 * (m + m.T))
    f, df = np.empty(2), np.empty(2)
    for k, x in enumerate(w):
        lo, dlo = switch(x, m0, m1)
        hi, dhi = switch(x, m2, m3)
        f[k] = (1.0 - lo) * hi
        df[k] = -dlo * hi + (1.0 - lo) * dhi
    g = float(f[0] * f[1])
    if g == 1.0:
        return 1.0, np.zeros((2, 2)), w
    dg = (v * np.array([df[0] * f[1], f[0] * df[1]])) @ v.T
    return g, dg, w


def sqrt_and_kernel(z):
    """(Z^1/2, V, L) of a symmetric positive Z: the square root and what its
    adjoint reads, Z = V diag(z) V^T and L_kl = 1 / (sqrt z_k + sqrt z_l)
    (`sqrt_backward`)."""
    w, v = np.linalg.eigh(0.5 * (z + z.T))
    if not np.all(w > 0.0):
        raise FloatingPointError(f'Z of a Kohn-Sham block is not positive: '
                                 f'eigenvalues {w}')
    r = np.sqrt(w)
    return (v * r) @ v.T, v, 1.0 / (r[:, None] + r[None, :])


def sqrt_backward(zh_bar, v, kernel):
    """Adjoint on Z of an adjoint on Z^1/2 (Daleckii-Krein, divided
    differences of sqrt)."""
    s = 0.5 * (zh_bar + zh_bar.T)
    return v @ ((v.T @ s @ v) * kernel) @ v.T


@dataclass(eq=False)
class DiagonalModel:
    """An orbital's own pole model, Sigma^c_pp(w) = sum_sm A_sm / (w - d_sm):
    its frozen `PoleSupport` (poles and active sets, the map onto them), the
    frequencies it maps from, A (norb, M) and d (norb, M)."""

    support: object
    nu: np.ndarray
    amp: np.ndarray
    d: np.ndarray

    @classmethod
    def build(cls, poles, wc, nu, eps, nocc):
        support = support_of(poles)
        amp = support.amplitudes(wc, nu).T
        return cls(support, np.asarray(nu, float), amp,
                   pole_denominators(support.poles, eps, nocc))

    @property
    def poles(self):
        return self.support.poles

    def value(self, w):
        return float(np.sum(self.amp / (w - self.d)))

    def slope(self, w):
        return float(-np.sum(self.amp / (w - self.d) ** 2))

    def backward(self, w_at, e, alpha, gamma, beta):
        """(wc_bar (nfreq, norb), eps_bar (norb,), w_bar, e_bar) of
        alpha Sigma(w_at) - gamma Sigma(e) + beta Sigma'(w_at)."""
        t, u = w_at - self.d, e - self.d
        a_bar = alpha / t - gamma / u - beta / t ** 2
        d_bar = self.amp * (alpha / t ** 2 - gamma / u ** 2 - 2.0 * beta / t ** 3)
        w_bar = float(np.sum(self.amp * (-alpha / t ** 2 + 2.0 * beta / t ** 3)))
        e_bar = float(np.sum(self.amp * gamma / u ** 2))
        return (self.support.transpose(a_bar.T, self.nu), d_bar.sum(axis=1),
                w_bar, e_bar)

    def backward_into(self, out, pos, w_at, e, alpha, gamma, beta):
        """(w_bar, e_bar) of `backward`, its contraction's adjoint and
        eps_bar added into out (`KSBlockAdjoint`) at set position pos."""
        wc, eps_bar, w_bar, e_bar = self.backward(w_at, e, alpha, gamma, beta)
        out.add_pair(pos, wc)
        out.eps += eps_bar
        return w_bar, e_bar


@dataclass(eq=False)
class OffModel:
    """The coupling of p and q on the window's units, 1/2 [S_U(w)_pq +
    S_V(w)_qp], each unit (U holding p, partner q; V the other way) on its own
    poles and this rank's column blocks."""

    sides: list          # [(unit, i, j)]

    def _sum(self, w, power):
        out = 0.0
        for u, i, j in self.sides:
            parts = {blk: np.array([np.sum(u.amp[r0:r1, i, j]
                                           / (w - u.d[x0:x1]) ** power)])
                     for blk, _, (x0, x1), (r0, r1) in u.cols.rows(u)}
            out += float(u.cols.total(parts, (1,))[0])
        return 0.5 * out

    def value(self, w):
        return self._sum(w, 1)

    def slope(self, w):
        return -self._sum(w, 2)

    def backward(self, key, ebar, mu, a_e, a_m, b_e, wc_bar, norb):
        """(eps_bar (norb,) of this rank's columns, ebar_bar, mu_bar) of
        a_e S(ebar) + a_m S(mu) + b_e S'(ebar), S the coupling; the
        contraction's adjoint added into wc_bar[key] (`PairAdjoint`)."""
        eps_bar, e_bar, m_bar = np.zeros(norb), {}, {}
        for u, i, j in self.sides:
            n_poles = len(u.poles)
            if key not in wc_bar:
                wc_bar[key] = PairAdjoint(u.cols, u)
            for blk, (q0, q1), (x0, x1), (r0, r1) in u.cols.rows(u):
                a = u.amp[r0:r1, i, j]
                t, s = ebar - u.d[x0:x1], mu - u.d[x0:x1]
                c = 0.5 * (a_e / t + a_m / s - b_e / t ** 2)
                wc_bar[key].add(blk, u.element_support(j).transpose(
                    c.reshape(-1, n_poles).T, u.nu, cols=slice(q0, q1)))
                d_bar = 0.5 * a * (a_e / t ** 2 + a_m / s ** 2 - 2.0 * b_e / t ** 3)
                eps_bar[q0:q1] += d_bar.reshape(q1 - q0, n_poles).sum(axis=1)
                e_bar[blk] = e_bar.get(blk, 0.0) + float(
                    np.sum(0.5 * a * (-a_e / t ** 2 + 2.0 * b_e / t ** 3)))
                m_bar[blk] = m_bar.get(blk, 0.0) + float(
                    np.sum(-0.5 * a * a_m / s ** 2))
        cols = self.sides[0][0].cols
        tot = cols.total({b: np.array([e_bar.get(b, 0.0), m_bar.get(b, 0.0)])
                          for b in set(e_bar) | set(m_bar)}, (2,))
        return eps_bar, float(tot[0]), float(tot[1])

    def backward_into(self, out, key, ebar, mu, a_e, a_m, b_e):
        """(ebar_bar, mu_bar) of `backward`, its adjoints added into out
        (`KSBlockAdjoint`)."""
        eps_bar, e_bar, m_bar = self.backward(key, ebar, mu, a_e, a_m, b_e,
                                              out.wc, out.norb)
        out.eps_cols += eps_bar
        return e_bar, m_bar


@dataclass(eq=False)
class KSBlockPair:
    """One pair of the rule (module docstring) at one forward: orbitals
    p < q, their set positions, roots E (without the reaction field), s and
    its slopes on the two units' energies (what the switch reads; s = 1 in
    the window), b and its slope on the Kohn-Sham gap, the mode B
    element H^B (unscaled, the reaction field's in a continuum), mu, and the
    models; the forward's intermediates ride along for the backward.

    A model is any route's Sigma^c of the pair: `value(w)`, `slope(w)` and
    `backward_into`, which writes its own adjoints into the
    `KSBlockAdjoint` (the pole-model chain's `DiagonalModel` / `OffModel`,
    the quasi-boson route's `QBDiagonal` / `QBCoupling`)."""

    p: int
    q: int
    ip: int
    iq: int
    e: np.ndarray
    s: float
    dsdw: tuple
    b: float
    db: float
    gap: float
    full: float
    mu: float
    diag: tuple
    off: OffModel
    switched: bool
    # (index, `QPGroup`) of p's and of q's coupled group (`KSGroupPair`)
    groups: tuple = (None, None)
    g: float = 1.0
    dg: np.ndarray = None
    m_eig: np.ndarray = None
    k: np.ndarray = None
    h: np.ndarray = None
    ebar: float = None
    zh: np.ndarray = None
    zv: np.ndarray = None
    zl: np.ndarray = None
    z: np.ndarray = None

    @property
    def beta(self):
        return self.b * self.s * self.g

    def gated(self):
        """1 - (1 - Sigma^c') at the pair's mean root (2, 2); sets the mean
        root and the pole gate."""
        eb = 0.5 * (self.e[0] + self.e[1])
        mp, mq = self.diag
        sig1 = np.array([[mp.slope(eb), self.off.slope(eb)],
                         [self.off.slope(eb), mq.slope(eb)]])
        self.ebar = eb
        self.g, self.dg, self.m_eig = pole_gate(np.eye(2) - sig1)
        if self.g < 1.0:
            flag('qp_ks_block_near_pole',
                 f'Kohn-Sham pair ({self.p}, {self.q}): a pole of its '
                 f'self-energy lies at the mean of its roots ({eb:.6f} Ha), '
                 f"1 - Sigma' there has eigenvalues {self.m_eig.tolist()}; "
                 f'its one-energy block is weighted by {self.g:.4g} and the '
                 f'rest of the pair is mode B', RuntimeWarning, stacklevel=3)
        return sig1

    def raw_at(self, w):
        """The coupling with its Sigma^c at w in place of mu."""
        return self.full + self.off.value(w) - self.off.value(self.mu)

    def forward(self):
        """K of the pair (2, 2), or None where the pole gate g is 0; sets
        the intermediates."""
        sig1 = self.gated()
        e, eb = self.e, self.ebar
        mp, mq = self.diag
        if self.g == 0.0:
            self.k = None
            return None
        h = np.empty((2, 2))
        h[0, 0] = e[0] + mp.value(eb) - mp.value(e[0])
        h[1, 1] = e[1] + mq.value(eb) - mq.value(e[1])
        h[0, 1] = h[1, 0] = (self.full + self.off.value(eb)
                             - self.off.value(self.mu))
        z = np.linalg.inv(np.eye(2) - sig1)
        zh, zv, zl = sqrt_and_kernel(z)
        self.k = eb * np.eye(2) + zh @ (h - eb * np.eye(2)) @ zh
        self.k = 0.5 * (self.k + self.k.T)
        self.h, self.ebar, self.z, self.zh, self.zv, self.zl = h, eb, z, zh, zv, zl
        return self.k

    def corrections(self):
        """(beta (K_pp - E_p), beta (K_qq - E_q)): the pair's diagonal
        corrections before the shared normalization (`KSBlock`); zero
        where the pole gate is 0."""
        if self.k is None:
            return 0.0, 0.0
        return (self.beta * (self.k[0, 0] - self.e[0]),
                self.beta * (self.k[1, 1] - self.e[1]))

    def apply_coupling(self, hmat):
        """Set the pair's element of H (norb, norb) in place."""
        k, beta, s = self.k, self.beta, self.s
        p, q = self.p, self.q
        if k is None:
            hmat[p, q] = hmat[q, p] = s * self.full
            return
        hmat[p, q] = hmat[q, p] = s * self.full + beta * (k[0, 1] - s * self.full)

    def record(self):
        from src.Base.numerics.constants import HARTREE_TO_EV
        return {'pair': [self.p, self.q], 'ks_gap_Ha': self.gap,
                'b': self.b, 's': self.s, 'pole_gate': self.g,
                'm_eigenvalues': self.m_eig.tolist(),
                'ebar_eV': self.ebar * HARTREE_TO_EV,
                'levels_eV': (None if self.k is None else
                              (np.linalg.eigvalsh(self.k)
                               * HARTREE_TO_EV).tolist())}


@dataclass(eq=False)
class GroupElement:
    """Element (a, b) of a coupled group's Sigma^c on the group's common
    poles, sum_x A_x,ab / (w - d_x) (`QPGroup`), read at one energy w; its
    adjoint lands on the group's residues and denominators
    (`KSBlockAdjoint.of_group`)."""

    group: object
    index: int          # of the group in `QPHamiltonian.groups`
    a: int
    b: int

    def _t(self, w):
        return w - np.asarray(self.group.d, float).ravel()

    @property
    def e0(self):
        """The group's e0 = H - Sigma^c[H] here: F + Sigma_x - v_xc."""
        return float(group_static(self.group)[self.a, self.b])

    def value(self, w):
        return float(np.sum(self.group.amp[:, self.a, self.b] / self._t(w)))

    def slope(self, w):
        return float(-np.sum(self.group.amp[:, self.a, self.b]
                             / self._t(w) ** 2))

    def backward_into(self, out, pos, w, e, alpha, gamma, beta):
        """(w_bar, 0) of alpha Sigma(w) + beta Sigma'(w): there is no term at
        the element's own root e (gamma), which the group has none of."""
        t, amp = self._t(w), self.group.amp[:, self.a, self.b]
        got = out.of_group(self.index, self.group)
        amp_bar = 0.5 * (alpha / t - beta / t ** 2)
        got.amp[:, self.a, self.b] += amp_bar
        got.amp[:, self.b, self.a] += amp_bar
        d_bar = amp * (alpha / t ** 2 - 2.0 * beta / t ** 3)
        got.d += d_bar
        return -float(np.sum(d_bar)), 0.0


def group_static(group):
    """e0 (n, n) of a solved group: H - Sigma^c[H], from its fixed point."""
    e, u = np.linalg.eigh(np.asarray(group.h, float))
    r = 1.0 / (e[None, :] - np.asarray(group.d, float).ravel()[:, None])
    at = u.T @ group.amp @ u
    s = 0.5 * (np.einsum('xkl,xk->kl', at, r) + np.einsum('xkl,xl->kl', at, r))
    return np.asarray(group.h, float) - u @ s @ u.T


@dataclass(eq=False)
class KSGroupPair(KSBlockPair):
    """A pair of the rule one or both of whose orbitals sit in a coupled
    group. groups: ((index, `QPGroup`) or None) of p and of q; a grouped
    orbital's root is the diagonal of its group's H, its model the group's
    (`GroupElement`), and its entry of dsdw the slopes on the energies the
    group shows the switch (an array). It has no block of its own: it always
    chains three orbitals or more, so it is only read by its `KSCluster`."""

    def forward(self):
        self.gated()
        self.k = None if self.g == 0.0 else ()
        return self.k

    def to_mode_b(self):
        """Leave the pair's elements as they are."""
        self.g, self.k = 0.0, None

    def record(self):
        k, self.k = self.k, None
        out = super().record()
        self.k = k
        return dict(out, groups=[None if g is None else
                                 [int(x) for x in g[1].orbitals]
                                 for g in self.groups])


@dataclass(eq=False)
class GroupLink:
    """Two orbitals of one coupled group inside a cluster. In the block they
    are at one energy whatever the weights (beta = 1), so the block does not
    depend on how the two rotate into each other; mix = omega_U
    (`KSCluster`) is what of the block enters H, so the group is its solved
    H where nothing is near. full: H's element, off: Sigma^c's
    (`GroupElement`)."""

    p: int
    q: int
    index: int
    full: float
    off: GroupElement
    mix: float
    beta: float = 1.0
    s: float = 1.0
    switched: bool = False

    def raw_at(self, w):
        return self.off.e0 + self.off.value(w)


def seed_unit(w_seed, out, orbital, group, slope, c):
    """c times a pair's slope of s on one unit's energies: on a lone
    orbital's own (w_seed), or on a group's (`KSBlockAdjoint.units`)."""
    if group is None:
        w_seed[orbital] += c * slope
    else:
        k = group[0]
        out.units[k] = out.units.get(k, 0.0) + c * np.asarray(slope, float)


def linked_components(pairs):
    """The pairs grouped by the orbitals they chain (connected components of
    the graph whose edges are the pairs with a weight beta > 0, a coupled
    group being one node), each a list in the order the pairs came, the
    groups in the order of their first pair."""
    linked = [pr for pr in pairs if pr.beta > 0.0]
    root = {}

    def find(x):
        while root.setdefault(x, x) != x:
            x = root[x]
        return x

    def join(x, y):
        a, b = find(x), find(y)
        if a != b:
            root[max(a, b)] = min(a, b)

    for pr in linked:
        join(pr.p, pr.q)
        for g in pr.groups:
            for x in (() if g is None else g[1].orbitals):
                join(int(g[1].orbitals[0]), int(x))
    groups = {}
    for pr in linked:
        groups.setdefault(find(pr.p), []).append(pr)
    return list(groups.values())


@dataclass(eq=False)
class KSCluster:
    """Pairs of the rule that chain three or more orbitals, taken as one
    block. Pairwise, each pair at its own mean root and its own 2x2 Z, the
    levels of three near-degenerate orbitals move as two of them rotate into
    each other (benzoquinone def2-TZVPP, BHLYP, S1: three occupied orbitals
    within 1.4 mHa, two of them 7e-6 Ha apart, rotate over 1e-5 Angstrom and
    S1 steps by 3.9 meV). Here every link l = (x, y) of weight beta_l enters
    smoothly:

        omega_x = 1 - prod_{l holds x} (1 - beta_l),    nu_xy = beta_l / omega_x,
        ebar_x = (E_x + sum_y nu_xy E_y) / (1 + sum_y nu_xy),
        chi_l = beta_l^2 / (omega_x omega_y),  eps_l = (ebar_x + ebar_y) / 2,
        A_xx = E_x + Sigma_xx(ebar_x) - Sigma_xx(E_x) - ebar_x,
        A_xy = chi_l [H^B_l + Sigma_l(eps_l) - Sigma_l(mu)],
        S_xx = Sigma'_xx(ebar_x),  S_xy = chi_l Sigma'_l(eps_l),
        K = diag(ebar) + Z^1/2 A Z^1/2,  Z = (1 - S)^-1,
        H_xx -> E_x + omega_x (K_xx - E_x),
        H_xy -> s H^B_xy + beta_l (K_xy - chi_l s H^B_xy),

    H^B_l the link's mode B element (its Sigma^c taken at mu). The part of
    a link outside the block (1 - chi_l) stays mode B, so a link held weakly
    between two orbitals held strongly by others keeps its coupling while it
    switches on. At full weight on every link of a complete cluster this is
    one block at one energy, the cluster's mean root, invariant to how its
    orbitals rotate into each other; as a link's weight goes to 0 the block
    splits continuously into what is left (for two orbitals, the pair's own
    rule). The pairs' pole gates stay in their weights; where 1 - S is not
    positive the cluster is left to its pairs and flagged
    ('qp_ks_cluster_indefinite').

    A coupled group U with a pair to an orbital outside it is in the block
    whole: its inner links have weight 1 in the block (`GroupLink`), E_x and
    the links' mode B elements are its solved H's, and its elements at one
    energy are e0 + Sigma^c(ebar) on its common poles, e0 = H - Sigma^c[H].
    The block enters the group's own elements by one weight,

        H_UU -> H_UU + omega_U (K_UU - H_UU),
        omega_U = 1 - prod_l (1 - beta_l)

    over the pairs l that tie U to orbitals outside it; with omega_U = 0 the
    group is what it was solved to. Left to its pairs, such a
    cluster keeps the group's H and its mode B couplings to the others."""

    pairs: list
    members: list = field(default=())

    def __post_init__(self):
        self.members = sorted({x for pr in self.pairs for x in (pr.p, pr.q)})
        self.groups = {g[0]: g[1] for pr in self.pairs
                       for g in pr.groups if g is not None}
        self.group_at = {}
        for k, g in self.groups.items():
            for i, x in enumerate(g.orbitals):
                self.group_at[int(x)] = (k, i)
        self.members = sorted(set(self.members) | set(self.group_at))
        self.inner, self.group_mix = [], {}
        for k, g in self.groups.items():
            weight = 1.0 - float(np.prod([1.0 - pr.beta
                                          for pr in self.touching(k)]))
            self.group_mix[k] = weight
            self.inner += [
                GroupLink(int(p), int(q), k, float(g.h[i, j]),
                          GroupElement(g, k, i, j), weight)
                for i, p in enumerate(g.orbitals)
                for j, q in enumerate(g.orbitals) if i < j]
        self.links = self.pairs + self.inner
        self.at = {x: i for i, x in enumerate(self.members)}
        self.model, self.root, self.pos = {}, {}, {}
        for pr in self.pairs:
            for slot, x in enumerate((pr.p, pr.q)):
                if x not in self.model:
                    self.model[x] = pr.diag[slot]
                    self.root[x] = float(pr.e[slot])
                    self.pos[x] = pr.ip if slot == 0 else pr.iq
        for x, (k, i) in self.group_at.items():
            g = self.groups[k]
            self.model[x] = GroupElement(g, k, i, i)
            self.root[x] = float(g.h[i, i])
            self.pos[x] = int(g.positions[i])

    def touching(self, k):
        """The pairs that tie group k to an orbital outside it."""
        return [pr for pr in self.pairs
                if any(g is not None and g[0] == k for g in pr.groups)]

    def links_of(self, x):
        return [pr for pr in self.links if x in (pr.p, pr.q)]

    def forward(self):
        """K of the cluster, or None where 1 - S is not positive (then
        flagged); sets the intermediates."""
        n, at = len(self.members), self.at
        e = np.array([self.root[x] for x in self.members])
        self.omega = np.array([1.0 - float(np.prod(
            [1.0 - pr.beta for pr in self.links_of(x)]))
            for x in self.members])
        for i, x in enumerate(self.members):
            if self.omega[i] == 0.0:
                # weights so small that 1 - beta rounds to 1: their sum
                self.omega[i] = sum(pr.beta for pr in self.links_of(x))
        # how much of the block enters an orbital's diagonal
        self.mix = np.array([
            self.group_mix[self.group_at[x][0]] if x in self.group_at
            else self.omega[at[x]] for x in self.members])
        num, den = e.copy(), np.ones(n)
        for pr in self.links:
            i, j = at[pr.p], at[pr.q]
            num[i] += pr.beta / self.omega[i] * e[j]
            den[i] += pr.beta / self.omega[i]
            num[j] += pr.beta / self.omega[j] * e[i]
            den[j] += pr.beta / self.omega[j]
        ebar = num / den
        a, sig1 = np.zeros((n, n)), np.zeros((n, n))
        for x in self.members:
            i, m = at[x], self.model[x]
            if x in self.group_at:
                a[i, i] = m.e0 + m.value(ebar[i]) - ebar[i]
            else:
                a[i, i] = e[i] + m.value(ebar[i]) - m.value(e[i]) - ebar[i]
            sig1[i, i] = m.slope(ebar[i])
        self.chi, self.eps, self.raw, self.oslope = [], [], [], []
        for pr in self.links:
            i, j = at[pr.p], at[pr.q]
            chi = pr.beta ** 2 / (self.omega[i] * self.omega[j])
            w = 0.5 * (ebar[i] + ebar[j])
            raw = pr.raw_at(w)
            slope = pr.off.slope(w)
            a[i, j] = a[j, i] = chi * raw
            sig1[i, j] = sig1[j, i] = chi * slope
            self.chi.append(chi)
            self.eps.append(w)
            self.raw.append(raw)
            self.oslope.append(slope)
        m_eig = np.linalg.eigvalsh(np.eye(n) - sig1)
        self.e, self.ebar, self.a, self.m_eig = e, ebar, a, m_eig
        if not np.all(m_eig > 0.0):
            flag('qp_ks_cluster_indefinite',
                 f'Kohn-Sham cluster {self.members}: 1 - Sigma\' at its mean '
                 f'roots has eigenvalues {m_eig.tolist()}; the cluster is left '
                 f'to its pairs, which move as its orbitals rotate into each '
                 f'other', RuntimeWarning, stacklevel=3)
            self.k = None
            return None
        z = np.linalg.inv(np.eye(n) - sig1)
        self.zh, self.zv, self.zl = sqrt_and_kernel(z)
        self.z = z
        k = np.diag(ebar) + self.zh @ a @ self.zh
        self.k = 0.5 * (k + k.T)
        return self.k

    def apply(self, hmat):
        """Set the cluster's links and add its diagonal corrections into H
        (norb, norb) in place."""
        at, k = self.at, self.k
        for x in self.members:
            i = at[x]
            hmat[x, x] += self.mix[i] * (k[i, i] - self.e[i])
        for l, pr in enumerate(self.links):
            i, j = at[pr.p], at[pr.q]
            if isinstance(pr, GroupLink):
                # beside H's element and, in a continuum, the reaction field's
                add = pr.mix * (k[i, j] - pr.full)
                hmat[pr.p, pr.q] += add
                hmat[pr.q, pr.p] += add
                continue
            hmat[pr.p, pr.q] = hmat[pr.q, pr.p] = (
                pr.s * pr.full
                + pr.beta * (k[i, j] - self.chi[l] * pr.s * pr.full))

    def backward(self, h_bar, g_diag, g_off, w_seed, out, nocc, frontier):
        """The cluster's part of `KSBlock.backward`: its links' mode B
        adjoints into h_bar, seeds into w_seed and out."""
        at, n = self.at, len(self.members)
        e, ebar, omega, k = self.e, self.ebar, self.omega, self.k
        k_bar = np.zeros((n, n))
        e_bar, ebar_bar, omega_bar = np.zeros(n), np.zeros(n), np.zeros(n)
        beta_bar = np.zeros(len(self.links))
        mix_bar = {k: 0.0 for k in self.groups}
        for x in self.members:
            i, g = at[x], g_diag[x]
            k_bar[i, i] += self.mix[i] * g
            if x in self.group_at:
                mix_bar[self.group_at[x][0]] += g * (k[i, i] - e[i])
            else:
                omega_bar[i] += g * (k[i, i] - e[i])
            e_bar[i] -= self.mix[i] * g
        full_bar, chi_out = [], []
        for l, pr in enumerate(self.links):
            i, j = at[pr.p], at[pr.q]
            g, chi = g_off[(pr.p, pr.q)], self.chi[l]
            if isinstance(pr, GroupLink):
                k_bar[i, j] += 0.5 * pr.mix * g
                k_bar[j, i] += 0.5 * pr.mix * g
                mix_bar[pr.index] += g * (k[i, j] - pr.full)
                full_bar.append(0.0)
                chi_out.append(0.0)
                continue
            k_bar[i, j] += 0.5 * pr.beta * g
            k_bar[j, i] += 0.5 * pr.beta * g
            beta_bar[l] += g * (k[i, j] - chi * pr.s * pr.full)
            full_bar.append(g * pr.s * (1.0 - pr.beta * chi))
            chi_out.append(-g * pr.beta * pr.s * pr.full)
        # K = diag(ebar) + Z^1/2 A Z^1/2
        ebar_bar += np.diag(k_bar)
        a_bar = self.zh @ k_bar @ self.zh
        zh_bar = k_bar @ self.zh @ self.a + self.a @ self.zh @ k_bar
        z_bar = sqrt_backward(zh_bar, self.zv, self.zl)
        sig1_bar = self.z @ z_bar @ self.z
        for x in self.members:
            i = at[x]
            hb = float(a_bar[i, i])
            if x in self.group_at:
                w_b, _ = self.model[x].backward_into(
                    out, self.pos[x], ebar[i], e[i], hb, 0.0,
                    float(sig1_bar[i, i]))
                ebar_bar[i] += w_b - hb
                self._e0_seed(out, self.model[x], hb)
                continue
            w_b, e_b = self.model[x].backward_into(
                out, self.pos[x], ebar[i], e[i], hb, hb, float(sig1_bar[i, i]))
            ebar_bar[i] += w_b - hb
            e_bar[i] += hb + e_b
        for l, pr in enumerate(self.links):
            i, j = at[pr.p], at[pr.q]
            chi = self.chi[l]
            off_a = float(a_bar[i, j] + a_bar[j, i])
            off_s = float(sig1_bar[i, j] + sig1_bar[j, i])
            inner = isinstance(pr, GroupLink)
            if inner:
                eps_bar, _ = pr.off.backward_into(
                    out, None, self.eps[l], None, chi * off_a, 0.0,
                    chi * off_s)
                self._e0_seed(out, pr.off, chi * off_a)
            else:
                eps_bar, mu_bar = pr.off.backward_into(
                    out, (pr.p, pr.q), self.eps[l], pr.mu, chi * off_a,
                    -chi * off_a, chi * off_s)
            ebar_bar[i] += 0.5 * eps_bar
            ebar_bar[j] += 0.5 * eps_bar
            if inner:
                pass
            elif frontier is None:
                out.eps[nocc - 1] += 0.5 * mu_bar
                out.eps[nocc] += 0.5 * mu_bar
            else:
                out.eps += mu_bar * frontier
            full_bar[l] += chi * off_a
            # chi = beta^2 / (omega_x omega_y)
            chi_bar = (off_a * self.raw[l] + off_s * self.oslope[l]
                       + chi_out[l])
            beta_bar[l] += chi_bar * 2.0 * pr.beta / (omega[i] * omega[j])
            omega_bar[i] -= chi_bar * chi / omega[i]
            omega_bar[j] -= chi_bar * chi / omega[j]
            if inner:
                # H's element inside the correction; its own seed stays in
                # h_bar, where the group's backward reads it
                h = out.of_group(pr.index, self.groups[pr.index]).h
                part = -0.5 * g_off[(pr.p, pr.q)] * pr.mix
                h[pr.off.a, pr.off.b] += part
                h[pr.off.b, pr.off.a] += part
                continue
            if pr.switched:
                spurious = chi * off_a * pr.full / pr.s
                for x, g, slope in zip((pr.p, pr.q), pr.groups, pr.dsdw):
                    seed_unit(w_seed, out, x, g, slope, -spurious)
            # h_bar of the mode B element, as for a pair (`KSBlock.backward`)
            h_bar[pr.p, pr.q] = h_bar[pr.q, pr.p] = 0.5 * full_bar[l] / pr.s
        # ebar_x = (E_x + sum_y nu_xy E_y) / (1 + sum_y nu_xy)
        den = np.ones(n)
        for pr in self.links:
            i, j = at[pr.p], at[pr.q]
            den[i] += pr.beta / omega[i]
            den[j] += pr.beta / omega[j]
        e_bar += ebar_bar / den
        for l, pr in enumerate(self.links):
            for i, j in ((at[pr.p], at[pr.q]), (at[pr.q], at[pr.p])):
                nu = pr.beta / omega[i]
                e_bar[j] += ebar_bar[i] * nu / den[i]
                nub = ebar_bar[i] * (e[j] - ebar[i]) / den[i]
                beta_bar[l] += nub / omega[i]
                omega_bar[i] -= nub * nu / omega[i]
        # omega_x = 1 - prod (1 - beta_l)
        for x in self.members:
            i, links = at[x], self.links_of(x)
            for pr in links:
                rest = float(np.prod([1.0 - o.beta for o in links if o is not pr]))
                beta_bar[self.links.index(pr)] += omega_bar[i] * rest
        # a group's omega_U = 1 - prod (1 - beta_l)
        for k, seed in mix_bar.items():
            held = self.touching(k)
            for pr in held:
                rest = float(np.prod([1.0 - o.beta for o in held
                                      if o is not pr]))
                beta_bar[self.pairs.index(pr)] += seed * rest
        # beta = b s g, as for a pair
        for l, pr in enumerate(self.pairs):
            p, q, bb = pr.p, pr.q, beta_bar[l]
            sign = np.sign(pr.gap) if pr.gap else 1.0
            out.eps[q] += bb * pr.s * pr.g * pr.db * sign
            out.eps[p] -= bb * pr.s * pr.g * pr.db * sign
            if pr.switched:
                for x, g, slope in zip((p, q), pr.groups, pr.dsdw):
                    seed_unit(w_seed, out, x, g, slope, bb * pr.b * pr.g)
            if pr.g < 1.0:
                # g on the pair's own M = 1 - Sigma'(its mean root)
                gbar = -bb * pr.b * pr.s * pr.dg
                eb = 0.0
                for slot, m in enumerate(pr.diag):
                    w_b, _ = m.backward_into(out, pr.ip if slot == 0 else pr.iq,
                                             pr.ebar, pr.e[slot], 0.0, 0.0,
                                             float(gbar[slot, slot]))
                    eb += w_b
                w_b, _ = pr.off.backward_into(out, (p, q), pr.ebar, pr.mu, 0.0,
                                              0.0, float(gbar[0, 1] + gbar[1, 0]))
                eb += w_b
                e_bar[at[p]] += 0.5 * eb
                e_bar[at[q]] += 0.5 * eb
        for x in self.members:
            if x in self.group_at:
                k, i = self.group_at[x]
                out.of_group(k, self.groups[k]).h[i, i] += float(e_bar[at[x]])
                continue
            out.roots[x] = out.roots.get(x, 0.0) + float(e_bar[at[x]])
            out.pos[x] = self.pos[x]

    def _e0_seed(self, out, element, seed):
        """`seed` on an element of a group's e0, half on either order."""
        e0 = out.of_group(element.index, element.group).e0
        e0[element.a, element.b] += 0.5 * seed
        e0[element.b, element.a] += 0.5 * seed

    def record(self):
        from src.Base.numerics.constants import HARTREE_TO_EV
        return {'members': list(self.members),
                'pairs': [[pr.p, pr.q] for pr in self.pairs],
                **({'mix': self.mix.tolist(),
                    'groups': [[int(x) for x in g.orbitals]
                               for g in self.groups.values()]}
                   if self.groups else {}),
                'omega': self.omega.tolist(),
                'ebar_eV': (self.ebar * HARTREE_TO_EV).tolist(),
                'm_eigenvalues': self.m_eig.tolist(),
                'levels_eV': (None if self.k is None else
                              (np.linalg.eigvalsh(self.k)
                               * HARTREE_TO_EV).tolist())}


@dataclass(eq=False)
class KSBlock:
    """The pairs of one forward (`KSBlockPair`) and the backward of their
    corrections.

    A pair alone (no other pair with a weight shares an orbital with it) is
    blended in by its own weight beta. Pairs that chain three or more
    orbitals are taken as one block (`KSCluster`): pairwise, a rotation of
    two of them into each other moves the levels of the three (module
    docstring). Pairs whose one-energy block is not formed (pole gate g = 0)
    keep their mode B elements and join no cluster. An orbital in several
    pairs outside a cluster takes the normalized sum of their diagonal
    corrections,

        H_xx += sum_k beta_k c_k / D_x,  D_x = sum_k beta_k + prod_k (1 - beta_k),

    over the pairs k holding x (c_k = K^k_xx - E_x): D_x = 1 for one pair at
    any weight, n for n pairs at full weight (the mean of their corrections,
    not n times one), never below 1, and a polynomial in the weights, so as
    smooth as they are (C2) when a link switches on.

    frontier: d mu / d eps of the mean field's mid-gap mu the pairs' sums at
    mu are taken at (`qp_window.mid_gap_weights`); None is the plain
    (eps_HOMO + eps_LUMO) / 2."""

    pairs: list
    nocc: int
    norb: int
    members: tuple = field(default=())
    frontier: np.ndarray = None
    clusters: list = field(default_factory=list)

    def __post_init__(self):
        self.members = tuple(sorted({x for pr in self.pairs
                                     for x in (pr.p, pr.q)}))
        self.clusters = []
        for links in linked_components(
                [pr for pr in self.pairs if pr.k is not None]):
            cluster = KSCluster(links)
            if len(cluster.members) < 3:
                continue
            if cluster.forward() is not None:
                self.clusters.append(cluster)
                continue
            for pr in links:
                if isinstance(pr, KSGroupPair):
                    pr.to_mode_b()
        self.members = tuple(sorted(set(self.members) | {
            x for c in self.clusters for x in c.members}))
        held = {id(pr) for c in self.clusters for pr in c.pairs}
        # the pairs blended one by one, in the order they came
        self.lone = [pr for pr in self.pairs if id(pr) not in held]
        self.in_cluster = {x for c in self.clusters for x in c.members}

    def of(self, x):
        """[(pair, slot)] of the pairs outside a cluster holding x, slot 0
        for p, 1 for q."""
        return [(pr, 0 if pr.p == x else 1) for pr in self.lone
                if x in (pr.p, pr.q)]

    def normalizer(self, x):
        """(D_x, numerator N_x, [dD_x/dbeta_k] over `of(x)`)."""
        held = self.of(x)
        betas = [pr.beta for pr, _ in held]
        d = sum(betas) + float(np.prod([1.0 - b for b in betas]))
        num = sum(pr.corrections()[slot] for pr, slot in held)
        slopes = [1.0 - float(np.prod([1.0 - b for j, b in enumerate(betas)
                                       if j != k]))
                  for k in range(len(betas))]
        return d, num, slopes

    def apply(self, hmat):
        """Add every pair's corrections into H (norb, norb) in place."""
        for pr in self.lone:
            pr.apply_coupling(hmat)
        for x in self.members:
            if x in self.in_cluster:
                continue
            d, num, _ = self.normalizer(x)
            hmat[x, x] += num / d
        for cluster in self.clusters:
            cluster.apply(hmat)

    def backward(self, h_bar):
        """(h_bar for the mode B elements, seed on the unit energies (norb,),
        `KSBlockAdjoint`) of an adjoint h_bar (norb, norb), symmetric, both
        orders counted off the diagonal. The pairs' diagonals are consumed;
        each pair's element passes on as the adjoint on its mode B element
        (divided by s, which the switch's backward multiplies back, so its
        s-derivative there is the part (1 - beta) H^B the rule leaves; the
        rest of s's here)."""
        h_bar = np.array(h_bar, float)
        g_diag = {x: float(h_bar[x, x]) for x in self.members}
        g_off = {(pr.p, pr.q): float(h_bar[pr.p, pr.q] + h_bar[pr.q, pr.p])
                 for pr in self.pairs + [l for c in self.clusters
                                         for l in c.inner]}
        for x in self.members:
            h_bar[x, x] = 0.0
        w_seed = np.zeros(self.norb)
        out = KSBlockAdjoint(self.norb)
        for cluster in self.clusters:
            cluster.backward(h_bar, g_diag, g_off, w_seed, out, self.nocc,
                             self.frontier)
        # H_xx += N_x / D_x: each pair's correction takes g / D_x, and each
        # weight beta_k the normalizer's -g N_x / D_x^2 dD_x/dbeta_k; a
        # cluster's orbital takes no pair's correction
        g_norm, beta_norm = {}, {}
        for x in self.members:
            if x in self.in_cluster:
                g_norm[x] = 0.0
                continue
            d, num, slopes = self.normalizer(x)
            g_norm[x] = g_diag[x] / d
            for (pr, _), slope in zip(self.of(x), slopes):
                beta_norm[id(pr)] = (beta_norm.get(id(pr), 0.0)
                                     - g_diag[x] * num / d ** 2 * slope)
        for pr in self.lone:
            p, q = pr.p, pr.q
            gpq, gpp, gqq = g_off[(p, q)], g_norm[p], g_norm[q]
            k, beta, s, e = pr.k, pr.beta, pr.s, pr.e
            if k is None:
                # the pole gate is 0 with all its slopes: the pair is its
                # mode B element alone
                h_bar[p, q] = h_bar[q, p] = 0.5 * gpq
                continue
            # H_pq = s H^B + beta (K_pq - s H^B); H_xx += beta (K_xx - E_x) / D_x
            k_bar = beta * np.array([[gpp, 0.5 * gpq], [0.5 * gpq, gqq]])
            beta_bar = (gpq * (k[0, 1] - s * pr.full)
                        + gpp * (k[0, 0] - e[0]) + gqq * (k[1, 1] - e[1])
                        + beta_norm.get(id(pr), 0.0))
            e_bar = np.array([-beta * gpp, -beta * gqq])
            full_bar = gpq * s * (1.0 - beta)
            # beta = b s g: b on the Kohn-Sham gap, s on |w_p - w_q|, g on
            # M = 1 - Sigma'(ebar)
            gate = pr.g
            sign = np.sign(pr.gap) if pr.gap else 1.0
            out.eps[q] += beta_bar * s * gate * pr.db * sign
            out.eps[p] -= beta_bar * s * gate * pr.db * sign
            if pr.switched:
                gi, gj = pr.dsdw
                w_seed[p] += beta_bar * pr.b * gate * gi
                w_seed[q] += beta_bar * pr.b * gate * gj
            # K = ebar + Z^1/2 A Z^1/2, A = H(ebar) - ebar
            a = pr.h - pr.ebar * np.eye(2)
            a_bar = pr.zh @ k_bar @ pr.zh
            zh_bar = k_bar @ pr.zh @ a + a @ pr.zh @ k_bar
            z_bar = sqrt_backward(zh_bar, pr.zv, pr.zl)
            sig1_bar = pr.z @ z_bar @ pr.z
            if gate < 1.0:
                sig1_bar = sig1_bar - beta_bar * pr.b * s * pr.dg
            ebar_bar = float(np.trace(k_bar) - np.trace(a_bar))
            # H(ebar): the diagonal on each orbital's model, the coupling on
            # the units'
            mp, mq = pr.diag
            for x, m in enumerate((mp, mq)):
                hb = float(a_bar[x, x])
                w_b, e_b = m.backward_into(out, pr.ip if x == 0 else pr.iq,
                                           pr.ebar, e[x], hb, hb,
                                           float(sig1_bar[x, x]))
                ebar_bar += w_b
                e_bar[x] += hb + e_b
            off_bar = float(a_bar[0, 1] + a_bar[1, 0])
            full_bar += off_bar
            eb_off, mu_bar = pr.off.backward_into(
                out, (p, q), pr.ebar, pr.mu, off_bar, -off_bar,
                float(sig1_bar[0, 1] + sig1_bar[1, 0]))
            ebar_bar += eb_off
            if self.frontier is None:
                out.eps[self.nocc - 1] += 0.5 * mu_bar
                out.eps[self.nocc] += 0.5 * mu_bar
            else:
                out.eps += mu_bar * self.frontier
            e_bar += 0.5 * ebar_bar
            out.roots[p] = out.roots.get(p, 0.0) + float(e_bar[0])
            out.roots[q] = out.roots.get(q, 0.0) + float(e_bar[1])
            out.pos[p], out.pos[q] = pr.ip, pr.iq
            # the mode B element's adjoint, for the switch's (x s) and the
            # window's backward; the switch's backward also reads it as s's
            # adjoint times H^B, right for the part s (1 - beta) H^B and not
            # for H(ebar)'s, taken back here
            h_bar[p, q] = h_bar[q, p] = 0.5 * full_bar / s
            if pr.switched:
                spurious = off_bar * pr.full / s
                w_seed[p] -= spurious * gi
                w_seed[q] -= spurious * gj
        return h_bar, w_seed, out


@dataclass(eq=False)
class KSBlockAdjoint:
    """What the pairs' backward leaves for the reverse pass: seeds on roots
    {orbital: seed} (`pos` their set positions), eps_bar (norb,) whole on
    every rank, eps_cols (norb,) of this rank's column blocks (summed over
    the ranks by the caller), the diagonal contractions' adjoints [(i, i,
    (nfreq, norb))], the couplings' {(p, q): `PairAdjoint`} and `route`,
    {name: adjoint} of another route's models (the quasi-boson route's
    `QBPoleAdjoint` under 'qb'), each read by that route's own backward."""

    norb: int
    roots: dict = field(default_factory=dict)
    pos: dict = field(default_factory=dict)
    eps: np.ndarray = None
    eps_cols: np.ndarray = None
    diag: list = field(default_factory=list)
    wc: dict = field(default_factory=dict)
    route: dict = field(default_factory=dict)
    # {group index: `GroupSeed`} and {group index: seeds on the energies the
    # group shows the switch} of the coupled groups inside a cluster
    groups: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)

    def of_group(self, k, group):
        """The `GroupSeed` of group k, zeroed where it has none yet."""
        if k not in self.groups:
            n = len(group.orbitals)
            self.groups[k] = GroupSeed(
                np.zeros((n, n)), np.zeros((n, n)),
                np.zeros(np.shape(group.amp)), np.zeros(np.size(group.d)))
        return self.groups[k]

    def __post_init__(self):
        self.eps = np.zeros(self.norb)
        self.eps_cols = np.zeros(self.norb)

    def add_pair(self, i, w):
        self.diag.append((int(i), int(i), np.asarray(w, float)))


@dataclass(eq=False)
class GroupSeed:
    """A cluster's adjoint on one of its groups: on the solved H (without the
    reaction field), on e0, on the residues and on the denominators."""

    h: np.ndarray
    e0: np.ndarray
    amp: np.ndarray
    d: np.ndarray


def flag_diagonal_near_degenerate(eps, members, nocc, d2):
    """[(p, q, gap)] of the set members on one side of the gap whose
    Kohn-Sham gap lies inside the block switch's range (below Delta2), where
    the diagonal scheme D is not invariant to how they rotate into each
    other; flagged once ('qp_diagonal_ks_near_degenerate')."""
    members = sorted(int(p) for p in members)
    out = [(p, q, float(eps[q] - eps[p])) for i, p in enumerate(members)
           for q in members[i + 1:]
           if (p < nocc) == (q < nocc) and abs(eps[q] - eps[p]) < d2]
    if out:
        flag('qp_diagonal_ks_near_degenerate',
             f'diagonal quasiparticles: set orbitals {[(p, q) for p, q, _ in out]} '
             f'lie within {d2:.4g} Ha of each other in the mean field (gaps '
             f'{[round(g, 6) for *_, g in out]} Ha); the diagonal scheme is not '
             f'invariant to how they rotate into each other, and the BSE moves '
             f'with their mixing there', RuntimeWarning, stacklevel=3)
    return out
