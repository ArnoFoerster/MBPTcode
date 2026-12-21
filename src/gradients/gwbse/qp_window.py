"""The off-diagonal quasiparticle Hamiltonian over an energy window and its
backward (`QPNumerics.offdiagonal`).

Diagonal G0W0 gives each orbital its own root and drops Sigma^c_pq; in the
BSE the off-diagonal elements are not second order: the kernel adds H_pq
between i->p and i->q, so a state with amplitude on both moves at first order
in it (water aug-cc-pVDZ, LRC-wPBEh: the lowest singlet up by about 0.35 eV).
The window keeps them, one-shot, for every two orbitals of the explicit set
on one side of the gap with |eps - mu| below the window (and every orbital
of the window outside the set, see below):

    H_pq = <p|Sigma_x - v_xc|q>
           + (1 - delta_pq) 1/2 [Sigma^c_pq(mu) + Sigma^c_qp(mu)]
           + delta_pq Sigma^c_pp(eps_p),

mu the mean field's mid-gap (`mid_gap`; mode B of Kotani, van Schilfgaarde
and Faleev, `QPNumerics.offdiagonal_at`; each edge of the gap is the mean of
a degenerate frontier block, switched in with the pair rule's gap weight),
between the poles of Sigma^c, where the pole model converges, and eps_p the orbital's own solved quasiparticle
root (not its Kohn-Sham eigenvalue). Inside a Kohn-Sham near-degenerate pair
(`QPNumerics.ks_block`, `qp_ks_block`) every element of the pair is taken at
one energy instead, the mean ebar of the pair's roots, Z-renormalized,

    K = ebar + Z^1/2 (H(ebar) - ebar) Z^1/2,  Z = (1 - Sigma^c'(ebar))^-1,

and blended in by a smoothstep of the pair's Kohn-Sham gap; the pair's
elements to every other orbital stay at mu. Between two units U != V (a
group of the quasiparticle Hamiltonian, `QPHamiltonian`, or one orbital
alone)

    H_UV = <U|Sigma_x - v_xc|V> + 1/2 [S_U(mu)_UV + S_V(mu)_VU^T],
    S_U(mu) = sum_x A^U_x / (mu - d_x),

on the unit's own poles (an orbital's frozen poles, a group's common ones).
A record written with the elements at each unit's roots (mode A, retired)
resumes in it: S_U(H_U) = Re sum_x (H_U - d_x + i eta)^-1 A^U_x, a resolvent
of the unit's solved H. The amplitudes A^U = F_U^+ wc are the fixed linear map of the off-diagonal
contractions onto those poles (`subspace_residues`), so the elements are
smooth in the factors, the eigenvalues and the units' H.

The window couples every orbital it holds. One the pole model does not
carry (the pole condition admits about one gap around the frontier) takes poles
fitted to its own diagonal contraction for its off-diagonal elements, and one
outside the explicit set enters at its scissored energy on the diagonal
(`QuasiparticleSet._frozen_offdiagonal`).
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerics.constants import BYTES_PER_GB, SOP_OFFDIAGONAL_SUPPORT
from src.gradients.gwbse.qp_space_time import PairAdjoint, WindowColumns
from src.gradients.gwbse.qp_switch import switch
from src.SingleReference.GW.sum_over_poles import (PoleSupport,
                                                   pole_denominators,
                                                   support_of)


def broadened(t, eta):
    """Re 1/(t + i eta) = t / (t^2 + eta^2)."""
    return t / (t * t + eta * eta)


def broadened_slope(t, eta):
    """d/dt of `broadened`."""
    t2 = t * t
    return (eta * eta - t2) / (t2 + eta * eta) ** 2


def broadened_divided(t1, t2, eta):
    """[f(t1) - f(t2)] / (t1 - t2) of f = `broadened`, in the closed form
    that is f'(t1) at t1 = t2 (no cancellation between close arguments)."""
    return (eta * eta - t1 * t2) / ((t1 * t1 + eta * eta)
                                    * (t2 * t2 + eta * eta))


def _edge_mean(eps, nocc, upper, rule):
    """(value, gradient (norb,)) of the mean-field energy at one edge of the
    gap, taken over the orbitals the Kohn-Sham switch ties to it:

        e* = sum_j s_j e_j / sum_j s_j,  s_j = s(|e_edge - e_j|),

    over the orbitals j of the edge's side, s the quintic smoothstep of the
    pair rule (`qp_switch.switch`, `rule` = (Delta1, Delta2)): 1 below
    Delta1, so a degenerate block is taken at its mean, which is what a
    central difference of the block's extreme eigenvalue reads and does not
    depend on how the block's orbitals rotate into each other; 0 above
    Delta2, the single edge orbital."""
    d1, d2 = rule
    eps = np.asarray(eps, float)
    norb = len(eps)
    edge = nocc if upper else nocc - 1
    side = (np.arange(norb) >= nocc) if upper else (np.arange(norb) < nocc)
    idx = np.flatnonzero(side)
    gap = (eps[idx] - eps[edge]) if upper else (eps[edge] - eps[idx])
    w = np.zeros(len(idx))
    dw = np.zeros(len(idx))
    for n, g in enumerate(gap):
        w[n], dw[n] = switch(abs(g), d1, d2)
    total = float(w.sum())
    value = float(np.dot(w, eps[idx]) / total)
    grad = np.zeros(norb)
    sign = 1.0 if upper else -1.0          # d gap_j / d e_j
    dev = eps[idx] - value
    grad[idx] += (w + sign * dw * dev) / total
    # the edge orbital: its own weight 1 and every gap moves with it
    # (s'(0) = 0), the others' gaps with the opposite sign
    others = idx != edge
    grad[edge] += -sign * float(np.sum((dw * dev)[others])) / total
    return value, grad


def mid_gap(eps, nocc, rule=None):
    """mu = (eps_HOMO + eps_LUMO) / 2 of the mean field; with a Kohn-Sham
    switch `rule` (QP_KS_BLOCK_SWITCH) each edge is the switched mean of the
    orbitals tied to it (`_edge_mean`), smooth where the HOMO or LUMO has a
    near-degenerate partner."""
    if rule is None:
        return 0.5 * (float(eps[nocc - 1]) + float(eps[nocc]))
    return 0.5 * (_edge_mean(eps, nocc, False, rule)[0]
                  + _edge_mean(eps, nocc, True, rule)[0])


def mid_gap_weights(eps, nocc, rule=None):
    """(norb,) d mu / d eps of `mid_gap`."""
    out = np.zeros(len(eps))
    if rule is None:
        out[nocc - 1] += 0.5
        out[nocc] += 0.5
        return out
    for upper in (False, True):
        out += 0.5 * _edge_mean(eps, nocc, upper, rule)[1]
    return out


def gap_distance(eps, nocc):
    """|eps_p - mu| of every orbital, mu mid-gap."""
    return np.abs(np.asarray(eps, float) - mid_gap(eps, nocc))


def window_members(eps, nocc, energy):
    """The orbitals with |eps_p - mu| < energy, mu mid-gap."""
    return tuple(int(p) for p in np.flatnonzero(gap_distance(eps, nocc)
                                                < energy))


def cross_pairs(units, nocc):
    """(a, b), a < b, of every two orbitals of different units on one side
    of the gap: the elements the window adds."""
    unit_of = {p: k for k, u in enumerate(units) for p in u}
    members = sorted(unit_of)
    return [(a, b) for i, a in enumerate(members) for b in members[i + 1:]
            if unit_of[a] != unit_of[b] and (a < nocc) == (b < nocc)]


def window_working_set_gb(units, pairs, computed, grid, norb, nocc,
                          partners=None):
    """{part: GB a rank} of the window's elements (`window_hamiltonian`),
    whole on every rank: `computed` pairs' contractions (nfreq, norb), a row
    for each frequency of `grid`, held
    at once as `pair_contractions` makes them (one list, its stack reduced
    over the ranks; the largest block of `pair_contraction_blocks`) and
    every unit's amplitudes on its partners, this rank's column blocks
    (`allocate_amplitudes`: poles x its columns per unit orbital and
    partner); `pairs` the cross pairs, for the count; partners: {unit
    orbitals: partner orbitals} where the units take a subset of the cross
    pairs (the switched pairs), None for every orbital of the other units on
    the unit's side. The contractions read from a tape are held already and
    not counted."""
    side = {True: 0, False: 0}
    for u in units:
        for p in u.orbitals:
            side[p < nocc] += 1
    amp = 0
    for u in units:
        n_partners = (side[u.orbitals[0] < nocc] - len(u.orbitals)
                      if partners is None
                      else len(partners.get(u.orbitals, ())))
        amp += (u.cols.local_rows(u) * len(u.orbitals)
                * n_partners)
    gb = 8 / BYTES_PER_GB
    return {'contractions': 2 * int(computed) * len(grid.cosft_wt) * norb * gb,
            'amplitudes': amp * gb}


@dataclass(eq=False)
class WindowUnit:
    """One unit of the window: its orbitals (sorted), the H its resolvent is
    taken at (the root of a lone orbital, a group's solved H without the
    reaction field), its poles and denominators d (s-major, flat), its
    frozen `PoleSupport` and the frequencies it maps from, the partners
    (orbitals of other units on its side) with the support of each element
    (`element_support`), and its amplitudes A[x, a, b] on them, the rows x
    of this rank's column blocks (`WindowColumns`); `group` is the index of
    its group in `QPHamiltonian.groups`, None for a lone orbital."""

    orbitals: tuple
    h: np.ndarray
    poles: np.ndarray
    d: np.ndarray
    support: object
    nu: np.ndarray
    partners: tuple
    amp: np.ndarray
    group: object = None
    cols: object = None
    partner_supports: tuple = ()
    # the unit's support on every pole, shared by its partners
    # (`element_support`)
    all_poles: object = None

    def element_support(self, j):
        """The support of the element with partner j on this unit's poles:
        an off-diagonal element's residues have either sign, so it is fitted
        without a constraint, on every pole (SOP_OFFDIAGONAL_SUPPORT 'all'),
        or on the active poles of either orbital where the two share one set
        of poles (a degenerate block) and on this unit's own active poles
        otherwise ('union')."""
        return self.partner_supports[j]

    def eig(self):
        return np.linalg.eigh(self.h)

    def blocks(self, eta):
        """(e, u, [(block, (q0, q1), t, Ã)]): H's eigenpairs and, for each of
        this rank's column blocks, t[x, k] = e_k - d_x and the block's
        amplitudes in H's eigenbasis, Ã[x, k, b]."""
        e, u = self.eig()
        out = []
        for blk, qs, (x0, x1), (r0, r1) in self.cols.rows(self):
            t = e[None, :] - self.d[x0:x1, None]
            out.append((blk, qs, t,
                        np.einsum('ak,xab->xkb', u, self.amp[r0:r1])))
        return e, u, out

    def self_energy(self, eta):
        """S_U(H_U)[a, b] on the unit's orbitals a and its partners b: the
        sum over x a column block at a time, in block order."""
        _, u, blocks = self.blocks(eta)
        parts = {blk: np.einsum('xk,xkb->kb', broadened(t, eta), at)
                 for blk, _, t, at in blocks}
        return u @ self.cols.total(parts, (len(self.orbitals),
                                           len(self.partners)))

    def self_energy_at(self, mu):
        """Re Sigma^c_ab(mu) on the unit's poles, a its orbitals and b its
        partners, unbroadened (mode B: mu lies between the poles)."""
        parts = {blk: np.einsum('xab,x->ab', self.amp[r0:r1],
                                1.0 / (mu - self.d[x0:x1]))
                 for blk, _, (x0, x1), (r0, r1) in self.cols.rows(self)}
        return self.cols.total(parts, (len(self.orbitals),
                                       len(self.partners)))


@dataclass(eq=False)
class WindowCoupling:
    """The window of one forward: its orbitals, units, the cross pairs
    (i, j, a, b) (positions into the set, then orbitals) whose elements it
    adds, the contractions they were built from, and the broadening; mu
    None takes each unit's Sigma^c at its own H (mode A), a number takes
    it at that mid-gap mu (mode B, `mid_gap` of this forward's eps), and
    nocc is then where the adjoint puts mu's dependence on eps."""

    members: tuple
    units: list
    pairs: list
    eta: float
    mu: float = None
    nocc: int = None
    rule: tuple = None

    def unit_self_energy(self, u):
        return (u.self_energy(self.eta) if self.mu is None
                else u.self_energy_at(self.mu))

    def elements(self, static):
        """{(a, b): H_ab} of the cross pairs; static: (norb, norb)
        <p|Sigma_x - v_xc|q>, zero where it has none."""
        out = {(a, b): float(static[a, b]) for _, _, a, b in self.pairs}
        for u in self.units:
            s = self.unit_self_energy(u)
            for i, a in enumerate(u.orbitals):
                for j, b in enumerate(u.partners):
                    key = (a, b) if a < b else (b, a)
                    out[key] += 0.5 * s[i, j]
        return out

    def backward(self, h_bar, eps, nocc):
        """(wc_bar {(a, b): `PairAdjoint`}, eps_bar, unit seeds, Lambda) of
        sum_pq h_bar_pq H_pq over the cross pairs, h_bar symmetric (both
        orders counted): the adjoints on the off-diagonal contractions (by
        this rank's column blocks, `gather_rows` before the reverse pass
        reads them), on the eigenvalues through the denominators, on each
        unit's H (a list, each (n_U, n_U)), and on <p|Sigma_x - v_xc|q>
        (norb, norb). Every rank calls it, in step."""
        norb = len(eps)
        eps_bar = np.zeros(norb)
        lam = np.zeros((norb, norb))
        wc_bar = {}
        seeds = []
        for _, _, a, b in self.pairs:
            lam[a, b] += h_bar[a, b]
            lam[b, a] += h_bar[b, a]
        cols = self.units[0].cols if self.units else None
        if self.mu is not None:
            return self._backward_at_mu(h_bar, eps_bar, lam, wc_bar, cols, eps)
        for u in self.units:
            n_poles = len(u.poles)
            g = np.array([[0.5 * (h_bar[a, b] + h_bar[b, a])
                           for b in u.partners] for a in u.orbitals])
            e, v, blocks = u.blocks(self.eta)
            gt = v.T @ g
            parts = {}
            for blk, (q0, q1), t, at in blocks:
                f = broadened(t, self.eta)
                # A's adjoint, rotated back to the unit's orbitals
                amp_bar = np.einsum('ak,xk,kb->xab', v, f, gt)
                for i, a in enumerate(u.orbitals):
                    for j, b in enumerate(u.partners):
                        w = u.element_support(j).transpose(
                            amp_bar[:, i, j].reshape(-1, n_poles).T, u.nu,
                            cols=slice(q0, q1))
                        key = (a, b) if a < b else (b, a)
                        if key not in wc_bar:
                            wc_bar[key] = PairAdjoint(cols, u)
                        wc_bar[key].add(blk, w)
                # d_x = eps_s -+ Om_m: dS/dd_x = -f'(e_k - d_x)
                m = np.einsum('xkb,kb->xk', at, gt)
                d_bar = -np.einsum('xk,xk->x', broadened_slope(t, self.eta), m)
                eps_bar[q0:q1] += d_bar.reshape(q1 - q0, n_poles).sum(axis=1)
                # H_U's adjoint: Daleckii-Krein on f(H - d_x), divided
                # differences
                c = np.einsum('kb,xlb->xkl', gt, at)
                c = 0.5 * (c + np.transpose(c, (0, 2, 1)))
                lk = broadened_divided(t[:, :, None], t[:, None, :], self.eta)
                parts[blk] = np.einsum('xkl,xkl->kl', lk, c)
            n_u = len(u.orbitals)
            seeds.append(v @ u.cols.total(parts, (n_u, n_u)) @ v.T)
        if cols is not None:
            eps_bar = cols.reduced(eps_bar)
        return wc_bar, eps_bar, seeds, lam

    def _backward_at_mu(self, h_bar, eps_bar, lam, wc_bar, cols, eps):
        """`backward` of mode B: S_U = sum_x A_x / (mu - d_x) does not read
        H_U, so every unit's seed is zero; the adjoint lands on A (through
        F^+ onto the contractions), on eps through d_x = eps_s -+ Om_m and
        through mu = (eps_HOMO + eps_LUMO) / 2."""
        seeds = []
        mu_bar = 0.0
        for u in self.units:
            n_poles = len(u.poles)
            g = np.array([[0.5 * (h_bar[a, b] + h_bar[b, a])
                           for b in u.partners] for a in u.orbitals])
            for blk, (q0, q1), (x0, x1), (r0, r1) in u.cols.rows(u):
                f = 1.0 / (self.mu - u.d[x0:x1])
                amp_bar = f[:, None, None] * g[None]
                for i, a in enumerate(u.orbitals):
                    for j, b in enumerate(u.partners):
                        w = u.element_support(j).transpose(
                            amp_bar[:, i, j].reshape(-1, n_poles).T, u.nu,
                            cols=slice(q0, q1))
                        key = (a, b) if a < b else (b, a)
                        if key not in wc_bar:
                            wc_bar[key] = PairAdjoint(cols, u)
                        wc_bar[key].add(blk, w)
                # dS/dd_x = A_x / (mu - d_x)^2 = -dS/dmu
                d_bar = f * f * np.einsum('xab,ab->x', u.amp[r0:r1], g)
                eps_bar[q0:q1] += d_bar.reshape(q1 - q0, n_poles).sum(axis=1)
                mu_bar -= float(d_bar.sum())
            seeds.append(np.zeros((len(u.orbitals), len(u.orbitals))))
        eps_bar += mu_bar * mid_gap_weights(eps, self.nocc, self.rule)
        if cols is not None:
            eps_bar = cols.reduced(eps_bar)
        return wc_bar, eps_bar, seeds, lam


def build_units(members, groups, poles_of, roots, eps, nocc, nu_points,
                cols=None):
    """The units of the window before their amplitudes: every coupled group
    with a member in `members` whole, every other member alone.

    groups: the `QPGroup`s of the forward ([] without the quasiparticle
    Hamiltonian); poles_of: {orbital: frozen poles} of the lone orbitals;
    roots: {orbital: root without the reaction field}; cols: the column
    blocks the units' rows are dealt over (`WindowColumns`), every block on
    this rank where None."""
    cols = WindowColumns(len(eps)) if cols is None else cols
    units, taken = [], set()
    for k, g in enumerate(groups):
        if any(p in members for p in g.orbitals):
            units.append(([int(p) for p in g.orbitals], g.h,
                          support_of(g.poles), k))
            taken.update(int(p) for p in g.orbitals)
    for p in members:
        if p not in taken:
            units.append(([int(p)], np.array([[float(roots[p])]]),
                          support_of(poles_of[p]), None))
    out = []
    for orbitals, h, support, group in units:
        out.append(WindowUnit(
            orbitals=tuple(orbitals), h=np.array(h, float),
            poles=support.poles,
            d=pole_denominators(support.poles, eps, nocc).ravel(),
            support=support, nu=np.asarray(nu_points, float), partners=(),
            amp=None, group=group, cols=cols))
    return out


def allocate_amplitudes(units, nocc, partners=None):
    """Each unit's partners and zeroed amplitudes A[x, a, b] on them, this
    rank's column blocks' rows x (`WindowColumns.rows`), to be filled pair by
    pair (`fill_amplitudes`). partners: None for every orbital of the other
    units on the unit's side, or {unit orbitals: partner orbitals} for a
    subset of the cross pairs, symmetric (b a partner of a's unit where a is
    one of b's)."""
    members = sorted(p for u in units for p in u.orbitals)
    for u in units:
        own = set(u.orbitals)
        side = u.orbitals[0] < nocc
        u.partners = (tuple(p for p in members
                            if p not in own and (p < nocc) == side)
                      if partners is None
                      else tuple(sorted(partners.get(u.orbitals, ()))))
        u.amp = np.zeros((u.cols.local_rows(u), len(u.orbitals),
                          len(u.partners)))
    unit_of = {p: u for u in units for p in u.orbitals}
    for u in units:
        u.partner_supports = tuple(element_support(u, unit_of[b])
                                   for b in u.partners)
    return units


def element_support(u, v):
    """The support of an element of unit u with an orbital of unit v, on u's
    poles (`WindowUnit.element_support`)."""
    if SOP_OFFDIAGONAL_SUPPORT == 'all':
        # one support a unit, so its pseudoinverse is factored once for all
        # of its partners, not once a pair, orientation and column block
        if u.all_poles is None:
            u.all_poles = PoleSupport(u.poles)
        return u.all_poles
    if np.array_equal(u.poles, v.poles):
        return u.support.union(v.support)
    return u.support


def fill_amplitudes(units, wc):
    """A[:, a, b] = (F_U^+ wc_ab) s-major, F_U^+ the map of the element's
    support (`WindowUnit.element_support`), on this rank's column blocks, a
    block at a time, of every unit U holding a with b among its partners,
    for the cross pairs in wc {(a, b): (nfreq, norb)}, a < b: both units of
    a pair take it. Each entry is the same product whichever pairs come with
    it and on whichever rank, so filling the pairs in blocks over any ranks
    gives the same bits."""
    where = {}
    for u in units:
        col = {b: j for j, b in enumerate(u.partners)}
        for i, a in enumerate(u.orbitals):
            where[a] = (u, i, col)
    for (a, b), w in wc.items():
        w = np.asarray(w, float)
        for p, q in ((a, b), (b, a)):
            u, i, col = where[p]
            j = col.get(q)
            if j is None:
                continue
            for _, (q0, q1), _, (r0, r1) in u.cols.rows(u):
                u.amp[r0:r1, i, j] = u.element_support(j).amplitudes(
                    w[:, q0:q1], u.nu, cols=slice(q0, q1)).T.ravel()
    return units


def attach_amplitudes(units, wc, nocc, partners=None):
    """Each unit's partners and amplitudes A[x, a, b] = (F_U^+ wc_ab)
    s-major, from wc {(a, b): (nfreq, norb)}, a < b, of the cross pairs, all
    at once (`allocate_amplitudes`, `fill_amplitudes`)."""
    allocate_amplitudes(units, nocc, partners)
    return fill_amplitudes(units, wc)
