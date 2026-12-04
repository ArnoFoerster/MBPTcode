"""The off-diagonal quasiparticle Hamiltonian over an energy window and its
backward (`QPNumerics.offdiagonal`).

Diagonal G0W0 gives each orbital its own root and drops Sigma^c_pq; in the
BSE the off-diagonal elements are not second order: the kernel adds H_pq
between i->p and i->q, so a state with amplitude on both moves at first order
in it (water aug-cc-pVDZ, LRC-wPBEh: the lowest singlet up by about 0.35 eV).
The window keeps them, one-shot, for every two orbitals of the explicit set
on one side of the gap with |eps - mu| below the window (and every orbital
of the window outside the set, see below):

    H_pq = <p|Sigma_x - v_xc|q> + 1/2 Re[Sigma^c_pq(E_p + i eta)
                                         + Sigma^c_pq(E_q + i eta)],

E_p the orbital's own root, as on the diagonal (no self-consistency). An
orbital in a group of the quasiparticle Hamiltonian (`QPHamiltonian`) takes
its group's solved H instead: between two units U != V (a group, or one
orbital alone)

    H_UV = <U|Sigma_x - v_xc|V> + 1/2 [S_U(H_U)_UV + S_V(H_V)_VU^T],
    S_U(H_U) = Re sum_x (H_U - d_x + i eta)^-1 A^U_x,

a resolvent of the unit's H on the unit's own poles (an orbital's frozen
poles, a group's common ones), which rotates with any rotation of the group's
orbitals into each other; for a unit of one orbital it is Sigma^c_pq(E_p).
The amplitudes A^U = F_U^+ wc are the fixed linear map of the off-diagonal
contractions onto those poles (`subspace_residues`), so the elements are
smooth in the factors, the eigenvalues and the units' H.

The window couples every orbital it holds. One the pole model does not
carry (the pole condition admits about one gap around the frontier) takes poles
fitted to its own diagonal contraction for its off-diagonal elements, and one
outside the explicit set enters at its scissored energy, E_p + i eta
(`QuasiparticleSet._frozen_offdiagonal`).
"""
from dataclasses import dataclass

import numpy as np

from src.SingleReference.GW.sum_over_poles import (pole_denominators,
                                                   pole_pseudoinverse)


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


def gap_distance(eps, nocc):
    """|eps_p - mu| of every orbital, mu mid-gap."""
    mu = 0.5 * (float(eps[nocc - 1]) + float(eps[nocc]))
    return np.abs(np.asarray(eps, float) - mu)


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


@dataclass(eq=False)
class WindowUnit:
    """One unit of the window: its orbitals (sorted), the H its resolvent is
    taken at (the root of a lone orbital, a group's solved H without the
    reaction field), its poles and denominators d (s-major, flat), the
    pseudoinverse onto the poles, the partners (orbitals of other units on
    its side) and its amplitudes A[x, a, b] on them; `group` is the index of
    its group in `QPHamiltonian.groups`, None for a lone orbital."""

    orbitals: tuple
    h: np.ndarray
    poles: np.ndarray
    d: np.ndarray
    pinv: np.ndarray
    partners: tuple
    amp: np.ndarray
    group: object = None

    def eig(self):
        return np.linalg.eigh(self.h)

    def resolvent_terms(self, eta):
        """(e, u, t, Ã): H's eigenpairs, t[x, k] = e_k - d_x, and the
        amplitudes in H's eigenbasis, Ã[x, k, b]."""
        e, u = self.eig()
        t = e[None, :] - self.d[:, None]
        return e, u, t, np.einsum('ak,xab->xkb', u, self.amp)

    def self_energy(self, eta):
        """S_U(H_U)[a, b] on the unit's orbitals a and its partners b."""
        _, u, t, at = self.resolvent_terms(eta)
        return u @ np.einsum('xk,xkb->kb', broadened(t, eta), at)


@dataclass(eq=False)
class WindowCoupling:
    """The window of one forward: its orbitals, units, the cross pairs
    (i, j, a, b) (positions into the set, then orbitals) whose elements it
    adds, the contractions they were built from, and the broadening."""

    members: tuple
    units: list
    pairs: list
    eta: float

    def elements(self, static):
        """{(a, b): H_ab} of the cross pairs; static: (norb, norb)
        <p|Sigma_x - v_xc|q>, zero where it has none."""
        out = {(a, b): float(static[a, b]) for _, _, a, b in self.pairs}
        for u in self.units:
            s = u.self_energy(self.eta)
            for i, a in enumerate(u.orbitals):
                for j, b in enumerate(u.partners):
                    key = (a, b) if a < b else (b, a)
                    out[key] += 0.5 * s[i, j]
        return out

    def backward(self, h_bar, eps, nocc):
        """(wc_bar {(a, b): (nfreq, norb)}, eps_bar, unit seeds, Lambda) of
        sum_pq h_bar_pq H_pq over the cross pairs, h_bar symmetric (both
        orders counted): the adjoints on the off-diagonal contractions, on
        the eigenvalues through the denominators, on each unit's H (a list,
        each (n_U, n_U)), and on <p|Sigma_x - v_xc|q> (norb, norb)."""
        norb = len(eps)
        eps_bar = np.zeros(norb)
        lam = np.zeros((norb, norb))
        wc_bar = {}
        seeds = []
        for _, _, a, b in self.pairs:
            lam[a, b] += h_bar[a, b]
            lam[b, a] += h_bar[b, a]
        for u in self.units:
            n_poles = len(u.poles)
            g = np.array([[0.5 * (h_bar[a, b] + h_bar[b, a])
                           for b in u.partners] for a in u.orbitals])
            e, v, t, at = u.resolvent_terms(self.eta)
            gt = v.T @ g
            f = broadened(t, self.eta)
            # A's adjoint, rotated back to the unit's orbitals
            amp_bar = np.einsum('ak,xk,kb->xab', v, f, gt)
            for i, a in enumerate(u.orbitals):
                for j, b in enumerate(u.partners):
                    w = u.pinv.T @ amp_bar[:, i, j].reshape(-1, n_poles).T
                    key = (a, b) if a < b else (b, a)
                    wc_bar[key] = w if key not in wc_bar else wc_bar[key] + w
            # d_x = eps_s -+ Om_m: dS/dd_x = -f'(e_k - d_x)
            m = np.einsum('xkb,kb->xk', at, gt)
            d_bar = -np.einsum('xk,xk->x', broadened_slope(t, self.eta), m)
            eps_bar += d_bar.reshape(norb, n_poles).sum(axis=1)
            # H_U's adjoint: Daleckii-Krein on f(H - d_x), divided differences
            c = np.einsum('kb,xlb->xkl', gt, at)
            c = 0.5 * (c + np.transpose(c, (0, 2, 1)))
            lk = broadened_divided(t[:, :, None], t[:, None, :], self.eta)
            seeds.append(v @ np.einsum('xkl,xkl->kl', lk, c) @ v.T)
        return wc_bar, eps_bar, seeds, lam


def build_units(members, groups, poles_of, roots, eps, nocc, nu_points):
    """The units of the window before their amplitudes: every coupled group
    with a member in `members` whole, every other member alone.

    groups: the `QPGroup`s of the forward ([] without the quasiparticle
    Hamiltonian); poles_of: {orbital: frozen poles} of the lone orbitals;
    roots: {orbital: root without the reaction field}."""
    units, taken = [], set()
    for k, g in enumerate(groups):
        if any(p in members for p in g.orbitals):
            units.append(([int(p) for p in g.orbitals], g.h, g.poles, k))
            taken.update(int(p) for p in g.orbitals)
    for p in members:
        if p not in taken:
            units.append(([int(p)], np.array([[float(roots[p])]]),
                          np.asarray(poles_of[p], float), None))
    out = []
    for orbitals, h, poles, group in units:
        out.append(WindowUnit(
            orbitals=tuple(orbitals), h=np.array(h, float),
            poles=np.asarray(poles, float),
            d=pole_denominators(poles, eps, nocc).ravel(),
            pinv=pole_pseudoinverse(nu_points, poles), partners=(),
            amp=None, group=group))
    return out


def attach_amplitudes(units, wc, nocc, partners=None):
    """Each unit's partners and amplitudes A[x, a, b] = (F_U^+ wc_ab)
    s-major, from wc {(a, b): (nfreq, norb)}, a < b, of the cross pairs.
    partners: None for every orbital of the other units on the unit's side,
    or {unit orbitals: partner orbitals} for a subset of the cross pairs,
    symmetric (b a partner of a's unit where a is one of b's)."""
    members = sorted(p for u in units for p in u.orbitals)
    for u in units:
        own = set(u.orbitals)
        side = u.orbitals[0] < nocc
        u.partners = (tuple(p for p in members
                            if p not in own and (p < nocc) == side)
                      if partners is None
                      else tuple(sorted(partners.get(u.orbitals, ()))))
        n_x = None
        amp = None
        for i, a in enumerate(u.orbitals):
            for j, b in enumerate(u.partners):
                w = wc[(a, b) if a < b else (b, a)]
                x = (u.pinv @ np.asarray(w, float)).T.ravel()
                if amp is None:
                    n_x = len(x)
                    amp = np.zeros((n_x, len(u.orbitals), len(u.partners)))
                amp[:, i, j] = x
        u.amp = (np.zeros((len(u.d), len(u.orbitals), 0)) if amp is None
                 else amp)
    return units
