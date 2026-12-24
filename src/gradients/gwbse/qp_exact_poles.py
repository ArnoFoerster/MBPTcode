"""The A_sw, diagonal or full quasiparticle scheme with Sigma_c on the exact
poles of the direct RPA in place of the pole model, energy and force
(`QPNumerics.exact_poles`).

With D_ia = e_a - e_i, the density-fitted factor B and G = D^1/2 B_ov^T,

    C = D^2 + 4 G G^T = U Omega^2 U^T,       M = G^T U Omega^-1/2,
    W_ps^S = 2^1/2 sum_P B_P,ps M_PS,

    Sigma_pq(w) = sum_sS W_ps^S W_qs^S f_s(w - e_s, Omega_S),
    f_s(x, Omega) = sigma_s / (sigma_s x + Omega),
    sigma_s = +1 for an occupied s, -1 for a virtual one,

without broadening, fit or quadrature: the self-energy of the dense
quasi-boson route (`GW.quasi_boson`), of which the scheme reads the elements
it needs. Its roots are found between the poles (`PoleSum`). The scheme itself
is `qp_elements`: this is the reference that shows what the explicit set and
its outside curve cost, with nothing else changed.

The derivative. For E = sum_w sum_pq [G^w_pq Sigma_pq(w) + H^w_pq
Sigma'_pq(w)] at fixed w, the factors in the open take W's plain adjoint, and
the inner matrix is phi(C), phi(Omega^2) = f(Omega) / Omega, whose first
divided difference has the closed form

    phi[a^2, b^2] = -sigma [(r_a + r_b) / (a + b) + r_a r_b] / (2 a b),
    r_a = 1 / (sigma x + a),

regular where two RPA energies meet, so degenerate ones need no case of their
own. The slopes' part is its derivative in x.

It diagonalizes a matrix of the occupied-virtual pairs and visits every
orbital's column of B: the fifth to sixth power of the size. Density-fitted
factors on one rank, gas phase.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerics.constants import QB_QP_ROOT_TOL
from src.Base.orbital_spaces import ov_energies
from src.Base.utils.linear_algebra.matrix_functions import eigh_sym
from src.SingleReference.GW.sum_over_poles import pole_denominators
from src.SingleReference.LinearResponse.df_space_time import (
    particle_hole_factor)
from src.Solvers.qp_equation import PoleSum, find_qp_root
from src.gradients.gwbse.qp_factors import DensityFittedFactors
from src.gradients.gwbse.qp_window import mid_gap, mid_gap_weights
from src.gradients.rpa.df_space_time_adjoint import pair_adjoints_to_orbitals

#: The frequency of a `PoleTerms` entry taken at mid-gap, which moves with mu.
MID_GAP = None


class PoleTerms:
    """The adjoint of one element: [(w, g, h)], the weights on its value and
    slope at w, w held fixed; w = `MID_GAP` moves with mu. Sums append."""

    def __init__(self, terms):
        self.terms = [t for t in terms if t[1] != 0.0 or t[2] != 0.0]

    def __add__(self, other):
        return PoleTerms(self.terms + other.terms)

    def __radd__(self, zero):
        # `sum` starts from 0
        return self


@dataclass(eq=False)
class ExactElement:
    """Sigma_c,pq(w) = sum_i num_i / (w - pol_i), its slopes and adjoint.
    It holds views of the tape's arrays, num = w_p w_q formed when read: with
    every orbital explicit many elements are held at once."""

    w_p: np.ndarray
    w_q: np.ndarray
    pol: np.ndarray
    mu: float

    @property
    def num(self):
        return self.w_p * self.w_q

    def value(self, w):
        return float(np.sum(self.num / (w - self.pol)))

    def slope(self, w):
        return -float(np.sum(self.num / (w - self.pol) ** 2))

    def curvature(self, w):
        return 2.0 * float(np.sum(self.num / (w - self.pol) ** 3))

    def at_mid_gap(self):
        return self.value(self.mu)

    @staticmethod
    def adjoint(terms):
        return PoleTerms([(float(w), float(g), float(h)) for w, g, h in terms])

    @staticmethod
    def mid_gap_adjoint(g):
        return PoleTerms([(MID_GAP, float(g), 0.0)])


class ExactPoles:
    """The source `qp_elements` reads: nothing is fixed at the reference, each
    geometry has its own poles."""

    name = 'a self-energy on the exact RPA poles (qp exact_poles)'
    #: every weight of the pole sum is positive, so no root exceeds one
    z_max = 1.0

    def tape(self, factors, eps, nocc, rule, states, held=None, comm=None):
        return ExactTape.build(self, factors, eps, nocc, rule, states, held,
                               comm)


#: the one source every surface on the exact poles reads
EXACT_POLES = ExactPoles()


@dataclass(eq=False)
class ExactTape:
    """One geometry's exact self-energy.

    omega, u, m: Omega (n_ov,), U and M (naux, n_ov);
    w: W between the orbitals `held` and every orbital, (nheld, norb, n_ov);
    pol: the poles e_s -+ Omega_S, (norb, n_ov);
    middle: Sigma_c(mu) of every orbital pair."""

    source: ExactPoles
    factors: object
    eps: np.ndarray
    nocc: int
    mu: float
    mu_slope: np.ndarray
    states: np.ndarray
    held: dict
    omega: np.ndarray
    u: np.ndarray
    m: np.ndarray
    w: np.ndarray
    pol: np.ndarray
    middle: np.ndarray

    @classmethod
    def build(cls, source, factors, eps, nocc, rule, states, held=None,
              comm=None):
        if not isinstance(factors, DensityFittedFactors):
            raise ValueError(f'{source.name} needs the density-fitted factors '
                             "(factorization='df')")
        factors.require_one_rank('self-energy on the exact RPA poles', comm)
        eps = np.array(eps, float)
        d = ov_energies(eps, nocc)
        if not d.min() > 0.0:
            raise ValueError(f'{source.name}: an occupied orbital lies above '
                             f'a virtual one (smallest gap {d.min():.3e} Ha)')
        g = np.sqrt(d)[:, None] * particle_hole_factor(factors.B, nocc).T
        c = 4.0 * (g @ g.T)
        c[np.diag_indices_from(c)] += d * d
        squares, u = eigh_sym(c)
        del c
        omega = np.sqrt(squares)
        m = (g.T @ u) / np.sqrt(omega)
        orbitals = np.union1d(states, () if held is None else held).astype(int)
        mu, norb = mid_gap(eps, nocc, rule), len(eps)
        w = np.empty((len(orbitals), norb, len(omega)))
        middle = np.zeros((norb, norb))
        for s in range(norb):
            ws = couplings(factors.B, m, s)
            w[:, s] = ws[orbitals]
            sign = 1.0 if s < nocc else -1.0
            f = sign / (sign * (mu - eps[s]) + omega)
            middle += (ws * f) @ ws.T
        return cls(source, factors, eps, nocc, mu,
                   mid_gap_weights(eps, nocc, rule), np.array(states, int),
                   {int(p): i for i, p in enumerate(orbitals)}, omega, u, m,
                   w, pole_denominators(omega, eps, nocc),
                   0.5 * (middle + middle.T))

    def serves(self, factors, eps, source, states):
        return (self.w is not None and self.factors.key[0] is factors.key[0]
                and self.source is source
                and all(int(p) in self.held for p in states)
                and np.array_equal(self.eps, eps))

    def element(self, p, q):
        return ExactElement(self.w[self.held[p]], self.w[self.held[q]],
                            self.pol, self.mu)

    @staticmethod
    def mid_gap_adjoint(g):
        """The adjoint of g times an element of `middle`."""
        return ExactElement.mid_gap_adjoint(g)

    @staticmethod
    def root(p, element, level, start, follow, rescan):
        """The `QPRoot` of w = level + element(w) among every interval between
        the poles, labelled by the poles of weight that bracket it: those the
        dense route follows a root by. start and rescan are a sampled
        self-energy's."""
        poles = PoleSum(element.num, element.pol, level, QB_QP_ROOT_TOL,
                        prune=True)
        got = find_qp_root(poles, level, label=f'orbital {p}', follow=follow)
        if not np.isfinite(got.w):
            return got
        return got._replace(labels=poles.strong_labels_of(
            int(np.searchsorted(poles.pol, got.w)) - 1))

    def release(self):
        self.w = self.u = self.m = self.pol = self.middle = None

    def drop_residues(self):
        """Nothing here is kept for the residues."""

    def seeds(self, adjoints):
        """[(w, orbitals, G, H, at mid-gap)] of the adjoints by frequency: the
        symmetric weights on the values and slopes between `orbitals`."""
        by_w = {}
        for adj in adjoints:
            for w, g, h in adj.vector.terms:
                by_w.setdefault(w, []).append((adj.p, adj.q, g, h))
        out = []
        for w, terms in by_w.items():
            orbitals = sorted({x for p, q, _, _ in terms for x in (p, q)})
            at = {p: i for i, p in enumerate(orbitals)}
            g_w, h_w = np.zeros((2, len(orbitals), len(orbitals)))
            for p, q, g, h in terms:
                for a, b in ((at[p], at[q]), (at[q], at[p])):
                    g_w[a, b] += 0.5 * g
                    h_w[a, b] += 0.5 * h
            out.append((self.mu if w is MID_GAP else w, orbitals, g_w, h_w,
                        w is MID_GAP))
        return out

    def backward(self, adjoints, rows_block=None):
        """(eps_bar, B_bar, None) of a sum of `qp_elements.ElementAdjoint`s."""
        b, eps, nocc, omega = self.factors.B, self.eps, self.nocc, self.omega
        seeds, norb, n_ov = self.seeds(adjoints), len(eps), len(omega)
        rows = sum(len(orbitals) for _, orbitals, *_ in seeds)
        slopes = any(h.any() for *_, h, _ in seeds)
        eps_bar, mu_bar, b_bar = np.zeros(norb), 0.0, np.zeros_like(b)
        # sum_ps b_ps W_bar_ps, and the parts of phi[C]'s adjoint with one
        # and with two resolvents
        open_bar = np.zeros_like(self.m)
        single, double = np.zeros((2, n_ov, n_ov))
        for s in range(norb):
            sign = 1.0 if s < nocc else -1.0
            ws = couplings(b, self.m, s)
            w_bar = np.zeros_like(ws)
            left, right, r_all = np.empty((3, rows, n_ov))
            left_h, right_h = np.empty((2, rows if slopes else 0, n_ov))
            at = 0
            for w, orbitals, g, h, mid in seeds:
                r = 1.0 / (sign * (w - eps[s]) + omega)
                f, f1, f2 = sign * r, -r * r, 2.0 * sign * r ** 3
                own = ws[orbitals]
                g_own, here = g @ own, slice(at, at + len(orbitals))
                w_bar[orbitals] += 2.0 * f * g_own
                moved = float(np.sum((own * g_own) @ f1))
                eps_bar[s] -= moved
                mu_bar += moved if mid else 0.0
                left[here], right[here], r_all[here] = own * f, g_own, r
                if slopes:
                    h_own = h @ own
                    w_bar[orbitals] += 2.0 * f1 * h_own
                    eps_bar[s] -= float(np.sum((own * h_own) @ f2))
                    left_h[here], right_h[here] = own * f1, h_own
                at += len(orbitals)
            single += left.T @ right
            double += left.T @ (r_all * right)
            if slopes:
                single += left_h.T @ right_h
                double += 2.0 * (left_h.T @ (r_all * right_h))
            open_bar += b[:, :, s] @ w_bar
            b_bar[:, :, s] += np.sqrt(2.0) * (self.m @ w_bar.T)
        root = np.sqrt(omega)
        inner = (single + single.T) / np.add.outer(omega, omega)
        inner += 0.5 * (double + double.T)
        inner *= -0.5 / np.multiply.outer(root, root)
        del single, double
        d = ov_energies(eps, nocc)
        # G = D^1/2 B_ov^T in the open and in C = D^2 + 4 G G^T, and D in C
        g_bar = self.u @ (np.sqrt(2.0) * (open_bar / root).T
                          + 8.0 * inner @ (self.m * root).T)
        d_bar = 2.0 * d * np.einsum('iS,iS->i', self.u @ inner, self.u)
        ov = particle_hole_factor(b, nocc)
        d_bar += 0.5 * np.einsum('iP,Pi->i', g_bar, ov) / np.sqrt(d)
        eps_d, b_d = pair_adjoints_to_orbitals(
            np.sqrt(d) * g_bar.T, d_bar, b.shape, nocc, norb - nocc, norb)
        return eps_bar + eps_d + mu_bar * self.mu_slope, b_bar + b_d, None


def couplings(b, m, s):
    """W_ps^S of the column s, (norb, n_ov)."""
    return np.sqrt(2.0) * (b[:, :, s].T @ m)
