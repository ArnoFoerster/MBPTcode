"""The quasiparticle Hamiltonian of the dense quasi-boson route: off-diagonal
G0W0 on the exact poles, its couplings at the chemical potential (Kotani's
mode B: Kotani, van Schilfgaarde and Faleev, Phys. Rev. B 76, 165106
(2007)).

On the quasi-boson route every element of Sigma^c is a closed sum over the
bosons,

    Sigma^c_ab(w) = sum_x W_ax W_bx / (w - d_x),
    x = (s, nu),  d_x = eps_s - Om_nu (s occupied), eps_s + Om_nu (s virtual),

W the dressed couplings of `GW.quasi_boson.QPqb` (sqrt(2) (pq|I) [e^t U]).
Three modes (`QB_QP_MODES`):

  'diagonal'  every orbital of the set on its own root, nothing between
              them (no object of this module is built);
  'A_sw'      every orbital of the set on its own root on the diagonal, and
              between every two orbitals a, b of the set on one side of the
              gap

                  H_ab = delta_ab Re Sigma^c_aa(eps_a)
                         + (1 - delta_ab) s_ab Re Sigma^c_ab(mu)
                         + <a|Sigma_x - v_xc|b> (s_ab off the diagonal),

              eps_a the orbital's own solved root (not its Kohn-Sham
              eigenvalue), mu = (eps_HOMO + eps_LUMO) / 2 the mean-field
              mid-gap and s_ab the switch of their quasiparticle energies
              (`qp_switch`, QP_SWITCH: 1 below Delta1, 0 above Delta2), at
              each geometry;
  'full'      the same elements at s = 1 for every pair on one side of the
              gap.

Both coupled modes take a Kohn-Sham near-degenerate pair (a coupled pair
whose Kohn-Sham gap lies below the rule's Delta2, QP_KS_BLOCK_SWITCH) at one
energy, exactly as the pole-model chain does (`qp_ks_block`): every element
of the pair at the mean of its roots, Z-renormalized, blended in by a
smoothstep of its Kohn-Sham gap. Mode B alone is not invariant to how the two
Kohn-Sham orbitals rotate into each other there. The pair's Sigma^c is the
exact pole sum (`QBDiagonal`, `QBCoupling`); the pair's algebra is the
chain's own (`KSBlockPair`, `KSBlock`). The diagonal mode flags such a pair
of its set ('qp_diagonal_ks_near_degenerate') and records it.

The couplings are symmetric and need no broadening: mu lies in the gap, away
from every pole, so they are as smooth as the poles themselves. The static
block <a|Sigma_x - v_xc|b> is the Kohn-Sham reference's (zero on
Hartree-Fock, where it is round-off and not applied, as on the diagonal).

An orbital whose root at the reference geometry has pole strength outside
(0, 1] keeps its root on the diagonal and takes no couplings, decided once
there (`viable_orbitals`), so the surface never changes form along a walk.
An orbital with no quasiparticle there (pole strength QP_WINDOW_Z_MIN or
less, `BSEqb`'s `frozen`) carries the reference's root as a shift on its
mean-field energy, keeps its couplings at mu and takes no part in the
Kohn-Sham pair rule: the rule's energy, the mean of the pair's roots, is no
root, and among such an orbital's satellites poles of the exact sum sit at
and drift through it.

THE REVERSE PASS never differentiates the bosons' eigenvectors. A coupling is
a sum over the poles of P_x Q_x / (mu - d_x), P and Q the couplings W, which
in the bosons' own basis is L^T f(mu - eps_s +- Abar) R with f = 1/t: its
adjoint on Abar is the Daleckii-Krein divided difference -b b^T (b = 1/t), a
matrix product over the poles. A Kohn-Sham pair's sums at the pair's own
energies go as 1/t^k (k = 1, 2, 3: the value, its slope and the slope's
derivative), whose divided difference is -sum_{j=1..k} b^j (b^{k+1-j})^T.
mu moves with eps_HOMO and eps_LUMO. The
quasiparticle chain of the diagonal roots (`BSEqbAdjoint._qp_chain`) then
carries it into (F, ERI, t) with its own.
"""
from collections import defaultdict

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (QB_PAIR_BLOCK_BYTES, QP_KS_BLOCK_SWITCH,
                                         QP_OFFDIAGONAL_AT, QP_SWITCH)
from src.SingleReference.GW.sum_over_poles import pole_denominators
from src.gradients.gwbse.qp_ks_block import KSBlock, KSBlockPair, ks_gap_weight
from src.gradients.gwbse.qp_switch import ks_energy_blend, unit_links
from src.gradients.gwbse.qp_window import mid_gap, mid_gap_weights

#: The quasiparticle treatments of the dense quasi-boson BSE (module
#: docstring).
QB_QP_MODES = ('diagonal', 'A_sw', 'full')


def viable_orbitals(members, qp_z):
    """(kept, dropped) of `members` at the reference geometry: an orbital
    whose root has pole strength in (0, 1] takes couplings; any other keeps
    its root alone, recorded {'orbital', 'z'} and flagged
    'qp_subspace_dropped'. qp_z: {p: Z of p's root}."""
    kept, dropped = [], []
    for p in members:
        z = float(qp_z[p])
        if 0.0 < z <= 1.0:
            kept.append(int(p))
        else:
            dropped.append({'orbital': int(p), 'z': z})
    if dropped:
        flag('qp_subspace_dropped',
             f'quasi-boson quasiparticle Hamiltonian: the orbitals '
             f'{[d["orbital"] for d in dropped]} have roots of pole strength '
             f'{[round(d["z"], 4) for d in dropped]}, outside (0, 1], at the '
             f'reference geometry; each keeps its root and takes no '
             f'couplings', RuntimeWarning, stacklevel=3)
    return tuple(kept), dropped


class QBPoles:
    """The exact pole sums of one evaluation, sum_x W_ax W_bx / (w - d_x)^k,
    W (norb, X) the couplings and d (X,) the poles."""

    def __init__(self, w2, d):
        self.w2, self.d = w2, d

    def sum(self, a, b, w, k):
        return float(np.sum(self.w2[a] * self.w2[b] / (w - self.d) ** k))


class QBPoleAdjoint:
    """The adjoints a Kohn-Sham pair leaves on the pole sums: terms
    {w: {k: {(a, b): c}}} on sum_ab(w, k), and mu {(a, b): c} on the sums at
    mu, which ride with the couplings' own (`QBHamiltonian.backward`)."""

    def __init__(self):
        self.terms = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.mu = defaultdict(float)

    @classmethod
    def of(cls, out):
        """The one held by a `KSBlockAdjoint`."""
        return out.route.setdefault('qb', cls())

    def add(self, a, b, w, k, c):
        self.terms[float(w)][k][(a, b)] += float(c)


class QBDiagonal:
    """Sigma^c_pp(w) on the exact poles, a model of `KSBlockPair`."""

    def __init__(self, poles, p):
        self.poles, self.p = poles, int(p)

    def value(self, w):
        return self.poles.sum(self.p, self.p, w, 1)

    def slope(self, w):
        return -self.poles.sum(self.p, self.p, w, 2)

    def backward_into(self, out, pos, w_at, e, alpha, gamma, beta):
        """(w_bar, e_bar) of alpha Sigma(w_at) - gamma Sigma(e) + beta
        Sigma'(w_at); the sums' adjoints into out."""
        p, adj = self.p, QBPoleAdjoint.of(out)
        adj.add(p, p, w_at, 1, alpha)
        adj.add(p, p, e, 1, -gamma)
        adj.add(p, p, w_at, 2, -beta)
        w_bar = (alpha * self.slope(w_at)
                 + 2.0 * beta * self.poles.sum(p, p, w_at, 3))
        return w_bar, -gamma * self.slope(e)


class QBCoupling:
    """Sigma^c_pq(w) on the exact poles, a model of `KSBlockPair`."""

    def __init__(self, poles, p, q):
        self.poles, self.p, self.q = poles, int(p), int(q)

    def value(self, w):
        return self.poles.sum(self.p, self.q, w, 1)

    def slope(self, w):
        return -self.poles.sum(self.p, self.q, w, 2)

    def backward_into(self, out, key, ebar, mu, a_e, a_m, b_e):
        """(ebar_bar, mu_bar) of a_e S(ebar) + a_m S(mu) + b_e S'(ebar);
        the sums' adjoints into out. mu_bar is 0: the sum at mu is taken with
        the couplings' own, mu's adjoint with it."""
        p, q, adj = self.p, self.q, QBPoleAdjoint.of(out)
        adj.add(p, q, ebar, 1, a_e)
        adj.add(p, q, ebar, 2, -b_e)
        adj.mu[(p, q)] += float(a_m)
        return (a_e * self.slope(ebar)
                + 2.0 * b_e * self.poles.sum(p, q, ebar, 3)), 0.0


class QBHamiltonian:
    """The quasiparticle Hamiltonian of one quasi-boson evaluation in mode
    'A_sw' or 'full' (module docstring).

    coupled: the orbitals that take couplings (`viable_orbitals` at the
        reference), None for every member; static: (norb, norb)
        <p|Sigma_x - v_xc|q> on a Kohn-Sham reference, None on Hartree-Fock;
        switch: (Delta1, Delta2) in Ha; ks_block: the Kohn-Sham pair rule's
        (Delta1, Delta2) in Ha (QP_KS_BLOCK_SWITCH), None for none;
        frozen: the orbitals without a quasiparticle at the reference
        (`BSEqb`'s `frozen`), out of the Kohn-Sham pair rule.
    """

    def __init__(self, mode, coupled=None, static=None, switch=QP_SWITCH,
                 ks_block=QP_KS_BLOCK_SWITCH, frozen=()):
        if mode not in ('A_sw', 'full'):
            raise ValueError(f'mode={mode!r}: the coupled modes are A_sw and '
                             f'full; diagonal builds no Hamiltonian')
        self.mode = mode
        self.coupled = None if coupled is None else frozenset(
            int(p) for p in coupled)
        self.static = None if static is None else np.asarray(static, float)
        self.switch = tuple(float(x) for x in switch)
        self.ks_rule = (None if ks_block is None
                        else tuple(float(x) for x in ks_block))
        self.frozen = frozenset(int(p) for p in frozen)

    # ------------------------------------------------------------ forward
    def build(self, qp, members, roots):
        """(norb, norb) H over the set `members` at this geometry; `roots`
        {p: w} each member's root, its diagonal. Orbitals outside the set
        have no row."""
        self.qp = qp
        self.nocc, self.norb = qp.nocc, qp.norb
        self.d = pole_denominators(qp.omega, qp.eps, qp.nocc).ravel()
        self.mu = mid_gap(qp.eps, qp.nocc, self.ks_rule)
        self.w2 = qp.Wnu.reshape(qp.norb, -1)              # (a, x)
        members = sorted(int(p) for p in members)
        h = np.zeros((self.norb, self.norb))
        for p in members:
            h[p, p] = float(roots[p])
        coupled = [p for p in members
                   if self.coupled is None or p in self.coupled]
        self.units = [((p,), np.array([float(roots[p])])) for p in coupled]
        # a Kohn-Sham near-degenerate set shows the switch one energy
        # (`qp_switch.KSEnergyBlend`)
        self.energy_blend, self.unit_roots = None, None
        if self.mode == 'A_sw':
            self.energy_blend = ks_energy_blend(
                [p for p in coupled if p not in self.frozen], qp.eps,
                self.nocc, self.ks_rule)
        if self.energy_blend is not None:
            self.unit_roots = {p: float(roots[p]) for p in coupled}
            tilde = self.energy_blend.apply(self.unit_roots)
            self.units = [((p,), np.array([tilde.get(p, float(roots[p]))]))
                          for p in coupled]
        self.links = self._links()
        self.pairs, self.h0 = None, None
        if self.links:
            a = np.array([coupled[lk[0]] for lk in self.links])
            b = np.array([coupled[lk[1]] for lk in self.links])
            r = 1.0 / (self.mu - self.d)
            # pair by pair over the poles, in blocks of pairs: each element
            # is the same sum, without a (pairs, poles) array
            rows = max(1, QB_PAIR_BLOCK_BYTES // (8 * self.w2.shape[1]))
            h0 = np.concatenate([
                np.einsum('kx,kx->k', self.w2[a[k0:k0 + rows]] * r,
                          self.w2[b[k0:k0 + rows]])
                for k0 in range(0, a.size, rows)])
            if self.static is not None:
                h0 = h0 + self.static[a, b]
            s = np.array([lk[2] for lk in self.links])
            h[a, b] = s * h0
            h[b, a] = s * h0
            self.pairs, self.h0 = (a, b), h0
        self.ks_block = self._ks_block(h, roots)
        self.h = h
        return h

    def _ks_block(self, h, roots):
        """The Kohn-Sham near-degenerate pairs (`qp_ks_block`), their
        corrections added into h in place, or None: every coupled pair whose
        Kohn-Sham gap is below the rule's Delta2, on the exact poles, neither
        of its orbitals frozen.
        Recorded each forward (`ks_pairs`, None without the rule)."""
        self.ks_pairs = None if self.ks_rule is None else []
        if self.ks_rule is None or not self.links:
            return None
        eps = self.qp.eps
        poles = QBPoles(self.w2, self.d)
        switched = self.mode == 'A_sw'
        pairs = []
        for k, (_, _, s, gi, gj) in enumerate(self.links):
            p, q = int(self.pairs[0][k]), int(self.pairs[1][k])
            if p in self.frozen or q in self.frozen:
                continue
            gap = float(eps[q] - eps[p])
            b_w, db = ks_gap_weight(gap, *self.ks_rule)
            if b_w <= 0.0:
                continue
            dsdw = ((float(np.sum(gi)), float(np.sum(gj))) if switched
                    else (0.0, 0.0))
            pr = KSBlockPair(p, q, p, q,
                             np.array([roots[p], roots[q]], float), float(s),
                             dsdw, b_w, db, gap, float(self.h0[k]),
                             float(self.mu),
                             (QBDiagonal(poles, p), QBDiagonal(poles, q)),
                             QBCoupling(poles, p, q), switched)
            pr.forward()
            pairs.append(pr)
        self.ks_pairs = [pr.record() for pr in pairs]
        self.ks_clusters = []
        if not pairs:
            return None
        block = KSBlock(pairs, self.nocc, self.norb, frontier=mid_gap_weights(
            self.qp.eps, self.nocc, self.ks_rule))
        block.apply(h)
        self.ks_clusters = [c.record() for c in block.clusters]
        return block

    def _links(self):
        """[(i, j, s, ds/de_i, ds/de_j)] of the coupled orbitals' pairs on
        one side of the gap, i < j positions in `units`."""
        if self.mode == 'full':
            side = [p < self.nocc for (p,), _ in self.units]
            return [(i, j, 1.0, 0.0, 0.0) for i in range(len(side))
                    for j in range(i + 1, len(side)) if side[i] == side[j]]
        return unit_links(self.units, self.nocc, *self.switch)

    def record(self):
        """What this evaluation's Hamiltonian was: where its couplings were
        taken and its coupled orbital pairs with s."""
        return {'mode': self.mode, 'offdiagonal_at': QP_OFFDIAGONAL_AT, 'mu': float(self.mu),
                'links': [{'orbitals': [self.units[i][0][0],
                                        self.units[j][0][0]], 's': float(s)}
                          for i, j, s, _, _ in self.links],
                'ks_block': self.ks_pairs}

    # ------------------------------------------------------------ reverse
    def backward(self, h_bar):
        """The adjoint of sum_ab h_bar_ab H_ab (h_bar the derivative on each
        element, (norb, norb)) on everything H is made of:

        (c, gamma_f, static_w, eps_bar, wt_bar, t_eig) with
          c        (norb,) the weight on each orbital's root (its diagonal
                   and, in 'A_sw', the switch's energies);
          gamma_f  (norb, norb) the weight on F (the couplings' static part);
          static_w (norb, norb) the weight on <p|Sigma_x - v_xc|q>;
          eps_bar  (norb,) the weight on eps_s inside the pole positions and,
                   through mu, on eps_HOMO and eps_LUMO;
          wt_bar   (norb, norb, nb) the weight on the couplings W in the
                   bosons' eigenbasis;
          t_eig    (nb, nb) the weight on Abar in its eigenbasis.
        """
        qp, nocc, norb = self.qp, self.nocc, self.norb
        nb = qp.omega.size
        h_bar = np.asarray(h_bar, float)
        # the diagonal holds each root itself: its weight before a Kohn-Sham
        # pair's corrections are taken off it
        c = np.diag(h_bar).copy()
        gamma_f = np.zeros((norb, norb))
        static_w = np.zeros((norb, norb))
        eps_bar = np.zeros(norb)
        w_bar = np.zeros((norb, self.w2.shape[1]))
        t_eig = np.zeros((nb, nb))
        poles = None
        # the seeds on the switch's energies: apart from the roots' own where
        # a Kohn-Sham set blends them (`KSEnergyBlend`), else onto c
        cw = c if self.energy_blend is None else np.zeros(norb)
        if self.ks_block is not None:
            h_bar, w_seed, ks = self.ks_block.backward(h_bar)
            cw += w_seed
            for p, v in ks.roots.items():
                c[p] += v
            eps_bar += ks.eps + ks.eps_cols
            poles = ks.route.get('qb')
        if self.links:
            a, b = self.pairs
            gh = h_bar[a, b] + h_bar[b, a]                  # on each pair's H
            s = np.array([lk[2] for lk in self.links])
            s_bar = gh * self.h0
            for k, (_, _, _, gi, gj) in enumerate(self.links):
                cw[a[k]] += s_bar[k] * float(np.sum(gi))
                cw[b[k]] += s_bar[k] * float(np.sum(gj))
            g0 = s * gh                                     # on H0
            if self.static is not None:
                for m, n in ((a, b), (b, a)):
                    np.add.at(static_w, (m, n), 0.5 * g0)
                    np.add.at(gamma_f, (m, n), 0.5 * g0)
            r = 1.0 / (self.mu - self.d)                    # (X,)
            # every pair's weight in one (norb, norb) matrix, G[a, b] = g0 of
            # the pair (a, b): the sums over pairs become products with it
            G = np.zeros((norb, norb))
            np.add.at(G, (a, b), g0)
            if poles is not None:
                # a Kohn-Sham pair's sums at mu ride with the couplings'
                for (m, n), w in poles.mu.items():
                    G[m, n] += w
            rw = self.w2 * r                                # (norb, X)
            f = G @ rw                                      # sum_b G_ab r w_b
            w_bar += f + G.T @ rw
            # Abar: d_x = eps_s - sign_s Om_nu, so dr/dOm = -sign_s r^2,
            # which in the bosons' basis is -b b^T on sign-weighted rows
            sign = np.where(np.arange(norb) < nocc, 1.0, -1.0)
            t_eig -= np.einsum('asv,asm->vm',
                               rw.reshape(norb, norb, nb) * sign[None, :, None],
                               f.reshape(norb, norb, nb), optimize=True)
            pq = (rw * f).sum(axis=0)                       # (X,)
            del f, rw
            eps_bar += pq.reshape(-1, nb).sum(axis=1)
            mu_bar = -float(pq.sum())
            eps_bar += mu_bar * mid_gap_weights(qp.eps, nocc, self.ks_rule)
        if self.energy_blend is not None:
            seed = {p: float(cw[p]) for p in self.energy_blend.rows}
            w_seed_b, eps_b = self.energy_blend.backward(
                seed, self.unit_roots, norb)
            for p in seed:
                cw[p] = 0.0
            for p, v in w_seed_b.items():
                cw[p] += v
            eps_bar += eps_b
            c += cw
        if poles is not None:
            self._pole_sums_backward(poles, w_bar, eps_bar, t_eig)
        return (c, gamma_f, static_w, eps_bar,
                w_bar.reshape(norb, norb, nb), t_eig)

    def _pole_sums_backward(self, poles, w_bar, eps_bar, t_eig):
        """Add the adjoints of a Kohn-Sham pair's sums at its own energies
        (`QBPoleAdjoint.terms`) into w_bar (norb, X), eps_bar (norb,) and
        t_eig (nb, nb), in place: per energy w on the rows R it reads, r =
        1/(w - d) and G_k (R, R) the weights on the sums at 1/t^k, symmetric
        (half of each on both orders)."""
        nocc, norb = self.nocc, self.norb
        nb = self.qp.omega.size
        sign = np.where(np.arange(norb) < nocc, 1.0, -1.0)
        for w, by_k in poles.terms.items():
            rows = sorted({x for terms in by_k.values() for ab in terms
                           for x in ab})
            at = {x: i for i, x in enumerate(rows)}
            wr = self.w2[rows]                              # (R, X)
            r = 1.0 / (w - self.d)
            kmax = max(by_k)
            gk = {}
            for k, terms in by_k.items():
                g = np.zeros((len(rows), len(rows)))
                for (a, b), cval in terms.items():
                    g[at[a], at[b]] += 0.5 * cval
                    g[at[b], at[a]] += 0.5 * cval
                gk[k] = g
                w_bar[rows] += 2.0 * (g @ (wr * r ** k))
                # d r^k / d d_x = k r^(k+1), d_x = eps_s -+ Om_nu
                eps_bar += k * ((wr * (g @ wr)).sum(axis=0)
                                * r ** (k + 1)).reshape(norb, nb).sum(axis=1)
            # Abar: the divided difference of t^-k, -sum_j b^j (b^(k+1-j))^T,
            # on sign-weighted rows
            for j in range(1, kmax + 1):
                right = sum(g @ (wr * r ** (k + 1 - j))
                            for k, g in gk.items() if k >= j)
                if np.isscalar(right):
                    continue
                left = ((wr * r ** j).reshape(len(rows), norb, nb)
                        * sign[None, :, None])
                t_eig -= left.reshape(-1, nb).T @ right.reshape(-1, nb)
