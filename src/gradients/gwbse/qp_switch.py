"""The switched pair coupling of the quasiparticle Hamiltonian and its
backward (`QPNumerics.switch`).

The groups of the quasiparticle Hamiltonian are decided once, at the
reference geometry (`QuasiparticleSet._frozen_qp_subspaces`). Two orbitals
that come close only along a walk stay two units with their own roots and
nothing between them; where they then mix the frozen conventions cannot be
matched (`ConventionsLost`). The switch couples every two units U, V on one
side of the gap -- a coupled group, or an orbital on the pole model in no
group -- by the window's elements at their own roots (`qp_window`),

    H_ab = s_UV (H0_ab [+ <a|Sigma^env|b>]),   a in U, b in V,

H0 the element `WindowCoupling` takes, and

    s_UV = 1 - prod_{k in U, l in V} (1 - s(|e_k - e_l|)),

e the unit's quasiparticle energies (a lone orbital's root, a group's
eigenvalues with the reaction field: what the BSE reads), s a quintic
smoothstep, 1 below Delta1 and 0 above Delta2. For two lone orbitals s_UV is
s of their gap. Each orbital keeps its root (or its group's H) on the
diagonal, so far apart (every gap above Delta2) nothing changes, and the cost
is the close pairs' elements alone.

Orbitals that are near-degenerate in the mean field (the Kohn-Sham pair
rule's range, `qp_ks_block`) show the switch a weighted mean of their
energies in place of their own (`KSEnergyBlend`): where two of them rotate
into each other their roots trade characters, and read one by one they would
move the s of every link to a partner while the pair itself does not change
(acetylene, aug-cc-pVDZ, bent S1: the pi pair's roots swing by 0.15 eV over
1e-2 bohr, gmax 0.29 Eh/bohr where the surface has 6e-3).

With the pair rule every orbital of a coupled group is a unit of its own for
the switch, its energy the diagonal element of the group's H, blended like a
lone one's; between two orbitals of one group there is no link, as H holds
that element. Two orbitals joined into a group so keep the s they had alone,
as far as H's diagonal stays at their roots. The product above would count a
partner once for every orbital of the group and move the energy at nuclei
where nothing else changes; it is left to the retired mode A, which has no
pair rule.

The force: the elements' adjoint is the BSE's scaled by s, and s moves with
the energies, dE/de_k = sum_UV c_UV ds_UV/de_k with c_UV = 2 sum_ab
h_bar_ab (H0_ab [+ env_ab]); on a lone orbital that is a seed on its
quasiparticle energy, on an orbital of a group one on its diagonal element,
on a group taken whole sum_k g_k u_k u_k^T on its H.

Units with s_UV > 0 chained together are one unit of the frozen conventions'
matching (`FrozenConventions.hold_switched`): an orbital may rotate into a
close partner without the conventions being lost.

A set member on the inside scissor (off the pole model: eps_p + its frozen
shift) has no Sigma_pq to couple by. It joins the chains, and two of them
share their shifts by s,

    shift_p -> shift_p + 1/2 sum_q s_pq (shift_q - shift_p),

the mean of a pair at s = 1, and are coupled by the static part of their
block,

    H_pq = s_pq (<p|Sigma_x - v_xc|q> [+ <p|Sigma^env|q>]),

beside the diagonals eps_p + <p|Sigma_x - v_xc|p> (+ shift) each carries. At
s = 1 the pair is then one block, (F + Sigma_x - v_xc) on its span plus one
shift: where the two turn over inside a chain, which slot either holds
changes nothing, its static diagonal included (the diagonals alone swap with
the orbitals' characters and leave a notch of the size of their difference).
"""
from dataclasses import dataclass

import numpy as np

from src.Base.utils.smoothstep import quintic_step


def switch(delta, d1, d2):
    """(s, ds/dDelta) of the quintic smoothstep: 1 at or below d1, 0 at or
    above d2, C2 between."""
    x = (float(delta) - d1) / (d2 - d1)
    if x <= 0.0:
        return 1.0, 0.0
    if x >= 1.0:
        return 0.0, 0.0
    w, dw = quintic_step(x)
    return 1.0 - w, -dw / (d2 - d1)


def unit_switch(e_u, e_v, d1, d2):
    """(s_UV, ds_UV/de_U, ds_UV/de_V) of two units' energies."""
    e_u = np.asarray(e_u, float)
    e_v = np.asarray(e_v, float)
    s = np.zeros((len(e_u), len(e_v)))
    ds = np.zeros_like(s)
    for k, a in enumerate(e_u):
        for l, b in enumerate(e_v):
            s[k, l], d = switch(abs(a - b), d1, d2)
            ds[k, l] = d * np.sign(a - b)
    keep = 1.0 - s
    total = 1.0 - float(np.prod(keep))
    g = np.zeros_like(s)
    for k in range(len(e_u)):
        for l in range(len(e_v)):
            if ds[k, l] != 0.0:
                others = keep.copy()
                others[k, l] = 1.0
                g[k, l] = float(np.prod(others)) * ds[k, l]
    return total, g.sum(axis=1), -g.sum(axis=0)


def unit_links(units, nocc, d1, d2):
    """[(i, j, s, ds/de_i, ds/de_j)] of every two units (orbitals, energies)
    on one side of the gap with s > 0, i < j."""
    out = []
    for i, (oi, ei) in enumerate(units):
        for j in range(i + 1, len(units)):
            oj, ej = units[j]
            if (oi[0] < nocc) != (oj[0] < nocc):
                continue
            s, gi, gj = unit_switch(ei, ej, d1, d2)
            if s > 0.0:
                out.append((i, j, s, gi, gj))
    return out


@dataclass(eq=False)
class KSEnergyBlend:
    """The energies a Kohn-Sham near-degenerate set shows the switch.

    Each orbital p reads, in place of its own energy w_p (its root, or in a
    coupled group its diagonal element of the group's H),

        w~_p = (w_p + sum_q b_pq w_q) / (1 + sum_q b_pq),

    over the other such orbitals q on its side of the gap, b_pq the Kohn-Sham
    pair rule's weight on |eps_q - eps_p| (`qp_ks_block.ks_gap_weight`,
    QP_KS_BLOCK_SWITCH). Two orbitals of a degenerate pair (b = 1) rotate
    into each other with their roots trading characters; read alone, each
    root moves its links' s and the pair's switched couplings do not rotate
    with it. At b = 1 both read their mean, so every partner sees one s for
    the pair; b is C2 in the gap, so w~ is as smooth as the roots. rows:
    {p: [(q, b_pq, db_pq/d(eps_q - eps_p))]}, q the partner."""

    rows: dict

    def apply(self, w):
        """{p: w~_p} of {p: w_p} for the orbitals in `rows`."""
        out = {}
        for p, terms in self.rows.items():
            num = w[p] + sum(b * w[q] for q, b, _ in terms)
            out[p] = num / (1.0 + sum(b for _, b, _ in terms))
        return out

    def backward(self, seed, w, norb):
        """({q: adjoint on w_q}, eps_bar (norb,)) of seeds {p: adjoint on
        w~_p}."""
        tilde = self.apply(w)
        w_bar, eps_bar = {}, np.zeros(norb)
        for p, g in seed.items():
            terms = self.rows.get(p)
            if terms is None:
                w_bar[p] = w_bar.get(p, 0.0) + g
                continue
            den = 1.0 + sum(b for _, b, _ in terms)
            w_bar[p] = w_bar.get(p, 0.0) + g / den
            for q, b, db in terms:
                w_bar[q] = w_bar.get(q, 0.0) + g * b / den
                b_bar = g * (w[q] - tilde[p]) / den
                eps_bar[q] += b_bar * db
                eps_bar[p] -= b_bar * db
        return w_bar, eps_bar


def ks_energy_blend(orbitals, eps, nocc, rule):
    """The `KSEnergyBlend` of the orbitals `orbitals` under the pair
    rule's (Delta1, Delta2), or None where no two of them on one side of the
    gap lie closer than Delta2 in the mean field (or there is no rule)."""
    if rule is None:
        return None
    d1, d2 = rule
    orbitals = [int(p) for p in orbitals]
    rows = {}
    for i, p in enumerate(orbitals):
        for q in orbitals[i + 1:]:
            if (p < nocc) != (q < nocc):
                continue
            gap = float(eps[q] - eps[p])
            b, db = switch(abs(gap), d1, d2)
            if b <= 0.0:
                continue
            db = db * (np.sign(gap) if gap else 1.0)
            rows.setdefault(p, []).append((q, b, db))
            rows.setdefault(q, []).append((p, b, -db))
    return KSEnergyBlend(rows) if rows else None


def chained(units, links):
    """The orbitals of the units the links chain together, sorted tuples of
    two or more."""
    parent = list(range(len(units)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j, *_ in links:
        parent[root(i)] = root(j)
    out = {}
    for i, (orbitals, _) in enumerate(units):
        out.setdefault(root(i), []).extend(int(p) for p in orbitals)
    return tuple(sorted(tuple(sorted(c)) for c in out.values() if len(c) > 1))


@dataclass(eq=False)
class ScissorBlend:
    """The inside-scissor members' shared shifts of one forward: `delta`
    {p: added to eps^QP_p}, `jac` [(p, k, d delta_p / d e_k)] through s, and
    `pairs` [(p, q, s)] for the record."""

    delta: dict
    jac: list
    pairs: list

    def record(self):
        return [{'members': [int(p), int(q)], 's': float(s)}
                for p, q, s in self.pairs]

    def seeds(self, eqp_bar):
        """The adjoint on the members' eps^QP of sum_p eqp_bar_p delta_p
        (norb,): through s alone, the shifts being frozen."""
        out = np.zeros(len(eqp_bar))
        for p, k, d in self.jac:
            out[k] += eqp_bar[p] * d
        return out


def scissor_blend(units, links, shifts):
    """The `ScissorBlend` of the links [(i, j, s, ds/de_i, ds/de_j)] between
    lone inside-scissor units; shifts {p: frozen shift}."""
    delta, jac, pairs = {}, [], []
    for i, j, s, gi, gj in links:
        p, q = units[i][0][0], units[j][0][0]
        d = float(shifts[q]) - float(shifts[p])
        delta[p] = delta.get(p, 0.0) + 0.5 * s * d
        delta[q] = delta.get(q, 0.0) - 0.5 * s * d
        jac += [(p, p, 0.5 * float(gi[0]) * d), (p, q, 0.5 * float(gj[0]) * d),
                (q, p, -0.5 * float(gi[0]) * d), (q, q, -0.5 * float(gj[0]) * d)]
        pairs.append((p, q, s))
    return ScissorBlend(delta, jac, pairs)


@dataclass(eq=False)
class SwitchedCoupling:
    """The switched pairs of one forward: the units (orbitals, energies,
    eigenvectors in the unit's orbitals), the links with s > 0 and their
    derivatives, each switched element unscaled, {(a, b): H}, a < b, the
    inside-scissor members' `ScissorBlend`, and `static_pairs`, the (p, q)
    of the blended inside-scissor pairs, whose element is static alone."""

    units: list
    vectors: list
    links: list
    full: dict
    blend: object = None
    static_pairs: tuple = ()
    energy_blend: object = None
    roots: dict = None

    def scale(self):
        """{(a, b): s_UV} of the switched elements."""
        out = {}
        for i, j, s, _, _ in self.links:
            for a in self.units[i][0]:
                for b in self.units[j][0]:
                    out[(a, b) if a < b else (b, a)] = s
        return out

    def seeds(self, h_bar):
        """(h_bar scaled by s on the switched elements, M) of the BSE's
        adjoint h_bar (symmetric, both orders counted) on H's off-diagonal
        elements: the adjoint on the unscaled elements, zero where the switch
        is off, and M (norb, norb), symmetric, the adjoint on the units'
        quasiparticle energies through s (a lone orbital's on its diagonal, a
        group's on its block)."""
        scaled = np.array(h_bar, float)
        m = np.zeros_like(scaled)
        g = [np.zeros(len(e)) for _, e in self.units]
        for i, j, s, gi, gj in self.links:
            c = 0.0
            for a in self.units[i][0]:
                for b in self.units[j][0]:
                    c += (h_bar[a, b] + h_bar[b, a]) * self.full[
                        (a, b) if a < b else (b, a)]
                    scaled[a, b] *= s
                    scaled[b, a] *= s
            g[i] += c * gi
            g[j] += c * gj
        # an element of a group read with its others, its own s zero
        for a, b in set(self.full) - set(self.scale()):
            scaled[a, b] = scaled[b, a] = 0.0
        for (orbitals, _), u, gk in zip(self.units, self.vectors, g):
            idx = list(orbitals)
            m[np.ix_(idx, idx)] += (u * gk) @ u.T
        return scaled, m
