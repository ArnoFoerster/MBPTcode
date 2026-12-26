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
s of their gap; with a group it is invariant to how the group's orbitals
rotate into each other. Each orbital keeps its root (or its group's H) on
the diagonal, so far apart (every gap above Delta2) nothing changes, and the
cost is the close pairs' elements alone.

Lone orbitals that are near-degenerate in the mean field (the Kohn-Sham pair
rule's range, `qp_ks_block`) show the switch a weighted mean of their roots
in place of their own (`KSEnergyBlend`): where two of them rotate into each
other their roots trade characters, and read one by one they would move the
s of every link to a partner while the pair itself does not change
(acetylene, aug-cc-pVDZ, bent S1: the pi pair's roots swing by 0.15 eV over
1e-2 bohr, gmax 0.29 Eh/bohr where the surface has 6e-3). Where such a
neighbour sits in a coupled group, group and neighbour share their energies
in the same way (`UnitEnergyBlend`).

The force: the elements' adjoint is the BSE's scaled by s, and s moves with
the energies, dE/de_k = sum_UV c_UV ds_UV/de_k with c_UV = 2 sum_ab
h_bar_ab (H0_ab [+ env_ab]); on a lone orbital that is a seed on its
quasiparticle energy, on a group sum_k g_k u_k u_k^T on its H.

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


def shared_unit_switch(e_u, e_v, d1, d2, w_u, w_v):
    """`unit_switch` where a group shows energies it shares with an orbital
    outside it (`UnitEnergyBlend`), w its weight there: over the group's
    energies the product goes over to the mean,

        s_UV = (1 - w_U) [1 - prod_k (1 - s_kV)] + w_U mean_k s_kV,

    for V a lone orbital, and in the same way over V's energies where V is a
    group. At w = 1 its energies are one, and so the group's s is the s of the
    orbital it shares them with; the product would count that energy once for
    every orbital of the group. The slopes on a group's side carry ds/dw as a
    last entry."""
    e_u, e_v = np.asarray(e_u, float), np.asarray(e_v, float)
    n, m = len(e_u), len(e_v)
    s, ds = np.zeros((n, m)), np.zeros((n, m))
    for k, a in enumerate(e_u):
        for l, b in enumerate(e_v):
            s[k, l], d = switch(abs(a - b), d1, d2)
            ds[k, l] = d * np.sign(a - b)
    keep = 1.0 - s

    def others(axis):
        """prod of keep over `axis` without the element itself."""
        out = np.empty((n, m))
        for k in range(n):
            for l in range(m):
                line = keep[:, l] if axis == 0 else keep[k]
                out[k, l] = np.prod(np.delete(line, k if axis == 0 else l))
        return out
    every = np.empty((n, m))
    for k in range(n):
        for l in range(m):
            every[k, l] = np.prod(np.delete(keep.ravel(), k * m + l))
    both = 1.0 - float(np.prod(keep))
    over_v = float(np.mean(1.0 - np.prod(keep, axis=1)))
    over_u = float(np.mean(1.0 - np.prod(keep, axis=0)))
    mean = float(np.mean(s))
    total = ((1.0 - w_u) * ((1.0 - w_v) * both + w_v * over_u)
             + w_u * ((1.0 - w_v) * over_v + w_v * mean))
    g = ((1.0 - w_u) * ((1.0 - w_v) * every + w_v * others(0) / m)
         + w_u * ((1.0 - w_v) * others(1) / n + w_v / (n * m))) * ds
    g_u, g_v = g.sum(axis=1), -g.sum(axis=0)
    if n > 1:
        g_u = np.append(g_u, (1.0 - w_v) * (over_v - both)
                        + w_v * (mean - over_u))
    if m > 1:
        g_v = np.append(g_v, (1.0 - w_u) * (over_u - both)
                        + w_u * (mean - over_v))
    return total, g_u, g_v


def unit_links(units, nocc, d1, d2, shared=None):
    """[(i, j, s, ds/de_i, ds/de_j)] of every two units (orbitals, energies)
    on one side of the gap with s > 0, i < j. shared: a `UnitEnergyBlend`, the
    units' energies being its own (`shared_unit_switch`)."""
    out = []
    for i, (oi, ei) in enumerate(units):
        for j in range(i + 1, len(units)):
            oj, ej = units[j]
            if (oi[0] < nocc) != (oj[0] < nocc):
                continue
            if shared is None:
                s, gi, gj = unit_switch(ei, ej, d1, d2)
            else:
                s, gi, gj = shared_unit_switch(ei, ej, d1, d2, shared.own(i),
                                               shared.own(j))
            if s > 0.0:
                out.append((i, j, s, gi, gj))
    return out


@dataclass(eq=False)
class KSEnergyBlend:
    """The energies a Kohn-Sham near-degenerate set shows the switch.

    Each orbital p of a lone unit reads, in place of its own root w_p,

        w~_p = (w_p + sum_q b_pq w_q) / (1 + sum_q b_pq),

    over the other lone orbitals q on its side of the gap, b_pq the Kohn-Sham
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
    """The `KSEnergyBlend` of the lone orbitals `orbitals` under the pair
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


@dataclass(eq=False)
class UnitEnergyBlend:
    """`KSEnergyBlend` where a coupled group has a Kohn-Sham near-degenerate
    orbital outside it. Every unit shows the switch, in place of its energies
    e_i (a lone orbital's root, a group's eigenvalues),

        e~_i = (e_i + sum_j b_ij e_j) / (1 + sum_j b_ij)

    over the energies j of the units on its side of the gap: between two
    units b_UV = 1 - prod_{p in U, q in V} (1 - b(|eps_q - eps_p|)), b the
    pair rule's weight, and between a group's own energies
    1 - prod_V (1 - b_UV), so a group with nothing near shows its own. Two
    lone orbitals weigh as in `KSEnergyBlend`. sizes: the number of energies
    of each unit; between: {(U, V): (b_UV, {orbital: db/deps})}, U < V."""

    sizes: list
    between: dict

    def __post_init__(self):
        self.start = np.concatenate([[0], np.cumsum(self.sizes)]).astype(int)

    def _of(self, u):
        """[(other unit, b, {orbital: db/deps})] of the units tied to u."""
        return [(v if u == w else w, b, db)
                for (w, v), (b, db) in self.between.items() if u in (w, v)]

    def own(self, u):
        """The weight between unit u's own energies, 0 for a lone orbital."""
        if self.sizes[u] < 2:
            return 0.0
        return 1.0 - float(np.prod([1.0 - b for _, b, _ in self._of(u)]))

    def _weights(self):
        """W[i, j] of the energies, zero on the diagonal."""
        n = int(self.start[-1])
        w = np.zeros((n, n))
        at = [slice(self.start[u], self.start[u + 1])
              for u in range(len(self.sizes))]
        for (u, v), (b, _) in self.between.items():
            w[at[u], at[v]] = b
            w[at[v], at[u]] = b
        for u, size in enumerate(self.sizes):
            if size > 1:
                w[at[u], at[u]] = self.own(u)
        np.fill_diagonal(w, 0.0)
        return w, at

    def apply(self, energies):
        """[e~] of the units' energies [e]."""
        w, at = self._weights()
        e = np.concatenate([np.asarray(x, float) for x in energies])
        out = (e + w @ e) / (1.0 + w.sum(axis=1))
        return [out[s] for s in at]

    def backward(self, seeds, energies, norb):
        """([adjoint on e], eps_bar (norb,)) of the adjoints [g] on e~, a
        group's with the adjoint on its own weight as a last entry."""
        w, at = self._weights()
        on_own = {u: float(seeds[u][-1]) for u, n in enumerate(self.sizes)
                  if n > 1}
        seeds = [g[:n] for g, n in zip(seeds, self.sizes)]
        e = np.concatenate([np.asarray(x, float) for x in energies])
        g = np.concatenate([np.asarray(x, float) for x in seeds])
        den = 1.0 + w.sum(axis=1)
        tilde = (e + w @ e) / den
        e_bar = g / den + w.T @ (g / den)
        w_bar = (g / den)[:, None] * (e[None, :] - tilde[:, None])
        eps_bar = np.zeros(norb)
        b_bar = {uv: float(w_bar[at[uv[0]], at[uv[1]]].sum()
                           + w_bar[at[uv[1]], at[uv[0]]].sum())
                 for uv in self.between}
        for u, size in enumerate(self.sizes):
            if size < 2:
                continue
            block = w_bar[at[u], at[u]]
            own = float(block.sum() - np.trace(block)) + on_own[u]
            held = [uv for uv in self.between if u in uv]
            for uv in held:
                b_bar[uv] += own * float(np.prod(
                    [1.0 - self.between[o][0] for o in held if o != uv]))
        for uv, (_, db) in self.between.items():
            for p, d in db.items():
                eps_bar[p] += b_bar[uv] * d
        return [e_bar[s] for s in at], eps_bar


def unit_energy_blend(units, blended, eps, nocc, rule):
    """The `UnitEnergyBlend` of `units` [(orbitals, energies)], or None where
    no coupled group among them has an orbital outside it, of a unit in
    `blended` (indices), closer than Delta2 of the pair rule (Delta1, Delta2)
    in the mean field: `ks_energy_blend` then does."""
    if rule is None:
        return None
    d1, d2 = rule
    between, grouped = {}, False
    for i, u in enumerate(blended):
        for v in blended[i + 1:]:
            pu, pv = units[u][0], units[v][0]
            if (pu[0] < nocc) != (pv[0] < nocc):
                continue
            terms = []
            for p in pu:
                for q in pv:
                    gap = float(eps[q] - eps[p])
                    b, db = switch(abs(gap), d1, d2)
                    terms.append((p, q, b, db * (np.sign(gap) if gap else 1.0)))
            total = 1.0 - float(np.prod([1.0 - t[2] for t in terms]))
            if total <= 0.0:
                continue
            slopes = {}
            for k, (p, q, _, db) in enumerate(terms):
                rest = float(np.prod([1.0 - t[2] for l, t in enumerate(terms)
                                      if l != k]))
                slopes[q] = slopes.get(q, 0.0) + rest * db
                slopes[p] = slopes.get(p, 0.0) - rest * db
            between[(u, v)] = (total, slopes)
            grouped = grouped or len(pu) > 1 or len(pv) > 1
    if not grouped:
        return None
    return UnitEnergyBlend([len(e) for _, e in units], between)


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
    # a `UnitEnergyBlend` and the energies it reads, unit by unit
    unit_blend: object = None
    own_energies: list = None

    def scale(self):
        """{(a, b): s_UV} of the switched elements."""
        out = {}
        for i, j, s, _, _ in self.links:
            for a in self.units[i][0]:
                for b in self.units[j][0]:
                    out[(a, b) if a < b else (b, a)] = s
        return out

    def seeds(self, h_bar, w_seed=None, ks_adj=None):
        """(h_bar scaled by s on the switched elements, M) of the BSE's
        adjoint h_bar (symmetric, both orders counted) on H's off-diagonal
        elements: the adjoint on the unscaled elements, and M (norb, norb),
        symmetric, the adjoint on the units' quasiparticle energies through
        s (a lone orbital's on its diagonal, a group's on its block).

        w_seed, ks_adj: what the Kohn-Sham pairs' backward left on the lone
        orbitals' energies (already on eps^QP: taken here only through a
        `UnitEnergyBlend`, the difference returned in M) and on the groups'
        (`KSBlockAdjoint.units`, added to M)."""
        scaled = np.array(h_bar, float)
        m = np.zeros_like(scaled)
        # a group that shares its energies has a slope on its weight too
        extra = 0 if self.unit_blend is None else 1
        g = [np.zeros(len(e) + (extra if len(o) > 1 else 0))
             for o, e in self.units]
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
        for k, seed in ({} if ks_adj is None else ks_adj.units).items():
            g[k] += seed
        if self.unit_blend is not None:
            lone = [i for i, (o, _) in enumerate(self.units) if len(o) == 1]
            held = {i: 0.0 if w_seed is None
                    else float(w_seed[self.units[i][0][0]]) for i in lone}
            for i in lone:
                g[i] = g[i] + held[i]
            g, eps_bar = self.unit_blend.backward(g, self.own_energies,
                                                  len(h_bar))
            for i in lone:
                g[i] = g[i] - held[i]
            ks_adj.eps += eps_bar
        for (orbitals, _), u, gk in zip(self.units, self.vectors, g):
            idx = list(orbitals)
            m[np.ix_(idx, idx)] += (u * gk) @ u.T
        return scaled, m
