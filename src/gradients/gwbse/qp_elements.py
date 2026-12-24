"""The A_sw, diagonal and full quasiparticle schemes on a self-energy known
element by element, energy and force: what they do with Sigma_c, apart from
where it comes from.

The set, its roots' search and following, the switch, the Kohn-Sham pair rule,
the outside curve and every frozen choice are the pole-model scheme's. A
source of Sigma_c stands in for the pole model:

    `qp_continued.ContinuedGrid`    continued from the imaginary axis,
    `qp_exact_poles.ExactPoles`     the exact poles of the direct RPA.

A source has `z_max`, the largest pole strength a root is accepted with, `name`
and `tape(factors, eps, nocc, rule, states, held, comm)`, one geometry's
Sigma_c. A tape has

    mu, states            the mid-gap energy and the orbitals last solved,
    middle                Re Sigma_c at mu, every orbital pair,
    mid_gap_adjoint(g)    the adjoint of g times one of those,
    element(p, q)         Re Sigma_c,pq(w) of two held orbitals: `value`,
                          `slope`, `curvature`, `at_mid_gap`, and the adjoints
                          `adjoint([(w, g, h)])` of g S(w) + h S'(w) at fixed w
                          and `mid_gap_adjoint(g)`,
    root(p, element, level, start, follow, rescan)
                          the quasiparticle root of w = level + S(w),
    serves, release, drop_residues
    backward(adjoints, rows_block)
                          (eps_bar, x_bar, d_bar) of `ElementAdjoint`s, what
                          moves mu included.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerics.constants import QP_ROOT_TOL, SOP_N_POLES
from src.Base.utils.parallel.mpi_grid import current_comm, lockstep
from src.SingleReference.GW.contour_deformation import static_term
from src.SingleReference.GW.sum_over_poles import initial_poles
from src.Solvers.qp_equation import note_branch, quasiparticle_weight
from src.gradients.gwbse.qp_factors import qp_factors, read_on_tiles
from src.gradients.gwbse.qp_ks_block import KSBlockPair, ks_gap_weight
from src.gradients.gwbse.qp_space_time import (FALLBACK_ROUTE, fallback_route,
                                               followed_branch,
                                               pole_model_route,
                                               rescans_beside)


class ElementAdjoint:
    """The adjoint of one element (p, q) of Sigma_c, both orders of it
    counted, in the form the pairs' adjoints are merged in. Its blocks are what
    the source's elements return (`adjoint`, `mid_gap_adjoint`), which add."""

    def __init__(self, p, q):
        self.p, self.q, self.blocks = int(p), int(q), {}

    def add(self, block, v):
        self.blocks[block] = (v if block not in self.blocks
                              else self.blocks[block] + v)

    @property
    def vector(self):
        return sum(self.blocks.values())


@dataclass(eq=False)
class ElementDiagonal:
    """An orbital's Sigma_c as the Kohn-Sham pair rule reads it."""

    p: int
    element: object

    def value(self, w):
        return self.element.value(w)

    def slope(self, w):
        return self.element.slope(w)

    def backward_into(self, out, pos, w_at, e, alpha, gamma, beta):
        """(w_bar, e_bar) of alpha S(w_at) - gamma S(e) + beta S'(w_at), the
        adjoint on the element's values added to `out`."""
        s = self.element
        adj = ElementAdjoint(self.p, self.p)
        adj.add(0, s.adjoint([(w_at, alpha, beta), (e, -gamma, 0.0)]))
        out.diag.append((int(pos), int(pos), adj))
        return (alpha * s.slope(w_at) + beta * s.curvature(w_at),
                -gamma * s.slope(e))


@dataclass(eq=False)
class ElementCouplingModel:
    """The element between two orbitals as the pair rule reads it."""

    p: int
    q: int
    element: object

    def value(self, w):
        s = self.element
        return s.at_mid_gap() if w == s.mu else s.value(w)

    def slope(self, w):
        return self.element.slope(w)

    def backward_into(self, out, key, ebar, mu, a_e, a_m, b_e):
        """(ebar_bar, mu_bar) of a_e S(ebar) + a_m S(mu) + b_e S'(ebar); mu_bar
        is zero, what mu moves being in the adjoint of the element."""
        s = self.element
        if key not in out.wc:
            out.wc[key] = ElementAdjoint(*key)
        out.wc[key].add(0, s.adjoint([(ebar, a_e, b_e)])
                        + s.mid_gap_adjoint(a_m))
        return a_e * s.slope(ebar) + b_e * s.curvature(ebar), 0.0


class _WholeColumns:
    """One rank holds every column."""

    @staticmethod
    def reduced(a):
        return a


@dataclass(eq=False)
class ElementUnit:
    """A lone orbital as a unit of `ElementCoupling`."""

    orbitals: tuple
    partners: tuple
    group: object = None
    cols: object = _WholeColumns


@dataclass(eq=False)
class ElementCoupling:
    """The switched pairs' elements at mid-gap, in the form
    `qp_window.WindowCoupling` has: pairs [(i, j, a, b)], set positions and
    orbitals a < b."""

    units: list
    pairs: list
    tape: object

    @property
    def mu(self):
        return self.tape.mu

    @classmethod
    def build(cls, units, pairs, tape):
        """units: the lone orbitals that couple."""
        partners = {p: set() for p in units}
        for _, _, a, b in pairs:
            partners[a].add(b)
            partners[b].add(a)
        return cls([ElementUnit((p,), tuple(sorted(partners[p])))
                    for p in sorted(units)], pairs, tape)

    def elements(self, static):
        """{(a, b): <a|Sigma_x - v_xc|b> + Re Sigma_c,ab(mu)}."""
        return {(a, b): float(static[a, b])
                + float(self.tape.middle[a, b])
                for _, _, a, b in self.pairs}

    def backward(self, h_bar, eps, _nocc):
        norb = len(eps)
        lam, adjoints = np.zeros((norb, norb)), {}
        for _, _, a, b in self.pairs:
            lam[a, b] += h_bar[a, b]
            lam[b, a] += h_bar[b, a]
            adjoints[(a, b)] = ElementAdjoint(a, b)
            adjoints[(a, b)].add(0, self.tape.mid_gap_adjoint(
                h_bar[a, b] + h_bar[b, a]))
        return (adjoints, np.zeros(norb),
                [np.zeros((1, 1)) for _ in self.units], lam)


def element_set_gradient(X, D, eps, nocc, states, weights, *, source, rule,
                         xc_correction, route_out, tape=None, pairs=(),
                         scissor=None, seeds=None, z0=None, follow=None,
                         sop_poles=None, every=False, own_shifts=None, held=None,
                         rows_block=None, numerics=None, comm=None):
    """(roots, eps_bar, X_bar, D_bar) of the set, as `qp_set_gradient` returns
    them, with route_out filled as it fills it, on the self-energy of `source`.

    Every member with a quasiparticle at the reference is solved ('sop', the
    pole-model scheme's name for it, by which the couplings know their
    members), also one the pole condition does not admit: the condition is
    the pole model's, and no residue is taken here. Such a member without a
    quasiparticle there (`quasiparticle_weight`) keeps the pole-model
    scheme's treatment, a shift frozen on its root ('scissor'), so the surface
    follows no satellite. 'sop_poles' names the
    solved members with the unfitted start poles of a fit: a mark that is
    frozen with them, read by nothing here. pairs: [(i, j, adjoint)]. A root is
    accepted up to Z = source.z_max.

    seeds, z0: {orbital: root} and {orbital: Z} frozen at the reference;
    follow: the branches of the last accepted geometry.

    every: the set is every orbital and each is solved here, whatever the pole
    condition says of it. own_shifts: the `FrozenShiftBlend` of its orbitals
    without a quasiparticle, which take the route 'shift': eps_p plus their
    shift, whose adjoint is on the mean-field energies alone (their 'z', the
    weight of the static term in the root, is zero).

    held: the orbitals a later solve on this tape may name (the explicit
    set); rows_block: the adjoints in grid tiles over the ranks; numerics:
    the run's `Numerics`, whose layout sets the grid tiles; comm: None is
    `current_comm()`."""
    comm = current_comm() if comm is None else comm
    if comm is not None and comm.Get_size() < 2:
        comm = None
    eps = np.array(eps, float)
    states = np.atleast_1d(np.asarray(states, int))
    weights = np.array(weights, float)
    if comm is not None:
        # the roots and every choice made on them are read off these
        eps, weights = lockstep((eps, weights), comm)
    factors = qp_factors(X, D)
    read_on_tiles(factors, numerics)
    if tape is None or not tape.serves(factors, eps, source, states):
        tape = source.tape(factors, eps, nocc, rule, states, held, comm)
    tape.states = states.copy()
    gaps = (eps[nocc:].min() - eps[:nocc].max(), eps[-1] - eps[0])
    roots, z_of = np.zeros(len(states)), np.zeros(len(states))
    out = {name: {} for name in ('routes', 'weights', 'roots', 'labels',
                                 'branches', 'sop_poles', 'residues',
                                 'at_level')}
    shifts = {} if own_shifts is None else own_shifts.shifts
    shift_seeds = np.zeros_like(eps)
    eps_bar, adjoints = np.zeros_like(eps), []
    for si, p in enumerate(int(p) for p in states):
        if p in shifts:
            roots[si] = eps[p] + shifts[p]
            shift_seeds[p] = weights[si]
            out['routes'][p], out['residues'][p] = 'shift', []
            out['roots'][p] = float(roots[si])
            out['weights'][p] = float((z0 or {}).get(p, np.nan))
            continue
        xc_p = static_term(xc_correction, si)
        route, shift, _ = pole_model_route('sop', scissor, p, eps, nocc, seeds,
                                           sop_poles)
        beyond = route == FALLBACK_ROUTE
        if every or beyond:
            route = 'sop'
        branch = {}
        if route == 'scissor':
            w, z = float(eps[p] + xc_p + shift), 1.0
        else:
            s = tape.element(p, p)
            level = eps[p] + xc_p
            got = tape.root(
                p, s, float(level), float(eps[p]),
                followed_branch(follow, seeds, p),
                rescans_beside(z0, p, source.z_max))
            note_branch(got, f'orbital {p}', QP_ROOT_TOL, branch)
            w, z = float(got.w), float(got.z)
            if not np.isfinite(w):
                out['at_level'][p] = float(level + s.value(float(eps[p])))
            if beyond and not every and (
                    (seeds or {}).get(p) is not None
                    or not quasiparticle_weight(z, z_max=source.z_max)):
                # decided at the reference's first solve, before its root is
                # frozen; a member solved there holds start poles since. One
                # without any root is held at its level, as in an every-orbital
                # set
                route = fallback_route()
                w = out['at_level'].get(p, w)
        if route == 'sop':
            held = (sop_poles or {}).get(p)
            out['sop_poles'][p] = (initial_poles(SOP_N_POLES, *gaps)
                                   if held is None else held)
        roots[si], z_of[si] = w, z
        out['routes'][p], out['residues'][p] = route, []
        out['weights'][p], out['roots'][p] = float(z), float(w)
        out['labels'][p] = branch.get('labels')
        if followed_branch(follow, seeds, p) is not None and route != 'scissor':
            out['branches'][p] = branch
        zw = z * weights[si]
        if weights[si] == 0.0 or zw == 0.0:
            continue
        eps_bar[p] += zw
        if route != 'scissor':
            adj = ElementAdjoint(p, p)
            adj.add(0, s.adjoint([(w, zw, 0.0)]))
            adjoints.append(adj)
    if own_shifts is not None:
        eps_bar += shift_seeds + own_shifts.eps_adjoint(shift_seeds, len(eps))
    adjoints += [w for _, _, w in pairs]
    route_out.update(out, z=z_of, tape=tape, explicit_members=[])
    if not adjoints:
        return (roots, eps_bar, *factors.zero_result())
    e2, x_bar, d_bar = tape.backward(adjoints, rows_block)
    return roots, eps_bar + e2, x_bar, d_bar


def element_ks_pairs(rule, coupling, eps, roots, full, positions, scale):
    """The `KSBlockPair`s of the Kohn-Sham near-degenerate switched pairs, on
    the elements of the coupling's tape. scale {(p, q): (s, ds/dw_p, ds/dw_q)}
    of the switched pairs; None in the window, whose pairs are whole
    (s = 1)."""
    out = []
    for _, _, a, b in coupling.pairs:
        p, q = min(a, b), max(a, b)
        if (scale is not None and (p, q) not in scale
                or p not in roots or q not in roots):
            continue
        gap = float(eps[q] - eps[p])
        weight, slope = ks_gap_weight(gap, *rule)
        if weight <= 0.0:
            continue
        s, gp, gq = (1.0, 0.0, 0.0) if scale is None else scale[(p, q)]
        tape = coupling.tape
        pair = KSBlockPair(
            p, q, positions[p], positions[q],
            np.array([roots[p], roots[q]], float), s, (gp, gq), weight, slope,
            gap, float(full[(p, q)]), float(tape.mu),
            tuple(ElementDiagonal(x, tape.element(x, x)) for x in (p, q)),
            ElementCouplingModel(p, q, tape.element(p, q)),
            scale is not None)
        pair.forward()
        out.append(pair)
    return out
