"""The A_sw, diagonal or full quasiparticle scheme with Sigma_c continued from
the imaginary axis in place of the pole model, energy and force
(`QPNumerics.continued_points`).

One build of the self-energy on an imaginary-time grid gives the whole matrix

    Sigma_k = Sigma_c(mu + i omega_k),   omega_0 = 0, omega_1 ... omega_n

(n = `continued_points`, on the rule of the space-time GW's own, `pade_nodes`). What
the scheme reads of Sigma_c follows from it:

    on the diagonal, at each orbital's root    Re P_pp(w - mu),
    between two coupled orbitals, at mid-gap   Re Sigma_0,pq (no continuation:
                                               mu is on the sampled axis),
    in a Kohn-Sham near-degenerate pair        Re P(w - mu) and its slope,
                                               element by element,

P the Thiele continued fraction through the points k >= 1 of one element
(`pade_fit_elementwise`). The set, its roots' search and following, the switch, the pair
rule, the outside curve and every frozen choice are the pole-model scheme's.

The derivative. The continued fraction through n points is N/D with
deg N + deg D = n - 1, so for a change df of the values N' D - N D' is a
polynomial of degree n - 1 that takes the values D(z_k)^2 df_k at the points:

    dP(x) = sum_k c_k(x) df_k,
    c_k(x) = l_k(x) D(z_k)^2 / D(x)^2,   l_k(x) = prod_{j != k} (x - z_j) / (z_k - z_j).

It does not depend on the order the points were taken in. From the c_k the
adjoint goes onto Sigma_c at the time points through the transposed
transforms, through the self-energy build onto the factors and W(tau), and
through the inversion of [1 - chi0] onto chi0.

One self-energy build an evaluation serves every orbital and pair, and one
reverse pass every adjoint. Density-fitted factors on one rank, separable
ones on any number. In a continuum the diagonal scheme and the switched pairs
add the reaction field's static term to the roots and elements, as on the
pole model; the off-diagonal window has no such term here and is refused
(`numerics.solvated_window_refusal`).
"""
from dataclasses import dataclass, replace

import numpy as np

from src.Base.numerics.constants import (QP_ROOT_MAX_ITER, QP_ROOT_TOL,
                                         SOP_N_POLES)
from src.Base.utils.grids.analytic_continuation import (pade_fit_elementwise,
                                                        pade_nodes)
from src.Base.utils.grids.time_frequency import (COSINE_TW, COSINE_WT,
                                                 SINE_TW,
                                                 minimax_transform_weights)
from src.Base.utils.parallel.mpi_grid import (current_comm, lockstep,
                                              ordered_chain_sum)
from src.SingleReference.GW.contour_deformation import static_term
from src.SingleReference.GW.space_time import space_time_grids
from src.SingleReference.GW.sum_over_poles import initial_poles
from src.Solvers.qp_equation import SampledEquation, find_qp_root, note_branch
from src.gradients.gwbse.qp_factors import (axis_screening, qp_factors,
                                            read_on_tiles, self_energy_adjoint)
from src.gradients.gwbse.qp_ks_block import KSBlockPair, ks_gap_weight
from src.gradients.gwbse.qp_space_time import (FALLBACK_ROUTE, fallback_route,
                                               followed_branch,
                                               pole_model_route,
                                               rescans_beside)
from src.gradients.gwbse.qp_window import mid_gap, mid_gap_weights

#: An off-diagonal element below this fraction of the largest diagonal one at
#: every point is rounding noise (forbidden by symmetry): the continued
#: fraction divides by the values, so such an element is taken as zero.
ELEMENT_FLOOR = 1e-10


def denominator(x, z, a):
    """(D, D', D'') at the points x of the continued fraction
    a_0 / (1 + a_1 (x - z_0) / (1 + a_2 (x - z_1) / ...)), by its three-term
    recurrence."""
    x = np.atleast_1d(np.asarray(x, complex))
    low = [np.ones_like(x), np.zeros_like(x), np.zeros_like(x)]
    high = [v.copy() for v in low]
    for n in range(1, len(a)):
        t = x - z[n - 1]
        new = [high[0] + a[n] * t * low[0],
               high[1] + a[n] * (low[0] + t * low[1]),
               high[2] + a[n] * (2.0 * low[1] + t * low[2])]
        low, high = high, new
    return high


def numerator(x, z, a):
    """(N, N', N'') of the same fraction."""
    x = np.atleast_1d(np.asarray(x, complex))
    low = [np.zeros_like(x) for _ in range(3)]
    high = [np.full_like(x, a[0]), np.zeros_like(x), np.zeros_like(x)]
    for n in range(1, len(a)):
        t = x - z[n - 1]
        new = [high[0] + a[n] * t * low[0],
               high[1] + a[n] * (low[0] + t * low[1]),
               high[2] + a[n] * (2.0 * low[1] + t * low[2])]
        low, high = high, new
    return high


class ContinuedElement:
    """Re P(w - mu) of one element of Sigma_c, its slopes, and its adjoint on
    the element's values.

    omega: the points, omega[0] = 0; f: the element there, complex. The
    continuation takes the points from 1 on. An adjoint is one real vector of
    2 len(omega) + 1 numbers: on Re f, on Im f, and on mu, which moves the
    points."""

    def __init__(self, omega, f, mu, floor=0.0):
        self.n, self.mu = len(omega), float(mu)
        self.f = np.asarray(f, complex)
        self.zero = True
        if np.abs(self.f).max() > floor:
            self.z = 1j * np.asarray(omega, float)[1:]
            nodes, a = pade_fit_elementwise(
                self.z, self.f[1:, None, None], rel_tol=0.0)
            self.zero = False
            self.zo, self.a = nodes[:, 0, 0], a[:, 0, 0]
            # D at the points, in the order of omega
            d = denominator(self.z, self.zo, self.a)[0]
            gaps = self.z[:, None] - self.z[None, :]
            np.fill_diagonal(gaps, 1.0)
            self.scale = d ** 2 / np.prod(gaps, axis=1)

    def at(self, w):
        """(P, P', P'') at w, complex, arrays for an array."""
        if self.zero:
            return (np.zeros(np.shape(w)),) * 3
        x, z, a = np.asarray(w) - self.mu, self.zo, self.a
        n, n1, n2 = (v.reshape(np.shape(w)) for v in numerator(x, z, a))
        d, d1, d2 = (v.reshape(np.shape(w)) for v in denominator(x, z, a))
        p = n / d
        p1 = (n1 - p * d1) / d
        return p, p1, (n2 - 2.0 * p1 * d1 - p * d2) / d

    def value(self, w):
        p = np.real(self.at(w)[0])
        return p if np.ndim(w) else float(p)

    def slope(self, w):
        return float(np.real(self.at(w)[1]))

    def curvature(self, w):
        return float(np.real(self.at(w)[2]))

    def weights(self, w):
        """(c_k, dc_k/dw): the derivatives of P and P' at w on the values."""
        x = complex(w - self.mu)
        d, d1, _ = (v[0] for v in denominator(
            np.array([x]), self.zo, self.a))
        t = x - self.z
        others = np.array([np.prod(np.delete(t, k)) for k in range(len(t))])
        c = self.scale * others / d ** 2
        inverse = 1.0 / t
        return c, c * (inverse.sum() - inverse - 2.0 * d1 / d)

    def adjoint(self, terms):
        """The adjoint vector of sum over (w, g, h) in `terms` of
        g Re P(w - mu) + h Re P'(w - mu), each w held fixed."""
        out = np.zeros(2 * self.n + 1)
        if self.zero:
            return out
        for w, g, h in terms:
            if g == 0.0 and h == 0.0:
                continue
            c, dc = self.weights(w)
            c = g * c + h * dc
            out[1:self.n] += c.real
            out[self.n + 1:2 * self.n] -= c.imag
            out[-1] -= g * self.slope(w) + h * self.curvature(w)
        return out


class ElementAdjoint:
    """The adjoint of one element (p, q) of Sigma_c, both orders of it
    counted, in the form the pairs' adjoints are merged in."""

    def __init__(self, p, q):
        self.p, self.q, self.blocks = int(p), int(q), {}

    def add(self, block, v):
        self.blocks[block] = (v if block not in self.blocks
                              else self.blocks[block] + v)

    @property
    def vector(self):
        return sum(self.blocks.values())


@dataclass(eq=False)
class ContinuedDiagonal:
    """An orbital's continued Sigma_c as the Kohn-Sham pair rule reads it."""

    p: int
    element: ContinuedElement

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
class ContinuedCouplingModel:
    """The element between two orbitals as the pair rule reads it: at mid-gap
    the value on the sampled axis, elsewhere continued."""

    p: int
    q: int
    element: ContinuedElement

    def value(self, w):
        s = self.element
        return float(s.f[0].real) if w == s.mu else s.value(w)

    def slope(self, w):
        return self.element.slope(w)

    def backward_into(self, out, key, ebar, mu, a_e, a_m, b_e):
        """(ebar_bar, mu_bar) of a_e S(ebar) + a_m S(mu) + b_e S'(ebar); the
        value at mid-gap is a point of the axis, so mu_bar is zero (what mu
        moves is in the adjoint vector)."""
        s = self.element
        v = s.adjoint([(ebar, a_e, b_e)])
        v[0] += a_m
        if key not in out.wc:
            out.wc[key] = ElementAdjoint(*key)
        out.wc[key].add(0, v)
        return a_e * s.slope(ebar) + b_e * s.curvature(ebar), 0.0


class _WholeColumns:
    """One rank holds every column."""

    @staticmethod
    def reduced(a):
        return a


@dataclass(eq=False)
class ContinuedUnit:
    """A lone orbital as a unit of `ContinuedCoupling`."""

    orbitals: tuple
    partners: tuple
    group: object = None
    cols: object = _WholeColumns


@dataclass(eq=False)
class ContinuedCoupling:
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
        return cls([ContinuedUnit((p,), tuple(sorted(partners[p])))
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
            v = np.zeros(2 * len(self.tape.grid.omega) + 1)
            v[0] = h_bar[a, b] + h_bar[b, a]
            adjoints[(a, b)] = ElementAdjoint(a, b)
            adjoints[(a, b)].add(0, v)
        return (adjoints, np.zeros(norb),
                [np.zeros((1, 1)) for _ in self.units], lam)


@dataclass(eq=False)
class ContinuedGrid:
    """The quadratures of one surface, fixed at its reference spectrum: the
    grids of the space-time GW on that spectrum, with omega = 0 added to the
    Pade points. to_tau (ntau, nfreq) takes W to the time points; cosine and
    sine (npoints, ntau) take the even and odd parts of Sigma_c to the
    points."""

    chi0: object
    tau: np.ndarray
    omega: np.ndarray
    to_tau: np.ndarray
    cosine: np.ndarray
    sine: np.ndarray

    @classmethod
    def build(cls, eps, nocc, quadrature, points):
        eps = np.asarray(eps, float)
        quadrature = replace(quadrature, npade=int(points))
        nodes = np.asarray(pade_nodes(quadrature), float)
        axes = space_time_grids(
            [eps], [nocc], [eps],
            {'ntau': quadrature.ntau_st, 'nfreq': quadrature.nfreq_st,
             'pade_freq': nodes, 'tau_target': quadrature.tau_target},
            quadrature.w0_gl, None)
        r_w, r_s = axes['ranges']
        tau, omega = axes['tau_points'], np.concatenate([[0.0], nodes])
        to_tau = minimax_transform_weights(COSINE_WT, tau, axes['freq_points'],
                                           *r_w, warn=False)[0]
        cosine = minimax_transform_weights(COSINE_TW, tau, omega, *r_s,
                                           warn=False)[0]
        sine = np.zeros_like(cosine)
        sine[1:] = minimax_transform_weights(SINE_TW, tau, nodes, *r_s,
                                             warn=False)[0]
        return cls(axes['grid'], tau, omega, to_tau, cosine, sine)


@dataclass(eq=False)
class ContinuedTape:
    """One geometry's Sigma_c on the axis, the same bits on every rank and at
    every rank count, and what its reverse pass reads. Of the one build it
    keeps what the scheme reads:

    middle: Re Sigma_c(mu) of every orbital pair, (norb, norb) symmetric;
    block: Sigma_c at every point between the orbitals `held`, (npoints,
        nheld, nheld), whose elements can be continued (`element`);
    largest: the largest diagonal element of any orbital at any point."""

    factors: object
    eps: np.ndarray
    nocc: int
    mu: float
    mu_slope: np.ndarray
    grid: ContinuedGrid
    states: np.ndarray
    held: dict
    middle: np.ndarray
    block: np.ndarray
    largest: float
    screened: dict
    w_tau: object
    comm: object = None

    @classmethod
    def build(cls, factors, eps, nocc, rule, grid, states, held=None,
              comm=None):
        """held: the orbitals whose elements are continued, `states` among
        them; None, `states` alone."""
        mu = mid_gap(eps, nocc, rule)
        orbitals = np.union1d(states, () if held is None else held).astype(int)
        screened, w_tau = axis_screening(factors, eps, nocc, grid, comm)
        n, norb, nh = len(grid.omega), len(eps), len(orbitals)
        inside = np.ix_(orbitals, orbitals)

        def share(k, s_l, s_g):
            """The time point's share of (middle, the diagonals, the block),
            the last two real and imaginary part, in one vector."""
            even, odd = s_g + s_l, s_g - s_l
            c, s = -0.5 * grid.cosine[:, k], -0.5 * grid.sine[:, k]
            return np.concatenate([x.ravel() for x in (
                c[0] * even, np.multiply.outer(c, np.diagonal(even)),
                np.multiply.outer(s, np.diagonal(odd)),
                np.multiply.outer(c, even[inside]),
                np.multiply.outer(s, odd[inside]))])
        sizes = [norb * norb] + 2 * [n * norb] + 2 * [n * nh * nh]
        points = factors.self_energy_points(w_tau, eps, nocc, grid.tau, mu,
                                            comm)
        total = np.zeros(sum(sizes))
        if comm is None:
            for k, s_l, s_g in points:
                total += share(k, s_l, s_g)
        else:
            # in time order from rank to rank: the serial sum's bits
            total = ordered_chain_sum(
                {k: share(k, s_l, s_g) for k, s_l, s_g in points},
                np.arange(len(grid.tau)) % comm.Get_size(), comm, total)
        middle, d_re, d_im, re, im = np.split(total, np.cumsum(sizes)[:-1])
        middle = middle.reshape(norb, norb)
        block = (re + 1j * im).reshape(n, nh, nh)
        return cls(factors, np.array(eps, float), nocc, mu,
                   mid_gap_weights(eps, nocc, rule), grid,
                   np.array(states, int),
                   {int(p): i for i, p in enumerate(orbitals)},
                   0.5 * (middle + middle.T),
                   0.5 * (block + block.transpose(0, 2, 1)),
                   float(np.abs(d_re + 1j * d_im).max()), screened, w_tau,
                   comm)

    def serves(self, factors, eps, grid, states):
        return (self.block is not None and self.factors.key[0]
                is factors.key[0] and self.grid is grid
                and all(int(p) in self.held for p in states)
                and np.array_equal(self.eps, eps))

    def element(self, p, q):
        return ContinuedElement(
            self.grid.omega, self.block[:, self.held[p], self.held[q]],
            self.mu, 0.0 if p == q else ELEMENT_FLOOR * self.largest)

    def release(self):
        self.middle = self.block = self.screened = self.w_tau = None

    def drop_residues(self):
        """Nothing here is kept for the residues."""

    def backward(self, adjoints, rows_block=None):
        """(eps_bar, x_bar, d_bar) of a sum of `ElementAdjoint`s, x_bar and
        d_bar in tiles of `rows_block` grid points over ranks."""
        grid, eps = self.grid, self.eps
        n, norb, nh = len(grid.omega), len(eps), len(self.held)
        middle = np.zeros((norb, norb))
        real, imag = np.zeros((n - 1, nh, nh)), np.zeros((n - 1, nh, nh))
        mu_bar = 0.0
        for adj in adjoints:
            v = 0.5 * adj.vector
            for a, b in ((adj.p, adj.q), (adj.q, adj.p)):
                middle[a, b] += v[0]
                # the element at mid-gap alone needs no held orbitals
                if v[1:].any():
                    i, j = self.held[a], self.held[b]
                    real[:, i, j] += v[1:n]
                    imag[:, i, j] += v[n + 1:2 * n]
            mu_bar += 2.0 * float(v[-1])
        orbitals = np.fromiter(self.held, int, nh)
        inside = np.ix_(orbitals, orbitals)

        def seeds(k):
            even = -0.5 * grid.cosine[0, k] * middle
            even[inside] -= 0.5 * np.tensordot(grid.cosine[1:, k], real, 1)
            odd = np.zeros_like(even)
            odd[inside] = -0.5 * np.tensordot(grid.sine[1:, k], imag, 1)
            return even - odd, even + odd
        eps_bar, e_sigma, bars = self_energy_adjoint(
            self.factors, self.screened, self.w_tau, eps, self.nocc, grid,
            self.mu, seeds, rows_block, self.comm)
        # the propagators read eps - mu
        mu_bar -= float(e_sigma.sum())
        return (eps_bar + mu_bar * self.mu_slope, *self.factors.result(bars))


#: The largest Z a root of the continued self-energy is a quasiparticle with.
#: The weights of a continued fraction are not all positive, so its slope at a
#: clean quasiparticle can be slightly positive and Z above 1. At the start
#: geometries of 15 molecular states (def2-TZVPP, 16 points) 28 % of all
#: orbitals have Z above 1, 0.4 % above 1.2, the largest 1.72; near the gap it
#: is rare.
#: Each is flagged 'z_outside'. A root above 1 is taken only where no root of
#: Z in (0.5, 1] is in the window, or where it is the root nearest the one
#: followed. In a Kohn-Sham near-degenerate pair the pair rule fades out for Z
#: between 1.33 and 2 (`QP_KS_BLOCK_POLE_GATE`), flagged
#: 'qp_ks_block_near_pole'.
CONTINUED_Z_MAX = 2.0


def continued_set_gradient(X, D, eps, nocc, states, weights, *, grid, rule,
                           xc_correction, route_out, tape=None, pairs=(),
                           scissor=None, seeds=None, z0=None, follow=None,
                           sop_poles=None, every=False, own_shifts=None, held=None,
                           rows_block=None, numerics=None, comm=None):
    """(roots, eps_bar, X_bar, D_bar) of the set, as `qp_set_gradient` returns
    them, with route_out filled as it fills it, on the continued self-energy.

    Which member is solved ('sop', the pole-model scheme's name for it) and
    which is not ('scissor', the fallback) is decided by the pole condition as
    there, so both schemes solve the same orbitals. 'sop_poles' names the
    solved members with the unfitted start poles of a fit: a mark that is
    frozen with them, read by nothing here. pairs: [(i, j, adjoint)]. A root is
    accepted up to Z = CONTINUED_Z_MAX.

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
    if tape is None or not tape.serves(factors, eps, grid, states):
        tape = ContinuedTape.build(factors, eps, nocc, rule, grid, states,
                                   held, comm)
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
        if every:
            route = 'sop'
        elif route == FALLBACK_ROUTE:
            route = fallback_route()
        branch = {}
        if route == 'scissor':
            w, z = float(eps[p] + xc_p + shift), 1.0
        else:
            s = tape.element(p, p)
            level = eps[p] + xc_p
            source = SampledEquation(
                lambda x: x - level - s.value(x),
                fprime=lambda x: 1.0 - s.slope(x), vectorized=True,
                tol=QP_ROOT_TOL,
                max_iter=QP_ROOT_MAX_ITER, z_max=CONTINUED_Z_MAX,
                rescan=rescans_beside(z0, p, CONTINUED_Z_MAX))
            got = find_qp_root(source, float(eps[p]), label=f'orbital {p}',
                               follow=followed_branch(follow, seeds, p))
            note_branch(got, f'orbital {p}', QP_ROOT_TOL, branch)
            w, z = float(got.w), float(got.z)
            if not np.isfinite(w):
                out['at_level'][p] = float(level + s.value(float(eps[p])))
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


def continued_ks_pairs(rule, coupling, eps, roots, full, positions, scale):
    """The `KSBlockPair`s of the Kohn-Sham near-degenerate switched pairs, on
    the continued elements. scale {(p, q): (s, ds/dw_p, ds/dw_q)} of the
    switched pairs; None in the window, whose pairs are whole (s = 1)."""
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
            tuple(ContinuedDiagonal(x, tape.element(x, x)) for x in (p, q)),
            ContinuedCouplingModel(p, q, tape.element(p, q)),
            scale is not None)
        pair.forward()
        out.append(pair)
    return out
