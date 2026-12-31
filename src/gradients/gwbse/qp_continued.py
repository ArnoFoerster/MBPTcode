"""The A_sw, diagonal or full quasiparticle scheme with Sigma_c continued from
the imaginary axis in place of the pole model, energy and force
(`QPNumerics.continued_points`).

One build of the self-energy on an imaginary-time grid gives the whole matrix

    Sigma_k = Sigma_c(mu + i omega_k),   omega_0 = 0, omega_1 ... omega_n

(n = `continued_points`, on the rule of the space-time GW's own, `pade_nodes`).
The time grid is sized at a tighter accuracy than the other routes'
(`continued_tau_target`), since the continuation amplifies its error. What
the scheme reads of Sigma_c follows from it:

    on the diagonal, at each orbital's root    Re P_pp(w - mu),
    between two coupled orbitals, at mid-gap   Re Sigma_0,pq (no continuation:
                                               mu is on the sampled axis),
    in a Kohn-Sham near-degenerate pair        Re P(w - mu) and its slope,
                                               element by element,

P the Thiele continued fraction through the points k >= 1 of one element
(`pade_fit_elementwise`). The scheme itself is `qp_elements`.

The derivative. The continued fraction through n points is N/D with
deg N + deg D = n - 1, so for a change df of the values N' D - N D' is a
polynomial of degree n - 1 that takes the values D(z_k)^2 df_k at the points:

    dP(x) = sum_k c_k(x) df_k,
    c_k(x) = l_k(x) D(z_k)^2 / D(x)^2,   l_k(x) = prod_{j != k} (x - z_j) / (z_k - z_j).

It does not depend on the order the points were taken in. From the c_k the
adjoint goes onto Sigma_c at the time points through the transposed
transforms, through the self-energy build onto the factors and W(tau), and
through the inversion of [1 - chi0] onto chi0.

One self-energy build an evaluation serves every orbital and pair, the
corrections the frozen curve outside the explicit set is placed on at the
reference included (`ContinuedTape.diagonal_roots`), and one reverse pass every
adjoint. Density-fitted factors on one rank, separable
ones on any number. In a continuum the diagonal scheme and the switched pairs
add the reaction field's static term to the roots and elements, as on the
pole model; the off-diagonal window has no such term here and is refused
(`numerics.solvated_window_refusal`).
"""
from dataclasses import dataclass, replace

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (QP_ROOT_MAX_ITER, QP_ROOT_TOL,
                                         QP_WEAK_POLE_REACH,
                                         QP_WEAK_POLE_SLOPE, QP_WEAK_POLE_WEAK)
from src.Base.numerics.numerics import continued_tau_target
from src.Base.utils.grids.analytic_continuation import (pade_fit_elementwise,
                                                        pade_nodes)
from src.Base.utils.grids.time_frequency import (COSINE_TW, COSINE_WT,
                                                 SINE_TW,
                                                 minimax_transform_weights)
from src.Base.utils.parallel.mpi_grid import ordered_chain_sum
from src.SingleReference.GW.qp_solve import finish_qp
from src.SingleReference.GW.space_time import space_time_grids
from src.Solvers.qp_equation import SampledEquation, find_qp_root
from src.gradients.gwbse.qp_factors import axis_screening, self_energy_adjoint
from src.gradients.gwbse.qp_window import mid_gap, mid_gap_weights

#: An off-diagonal element below this fraction of the largest diagonal one at
#: every point is rounding noise (forbidden by symmetry): the continued
#: fraction divides by the values, so such an element is taken as zero.
ELEMENT_FLOOR = 1e-10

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


def mid_gap_vector(n, g):
    """The adjoint vector (`ContinuedElement`) of g Re f_0 on n points."""
    v = np.zeros(2 * n + 1)
    v[0] = g
    return v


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

    def poles(self):
        """(places, strengths): the poles of P on the axis of w and their
        residues, complex, from the recurrence of D as a polynomial; the
        places are refined on the recurrence itself."""
        none = np.zeros(0, complex)
        if self.zero:
            return none, none
        poly = np.polynomial.polynomial
        s = np.abs(self.z).max()
        low = high = np.ones(1, complex)
        for n in range(1, len(self.a)):
            step = poly.polymul([-self.zo[n - 1] / s, 1.0], low)
            low, high = high, poly.polyadd(high, self.a[n] * s * step)
        if not np.isfinite(high).all():
            return none, none
        x = s * poly.polyroots(high)
        with np.errstate(divide='ignore', invalid='ignore'):
            for _ in range(3):
                d = denominator(x, self.zo, self.a)
                x = x - d[0] / d[1]
            r = (numerator(x, self.zo, self.a)[0]
                 / denominator(x, self.zo, self.a)[1])
        keep = np.isfinite(x) & np.isfinite(r)
        return x[keep] + self.mu, r[keep]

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

    def at_mid_gap(self):
        """The value on the sampled axis."""
        return float(self.f[0].real)

    def mid_gap_adjoint(self, g):
        """The adjoint vector of g times the value at mid-gap."""
        return mid_gap_vector(self.n, g)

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


def weak_pole(element, w):
    """(distance, strength), both complex in Ha, of the pole of the fraction
    that adds most to its slope at the energy w among those weaker than
    QP_WEAK_POLE_WEAK and within QP_WEAK_POLE_REACH of it, where that is more
    than QP_WEAK_POLE_SLOPE; None without one."""
    place, strength = element.poles()
    distance = place - w
    size = np.abs(distance)
    weight = np.abs(strength)
    near = np.where((size < QP_WEAK_POLE_REACH) & (weight < QP_WEAK_POLE_WEAK)
                    & (weight > QP_WEAK_POLE_SLOPE * size ** 2))[0]
    if not len(near):
        return None
    k = max(near, key=lambda i: weight[i] / max(size[i], 1e-12) ** 2)
    return complex(distance[k]), complex(strength[k])


def flag_weak_poles(reads):
    """Warn of the elements read next to a weak pole (`weak_pole`), in one
    flag. reads: [(p, q, w, element)], the energy w an element is read at."""
    found = []
    for p, q, w, element in reads:
        hit = weak_pole(element, float(w))
        if hit is not None:
            (d, r), name = hit, (f'orbital {p}' if p == q
                                 else f'orbitals {p} and {q}')
            found.append(f'{name}, read at {w:.6f} Ha: a pole of strength '
                         f'{abs(r):.1e} Ha at {d.real:+.4f}{d.imag:+.4f}i Ha '
                         f'from there ({abs(r) / abs(d) ** 2:.1e})')
    if found:
        flag('qp_weak_pole',
             'the self-energy continued from the imaginary axis is read next '
             f'to a weak pole of the continuation: {"; ".join(found)}. In '
             'brackets strength over distance squared, what the pole adds to '
             'the slope. The energy is little affected; the force and the '
             'density can be wrong here, and right again a small step away',
             RuntimeWarning, stacklevel=3)
    return found


def block_reads(block):
    """[(p, q, w, element)] of a `KSBlock` on continued elements: each at the
    energy its cluster, or its pair alone, takes it at."""
    reads = []
    for c in block.clusters:
        reads += [(x, x, c.ebar[c.at[x]], m.element)
                  for x, m in c.model.items()]
        reads += [(pr.p, pr.q, w, pr.off.element)
                  for pr, w in zip(c.pairs, c.eps)]
    for pr in block.lone:
        reads += [(pr.p, pr.p, pr.ebar, pr.diag[0].element),
                  (pr.q, pr.q, pr.ebar, pr.diag[1].element),
                  (pr.p, pr.q, pr.ebar, pr.off.element)]
    return reads


@dataclass(eq=False)
class ContinuedGrid:
    """The quadratures of one surface, fixed at its reference spectrum: the
    grids of the space-time GW on that spectrum, with omega = 0 added to the
    Pade points. to_tau (ntau, nfreq) takes W to the time points; cosine and
    sine (npoints, ntau) take the even and odd parts of Sigma_c to the
    points. fit_error: the minimax residual of the time grid, on the fewer
    points this spectrum asks for where the grid holds more; None where its
    size was given."""

    chi0: object
    tau: np.ndarray
    omega: np.ndarray
    to_tau: np.ndarray
    cosine: np.ndarray
    sine: np.ndarray
    fit_error: object = None

    name = ('a self-energy continued from the imaginary axis (qp '
            'continued_points)')
    z_max = CONTINUED_Z_MAX

    def tape(self, factors, eps, nocc, rule, states, held=None, comm=None):
        return ContinuedTape.build(factors, eps, nocc, rule, self, states,
                                   held, comm)

    @classmethod
    def build(cls, eps, nocc, quadrature, points, ntau_floor=None):
        """The grids on the spectrum `eps`, for a fraction through `points`
        values. ntau_floor: a time point count taken at least, a refrozen
        surface's from the one before, whose energies its own are compared
        with."""
        eps = np.asarray(eps, float)
        quadrature = replace(quadrature, npade=int(points))
        nodes = np.asarray(pade_nodes(quadrature), float)
        found = {}

        def sized(count):
            return space_time_grids(
                [eps], [nocc], [eps],
                {'ntau': count, 'nfreq': quadrature.nfreq_st, 'pade_freq': nodes,
                 'tau_target': continued_tau_target(quadrature)},
                quadrature.w0_gl, found)
        axes = sized(quadrature.ntau_st)
        if ntau_floor is not None and axes['ntau'] < ntau_floor:
            axes = sized(int(ntau_floor))
        r_w, r_s = axes['ranges']
        tau, omega = axes['tau_points'], np.concatenate([[0.0], nodes])
        to_tau = minimax_transform_weights(COSINE_WT, tau, axes['freq_points'],
                                           *r_w, warn=False)[0]
        cosine = minimax_transform_weights(COSINE_TW, tau, omega, *r_s,
                                           warn=False)[0]
        sine = np.zeros_like(cosine)
        sine[1:] = minimax_transform_weights(SINE_TW, tau, nodes, *r_s,
                                             warn=False)[0]
        return cls(axes['grid'], tau, omega, to_tau, cosine, sine,
                   found.get('tau_fit_error'))


@dataclass(eq=False)
class ContinuedTape:
    """One geometry's Sigma_c on the axis, the same bits on every rank and at
    every rank count, and what its reverse pass reads. Of the one build it
    keeps what the scheme reads:

    middle: Re Sigma_c(mu) of every orbital pair, (norb, norb) symmetric;
    block: Sigma_c at every point between the orbitals `held`, (npoints,
        nheld, nheld), whose elements can be continued (`element`);
    diagonal: Sigma_c of every orbital at every point, (npoints, norb);
    largest: the largest element of `diagonal`.

    levels_read: `flag_levels` has been through this tape's levels."""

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
    diagonal: np.ndarray
    largest: float
    screened: dict
    w_tau: object
    comm: object = None
    levels_read: bool = False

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
        diagonal = (d_re + 1j * d_im).reshape(n, norb)
        return cls(factors, np.array(eps, float), nocc, mu,
                   mid_gap_weights(eps, nocc, rule), grid,
                   np.array(states, int),
                   {int(p): i for i, p in enumerate(orbitals)},
                   0.5 * (middle + middle.T),
                   0.5 * (block + block.transpose(0, 2, 1)),
                   diagonal, float(np.abs(diagonal).max()), screened, w_tau,
                   comm)

    def serves(self, factors, eps, grid, states):
        return (self.block is not None and self.factors.key[0]
                is factors.key[0] and self.grid is grid
                and all(int(p) in self.held for p in states)
                and np.array_equal(self.eps, eps))

    def flag_levels(self, roots, routes):
        """`flag_weak_poles` of the levels {orbital: root} that are solved
        ('sop' in `routes`), once a tape."""
        if self.levels_read:
            return
        self.levels_read = True
        flag_weak_poles([(p, p, w, self.element(p, p))
                         for p, w in sorted(roots.items())
                         if routes[p] == 'sop' and np.isfinite(w)])

    def element(self, p, q):
        return ContinuedElement(
            self.grid.omega, self.block[:, self.held[p], self.held[q]],
            self.mu, 0.0 if p == q else ELEMENT_FLOOR * self.largest)

    def diagonal_roots(self, states, xc_diagonal, failures):
        """(roots, Z) of any `states`, held or not, by the root finish of the
        space-time GW (`qp_solve.finish_qp`, the root of largest Z), the static
        term `xc_diagonal` in and no reaction field; energies only. A state
        whose continuation fails is NaN, its exception in `failures`."""
        return finish_qp(self.diagonal[1:, states].T, self.eps, self.nocc,
                         states, self.mu, self.grid.omega[1:], None, None,
                         None, True, None, comm=self.comm,
                         xc_diagonal=xc_diagonal, with_z=True,
                         failures=failures)

    def mid_gap_adjoint(self, g):
        """The adjoint of g times an element of `middle`."""
        return mid_gap_vector(len(self.grid.omega), g)

    @staticmethod
    def root(p, element, level, start, follow, rescan):
        """The `QPRoot` of w = level + element(w), searched on a grid about
        `start`, and about `level` where that is far from it: the fraction's
        poles are not used."""
        return find_qp_root(SampledEquation(
            lambda x: x - level - element.value(x),
            fprime=lambda x: 1.0 - element.slope(x), vectorized=True,
            tol=QP_ROOT_TOL, max_iter=QP_ROOT_MAX_ITER, z_max=CONTINUED_Z_MAX,
            rescan=rescan, bare=level), start, label=f'orbital {p}',
            follow=follow)

    def release(self):
        self.middle = self.block = self.diagonal = None
        self.screened = self.w_tau = None

    def drop_residues(self):
        """Nothing here is kept for the residues."""

    def backward(self, adjoints, rows_block=None):
        """(eps_bar, x_bar, d_bar) of a sum of `qp_elements.ElementAdjoint`s,
        x_bar and d_bar in tiles of `rows_block` grid points over ranks."""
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
