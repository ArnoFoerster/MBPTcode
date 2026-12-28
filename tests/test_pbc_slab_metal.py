"""The screened interaction of a metal slab around zero momentum transfer (`pbc_slab_metal`), without a mean field.

* The reduction to plane waves along z and levels is the average of W, made in full matrices, also with an interaction
  between the G_par != 0 that the levels polarize.
* A sheet that conducts perfectly: 4 pi z0 and what follows it. A sheet with a gap: `SlabHeadLimit`.
* A film of free electrons between hard walls, whose polarizability is known at every momentum: a charge outside and one
  at the Fermi surface, at the first Matsubara frequencies, with levels from a converged sum.
* The same with levels, transitions and transfers of a 4x4 and an 8x8 mesh of a small cell, where the Drude weight of the levels
  is off by a factor of about two.
* A flat level some widths above the Fermi level, with velocities and polarizability made as for a self-energy.
* The flags, the mesh without a moving level, and the one whose levels do not respond at zero frequency.

Run: python tests/test_pbc_slab_metal.py, or under pytest.
"""
import os
import sys
import warnings
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto
from scipy.optimize import brentq

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import HARTREE_TO_EV
from src.SingleReference.Periodic.pbc_fermi_velocity import fermi_surface_motion
from src.SingleReference.Periodic.pbc_integrals import get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_isdf_gw import fermi_surface_polarizability_q
from src.SingleReference.Periodic.pbc_isdf_rpa import polarizability_q_frequency
from src.SingleReference.Periodic.pbc_slab_limit import SlabHeadLimit
from src.SingleReference.Periodic.pbc_slab_metal import FermiSurfaceLevels, SlabMetalScreening, fermi_surface_levels

T = 0.01                                              # Ha, the smearing width
HEIGHT = 44.0
GZ = 2.0 * np.pi / HEIGHT * np.arange(-60, 61)


def slab_cell(area, hexagonal=False):
    side = np.sqrt(area / (np.sqrt(0.75) if hexagonal else 1.0))
    a = np.diag([side, side, HEIGHT])
    if hexagonal:
        a[1] = -0.5 * side, np.sqrt(0.75) * side, 0.0
    return gto.M(atom='He 0 0 0', a=a, unit='B', basis={'default': [[0, [1.0, 1.0]]]}, dimension=2, mesh=[5, 5, 61], verbose=0)


def on_the_line(cell, shapes):
    """B: Gaussians (height, width) along z, one electron each, uniform in the plane."""
    z, width = np.array(shapes, dtype=float).T
    return np.exp(-1j * np.outer(z, GZ) - 0.5 * np.outer(width ** 2, GZ ** 2)) / np.sqrt(cell.vol)


def average_in_full(screening, V_r, B, P, bare=0.0):
    """{W}_0 - V_0 with W = (1 - V P)^-1 V at every momentum of the rule. P(k): all of the polarizability."""
    out = np.zeros_like(V_r, dtype=complex)
    for k, w, u in zip(screening.slab.k, screening.slab.w, screening.u):
        V = V_r + (B * u) @ B.conj().T
        out += w * (np.linalg.solve(np.eye(len(V)) - V @ P(k), V) - V)
    return out


def test_reduction_is_the_average_of_the_whole_matrix():
    rng = np.random.default_rng(5)
    cell = slab_cell(60.0)
    kpts, M = cell.make_kpts([3, 3, 1]), 12

    def positive(n, size):
        X = rng.normal(size=(M, n)) + 1j * rng.normal(size=(M, n))
        return size * X @ X.conj().T / (n * M)

    B = on_the_line(cell, np.column_stack([rng.uniform(-6, 6, M), rng.uniform(0.7, 1.5, M)]))
    V_r = positive(M, 1.0)
    density = rng.normal(size=(M, 4)) + 1j * rng.normal(size=(M, 4))
    levels = FermiSurfaceLevels(density, np.array([2.0, 1.0, 3.0, 0.5]), np.array([2.1, 1.0, 2.9, 0.0]), np.array([0.8, 0.1, 0.4, 0.0]), 1.1)
    profile = np.exp(-0.5 * GZ ** 2)
    screening = SlabMetalScreening(cell, kpts, GZ, V_r, B, levels, profile)
    P_b = -positive(6, 2.0)
    ground = screening.background(P_b)
    for nu in (0.0, 0.06):
        def P(k):
            return P_b - (density * levels.moving(k, nu)) @ density.conj().T

        found = screening.correction(ground, nu)
        full = average_in_full(screening, V_r, B, P)
        assert np.abs(full).max() > 0.1
        assert np.abs(found - full).max() < 1e-6 * np.abs(full).max()
        k = 0.1
        V = V_r + (B * screening.kernel(k)) @ B.conj().T
        W = np.linalg.solve(np.eye(M) - V @ P(k), V)
        assert np.abs(screening.at(ground, k, nu) - W).max() < 1e-10 * np.abs(W).max()


def test_a_flat_level_above_the_fermi_level_does_not_screen_itself():
    """Velocities, levels and the static polarizability of all pairs as the self-energy takes it, together: two bands and a flat level of a
    molecule, six widths above the Fermi level. At nu = 0 W(k) is that of the whole static polarizability, and the flat level is not in it."""
    cell = slab_cell(60.0)
    kpts, mu, rng = cell.make_kpts([4, 4, 1]), 0.15, np.random.default_rng(3)

    def bands(k):
        x = 1.0 - np.cos(np.asarray(k)[..., :2] * np.sqrt(60.0)).mean(axis=-1)
        return np.stack([0.13 * x, 0.05 + 0.12 * x, np.full_like(x, mu + 6.0 * T)], axis=-1)

    e, M = bands(kpts), 8
    motion = fermi_surface_motion(lambda k: (np.array([np.diag(x) for x in bands(k)]), np.array([np.eye(3)] * len(k))),
                                  lambda k, q: np.array([np.eye(3)] * len(k)), kpts, e, [np.eye(3)] * len(e), mu, T)
    X = [np.abs(rng.normal(size=(M, 3))) + 0.0j for _ in e]
    f, kplus = 1.0 - np.tanh((e - mu) / (2.0 * T)), get_momentum_transfer_map(cell, kpts)
    P = polarizability_q_frequency(X, e, f, kplus, 0, [0.0])[0] + fermi_surface_polarizability_q(X, e, f, kplus, 0, 1.0 / T)
    B = on_the_line(cell, np.column_stack([rng.uniform(-6, 6, M), rng.uniform(0.7, 1.5, M)]))
    V_r = 0.1 * np.eye(M)

    def averaged(kept):
        densities = [np.abs(x[:, kept] @ motion.mo_coeff[i][np.ix_(kept, kept)]) ** 2 for i, x in enumerate(X)]
        some = replace(motion, response=motion.response[:, kept], static=motion.static[:, kept], speed2=motion.speed2[:, kept])
        levels = fermi_surface_levels(some, densities)
        screening = SlabMetalScreening(cell, kpts, GZ, V_r, B, levels, np.exp(-0.5 * GZ ** 2))
        return screening, screening.background(levels.others(P, 0.0))

    (screening, ground), (without, other) = averaged([0, 1, 2]), averaged([0, 1])
    V = V_r + (B * screening.kernel(0.1)) @ B.conj().T
    assert np.abs(screening.at(ground, 0.1, 0.0) - np.linalg.solve(np.eye(M) - V @ P, V)).max() < 1e-8 * np.abs(V).max()
    whole = screening.correction(ground, 0.0)
    assert motion.response[:, 2].min() > 0.3 and motion.response[:, 1].max() > 10.0
    assert np.abs(whole - without.correction(other, 0.0)).max() < 1e-8 * np.abs(whole).max()


def lopsided(z):
    """Fourier coefficients of a charge that has no mirror plane, one electron, moved by z."""
    return np.exp(-1j * GZ * z) * (0.7 * np.exp(-0.5 * GZ ** 2) + 0.3 * np.exp(-1j * GZ * 2.5 - 0.5 * (0.7 * GZ) ** 2))


def test_transitions_on_a_profile_without_a_mirror_plane():
    """The k^2 term against full matrices, in which the last function is the profile itself; a found back from the response at the
    transfers; and the same slab at another height."""
    rng = np.random.default_rng(8)
    cell, a, nu = slab_cell(60.0), 5.0, 0.06
    kpts, M = cell.make_kpts([3, 3, 1]), 8
    X = rng.normal(size=(M, 3)) + 1j * rng.normal(size=(M, 3))
    density = rng.normal(size=(M, 3))
    X[-1] = 0.0                                       # the profile is uniform in the plane
    V_r = 0.1 * X @ X.conj().T
    where = np.column_stack([rng.uniform(-3, 5, M - 1), rng.uniform(0.7, 1.5, M - 1)])
    levels = FermiSurfaceLevels(density, np.array([2.0, 1.0, 3.0]), np.array([2.0, 1.0, 3.0]), np.array([0.8, 0.1, 0.4]), 1.1)
    Y = rng.normal(size=(M, 4))
    P_b = -0.05 * Y @ Y.T
    found = []
    for z in (0.0, 4.0):
        B = np.concatenate([on_the_line(cell, where + [z, 0.0]), lopsided(z)[None] / np.sqrt(cell.vol)])
        screening = SlabMetalScreening(cell, kpts, GZ, V_r, B, levels, lopsided(z))
        ground = screening.background(P_b)

        def P(k):
            out = P_b - (density * levels.moving(k, nu)) @ density.conj().T
            out[-1, -1] -= k * k * a * 60.0
            return out

        full, got = average_in_full(screening, V_r, B, P), screening.correction(ground, nu, a)
        assert np.abs(got - full).max() < 1e-6 * np.abs(full).max()
        assert np.abs(got - screening.correction(ground, nu)).max() > 1e-2 * np.abs(full).max()
        V = V_r + (B * screening.kernel(0.15)) @ B.conj().T
        W = np.linalg.solve(np.eye(M) - V @ P(0.15), V)
        assert np.abs(screening.at(ground, 0.15, nu, a) - W).max() < 1e-10 * np.abs(W).max()
        change = {}
        for q in screening.used:
            k = screening.far.qnorm[q]
            V = V_r + (B * screening.kernel(k)) @ B.conj().T
            full_response = P(k) @ np.linalg.inv(np.eye(M) - V @ P(k))
            one = B[:, screening.zero]
            change[q] = (one.conj() @ full_response @ one).real * HEIGHT * screening.slab.head(k)
        assert np.allclose(screening.transitions(ground, nu, change), a, rtol=1e-6)
        found.append(got)
    assert np.abs(found[0] - found[1]).max() < 1e-6 * np.abs(found[0]).max()


@pytest.mark.parametrize('sides, mesh, estimate', [((8, 8), 4, True), ((8, 9), 4, True), ((8, 8), 2, True), (None, 2, False)])
def test_a_second_fit_or_none(sides, mesh, estimate):
    """A square cell compares one shell with two, a rectangular one, where one shell does not determine the fit, with a larger set.
    A mesh with a single set has no estimate, which no caller can take for zero."""
    if sides is None:
        cell = slab_cell(60.0, hexagonal=True)
    else:
        cell = gto.M(atom='He 0 0 0', a=np.diag([*sides, HEIGHT]), unit='B', basis={'default': [[0, [1.0, 1.0]]]}, dimension=2,
                     mesh=[5, 5, 61], verbose=0)
    B = on_the_line(cell, [(0.0, 0.8)])
    none = FermiSurfaceLevels(np.zeros((1, 0)), np.zeros(0), np.zeros(0), np.zeros(0), 0.0)
    screening = SlabMetalScreening(cell, cell.make_kpts([mesh, mesh, 1]), GZ, np.zeros((1, 1)), B, none, np.exp(-0.5 * (0.8 * GZ) ** 2))
    ground = screening.background(np.zeros((1, 1)))

    def response(b):
        return {q: response_of(screening, B, np.array([[-cell.vol / HEIGHT * k * k * (2.0 + b * k ** 4)]]), k)
                for q, k in ((q, screening.far.qnorm[q]) for q in screening.used)}

    a, other = screening.transitions(ground, 0.06, response(0.0))
    assert a == pytest.approx(2.0, rel=1e-6)
    if not estimate:
        assert other is None
        with pytest.raises(TypeError):
            screening.correction(ground, 0.06, other)
        return
    assert other == pytest.approx(2.0, rel=1e-6)
    a, other = screening.transitions(ground, 0.06, response(-2.0))
    print(f'{sides}, {mesh}x{mesh}: a that falls with k, {a:.4f} and {other:.4f} bohr')
    assert abs(a - other) > 1e-3


def test_kernel_at_every_momentum_of_the_rule():
    """The formula, also at momenta far outside the plane waves of the cell, and the average that the integrals hold."""
    cell = slab_cell(60.0)
    none = FermiSurfaceLevels(np.zeros((1, 0)), np.zeros(0), np.zeros(0), np.zeros(0), 0.0)
    screening = SlabMetalScreening(cell, cell.make_kpts([3, 3, 1]), GZ, np.zeros((1, 1)), np.zeros((1, len(GZ))), none, np.ones(len(GZ)))
    k = screening.slab.k[:, None]
    assert k.max() > 10.0 * np.pi / np.sqrt(60.0)
    want = 4.0 * np.pi / (k ** 2 + GZ ** 2) * (1.0 - np.cos(0.5 * HEIGHT * GZ) * np.exp(-0.5 * HEIGHT * k))
    assert np.allclose(screening.u, want, rtol=1e-7)
    assert np.allclose(screening.slab.w @ screening.u, screening.bare, rtol=1e-5)


def test_response_of_a_level_is_the_mean_over_directions():
    level = FermiSurfaceLevels(np.ones((1, 1)), np.array([1.7]), np.array([1.7]), np.array([0.81]), 0.5 * 1.7 * 0.81)
    angle = 2.0 * np.pi * (np.arange(400) + 0.5) / 400
    for k, nu in ((0.1, 0.06), (0.01, 0.06), (0.3, 0.02)):
        x = (0.9 * k * np.cos(angle)) ** 2
        assert level.moving(k, nu)[0] == pytest.approx(1.7 * np.mean(x / (nu ** 2 + x)), rel=1e-10)


def test_perfect_conductor_holds_the_image_charge():
    """Sheet at 0, charge at z0: {(2 pi/k)(1 - e^{-2 k z0})}_0 = 4 pi z0 - 18.07 z0^2/sqrt(N A) + ..., the sum of 1/|n|
    over a square lattice giving 4 pi 1.438. The sheet has a width, and so an interaction with itself that is smaller by 4 sqrt(pi) times it."""
    z0, narrow, n = 3.0, 0.35, 6
    cell = slab_cell(100.0)
    B = on_the_line(cell, [(0.0, narrow), (z0, narrow)])
    levels = FermiSurfaceLevels(np.array([[1.0], [0.0]]), np.array([1e6]), np.array([1e6]), np.array([1.0]), 5e5)
    screening = SlabMetalScreening(cell, cell.make_kpts([n, n, 1]), GZ, np.zeros((2, 2)), B, levels, np.exp(-0.5 * (narrow * GZ) ** 2))
    got = screening.correction(screening.background(np.zeros((2, 2))), 0.0)[1, 1].real * 100.0
    bare = screening.slab.constant * screening.slab.size
    series = 4.0 * np.pi * z0 - 18.07 * z0 ** 2 / 60.0 - 4.0 * np.sqrt(np.pi) * narrow
    print(f'W of the charge {bare + got:.3f}, series {series:.3f}, 4 pi z0 {4.0 * np.pi * z0:.3f} bohr^2 Ha')
    assert bare + got == pytest.approx(series, abs=0.6)


def test_sheet_with_a_gap_is_the_limit_of_an_insulator():
    """No levels, a polarizable sheet: `SlabHeadLimit.head`. The profile has a width, a point in that formula, so the
    two differ by (N A)^(-3/2) in a level, for 2 pi a small against the length of the supercell."""
    a, off = 0.3, []
    none = FermiSurfaceLevels(np.zeros((1, 0)), np.zeros(0), np.zeros(0), np.zeros(0), 0.0)
    for n in (3, 6):
        cell = slab_cell(60.0)
        kpts, B = cell.make_kpts([n, n, 1]), on_the_line(cell, [(0.0, 0.8)])
        screening = SlabMetalScreening(cell, kpts, GZ, np.zeros((1, 1)), B, none, np.exp(-0.5 * (0.8 * GZ) ** 2))
        got = screening.correction(screening.background(np.zeros((1, 1))), 0.06, a)[0, 0].real / n ** 2
        limit = SlabHeadLimit(cell, kpts, 1)
        coefficients = np.zeros((1 + len(limit.tensors), 1))
        coefficients[0] = a
        off.append(got - float(limit.head(coefficients)[0]))
    print('differences', off)
    assert abs(off[0]) < 3e-3 and 6.0 < off[0] / off[1] < 10.0


# ---- the film of free electrons

EDGE = 3.0 * np.pi / (8.0 * 0.925)                    # from the edge of the background to the wall, bohr
SPACING, DENSITY = 4.4187, 0.026771                   # of Al(111) layers, bohr, and of its electrons
NODE, WEIGHT = np.polynomial.legendre.leggauss(64)
THERMAL, WEIGHT = np.log((1.0 + NODE) / (1.0 - NODE)), 0.5 * WEIGHT


class Film:
    """Subbands sin(n pi z/D), density per area DENSITY * SPACING per layer. Fitting functions: cos(m pi z/D) between the walls,
    whose sums and differences are the products of two subbands, and two Gaussian probes: a charge 5 bohr outside the wall
    and, between the walls, the density of the Fermi surface."""

    def __init__(self, layers, area, nsub):
        self.area, self.D, self.n2, self.nsub = area, layers * SPACING + 2 * EDGE, layers * SPACING * DENSITY, nsub
        self.E = 0.5 * (np.arange(1, nsub + 1) * np.pi / self.D) ** 2
        self.mu = brentq(lambda mu: T / np.pi * np.logaddexp(0.0, (mu - self.E) / T).sum() - self.n2, -1.0, 3.0)
        m = np.arange(2 * nsub + 1)
        n1, n2 = np.meshgrid(m[1:nsub + 1], m[1:nsub + 1], indexing='ij')
        self.pair = np.zeros((nsub, nsub, len(m) + 1))
        i, j = n1 - 1, n2 - 1
        self.pair[i, j, np.abs(n1 - n2)] += 1.0 / self.D
        self.pair[i, j, n1 + n2] -= 1.0 / self.D
        edge = 0.5 * self.D
        q = m[:, None] * np.pi / self.D

        def exponential(p):                           # int over the film of e^{i p z}
            return self.D * np.sinc(p * edge / np.pi)

        waves = 0.5 * (np.exp(1j * q * edge) * exponential(q - GZ) + np.exp(-1j * q * edge) * exponential(-q - GZ))
        probe = np.exp(-1j * GZ * (edge + 5.0) - 0.5 * (0.7 * GZ) ** 2)
        self.B = np.concatenate([waves, probe[None]]) / np.sqrt(area * HEIGHT)
        self.p2 = np.maximum(2.0 * (self.mu + T * THERMAL - self.E[:, None]), 0.0)
        self.filled = (self.p2 > 0.0) @ WEIGHT
        self.own = self.pair[np.arange(nsub), np.arange(nsub)]
        self.outside = np.eye(len(m) + 1)[-1]
        self.surface = self.filled @ self.own / self.filled.sum()
        many = np.logaddexp(0.0, (self.mu - self.E) / T)
        self.profile = (many @ self.own / many.sum()) @ self.B * np.sqrt(area * HEIGHT)

    def matrix(self, response):
        """P (per cell) from the response per area of the ordered pairs of subbands."""
        return self.area * np.einsum('nm,nma,nmb->ab', response, self.pair, self.pair, optimize=True)

    def exact(self, k, nu):
        """c = E_n - E_m - k^2/2 + i nu: (2/pi) < c (1 - sqrt(1 - (p k/c)^2)) / k^2 >, the mean over -df/de."""
        c = (self.E[:, None] - self.E - 0.5 * k * k + 1j * nu)[..., None]
        y = self.p2[:, None] * k * k / c ** 2
        return self.matrix(2.0 / np.pi * ((c * y / (1.0 + np.sqrt(1.0 - y))).real @ WEIGHT) / k ** 2)

    def between(self, nu, many=None):
        """The pairs of different subbands at k = 0; many: electrons per area in each subband."""
        many = self.p2 @ WEIGHT / (2.0 * np.pi) if many is None else many
        gap = self.E[:, None] - self.E
        return self.matrix(2.0 * many[:, None] * gap / (nu ** 2 + gap ** 2 + 1e-300))

    def levels(self):
        """Levels of a converged sum over k: one for each subband and thermal node."""
        n, t = np.nonzero(self.p2 > 0.0)
        return FermiSurfaceLevels(self.own[n].T, self.area * WEIGHT[t] / np.pi, self.area * WEIGHT[t] / np.pi, self.p2[n, t], self.area * self.n2)


class MeshFilm(Film):
    """The same with every sum over k on an n x n hexagonal mesh of the cell."""

    def __init__(self, layers, area, nsub, cell, n):
        super().__init__(layers, area, nsub)
        b = cell.reciprocal_vectors()[:2, :2] / n
        i = np.arange(-6 * n, 6 * n + 1)
        self.k = (i[:, None, None] * b[0] + i[None, :, None] * b[1]).reshape(-1, 2)
        self.k = self.k[np.linalg.norm(self.k, axis=1) < 2.6]
        self.count = n * n * area
        kinetic = 0.5 * (self.k ** 2).sum(axis=1)

        def filling(mu):
            return 0.5 * (1.0 - np.tanh((kinetic[:, None] + self.E - mu) / (2.0 * T)))

        mu = brentq(lambda x: 2.0 * filling(x).sum() / self.count - self.n2, -1.0, 3.0)
        self.f, self.kinetic = filling(mu), kinetic
        self.many = 2.0 * self.f.sum(axis=0) / self.count

    def levels(self, scaled=True):
        g = 2.0 * self.f * (1.0 - self.f) / T / n_cells(self)
        k, n = np.nonzero(g > 1e-8 * g.max())
        speed2 = 2.0 * self.kinetic[k]
        weight = self.area * self.n2 if scaled else 0.5 * g[k, n] @ speed2
        return FermiSurfaceLevels(self.own[n].T, g[k, n], g[k, n], speed2, weight)

    def at_transfer(self, q, nu):
        shifted = 0.5 * ((self.k + q[:2]) ** 2).sum(axis=1)
        out = np.zeros((self.nsub, self.nsub))
        for n in np.flatnonzero(self.many > 1e-12):
            gap = (self.kinetic + self.E[n])[:, None] - shifted[:, None] - self.E
            out[n] = 4.0 / self.count * (self.f[:, n] @ (gap / (nu ** 2 + gap ** 2 + 1e-300)))
        return self.matrix(out)


def n_cells(film):
    return film.count / film.area


def response_at(screening, film, P, k):
    return response_of(screening, film.B, P, k)


def response_of(screening, B, P, k):
    """eps^-1_00 - 1 at the momentum k for the polarizability P."""
    u = screening.kernel(k)
    p = B.conj().T @ P @ B
    return np.linalg.solve(np.eye(len(u)) - p * u, p)[screening.zero, screening.zero].real * HEIGHT * screening.slab.head(k)


def exact_average(film, screening, nu):
    """{W}_0 - V_0 with the polarizability of the converged film at every momentum."""
    return average_in_full(screening, np.zeros((len(film.B),) * 2), film.B, lambda k: Film.exact(film, k, nu))


def per_level(film, screening, off):
    """eV per level: half of a difference of W over the number of k-points, for the charge outside and that at the Fermi surface."""
    return np.array([x @ off.real @ x for x in (film.outside, film.surface)]) * 0.5 * HARTREE_TO_EV * film.area / screening.slab.size


@pytest.mark.parametrize('layers', [1, 2])
def test_film_against_its_exact_response(layers):
    cell = slab_cell(101.4)
    film = Film(layers, 101.4, 5 + 3 * layers)
    screening = SlabMetalScreening(cell, cell.make_kpts([3, 3, 1]), GZ, np.zeros((len(film.B),) * 2), film.B, film.levels(), film.profile)
    for m in (0, 1, 2, 4):
        nu = 2.0 * np.pi * T * m
        off = per_level(film, screening, screening.correction(screening.background(film.between(nu)), nu) - exact_average(film, screening, nu))
        print(f'{layers} layers, nu {nu:.4f} Ha: outside {off[0]:+.5f}, Fermi surface {off[1]:+.5f} eV per level')
        assert np.abs(off).max() < 2e-3


@pytest.mark.parametrize('mesh, bar, bar_fitted', [(4, 0.02, 0.08), (8, 2e-3, 0.01)])
def test_film_on_a_coarse_mesh(mesh, bar, bar_fitted):
    """Two layers, with the Drude weight of all electrons and with that of the levels; and with a fitted to the transfers, where it is
    zero in truth: what comes out is the noise of the mesh."""
    area = 25.363
    cell = slab_cell(area, hexagonal=True)
    film, made = MeshFilm(2, area, 9, cell, mesh), {}
    for scaled in (True, False):
        made[scaled] = SlabMetalScreening(cell, cell.make_kpts([mesh, mesh, 1]), GZ, np.zeros((len(film.B),) * 2), film.B,
                                          film.levels(scaled), film.profile)
    screening = made[True]
    print(f'{mesh}x{mesh}: Drude weight of the levels over that of all electrons {1.0 / screening.levels.scale:.2f}')
    for m in (0, 1, 4):
        nu = 2.0 * np.pi * T * m
        ground, exact = screening.background(film.between(nu, film.many)), exact_average(film, screening, nu)
        plain = screening.correction(ground, nu)
        off = per_level(film, screening, plain - exact)
        print(f'  nu {nu:.4f} Ha: outside {off[0]:+.4f}, Fermi surface {off[1]:+.4f} eV per level')
        assert np.abs(off).max() < (bar if m else 0.01)
        if m == 0:
            continue
        other = made[False]
        unscaled = per_level(film, screening, other.correction(ground, nu) - exact)
        change = {q: response_at(screening, film, film.at_transfer(screening.far.qvec[q], nu), screening.far.qnorm[q])
                  for q in screening.used}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a, a1 = screening.transitions(ground, nu, change)
        two, one = (screening.correction(ground, nu, x) if x else plain for x in (a, a1))
        fitted, spread = (per_level(film, screening, x) for x in (two - exact, two - one))
        print(f'    levels alone {unscaled[0]:+.4f}, {unscaled[1]:+.4f}; a = {a:.2f} ({a1:.2f}) bohr {fitted[0]:+.4f}, {fitted[1]:+.4f}, '
              f'two shells less one {spread[0]:+.4f}, {spread[1]:+.4f}')
        assert np.abs(unscaled).max() > 0.02 and np.abs(unscaled).max() > 4.0 * np.abs(off).max()
        assert np.abs(fitted).max() < bar_fitted


def test_a_mesh_that_misses_the_fermi_surface():
    cell, flags = slab_cell(60.0), []
    kpts, B = cell.make_kpts([3, 3, 1]), on_the_line(cell, [(0.0, 0.8)])
    profile = np.exp(-0.5 * (0.8 * GZ) ** 2)

    def made(speed2, drude, g=1.0):
        return SlabMetalScreening(cell, kpts, GZ, np.zeros((1, 1)), B,
                                  FermiSurfaceLevels(np.ones((1, 1)), np.array([g]), np.array([g]), np.array([speed2]), drude), profile)

    with collecting(flags), pytest.warns(RuntimeWarning):
        made(1.0, 100.0, 50.0)
    assert [x['flag'] for x in flags] == ['pbc_slab_drude_weight']
    with pytest.raises(RuntimeError, match='no moving level'):
        made(0.0, 2.0)
    screening = made(1.0, 0.5)
    ground, nu = screening.background(np.zeros((1, 1))), 0.06
    q = screening.used

    def response(P):
        return {i: response_of(screening, B, P(screening.far.qnorm[i]), screening.far.qnorm[i]) for i in q}

    del flags[:]
    with collecting(flags):
        own = screening.transitions(ground, nu, response(lambda k: -np.diag(screening.levels.moving(k, nu))))
        more = screening.transitions(ground, nu, response(lambda k: -np.diag(screening.levels.moving(k, nu)) - 2.0 * 60.0 * k * k))
    assert flags == [] and np.allclose(own, 0.0, atol=1e-6) and np.allclose(more, 2.0, rtol=1e-6)
    with collecting(flags), pytest.warns(RuntimeWarning):
        less = screening.transitions(ground, nu, response(lambda k: -0.5 * np.diag(screening.levels.moving(k, nu))))
        screening.flag_negative()
    assert less == (0.0, 0.0) and [x['flag'] for x in flags] == ['pbc_slab_transitions_negative']


def test_the_static_response_fits_that_at_small_frequencies():
    """One level whose static response is a share of that at every other frequency. Without the check the constant 2 pi/k stays in W at zero
    frequency alone, and the only sign of it is a pole in the self-energy."""
    cell = slab_cell(60.0)
    kpts, B, g = cell.make_kpts([3, 3, 1]), on_the_line(cell, [(0.0, 0.8)]), 50.0

    def made(share):
        levels = FermiSurfaceLevels(np.ones((1, 1)), np.array([g]), np.array([share * g]), np.array([1.0]), 0.5 * g)
        return SlabMetalScreening(cell, kpts, GZ, np.zeros((1, 1)), B, levels, np.exp(-0.5 * (0.8 * GZ) ** 2))

    flags = []
    with collecting(flags):
        whole = made(1.0)
    assert flags == [] and whole.constant_left() == 0.0
    with collecting(flags), pytest.warns(RuntimeWarning, match='finer k-mesh or a wider smearing'):
        tenth = made(0.1)
    assert [x['flag'] for x in flags] == ['pbc_slab_static_screening']
    for share in (0.0, 0.02):                          # nothing, and a little, which is no better
        with pytest.raises(RuntimeError, match='finer k-mesh or a wider smearing'):
            made(share)
    static = [x.correction(x.background(np.zeros((1, 1))), 0.0)[0, 0].real for x in (tenth, whole)]
    constant = tenth.slab.constant * tenth.slab.size / 60.0
    print(f'left of the constant with a tenth of the response: {tenth.constant_left():.4f}')
    # a sheet that conducts perfectly at small frequencies: 1 - (s/R) ln(1 + R/s), s = 2 pi g/A, over a disc of the area of the cell of q = 0
    s, R = 2.0 * np.pi * 0.1 * g / 60.0, 2.0 * np.sqrt(np.pi / 540.0)
    assert tenth.constant_left() == pytest.approx(1.0 - s / R * np.log(1.0 + R / s), abs=0.04)
    assert tenth.constant_left() == pytest.approx((static[0] - static[1]) / constant, rel=1e-6)


def test_the_static_check_with_levels_that_polarize_the_cell():
    """`constant_left` for two levels of different density, a Drude weight that is not theirs and an interaction with G_par != 0, against
    `correction` with the one and with the other response, which full matrices confirm. Red without `levels.scale` in the limit, without
    `ground.to_levels` in what the levels feel, or without `ground.m` in their response."""
    cell = slab_cell(60.0)
    kpts, B = cell.make_kpts([3, 3, 1]), on_the_line(cell, [(0.0, 0.8), (3.0, 1.1)])
    V_r = np.array([[0.5, 0.1], [0.1, 0.3]])
    density, g, speed2 = np.array([[0.8, 0.3], [0.2, 0.7]]), np.array([30.0, 20.0]), np.array([0.8, 0.3])
    c = 1.7
    levels = FermiSurfaceLevels(density, g, np.array([6.0, 9.0]), speed2, c * 0.5 * float(g @ speed2))
    profile = np.exp(-0.5 * (0.8 * GZ) ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        static, limit = (SlabMetalScreening(cell, kpts, GZ, V_r, B, x, profile) for x in (levels, replace(levels, static=c * g)))
    nothing = np.zeros((2, 2))
    change = static.correction(static.background(nothing), 0.0) - limit.correction(limit.background(nothing), 0.0)
    charge = density @ (g * speed2) / (g @ speed2)          # one electron: so are the columns of `density`
    want = float((charge @ change @ charge).real) / (static.slab.constant * static.slab.size / 60.0)
    print(f'left of the constant: {static.constant_left():.5f}, from the two averages {want:.5f}')
    assert want > 0.01 and static.constant_left() == pytest.approx(want, rel=1e-6)
    assert abs(limit.constant_left()) < 1e-10


def test_a_mesh_with_the_tail_of_a_level_alone_is_refused():
    """The mesh that the check is for: at 5.5 widths a level has some response, none at zero frequency, and the Drude weight of the slab is
    hundreds of times its own. Without `levels.scale` in the limit both sides screen next to nothing, and the mesh would be flagged only."""
    cell, g = slab_cell(60.0), 0.07
    levels = FermiSurfaceLevels(np.ones((1, 1)), np.array([g]), np.zeros(1), np.array([1.0]), 25.0)
    assert levels.scale > 700.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                    # the Drude weight is flagged as well
        with pytest.raises(RuntimeError, match='finer k-mesh or a wider smearing'):
            SlabMetalScreening(cell, cell.make_kpts([3, 3, 1]), GZ, np.zeros((1, 1)), on_the_line(cell, [(0.0, 0.8)]), levels,
                               np.exp(-0.5 * (0.8 * GZ) ** 2))


def test_a_mesh_without_any_level_at_the_fermi_level():
    none = np.zeros(0)
    with pytest.raises(RuntimeError, match='no moving level'):
        FermiSurfaceLevels(np.zeros((1, 0)), none, none, none, 2.0).scale
    assert FermiSurfaceLevels(np.zeros((1, 0)), none, none, none, 0.0).scale == 1.0


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v', '-s']))
