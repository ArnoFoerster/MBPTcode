"""The fold of the electron-hole pairs into a set of diabats as a function of
energy: level shifts and decay rates where the pairs form a continuum.

`src.fragments.partition` eliminates Q, every pair but the diabats P, at one
real energy Omega_0 below all of Q. That is the fold to use wherever such an
energy exists. For a molecule on a metal it does not: the pairs of the metal
start near zero energy, some of them lies arbitrarily close to any Omega_0,
and the static sum over them never settles as the k-mesh is refined. The same
elimination at a complex energy z does settle,

    A(z) = K_PP - K_PQ (K_QQ - z S_QQ)^-1 K_QP ,

and one matrix function, the spectral density of the coupling, holds all of
it. In the Tamm-Dancoff approximation (S = 1), with w_nu and |nu> the
eigenpairs of K_QQ and V_nu,a = <nu|K|p_a>,

    J_ab(w) = Sum_nu V_nu,a^* V_nu,b delta(w - w_nu) ,
    A(Omega + i0) = K_PP + P.V. Int dw J(w) / (Omega - w) - i pi J(Omega) .

The real part shifts and couples the diabats, also through the pairs of Q; the
imaginary part is their decay, in lowest order with the rate
2 pi J_aa(Omega_a) / hbar. J is Hermitian and positive semidefinite, and its
integral needs no fold: Int J dw = (K^2)_PP - (K_PP)^2.

FULL BSE. With S = diag(1, -1) and K positive definite the poles stay real.
Those at negative energy enter with a minus sign, so J is not positive there,
and the integral is P^+ K S K P - (K_PP)^2.

ONE KRYLOV RUN (`coupling_spectrum`). A block-Lanczos run from the vectors
K_QP p, its vectors kept orthogonal, turns Q into a few hundred Ritz pairs.
They give A(z) at every energy, J with any broadening and all moments. The run
stops when A(Omega + i eta) no longer changes on the energies asked for
(and, in `spectral_fold`, at the levels of the diabats): the
smaller eta, the longer the run. The full BSE runs with S^-1 K in the inner
product of K, in which it is self-adjoint; the weight of a Ritz pair at theta
is then 1 / theta, which carries the minus sign above.

FAR AND NEAR PAIRS (`split`). A smooth window f(w), 1 for 0 < w < W_c, falling
to 0 over an edge above W_c, and 0 for w <= 0, divides J into f J + (1 - f) J.
The far pairs vary slowly over the diabats' range, so their value and slope at
Omega_0 are enough:

    A_F  = K_PP + Int dw (1 - f) J / (Omega_0 - w) ,
    A_F' = -Int dw (1 - f) J / (Omega_0 - w)^2 ,      Z = (1 - A_F')^-1 ,
    H    = Z^1/2 (A_F - Omega_0 A_F') Z^1/2 ,
    J_model(w) = Z^1/2 f(w) J(w) Z^1/2 ,

and the propagator of the diabats is

    G_PP(z) = Z^1/2 [z - H - Int dw J_model(w) / (z - w)]^-1 Z^1/2 .

No pair is left out: the near ones are J_model. H alone depends on W_c; G_PP
does not, up to the error of the linear expansion of the far part. With the
whole window below Q, J_model = 0 and A_F, A_F' are A_eff and dA_eff/dOmega of
the static fold.

BROADENING. On a finite mesh J is a set of spikes, read with a broadening eta
that must exceed the spacing of the pairs that couple. Refine the mesh at a
fixed eta first, then lower eta. The far part is never broadened.

TWO CHECKS stand in the place of the static fold's guard (`split`): every
diabat that couples to far pairs has to lie inside the window, an edge or more
below W_c, and J at the diabats must not change when eta is doubled.

Reads of the operator only `apply`, `metric`, `tda`, `dim` and `omega` of the
`SinglesOperator` protocol (`src.fragments.partition`). The diabats are given
as vectors in the operator's own basis, of any origin.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

from src.Base.numerics.constants import (SPECTRAL_FOLD_BROADENING_BAR,
                                         SPECTRAL_FOLD_CHECK_GROWTH,
                                         SPECTRAL_FOLD_CONV_TOL,
                                         SPECTRAL_FOLD_DEPENDENT_TOL,
                                         SPECTRAL_FOLD_FIRST_CHECK,
                                         SPECTRAL_FOLD_MAX_BLOCKS,
                                         SPECTRAL_FOLD_NORM_TOL,
                                         SPECTRAL_FOLD_SAME_DIABAT)
from src.Base.utils.linear_algebra.krylov import root_driven_solve
from src.Base.utils.parallel.mpi_grid import lockstep
from src.fragments.partition import DiabatProjector, flag_numerics


@dataclass
class PoleSum:
    """J(w) = Sum_k s_k a_k^+ a_k delta(w - w_k), a_k the k-th row of
    `amplitudes`."""
    poles: np.ndarray              # (m,) w_k, Hartree
    amplitudes: np.ndarray         # (m, n_p) <k|K|p_a>, Hartree
    signs: np.ndarray              # (m,) +1, or -1 at a negative energy of the full BSE

    def weighted(self, factors):
        """(..., n_p, n_p) Int dw g(w) J(w) for `factors` (..., m), g at the
        poles."""
        left = self.amplitudes.conj().T * (np.asarray(factors)
                                           * self.signs)[..., None, :]
        return left @ self.amplitudes

    def moment(self, n):
        """Int dw w^n J(w)."""
        return self.weighted(self.poles ** n)

    def transform(self, z):
        """Int dw J(w) / (z - w) at the complex energies z, any shape."""
        return self.weighted(1.0 / (np.asarray(z)[..., None] - self.poles))

    def density(self, energies, eta):
        """J at real `energies`, each pole a Lorentzian of half width eta: the
        anti-Hermitian part of `transform` at energies + i eta over -pi."""
        off = np.asarray(energies, float)[..., None] - self.poles
        return self.weighted(eta / np.pi / (off ** 2 + eta ** 2))


@dataclass
class CouplingSpectrum:
    """A(z) of the diabats and what it is made of."""
    k_pp: np.ndarray               # (n_p, n_p) P block of K
    coupling: PoleSum              # J
    eta: float                     # the broadening the run was converged for, Hartree
    settled: np.ndarray            # the energies A(Omega + i eta) was converged at, Hartree
    vectors: int                   # length of the Krylov basis
    complete: bool                 # the basis spans all that couples: exact
    change: float                  # last change of A(z) on the grid, Hartree
    coarser: PoleSum = None        # J at the check before the last
    flags: dict = field(default_factory=dict)

    def effective(self, z):
        """(..., n_p, n_p) A(z) at complex energies z off the real axis (or
        real ones away from Q)."""
        return self.k_pp + self.coupling.transform(z)


@dataclass
class SpectralFold:
    """Diabats with all pairs folded in: H and J_model together."""
    omega0: float
    cutoff: float                  # W_c, where the window starts to fall
    edge: float                    # width over which it falls to zero
    eta: float
    far: np.ndarray                # A_F(Omega_0)
    slope: np.ndarray              # A_F'(Omega_0)
    z_half: np.ndarray             # Z^1/2
    h: np.ndarray
    model: PoleSum                 # J_model
    levels: np.ndarray             # (n_p,) eigenvalues of h, the diabats' energies
    broadening_change: list        # of J at each level when eta is doubled, relative;
                                   # None: no pairs at its energy
    spectrum: CouplingSpectrum
    flags: dict = field(default_factory=dict)

    @property
    def z(self):
        """Z = (1 - A_F')^-1."""
        return self.z_half @ self.z_half

    def propagator(self, z):
        """(..., n_p, n_p) G_PP at the complex energies z."""
        z = np.asarray(z)
        inner = (z[..., None, None] * np.eye(len(self.h)) - self.h
                 - self.model.transform(z))
        return self.z_half @ np.linalg.inv(inner) @ self.z_half


def window(w, cutoff, edge):
    """f(w): 1 for 0 < w <= cutoff, 0 for w <= 0 and from cutoff + edge on,
    with all derivatives continuous over the edge."""
    w = np.asarray(w, float)
    x = (w - cutoff) / edge
    f = np.where(x <= 0.0, 1.0, 0.0)
    falling = (x > 0.0) & (x < 1.0)
    f[falling] = expit(1.0 / x[falling] - 1.0 / (1.0 - x[falling]))
    f[w <= 0.0] = 0.0
    return f


def _check_window(omega0, cutoff, edge, eta):
    if not (omega0 > 0.0 and edge > 0.0 and eta > 0.0):
        raise ValueError(f'omega0 = {omega0!r}, edge = {edge!r}, eta = '
                         f'{eta!r} Ha: all three must be positive')
    if not cutoff > omega0:
        raise ValueError(f'the window ends at {cutoff!r} Ha, not above '
                         f'Omega_0 = {omega0!r} Ha: pairs at the diabats '
                         f'would be expanded around Omega_0')


def _far_part(k_pp, coupling, omega0, cutoff, edge):
    """(A_F, A_F') at Omega_0, without broadening."""
    far = 1.0 - window(coupling.poles, cutoff, edge)
    at = np.flatnonzero(far)                      # none of them at Omega_0
    value, slope = np.zeros((2, len(far)))
    value[at] = far[at] / (omega0 - coupling.poles[at])
    slope[at] = -far[at] / (omega0 - coupling.poles[at]) ** 2
    return k_pp + coupling.weighted(value), coupling.weighted(slope)


def _diabats(far, slope, omega0):
    """(Z^1/2, H, its eigenvalues, its eigenvectors) of the far part; None where
    1 - A_F' is not positive."""
    w, u = np.linalg.eigh(np.eye(len(far)) - slope)
    if not w[0] > 0.0:
        return None
    z_half = (u / np.sqrt(w)) @ u.conj().T
    h = z_half @ (far - omega0 * slope) @ z_half
    h = 0.5 * (h + h.conj().T)
    return z_half, h, *np.linalg.eigh(h)


def _around(levels, eta):
    """The energies J is read at: each level and eta to either side."""
    return np.add.outer(levels, eta * np.array([-1.0, 0.0, 1.0])).ravel()


def _couples(weight, poles, energy, eta):
    """Whether pairs at `poles` with squared couplings `weight` move A or J at
    `energy` by more than SPECTRAL_FOLD_CONV_TOL."""
    return bool(np.sum(weight / np.hypot(energy - poles, eta))
                > SPECTRAL_FOLD_CONV_TOL)


def _pairs_at(j, energy, eta):
    """Whether J has pairs at `energy`: ones that couple on both sides of it, or
    within eta. Otherwise J there is the tail that the broadening gives to
    pairs further up or down."""
    weight = np.sum(np.abs(j.amplitudes) ** 2, axis=1)
    below, above = j.poles <= energy + eta, j.poles >= energy - eta
    return (_couples(weight * below, j.poles, energy, eta)
            and _couples(weight * above, j.poles, energy, eta))


def _broadening_change(j, energy, eta):
    """The largest relative change of the matrix J (Frobenius norm) at `energy`
    and eta to either side of it when eta is doubled."""
    at = _around([energy], eta)
    once, twice = j.density(at, eta), j.density(at, 2.0 * eta)
    return float((np.linalg.norm(twice - once, axis=(1, 2))
                  / np.linalg.norm(once, axis=(1, 2))).max())


class _Columns:
    """A (rows, n) array that grows by columns, real until a complex block
    comes in."""

    def __init__(self, rows):
        self._store, self.n = np.zeros((rows, 0)), 0

    @property
    def array(self):
        return self._store[:, :self.n]

    def append(self, block):
        n = self.n + block.shape[1]
        kind = np.result_type(self._store, block)
        if n > self._store.shape[1] or kind != self._store.dtype:
            grown = np.zeros((len(block), max(n, 2 * self.n)), kind, order='F')
            grown[:, :self.n] = self.array
            self._store = grown
        self._store[:, self.n:n] = block
        self.n = n


def _orthonormal(x, dual, basis, basis_dual, scale):
    """(q, G q): an orthonormal basis, in the inner product G, of the columns
    x given with dual = G x, both already orthogonal to `basis`. Columns are
    taken by size over `scale`, their size before `basis` was projected out,
    and what is left below SPECTRAL_FOLD_DEPENDENT_TOL of it is dropped as
    linearly dependent."""
    x, dual = x.copy(), dual.copy()
    q, dq = _Columns(len(x)), _Columns(len(x))
    left = np.arange(x.shape[1])
    while left.size:
        square = np.einsum('ij,ij->j', dual[:, left].conj(), x[:, left]).real
        floor = SPECTRAL_FOLD_DEPENDENT_TOL * scale[left]
        if (square < -floor ** 2).any():
            raise ValueError('K is not positive definite on the complement of '
                             'the diabats: the full BSE has no real spectrum '
                             'to fold there (use the Tamm-Dancoff one)')
        size = np.sqrt(np.maximum(square, 0.0))
        best = int(np.argmax(size / np.where(floor > 0.0, floor, 1.0)))
        if size[best] <= floor[best]:
            break
        j, left = left[best], np.delete(left, best)
        one, done = x[:, [j]] / size[best], dual[:, [j]] / size[best]
        # a column that was nearly dependent has lost digits: once more
        for b, db in ((basis, basis_dual), (q, dq)):
            c = db.array.conj().T @ one
            one, done = one - b.array @ c, done - db.array @ c
        norm = np.sqrt(np.vdot(done, one).real)
        one, done = one / norm, done / norm
        c = done.conj().T @ x[:, left]
        x[:, left] -= one @ c
        dual[:, left] -= done @ c
        q.append(one)
        dq.append(done)
    return q.array, dq.array


def _block_lanczos(k_q, project, rhs, metric, tda, measures, say):
    """(PoleSum, the one at the check before, vectors, complete, change) of
    rhs^+ (K_QQ - z S_QQ)^-1 rhs, `k_q` the action of K_QQ, `project` the
    projector on Q and rhs = K_QP p.

    Tamm-Dancoff: K_QQ itself, G = 1. Full BSE: M = S^-1 K_QQ from S^-1 rhs
    with G = K_QQ. The projected matrix is taken from the full projection on
    all earlier vectors, not from the three-term recursion. Each new vector is
    projected on Q as well: the diabats are eigenvectors of K_QQ at zero, and
    where zero lies outside the pairs the recursion amplifies what rounding
    leaves of them from block to block, until they enter the basis as pairs at
    zero energy.

    measures: PoleSum -> arrays (Hartree); the run ends when none of their
    elements moves by more than SPECTRAL_FOLD_CONV_TOL between two checks, the
    basis SPECTRAL_FOLD_CHECK_GROWTH times longer at each.
    """
    def dual(x):
        return x if tda else k_q(x)

    n_p = rhs.shape[1]
    v = _Columns(len(rhs))
    d = v if tda else _Columns(len(rhs))
    start = rhs if tda else metric[:, None] * rhs
    start_dual = dual(start)
    scale = np.sqrt(np.abs(np.einsum('ij,ij->j', start_dual.conj(), start)))
    new, new_dual = _orthonormal(start, start_dual, v, d, scale)
    first = new_dual.conj().T @ start             # the start block in the basis
    n_first, projected = len(first), []

    def ritz():
        t = np.zeros((v.n, v.n), np.result_type(*projected))
        at = 0
        for c in projected:
            t[:len(c), at:at + c.shape[1]] = c
            at += c.shape[1]
        w, s = np.linalg.eigh(t, UPLO='U')
        amplitudes = s[:n_first].conj().T @ first
        if tda:
            return PoleSum(w, amplitudes, np.ones(len(w)))
        return PoleSum(w, amplitudes / np.sqrt(np.abs(w))[:, None], np.sign(w))

    if not n_first:                               # nothing couples
        none = PoleSum(np.zeros(0), np.zeros((0, n_p), first.dtype), np.zeros(0))
        return none, None, 0, True, 0.0
    before, seen, change = None, None, np.inf
    check_at = SPECTRAL_FOLD_FIRST_CHECK * n_first
    while True:
        v.append(new)
        if not tda:
            d.append(new_dual)
        x = k_q(new) if tda else metric[:, None] * new_dual
        c = d.array.conj().T @ x
        projected.append(c)
        full = v.n >= SPECTRAL_FOLD_MAX_BLOCKS * n_first
        if v.n >= check_at or full:
            now = ritz()
            values = [np.asarray(m) for m in measures(now)]
            if seen is not None:
                change = max(float(np.abs(a - b).max())
                             for a, b in zip(values, seen))
            say(f'coupling spectrum: {v.n} vectors, change {change:.1e} Ha')
            if change <= SPECTRAL_FOLD_CONV_TOL or full:
                return now, before, v.n, False, change
            before, seen = now, values
            check_at = int(np.ceil(SPECTRAL_FOLD_CHECK_GROWTH * v.n))
        x = x - v.array @ c
        x = x - v.array @ (d.array.conj().T @ x)
        x = project(x)
        x_dual = dual(x)
        rest = np.einsum('ij,ij->j', x_dual.conj(), x).real
        scale = np.sqrt(np.sum(np.abs(c) ** 2, axis=0) + np.maximum(rest, 0.0))
        new, new_dual = _orthonormal(x, x_dual, v, d, scale)
        if not new.shape[1]:
            say(f'coupling spectrum: {v.n} vectors span all that couples')
            return ritz(), None, v.n, True, 0.0


def coupling_spectrum(operator, p, energies, eta, measures=None, progress=None):
    """The `CouplingSpectrum` of the diabats `p`, converged for
    A(Omega + i eta) at Omega in `energies`.

    operator: a `SinglesOperator` (`src.fragments.partition`) with K
              independent of energy; p: (dim, n_p), P^+ S P = 1, in the basis
              `operator.apply` acts in, real or complex.
    energies: (n,) Hartree; eta: the smallest broadening A and J will be read
              with, Hartree.
    measures: what else has to settle before the run stops, a function of
              (K_PP, PoleSum) returning further energies for A(Omega + i eta)
              and a list of further arrays in Hartree; both keep their shapes.
    progress: a callable taking one string.

    A run that reaches SPECTRAL_FOLD_MAX_BLOCKS blocks first keeps its last
    Ritz pairs and is flagged 'coupling_spectrum_not_converged'.
    """
    say = progress if progress is not None else (lambda msg: None)
    if operator.omega is not None:
        raise ValueError('the operator is a K(Omega) taken at one energy; the '
                         'fold as a function of energy needs a K that does '
                         'not depend on it')
    if not eta > 0.0:
        raise ValueError(f'eta = {eta!r} Ha: the broadening must be positive')
    p = lockstep(np.ascontiguousarray(p), check=True)
    if p.ndim != 2 or len(p) != operator.dim:
        raise ValueError(f'diabats of shape {p.shape} for an operator of '
                         f'{operator.dim} rows')
    metric = np.asarray(operator.metric, float)
    space = DiabatProjector(p, metric)
    off = float(np.abs(p.conj().T @ space.sp - np.eye(p.shape[1])).max())
    if off > SPECTRAL_FOLD_NORM_TOL:
        raise ValueError(f'the diabats are not orthonormal in the metric: '
                         f'P^+ S P is off the unit matrix by {off:.1e}')
    energies = np.atleast_1d(np.asarray(energies, float))

    def solve(act):
        def k(x):
            # an operator takes real vectors
            if np.iscomplexobj(x):
                return act(x.real) + 1j * act(x.imag)
            return act(x)
        kp = k(p)
        k_pp = p.conj().T @ kp
        k_pp = 0.5 * (k_pp + k_pp.conj().T)

        settled = [energies]

        def settling(coupling):
            further, arrays = (([], []) if measures is None
                               else measures(k_pp, coupling))
            settled[0] = np.concatenate([energies, further])
            return [coupling.transform(settled[0] + 1j * eta), *arrays]
        run = _block_lanczos(
            lambda x: space.project_t(k(space.project(x))), space.project,
            space.project_t(kp), metric, operator.tda, settling, say)
        return k_pp, settled[0], *run
    k_pp, settled, coupling, coarser, vectors, complete, change = (
        root_driven_solve(solve, operator.apply, operator.dim))
    flags = {}
    if not (complete or change <= SPECTRAL_FOLD_CONV_TOL):
        flag_numerics(flags, 'coupling_spectrum_not_converged',
                      f'coupling spectrum: A(Omega + i eta) or the far part '
                      f'still moves by {change:.1e} Ha after {vectors} Krylov '
                      f'vectors; the last Ritz pairs are kept', change=change,
                      vectors=vectors)
    return CouplingSpectrum(k_pp=k_pp, coupling=coupling, eta=float(eta),
                            settled=settled, vectors=vectors, complete=complete, change=change,
                            coarser=coarser, flags=flags)


def split(spectrum, omega0, cutoff, edge, eta, progress=print):
    """The `SpectralFold` of `spectrum` with the far pairs taken at Omega_0 and
    the window (`cutoff`, `edge`), Hartree.

    In the place of the static fold's guard stand two checks, told to
    `progress` and kept in the record. Both look at every diabat, by the
    eigenvalues of H (`levels`):

    - the window: a level at or above W_c that couples to pairs there is flagged
      'diabat_outside_window' (or one not above zero that couples to pairs
      there), since J_model holds no pairs at its energy, so its decay is
      missing and its shift is wrong. A level, or Omega_0, closer than one edge
      to W_c or to zero is flagged 'window_close_to_diabats' where it couples to
      pairs beyond that end, since the far part is expanded to first order
      around Omega_0;
    - the broadening: J_model at eta against J_model at 2 eta, at each level and
      eta to either side (`_broadening_change`). A change above
      SPECTRAL_FOLD_BROADENING_BAR is flagged 'broadening_not_converged': the
      mesh is too coarse for this eta, or J has structure narrower than it.
      Tested are the whole matrix and the block of the level alone, which a
      strongly coupled diabat beside it would hide. The whole matrix also holds
      the coupling of two diabats through common pairs; where its sign varies
      from pair to pair it needs a larger eta than the rates. Levels within
      SPECTRAL_FOLD_SAME_DIABAT are one block, so that the choice of vectors
      among them does not matter. Where all coupled pairs lie on one side of
      the level and further than eta, J is the tail of the broadening; that is
      said, and is no flag.

    A `spectrum` can be split with another window, Omega_0 or eta than its run
    was made for. What the run had not settled is flagged: the far part
    'far_part_not_converged'; A at the levels, compared between the last two
    checks of the run, 'density_not_settled'; and an eta below that of the run
    'broadening_below_krylov_run', since J away from the levels may then show
    the Ritz pairs of the unfinished run. While J at the levels is not settled
    the broadening is not judged: `coupling_spectrum` has to be run again with
    these levels among its energies.
    """
    _check_window(omega0, cutoff, edge, eta)

    def solve(_):
        coupling = spectrum.coupling
        far, slope = _far_part(spectrum.k_pp, coupling, omega0, cutoff, edge)
        moved = 0.0
        if spectrum.coarser is not None:
            far_0, slope_0 = _far_part(spectrum.k_pp, spectrum.coarser, omega0,
                                       cutoff, edge)
            moved = max(float(np.abs(far - far_0).max()),
                        (cutoff - omega0) * float(np.abs(slope - slope_0).max()))
        dressed = _diabats(far, slope, omega0)
        if dressed is None:
            raise ValueError('1 - A_F\' is not positive: the pairs at negative '
                             'energy outweigh the others, and the diabats '
                             'have no positive weight Z')
        z_half, h, levels, states = dressed
        # how far A at the levels moved between the last two checks of the run
        z = _around(levels, eta) + 1j * eta
        drift = (0.0 if spectrum.complete else
                 np.inf if spectrum.coarser is None else
                 float(np.abs(coupling.transform(z)
                              - spectrum.coarser.transform(z)).max()))
        near = window(coupling.poles, cutoff, edge)
        at = np.flatnonzero(near)
        model = PoleSum(coupling.poles[at], np.sqrt(near[at])[:, None]
                        * (coupling.amplitudes[at] @ z_half), coupling.signs[at])
        far_weight = 1.0 - near
        scaled = coupling.amplitudes @ z_half
        # (energy, whether it couples to pairs above W_c, to pairs below zero)
        total = far_weight * np.sum(np.abs(scaled) ** 2, axis=1)
        above, below = coupling.poles > cutoff, coupling.poles <= 0.0
        reach = [(omega0, _couples(total * above, coupling.poles, omega0, eta),
                  _couples(total * below, coupling.poles, omega0, eta))]
        change = []
        first = 0
        while first < len(levels):
            last = int(np.searchsorted(
                levels, levels[first] + SPECTRAL_FOLD_SAME_DIABAT, 'right'))
            own, e = states[:, first:last], float(np.mean(levels[first:last]))
            weight = far_weight * np.sum(np.abs(scaled @ own) ** 2, axis=1)
            reach.append((e, _couples(weight * above, coupling.poles, e, eta),
                          _couples(weight * below, coupling.poles, e, eta)))
            block = PoleSum(model.poles, model.amplitudes @ own, model.signs)
            change += [max(_broadening_change(block, e, eta),
                           _broadening_change(model, e, eta))
                       if _pairs_at(block, e, eta) else None] * (last - first)
            first = last
        if progress is not None:
            progress(f'window: W_c - Omega_0 = {cutoff - omega0:.6f} Ha, edge '
                     f'{edge:.6f} Ha; W_c - diabats '
                     + ' '.join(f'{cutoff - e:.6f}' for e in levels) + ' Ha')
            progress(f'broadening: eta = {eta:.6f} Ha; change of J at the '
                     'diabats when it is doubled: ' + ', '.join(
                         'no pairs at this energy, J is the tail of others'
                         if x is None else f'{100.0 * x:.1f}%' for x in change))
        return dict(far=far, slope=slope, z_half=z_half, h=h, model=model,
                    levels=levels, broadening_change=change), moved, drift, reach
    found, moved, drift, reach = root_driven_solve(solve)
    flags = dict(spectrum.flags)
    outside = [e for e, above, below in reach
               if (e >= cutoff and above) or (e <= 0.0 and below)]
    if outside:
        flag_numerics(flags, 'diabat_outside_window',
                      f'spectral fold: diabats at {np.round(outside, 6)} Ha lie '
                      f'outside the window, 0 to {cutoff:.6f} Ha, and couple '
                      f'to pairs there: their decay is missing and their '
                      f'shift is wrong', levels=outside, cutoff=cutoff)
    room = min([cutoff - e for e, above, _ in reach if above and e < cutoff]
               + [e for e, _, below in reach if below and e > 0.0],
               default=np.inf)
    if room < edge:
        flag_numerics(flags, 'window_close_to_diabats',
                      f'spectral fold: an end of the window is {room:.6f} Ha '
                      f'from Omega_0 or a diabat, less than its edge of '
                      f'{edge:.6f} Ha; the far pairs may vary over the '
                      f'diabats\' range', distance=room, edge=edge)
    change = max([x for x in found['broadening_change'] if x is not None],
                 default=0.0)
    # ten times the tolerance of the run: its levels moved within that as well
    unfinished = drift > 10.0 * SPECTRAL_FOLD_CONV_TOL
    if unfinished:
        flag_numerics(flags, 'density_not_settled',
                      f'spectral fold: A at the diabats, '
                      f'{np.round(found["levels"], 6)} Ha, still moved by '
                      f'{drift:.1e} Ha between the last two checks of the '
                      f'Krylov run, which was settled at other energies; run it '
                      f'again with these', change=drift)
    if change > SPECTRAL_FOLD_BROADENING_BAR and not unfinished:
        flag_numerics(flags, 'broadening_not_converged',
                      f'spectral fold: J at a diabat changes by '
                      f'{100.0 * change:.0f}% when eta = {eta:.6f} Ha is '
                      f'doubled: it is not converged in the broadening (a mesh '
                      f'too coarse for this eta, or structure of J narrower '
                      f'than it)', eta=eta, change=change)
    if eta < spectrum.eta and not spectrum.complete:
        flag_numerics(flags, 'broadening_below_krylov_run',
                      f'spectral fold: eta = {eta:.6f} Ha is below the '
                      f'{spectrum.eta:.6f} Ha the Krylov run was converged '
                      f'for; J may show its Ritz pairs', eta=eta,
                      converged=spectrum.eta)
    if moved > SPECTRAL_FOLD_CONV_TOL:
        flag_numerics(flags, 'far_part_not_converged',
                      f'spectral fold: the far part for this window moved by '
                      f'{moved:.1e} Ha between the last two checks of the '
                      f'Krylov run', change=moved)
    return SpectralFold(omega0=float(omega0), cutoff=float(cutoff),
                        edge=float(edge), eta=float(eta), spectrum=spectrum,
                        flags=flags, **found)


def spectral_fold(operator, p, omega0, cutoff, edge, energies, eta,
                  progress=print):
    """`coupling_spectrum` converged for A(Omega + i eta) on `energies` and at
    the diabats' levels, which it finds as it goes, and for the far part at
    `omega0`; then its `split`: the `SpectralFold` of the diabats `p`."""
    _check_window(omega0, cutoff, edge, eta)

    def measures(k_pp, coupling):
        far, slope = _far_part(k_pp, coupling, omega0, cutoff, edge)
        dressed = _diabats(far, slope, omega0)
        levels = np.linalg.eigvalsh(k_pp) if dressed is None else dressed[2]
        return _around(levels, eta), [far, (cutoff - omega0) * slope]
    spectrum = coupling_spectrum(operator, p, energies, eta, measures=measures,
                                 progress=progress)
    return split(spectrum, omega0, cutoff, edge, eta, progress=progress)
