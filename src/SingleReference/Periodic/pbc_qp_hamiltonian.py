"""The static quasiparticle Hamiltonian H_QP(k) of one-shot G0W0, a matrix between the bands of the mean field.

The quasiparticle energies of `pbc_quasiparticle_mu` and `pbc_isdf_gw.qp_energy_thc` leave the orbitals of the mean field as they
are. A level of a molecule on a surface mixes with the bands of the surface through the elements between them. They are those of
mode B of Kotani, van Schilfgaarde and Faleev (Phys. Rev. B 76, 165106 (2007)), as in the molecular quasiparticle Hamiltonian
(`QPNumerics.offdiagonal_at` = 'mu'):

    H_pq = <p|Sigma_x - v_xc|q> + 1/2 [Sigma_c(mu) + Sigma_c(mu)^+]_pq     for p != q,      H_pp = E_p,

E_p the root of the level's own quasiparticle equation. In one-shot G0W0 of a metal the poles of Sigma_c move with the Fermi surface,
by the shift Delta of `pbc_quasiparticle_mu` (none with a gap): Sigma_c(w) becomes Sigma_c(w - Delta) and the Fermi level mu0 + Delta, so the elements
between bands are those at the Fermi level mu0 of the mean field, from the unshifted build, and constants stay on the diagonal.

ONE BUILD. The self-energy at the interpolation points gives all bands of all k-points. The levels, the alignment of the Fermi level
and the elements between the bands are read from one build of it.

THE STEP TO mu. With a temperature `pbc_isdf_gw.fermi_level_rules`, from the imaginary frequencies. At T = 0 and with a gap no pole of
Sigma_c is near mu, and the time grid gives the value at mu itself (`pbc_isdf_gw.gap_rules`). The same by two other rules gives
`QuasiparticleHamiltonian.spread`.

A GAP AT T = 0. There the q -> 0 head of the screened interaction is known, for a crystal and for a slab (`pbc_head`). At q = 0 a plane
wave couples a band to itself alone, so the head adds h(tau) S G^k(tau) S, on the diagonal in the bands of G, and nothing between
them. mu is the middle of the gap of the mean field, as in the molecular Hamiltonian. Any other energy in the gap would do for a
Fermi level, and H depends on it: the elements between bands move by the slope of Sigma_c times the distance, and the levels do not
move but for their mixing.

EQUAL LEVELS. Mode B takes the diagonal at E_p and the rest at mu, so H depends on how equal levels of the mean field are mixed. Inside
each set of equal levels H is first diagonalized at mu, those combinations get their quasiparticle energies, and the matrix is turned
back: H of one set of orbitals is that of any other. The combinations of a set of levels that symmetry makes equal have one
self-energy, to the error of the interpolation points, and one energy.

WHAT MODE B LEAVES OPEN. Two levels of different character that are close in the mean field and far from mu, such as an adsorbate
level in a band, are strong mixtures of the two characters, and their coupling is taken at mu instead of at their own energies.
`QuasiparticleHamiltonian.at_own_energy` says how much each element would change by that, to first order. Their coupling also lacks
the pole strength Z: E_p on the diagonal contains it, H_pq does not. In self-consistent GW, for which mode B was made, the elements
between the levels vanish at the solution and neither matters; in one-shot G0W0 a pair of levels with a strong coupling, a few mHa
apart in the mean field, is split too far, by a factor of 2 to 3 for a level of CO and a band of an Al(111) film. Pairs with a weak
coupling are not affected.
H is not continuous where two such levels become equal. As a set of equal levels they are diagonalized before their energies are
solved, and their splitting then contains Z; a little farther apart it does not. Energies along a path on which two strongly coupled
levels meet can therefore jump at PBC_DLIN_SAME_LEVEL_TOL."""
from dataclasses import dataclass, field

import numpy as np

from src.Base.numerical_flags import collecting, flag
from src.Base.numerics.constants import (HARTREE_TO_EV, PBC_DLIN_SAME_LEVEL_TOL, PBC_QP_Z_MAX,
                                         PBC_QP_CONTINUATION_SPREAD)
from src.Base.numerics.numerics import numerics_or_default
from src.Base.pyscf.kpoint_mean_field import only_levels, without_placeholders
from src.Base.utils.grids.analytic_continuation import PadeFit
from src.Base.utils.grids.matsubara import beta_from_mf
from src.SingleReference.Periodic.pbc_head import is_slab, one_shot_head, polarizability_head, refuse_metal
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals, get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts
from src.SingleReference.Periodic.pbc_isdf_gw import (BandMatrix, MinimaxSettings, check_head_of_g0w0, continuation_spread,
                                                      second_roots, warn_of_continuation, warn_of_second_roots, zero_temperature_sigma)
from src.SingleReference.Periodic.pbc_isdf_rpa import chemical_potential, polarizability_q_frequency
from src.SingleReference.Periodic.pbc_quasiparticle_mu import (ROUTES, energies_of_all, flag_uncertain, levels_from_sigma,
                                                               levels_there, middle_of_the_gap, start_from_metal)
from src.SingleReference.Periodic.pbc_rpa import check_reference_filling
from src.SingleReference.Periodic.pbc_rpa_damping import kmesh_from_kpts
from src.SingleReference.Periodic.pbc_self_energy import (ExchangeCorrection, exchange_minus_vxc_matrix, sigma_c_matrix,
                                                          solve_rpa_all_q)
from src.SingleReference.Periodic.pbc_slab_metal import SlabScreeningReport
from src.Solvers.qp_equation import SampledEquation, find_qp_root


class HamiltonianUncertain(RuntimeWarning):
    """Elements of the quasiparticle Hamiltonian that the calculation does not determine well; the message names them."""


@dataclass(frozen=True)
class QuasiparticleHamiltonian:
    """Energies in Ha. matrix: H - mu, (nk, nmo, nmo), Hermitian, between the bands of the mean field.

    mu: the Fermi level of the quasiparticles on the scale of `qp_energy_thc`, the middle of their gap where they have one, between
    the energies that stand in the matrix. The
    matrix of a metal is relative to it, and it is no converged number itself (`pbc_quasiparticle_mu`).
    mu_mean_field: where on the scale of the mean field Sigma_c was taken between the bands.
    energies, weights, continuation: E - mu, pole strength and `continuation_spread` of every level (nk, nmo), for equal levels
    those of the combinations that the module docstring describes. The diagonal of `matrix` holds the energies elsewhere. The
    continuation magnifies rounding: H is the same for any choice of equal orbitals, and at -k the complex conjugate, to about the
    `continuation` of its levels, usually far better (measured for diamond within 20 eV: below 0.8 meV, one level 12 meV); between
    bands to 1e-4 meV.
    spread: how far each eigenvalue of `matrix`, ascending, hangs on the rule that takes Sigma_c between the bands to mu (nk, nmo).
    at_own_energy: what the elements between bands would change by, to first order, at the mean energy of their two levels instead of
    at mu, (nk, nmo, nmo). A diagnostic of mode B, not contained in `matrix`.
    A mean field can keep fewer orbitals at one k-point than at another (`Base.pyscf.kpoint_mean_field`). The places without an orbital
    are NaN in every array, rows and columns of the matrices, and the last eigenvalues of `spread`.
    mo_coeff, overlap: of the mean field. numerical_flags: what was flagged on the way. screening, second_roots: as in `QuasiparticleLevels`."""
    matrix: np.ndarray
    mu: float
    mu_mean_field: float
    energies: np.ndarray
    weights: np.ndarray
    continuation: np.ndarray
    spread: np.ndarray
    at_own_energy: np.ndarray
    mo_coeff: np.ndarray
    overlap: np.ndarray
    numerical_flags: list
    screening: SlabScreeningReport | None = None
    second_roots: dict = field(default_factory=dict)

    def in_ao(self):
        """<mu|H - mu|nu> at every k-point (`ao_operator`), for projections on fragments; adding mu times the overlap gives H."""
        return ao_operator(self.matrix, self.mo_coeff, self.overlap)


def ao_operator(matrix, mo_coeff, overlap):
    """S C O C^+ S of matrices O between the bands C of every k-point: the operator in the atomic orbitals where C is the full set, with
    C^+ S C = 1. For some of the bands it is the operator between projections on them. A column of zeros in C is a place without an
    orbital, whose row and column in O are not read."""
    out = []
    for o, c, s in zip(matrix, mo_coeff, overlap):
        there = np.any(c, axis=0)
        if not there.all():
            o, c = o[np.ix_(there, there)], np.asarray(c)[:, there]
        sc = np.asarray(s) @ np.asarray(c)
        out.append(sc @ o @ sc.conj().T)
    return np.array(out)


def equal_levels(mo_energy):
    """[(k, levels)] of the sets of levels of a k-point whose neighbours are closer than PBC_DLIN_SAME_LEVEL_TOL."""
    out = []
    for k, e in enumerate(np.asarray(mo_energy)):
        there = np.flatnonzero(~np.isnan(e))
        order = there[np.argsort(e[there], kind='stable')]
        for part in np.split(order, np.flatnonzero(np.diff(e[order]) > PBC_DLIN_SAME_LEVEL_TOL) + 1):
            if len(part) > 1:
                out.append((k, np.sort(part)))
    return out


class _Frame:
    """The orbitals in which the levels are solved: those of the mean field, but in each set of equal levels the combinations that
    diagonalize the static matrix V + S, V the matrix of Sigma_x - v_xc and S the Hermitian part of Sigma_c at mu."""

    def __init__(self, mo_energy):
        self.shape = np.shape(mo_energy)
        self.there = ~np.isnan(mo_energy)                                                  # where there is an orbital
        self.row = np.cumsum(self.there).reshape(self.shape) - 1                           # the place in `levels_there`
        self.sets = equal_levels(mo_energy)
        self.pairs = [(k, n, m) for k, at in self.sets for n in at for m in at]
        self.U = np.broadcast_to(np.eye(self.shape[1], dtype=np.complex128), (*self.shape, self.shape[1])).copy()

    def levels(self, static, sigma, between):
        """sigma (number of `levels_there`, nw) in the new frame, from that of the bands and `between`, its values at `self.pairs`."""
        sigma, first = np.array(sigma), 0
        for k, at in self.sets:
            block = static[k][np.ix_(at, at)]
            u = np.linalg.eigh(0.5 * (block + block.conj().T))[1]
            self.U[k][np.ix_(at, at)] = u
            size = len(at) ** 2
            inside = between[first:first + size].reshape(len(at), len(at), -1)
            sigma[self.row[k, at]] = np.einsum('ni,nmw,mi->iw', u.conj(), inside, u, optimize=True)
            first += size
        return sigma

    def array(self, values):
        """(nk, nmo) from one number for each of `levels_there`."""
        out = np.full(self.shape, np.nan)
        out[self.there] = values
        return out

    def elements(self, matrix, elsewhere):
        """Matrices between the bands with `elsewhere` in the rows and columns of places without an orbital."""
        if self.there.all():
            return matrix
        return np.where(self.there[:, :, None] & self.there[:, None, :], matrix, elsewhere)

    def eigenvalues(self, matrix):
        out = np.full(self.shape, np.nan)
        for k, at in enumerate(self.there):
            values = np.linalg.eigvalsh(matrix[k][np.ix_(at, at)])
            out[k, :len(values)] = values
        return out

    def turned(self, matrix):
        return self.U.conj().swapaxes(1, 2) @ matrix @ self.U if self.sets else matrix

    def back(self, matrix):
        return self.U @ matrix @ self.U.conj().swapaxes(1, 2) if self.sets else matrix

    def diagonal(self, matrix):
        return np.einsum('knn->kn', self.turned(matrix)).real


def _checked_exchange(x, mf, exxdiv):
    if exxdiv is not None:
        raise ValueError(f'exxdiv={exxdiv!r} is for the exchange that this function makes; exchange_minus_vxc has its own already.')
    e = np.shape(mf.mo_energy)
    if not isinstance(x, ExchangeCorrection) or np.shape(x.value) != (*e, e[1]):
        raise ValueError('the quasiparticle Hamiltonian needs Sigma_x - v_xc between all bands: hand in what '
                         'exchange_minus_vxc_matrix(mf) returns')
    return x


def quasiparticle_hamiltonian(mf, route='thc', exchange_minus_vxc=None, exxdiv=None, coulG_fn=None, head=False, mu=None,
                              numerics=None, **points):
    """`QuasiparticleHamiltonian` of the mean field `mf`, for all bands of all k-points.

    With Fermi smearing, a metal: route, coulG_fn and points are those of `quasiparticle_levels`, whose levels, Fermi level and
    flags these are. Without smearing `mf` has to have a gap: the levels are those of `qp_energy_thc` at T = 0, and points takes its
    ntau, nw_screening, nw_sigma and tau_target too; route='gdf' is the reference from the poles.
    head: for a metal slab that of `quasiparticle_levels`, between the bands as well. For a gap without smearing the q -> 0 term of the screened interaction, for a crystal with exxdiv='ewald', for a slab with
    coulG_fn=make_coulG_slab(cell, kmesh), as in `qp_energy_thc`; numerics: its settings.
    mu, for a gap without smearing: the energy in the gap of the mean field at which Sigma_c is taken between the bands, the middle if
    None.
    exchange_minus_vxc: what `exchange_minus_vxc_matrix(mf)` returns, plus any further static term, a matrix; made here if None, with
    `exxdiv`.

    The flag 'pbc_qp_hamiltonian' names the levels far from the Fermi level that have no quasiparticle and stand with the
    self-energy at their energy in the mean field, and the k-points where an eigenvalue hangs on the step to mu by more than
    PBC_QP_CONTINUATION_SPREAD. 'pbc_qp_mu_uncertain' says that such a level is an edge of the gap, or that the gap has closed.
    'pbc_qp_second_root' names the levels whose equation has a second solution that a small change can put in the place of the one taken
    (`pbc_isdf_gw.second_roots`). Where the one taken is no quasiparticle, the matrix holds neither, see the first flag, and a small
    change can bring a quasiparticle there."""
    flags = []
    if beta_from_mf(mf) is None:
        with collecting(flags):
            return _with_a_gap(without_placeholders(mf), route, exchange_minus_vxc, exxdiv, coulG_fn, head, mu, numerics, points, flags)
    if mu is not None:
        raise ValueError('mu is for a mean field with a gap and without smearing: the Fermi level of a metal is found')
    with collecting(flags):
        mf = without_placeholders(mf)
        held = ('slab' if exxdiv is None else exxdiv) if exchange_minus_vxc is None else getattr(exchange_minus_vxc, 'exxdiv', None)
        beta, mu0, slab = start_from_metal(mf, route, coulG_fn, head, held)
        x = (exchange_minus_vxc_matrix(mf, exxdiv, coulG_fn, points.get('mesh')) if exchange_minus_vxc is None
             else _checked_exchange(exchange_minus_vxc, mf, exxdiv))
        frame = _Frame(mf.mo_energy)
        levels = levels_there(mf.mo_energy)
        sigma, w, between = ROUTES[route](mf, levels, beta, mu0, coulG_fn, points, pairs=frame.pairs, slab=slab)
        x, at_mu, sigma, own = _in_frame(frame, x, between, sigma)
        got, found = levels_from_sigma(mf, levels, beta, mu0, own, sigma, w, flags, slab)
        return _assemble(mf, frame, x.value, own, at_mu, mu0, got.shift, got.mu, found, got.continuation, flags, got.screening, got.second_roots)


def _in_frame(frame, x, between, sigma):
    """(x and the `BandMatrix.at_mu` with zeros at the places without an orbital, sigma of the levels in the `_Frame`, which this sets,
    and the diagonal of x there)."""
    x = ExchangeCorrection(frame.elements(x.value, 0.0), frame.elements(x.shift, 0.0), x.exxdiv)
    at_mu = np.array([frame.elements(rows, 0.0) for rows in between.at_mu])
    sigma = frame.levels(x.value + at_mu[0], sigma, between.pairs)
    return x, at_mu, sigma, ExchangeCorrection(frame.diagonal(x.value), frame.diagonal(x.shift), x.exxdiv)


def _middle_or(mu, e, f):
    """mu in the gap of the levels e: the middle for None."""
    top, bottom = e[f > 1.0].max(), only_levels(e[f <= 1.0]).min()
    if mu is None:
        return chemical_potential(e, f)
    if not top < mu < bottom:
        raise ValueError(f'mu = {mu:.6f} Ha is not in the gap of the mean field, {top:.6f} to {bottom:.6f} Ha')
    return float(mu)


def _with_a_gap(mf, route, exchange_minus_vxc, exxdiv, coulG_fn, head, mu, numerics, points, flags):
    """`quasiparticle_hamiltonian` at T = 0."""
    if route not in GAP_ROUTES:
        raise ValueError(f'route={route!r}: one of {sorted(GAP_ROUTES)}')
    e, f = np.asarray(mf.mo_energy, dtype=float), np.asarray(mf.mo_occ, dtype=float)
    try:
        refuse_metal(f)
    except ValueError as err:
        raise ValueError('the quasiparticle Hamiltonian of a metal needs a mean field with Fermi smearing '
                         '(pyscf.pbc.scf.addons.smearing_)') from err
    if exchange_minus_vxc is not None:
        exchange_minus_vxc = _checked_exchange(exchange_minus_vxc, mf, exxdiv)
        exxdiv = exchange_minus_vxc.exxdiv
    check_head_of_g0w0(mf, head, 'slab' if exchange_minus_vxc is None and is_slab(mf.cell) else exxdiv, coulG_fn)
    check_reference_filling(e, f, mf.cell, np.asarray(mf.kpts))
    mu0 = _middle_or(mu, e, f)
    x = (exchange_minus_vxc_matrix(mf, exxdiv, coulG_fn, points.get('mesh')) if exchange_minus_vxc is None
         else exchange_minus_vxc)
    frame = _Frame(e)
    sigma, w, between = GAP_ROUTES[route](mf, mu0, head, exxdiv, coulG_fn, numerics, points, frame.pairs)
    x, at_mu, sigma, own = _in_frame(frame, x, between, sigma)

    found, spreads, seconds, names = [], [], [], levels_there(e)
    for (k, n), values in zip(names, sigma):
        def solve(z, values, label='', at=e[k, n], static=own.value[k, n] - own.shift[k, n]):
            fit = PadeFit(z, values)

            def real(energy):
                return fit(np.asarray(energy, dtype=complex)).real

            source = SampledEquation(lambda y: y - at - static - real(y), vectorized=True, z_max=PBC_QP_Z_MAX if head else 1.0)
            return find_qp_root(source, at, label=label), real, source

        side = (w < 0.0) if f[k, n] > 1.0 else (w > 0.0)
        z = mu0 + 1j * w[side]
        *one, equation = solve(z, values[side], f'level {n} at k-point {k}')
        found.append(one)
        halves = []

        def level(z, values, solve=solve, halves=halves):
            halves.append(solve(z, values)[0].w)
            return halves[-1]

        spreads.append(continuation_spread(z, values[side], level, one[0].w))
        seconds.append(second_roots(equation, e[k, n], one[0], halves))
    warn_of_continuation(names, spreads)
    there = frame.there
    energies, quasiparticles = energies_of_all(*zip(*found), e[there], (own.value - own.shift)[there])
    middle, _, reasons = middle_of_the_gap(energies + own.shift[there], quasiparticles, f[there], names)
    flag_uncertain(reasons)
    at_zero = own.shift[there] - middle                 # from a root to E - mu
    seconds = warn_of_second_roots(names, [r.w + a for (r, _), a in zip(found, at_zero)], [r.z for r, _ in found],
                                   [[(y + a, z) for y, z in other] for other, a in zip(seconds, at_zero)], e[there] - mu0)
    return _assemble(mf, frame, x.value, own, at_mu, mu0, 0.0, middle, found, spreads, flags, second=seconds)


def _gap_thc(mf, mu, head, exxdiv, coulG_fn, numerics, points, pairs):
    """(Sigma_c of all levels at mu + i w, w, `BandMatrix`) over interpolation points at T = 0."""
    grid, points = MinimaxSettings.taken_from(points)
    cell, kpts, e, f = mf.cell, np.asarray(mf.kpts), np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)
    mo, kplus, term = [np.asarray(c) for c in mf.mo_coeff], get_momentum_transfer_map(cell, kpts), None
    if head:
        term = polarizability_head(cell, kpts, mo, f, kplus, numerics_or_default(numerics).pbc_scgw.head_shells)
    X, V, _ = build_isdf_kpts(cell, mo, kpts, coulG_fn=coulG_fn, **points)
    if head:                                             # refuses a mesh too coarse for the fit
        term.inverse_at_zero(lambda q: polarizability_q_frequency(X, e, f, kplus, q, [0.0], plane_wave=term.plane_wave(q)), V)
    return zero_temperature_sigma(X, V, e, f, kmesh_from_kpts(cell, kpts), kplus, levels_there(e), mu, {}, grid, term=term, pairs=pairs)[:3]


def _gap_gdf(mf, mu, head, exxdiv, coulG_fn, numerics, points, pairs):
    """The same from the poles over density-fitted integrals, at mu itself: the reference for `_gap_thc`, for small cells."""
    if points or coulG_fn is not None:
        raise ValueError(f"{sorted(points) or ['coulG_fn']} belong to route='thc'")
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    states, term = solve_rpa_all_q(d), one_shot_head(d, exxdiv, numerics) if head else None
    e = np.asarray(mf.mo_energy)
    gap = min(mu - e[e < mu].max(), e[e > mu].min() - mu)
    nodes, step = gap * np.geomspace(0.3, 30.0, 16), 1e-3 * gap
    w = np.concatenate([-nodes, nodes])
    whole = np.array([sigma_c_matrix(d, states, k, mu + 1j * np.concatenate([[0.0, step, -step], w]), eta=0.0, head=term)
                      for k in range(d.nkpts)])
    at_mu = np.array([whole[:, 0]] * 3 + [(whole[:, 1] - whole[:, 2]) / (2j * step)])
    sigma = np.moveaxis(np.einsum('kwnn->kwn', whole[:, 3:]), 1, 2)[~np.isnan(e)]
    between = np.array([whole[k, 3:, n, m] for k, n, m in pairs]).reshape(-1, len(w))
    return sigma, w, BandMatrix(at_mu, between)


GAP_ROUTES = {'thc': _gap_thc, 'gdf': _gap_gdf}


def _assemble(mf, frame, exchange, own, at_mu, mu0, shift, mu, found, continuation, flags, screening=None, second=None):
    """The `QuasiparticleHamiltonian` from what one build gave. exchange: the matrix of Sigma_x - v_xc; own: its diagonal in the frame;
    found: (root, Re Sigma_c on the real axis) of every level."""
    e, there = np.asarray(mf.mo_energy, dtype=float), frame.there
    root, quasiparticles = energies_of_all(*zip(*found), e[there], (own.value - own.shift)[there] - shift)
    root, missing = frame.array(root), np.argwhere(there)[~quasiparticles]
    energies = root + shift + own.shift - mu
    off = ~np.eye(frame.shape[1], dtype=bool)

    def matrix(static):
        turned = frame.turned(exchange + static) * off
        turned[:, ~off] = np.where(there, energies, 0.0)
        out = frame.back(turned)
        return 0.5 * (out + out.conj().swapaxes(1, 2))

    H, *others = (matrix(static) for static in at_mu[:3])
    levels = frame.eigenvalues(H)
    spread = np.max([np.abs(frame.eigenvalues(other) - levels) for other in others], axis=0)
    distance = np.where(there, root - mu0, 0.0)
    slope = frame.turned(at_mu[3]) * 0.5 * (distance[:, :, None] + distance[:, None, :]) * off
    reasons = []
    if len(missing):
        reasons.append('no quasiparticle, the self-energy is that at the energy of the mean field: '
                       + '; '.join(f'level {n} at k-point {k}, {energies[k, n] * HARTREE_TO_EV:.1f} eV from the Fermi level'
                                   for k, n in missing))
    open_ = np.flatnonzero(np.nanmax(spread, axis=1) > PBC_QP_CONTINUATION_SPREAD)
    if len(open_):
        reasons.append('eigenvalues that hang on the step of the self-energy from imaginary frequencies to the Fermi level by more '
                       f'than {PBC_QP_CONTINUATION_SPREAD * HARTREE_TO_EV:.2f} eV: '
                       + '; '.join(f'k-point {k}, {np.nanmax(spread[k]) * HARTREE_TO_EV:.2f} eV' for k in open_))
    if reasons:
        flag('pbc_qp_hamiltonian', f'quasiparticle Hamiltonian: {". ".join(reasons)}.', HamiltonianUncertain, stacklevel=3)
    return QuasiparticleHamiltonian(
        matrix=frame.elements(H, np.nan), mu=float(mu), mu_mean_field=float(mu0), energies=energies,
        weights=frame.array([r.z for r, _ in found]), continuation=frame.array(continuation), spread=spread,
        at_own_energy=frame.elements(frame.back(slope), np.nan),
        mo_coeff=np.asarray(mf.mo_coeff), overlap=np.asarray(mf.get_ovlp()),
        numerical_flags=list({(entry['flag'], entry['message']): entry for entry in flags}.values()), screening=screening,
        second_roots=second or {})
