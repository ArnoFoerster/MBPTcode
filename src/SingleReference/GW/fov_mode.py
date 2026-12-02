"""Quasiparticle energies from the Dyson equation of F[D] + Sigma_c(w) on a
window of levels: the f_ov mode, on every route.

`calc_qp_energy` comes here when `numerics.qp` sets either of two choices.

f_ov, the reference G0 is built on:
    'none'     the route's own orbitals C and energies e; the static
               operator relative to G0 is Sigma_x - v_xc of the mean field
               (`mean_field_static_operator`), as on the route itself;
    'rotated'  the semicanonical reference: e and C diagonalize
               F[gamma] = h + J - K/2 of the mean field's density in its
               occupied and in its virtual block (`semicanonicalize_restricted`,
               the renormalized-singles reference of Li and Yang, J. Phys.
               Chem. Lett. 13, 9372 (2022)); the static operator relative to G0
               is the occupied-virtual block f_ov alone (zero on Hartree-Fock),
               and every route builds G0, W0, the BSE kernel and the vertex on
               (e, C), handed a view of the mean field that carries them
               (`reference_view`).
static_update, the density D of the static part:
    'none'     the reference's: D0, plus the singles density
               f_ia / (e_i - e_a) under 'rotated';
    'dlin'     plus the linearized density -(G0 Sigma_c G0)(beta^-), the
               route's own unrelaxed D_lin (with the singles term of the
               reference: f_ov under 'rotated', Sigma_x - v_xc under 'none');
    'dyson'    D1 = -G1(beta^-), G1 = [(i w + mu) - F_ref - Sigma_c(i w)]^-1
               solved once on the fermionic IR grid of the reference spectrum
               (`GW.dyson`), mu at mid-gap and F_ref = diag(e) + S0 (its ov
               block f_ov under 'rotated'); the electron count of G1, which a
               one-shot G does not conserve, is recorded.

The static part relative to G0 is S0 + (J - K/2)[D - D0] in the basis C, S0
the static operator of the reference above, and the quasiparticle energies
are the eigenvalues of M(w) = diag(e) + static + Sigma_c(w) on the window of
eigenvectors of diag(e) + static (`window_levels`, the rule of `numerics.qp`),
each state followed from its level by `solve_window_qp`. The draft scheme that
is independent of the starting point is ('rotated', 'dlin'); its Hartree-Fock
one-shot is ('none', 'dyson').

Each route provides Sigma_c(w) as a window matrix with its slope, and for
'dlin' its D_lin and for 'dyson' the full Sigma_c,pq(mu + i w_n) on the IR
points:

    casida         the Lehmann amplitudes projected on the window vectors,
                   exact poles at eta = 0 (GW, GWGammaInf, PSD); D_lin from
                   the same amplitudes (`casida_density_blocks`), GW and
                   GWGammaInf; the full pole sum at mu + i w_n;
    imagfrequency  the full Sigma_c,pq(mu + i w) of the route
    space-time     (`self_energy_matrix_imaginary_axis`,
                   `self_energy_matrix_space_time`) at the Pade nodes of
                   numerics.quadrature, projected on the window vectors and
                   continued element by element by the route's Thiele-Pade;
                   D_lin from the route's own `*_unrelaxed_blocks`; the same
                   matrix builders on the IR points. GW@RPA only, as the
                   routes themselves;
    space-time     the pairs of its grid-subspace route (GWGammaInf with
    (subspace)     RPA or BSE screening, GW@BSE): the amplitudes on the
                   window vectors in row form and D_lin by its exponential
                   sums (`GW.space_time_vertex`), exact poles at eta = 0;
                   'dyson' is not built there.

A combination a route cannot do is refused by name.
"""
import numpy as np
from pyscf import scf

from src.Base.numerics.constants import (HARTREE_TO_EV,
                                         QP_Z_DERIV_STEP)
from src.Base.numerics.numerics import required_numerics
from src.Base.pyscf.pyscf_interface import require_gas_phase_ground_state
from src.SingleReference.DensityMatrix.density_matrix import semicanonicalize_restricted
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.SingleReference.GW import qp_energy  # module import: qp_energy imports this file
from src.SingleReference.GW.dyson import build_G_from_F, density_matrix_ir, ir_grid_rule
from src.Base.utils.grids.analytic_continuation import PadeFit, pade_nodes
from src.SingleReference.GW.density_matrix import (casida_density_blocks,
                                                   imagfrequency_unrelaxed_blocks,
                                                   space_time_unrelaxed_blocks,
                                                   static_ov_term_unrelaxed)
from src.SingleReference.GW.imaginary_axis import self_energy_matrix_imaginary_axis
from src.SingleReference.GW.space_time import self_energy_matrix_space_time
from src.SingleReference.GW.space_time_vertex import (LaplaceDensity, VertexFactors,
                                                      window_amplitudes)
from src.SingleReference.GW.self_energy import (get_method_info, pole_positions,
                                                 pole_sum_terms)
from src.SingleReference.common.mean_field_operators import (hartree_fock_operator,
                                                              mean_field_static_operator)
from src.Solvers.qp_equation import solve_window_qp

#: the routes of the mode, by `calc_qp_energy`'s mode key
ROUTES = ('casida', 'imagfrequency', 'imag-frequency', 'space-time')
#: route keywords the space-time route of the mode reads (its ISDF fit)
SPACE_TIME_KEYWORDS = frozenset({'auxbasis', 'screen_r_cut'})
#: the static self-energy updates the mode builds
UPDATES = ('none', 'dlin', 'dyson')
#: the self-energies whose linearized density the Casida route builds
DLIN_VERTEX_MODES = ('GW', 'GWGammaInf')
#: route keywords the grid-subspace route of the mode reads: a points file of
#: its vectors and a checkpoint prefix of its linearized density
SUBSPACE_KEYWORDS = frozenset({'subspace_points', 'dlin_checkpoint'})


def active(numerics):
    """Whether `numerics` asks for the window problem (either choice set)."""
    return numerics is not None and (numerics.qp.f_ov != 'none'
                                     or numerics.qp.static_update != 'none')


class Reference:
    """The basis the quasiparticle problem is posed in: `view` (the mean field,
    or under 'rotated' pyscf's shallow copy of it with mo_coeff = C and
    mo_energy = e, its J/K backend, grid and fit unchanged), e, C, nocc, the
    static operator relative to G0 `s0` (nmo, nmo), its ov block `static_ov`
    (the singles term's numerator; None under 'none', where the routes take
    Sigma_x - v_xc themselves) and F[D0] in the basis C (`f0`)."""

    def __init__(self, mf, mol, f_ov):
        where = 'calc_qp_energy with numerics.qp f_ov/static_update'
        require_gas_phase_ground_state(mf, where, mol=mol)
        if not isinstance(mf, scf.hf.RHF) or isinstance(mf, scf.rohf.ROHF):
            raise NotImplementedError(
                f'{where}: the window problem is built for a closed-shell '
                f'restricted mean field, not {type(mf).__name__}')
        self.mol, self.nocc = mol, mol.nelectron // 2
        if f_ov == 'rotated':
            C, e, block, _, _ = semicanonicalize_restricted(mf, mol)
            view = mf.copy()
            view.mo_coeff = C
            view.mo_energy = e
            self.s0 = ov_matrix(block, len(e))
            self.static_ov = block
        else:
            view, C, e = mf, mf.mo_coeff, np.asarray(mf.mo_energy, float)
            self.s0 = C.T @ mean_field_static_operator(mf, mol) @ C
            self.static_ov = None
        self.view, self.e, self.C = view, np.asarray(e, float), C
        self.f0 = self.fock(self.reference_density())

    def reference_density(self):
        """D0 per spin in the basis C: one on the occupied diagonal."""
        D = np.zeros((len(self.e), len(self.e)))
        D[:self.nocc, :self.nocc] = np.eye(self.nocc)
        return D

    def fock(self, D):
        """F[D] = h + J - K/2 of the per-spin density D (basis C) in the basis
        C, from the mean field's own integrals (`hartree_fock_operator`)."""
        C = self.C
        F = C.T @ hartree_fock_operator(self.view, self.mol, 2.0 * C @ D @ C.T) @ C
        return 0.5 * (F + F.T)

    def static(self, D):
        """The static part relative to G0 at density D: s0 + (J - K/2)[D - D0]."""
        return self.s0 + self.fock(D) - self.f0

    def singles_density(self):
        """The singles term of the reference, per spin, (nocc, nvir)."""
        return static_ov_term_unrelaxed(self.view, self.mol, self.e, self.nocc,
                                        static_ov=self.static_ov)


def ov_matrix(f_ov, nmo):
    """The symmetric (nmo, nmo) matrix whose ov and vo blocks are f_ov."""
    nocc = f_ov.shape[0]
    out = np.zeros((nmo, nmo))
    out[:nocc, nocc:] = f_ov
    out[nocc:, :nocc] = f_ov.T
    return out


def density_matrix(nocc, nmo, blocks):
    """D0 + the per-spin (oo, ov, vv) blocks, (nmo, nmo)."""
    oo, ov, vv = blocks
    D = np.zeros((nmo, nmo))
    D[:nocc, :nocc] = np.eye(nocc) + oo
    D[nocc:, nocc:] = vv
    D[:nocc, nocc:] = ov
    D[nocc:, :nocc] = ov.T
    return D


def dyson_density(reference, sigma):
    """(D1, nelec): D1 = -G1(beta^-) per spin in the reference's basis, G1
    the Dyson G of F_ref = diag(e) + S0 and the route's Sigma_c on the
    fermionic IR grid of the reference spectrum (`ir_grid_rule`), and
    2 tr D1."""
    e, nocc = reference.e, reference.nocc
    beta, omega_max, factor = ir_grid_rule(e, nocc)
    grid = TimeFrequencyGrid.ir(beta, omega_max, statistics='fermion',
                                n_matsubara_factor=factor)
    sig, mu = sigma.imaginary_axis(grid.omega_points)
    G1 = build_G_from_F(mu, grid.omega_points, sig, np.diag(e) + reference.s0)
    D1 = density_matrix_ir(G1, grid).real
    D1 = 0.5 * (D1 + D1.T)
    return D1, float(2.0 * np.trace(D1))


def window_levels(levels, nocc, qp):
    """Indices of the window among the ascending `levels` (eigenvalues of
    diag(e) + static): qp.matrix_levels on either side of the gap, occupied
    ones only within qp.matrix_valence (Ha) of the mid-gap."""
    levels = np.asarray(levels, float)
    mu = 0.5 * (levels[nocc - 1] + levels[nocc])
    keep = np.arange(max(0, nocc - qp.matrix_levels),
                     min(len(levels), nocc + qp.matrix_levels))
    return keep[levels[keep] > mu - qp.matrix_valence]


class PoleWindowSigma:
    """Sigma_c(w) on a window as exact pole sums at eta = 0: `project` sets
    `weights` and `_window`, [(left, right, poles)] with the amplitudes
    (state x internal r, window w) flattened over (state, r) as the poles."""

    def __call__(self, w):
        """(Sigma_c(w), dSigma_c/dw) on the window."""
        s = 0.0
        ds = 0.0
        for c, (left, right, poles) in zip(self.weights, self._window):
            d = 1.0 / (w - poles)
            m = (left * d[:, None]).T @ right
            m2 = (left * (d * d)[:, None]).T @ right
            s = s + 0.5 * c * (m + m.T)
            ds = ds - 0.5 * c * (m2 + m2.T)
        return s, ds


class CasidaWindowSigma(PoleWindowSigma):
    """Sigma_c(w) of the Casida route as exact pole sums at eta = 0: per pole
    sum k of the method, amplitudes left_k, right_k (state, internal r,
    external p) at the poles P_Sr = e_r - s_r Omega_S and a weight c_k
    (`pole_sum_terms`), so that

        Sigma_pq(w) = sum_k c_k/2 sum_Sr [left_Srp right_Srq + (p <-> q)] / (w - P_Sr),

    whose diagonal is the route's own Sigma_pp."""

    def __init__(self, view, mol, nocc, method, polarizability, df, tda):
        mode = get_method_info(method)['vertex_mode']
        self.method, self.mode = method, mode
        e, omega, chi_a, chi_b, omega_t, chi_b_t = qp_energy.casida_amplitudes(
            view, mol, nocc, method, polarizability, df, tda)
        # restricted: the spin factor 2, as `SelfEnergySolver._spin`
        terms, self.weights = pole_sum_terms(mode, chi_a, chi_b, omega, chi_b_t, omega_t)
        self.terms = [(left, right, pole_positions(e, nocc, om))
                      for left, right, om in terms]
        self.omega, self.chi_a, self.chi_b = omega, chi_a, chi_b
        self.e, self.nocc = e, nocc

    def project(self, U):
        """Sigma_c on the window of orthonormal columns U (nmo, nw)."""
        nw = U.shape[1]
        self._window = [(np.ascontiguousarray((left @ U).reshape(-1, nw)),
                         np.ascontiguousarray((right @ U).reshape(-1, nw)), poles)
                        for left, right, poles in self.terms]

    def imaginary_axis(self, freqs):
        """(Sigma_c,pq(mu + i freqs), mu), (nfreq, nmo, nmo), mu at mid-gap:
        the full pole sum, every orbital."""
        mu = 0.5 * (self.e[self.nocc - 1] + self.e[self.nocc])
        nmo = len(self.e)
        flat = [(left.reshape(-1, nmo), right.reshape(-1, nmo), poles)
                for left, right, poles in self.terms]
        out = np.zeros((len(freqs), nmo, nmo), dtype=complex)
        for k, w in enumerate(freqs):
            for c, (left, right, poles) in zip(self.weights, flat):
                m = (left * (1.0 / (mu + 1j * w - poles))[:, None]).T @ right
                out[k] += 0.5 * c * (m + m.T)
        return out, mu

    def dlin_blocks(self, reference):
        """The per-spin (oo, ov, vv) of D_lin: the residues of G0 Sigma_c G0
        below mu from the same amplitudes (`casida_density_blocks`) and the
        reference's singles term."""
        left = self.chi_a if self.mode == 'GW' else self.chi_a - 0.5 * self.chi_b
        oo, ov, vv = casida_density_blocks(self.e, self.nocc, self.omega, self.chi_a,
                                           left)
        return oo, ov + reference.singles_density(), vv


class SubspaceWindowSigma(PoleWindowSigma):
    """Sigma_c(w) of the grid-subspace route of mode='space-time' (GWGammaInf
    with RPA or BSE screening, GW@BSE) as exact pole sums at eta = 0: the
    subspace solution of the reference (`qp_energy.subspace_spectrum_setup`),
    its amplitudes on the window vectors in row form (`window_amplitudes`),
    D_lin by exponential sums (`LaplaceDensity`, restartable from
    `checkpoint`). points_file: the subspace vectors read from or written to
    this path. `record` holds the subspace's counts and, after
    `dlin_blocks`, the density's nodes and resume."""

    def __init__(self, view, mol, nocc, method, polarizability, numerics,
                 points_file=None, checkpoint=None):
        setup, spectrum, info = qp_energy.subspace_spectrum_setup(
            view, mol, method, polarizability, numerics, points_file)
        self.mode, self.vertex = info['vertex_mode'], info['needs_vertex']
        self.e, self.nocc, self.omega = np.asarray(setup['eps'], float), nocc, spectrum.omega
        self.factors = VertexFactors(setup['df_coeff'], setup['w_aux'], nocc, spectrum,
                                     numerics)
        self.mol, self.checkpoint = mol, checkpoint
        self.record = dict(spectrum.record, roots=len(spectrum.omega),
                           omega1_eV=float(spectrum.omega[0] * HARTREE_TO_EV),
                           screening=qp_energy.subspace_screening(polarizability))

    def project(self, U):
        """The amplitudes on the window of orthonormal columns U (nmo, nw)."""
        nw = U.shape[1]
        chi_a, chi_b = window_amplitudes(self.factors, U, self.vertex)
        terms, self.weights = pole_sum_terms(self.mode, chi_a, chi_b, self.omega)
        self._window = [(np.ascontiguousarray(left.reshape(-1, nw)),
                         np.ascontiguousarray(right.reshape(-1, nw)),
                         pole_positions(self.e, self.nocc, om))
                        for left, right, om in terms]

    def dlin_blocks(self, reference):
        """The per-spin (oo, ov, vv) of D_lin by `LaplaceDensity` on the
        reference's orbitals, with the reference's singles term."""
        density = LaplaceDensity(self.factors, self.e, self.vertex,
                                 checkpoint=self.checkpoint, mo_coeff=reference.C,
                                 overlap=self.mol.intor_symmetric('int1e_ovlp'),
                                 coords=self.mol.atom_coords())
        dD = density.density()
        self.record['dlin'] = density.record
        o = self.nocc
        return dD[:o, :o], dD[:o, o:] + reference.singles_density(), dD[o:, o:]


class ContinuedWindowSigma:
    """Sigma_c(w) of an imaginary-axis route: its full Sigma_c,pq(mu + i w) at
    the Pade nodes of numerics.quadrature (`pade_nodes`), projected on the
    window vectors and continued element by element by Thiele-Pade
    (`PadeFit`, greedy), as the route continues its diagonal; the slope by a
    central difference of the continued fractions, QP_Z_DERIV_STEP on either
    side."""

    def __init__(self, view, mol, nocc, mode_key, numerics, route_kwargs):
        self.view, self.mol, self.nocc = view, mol, nocc
        self.mode_key, self.numerics = mode_key, numerics
        self.route_kwargs = dict(route_kwargs)
        self.e = np.asarray(view.mo_energy, float)
        nodes = pade_nodes(numerics.quadrature)
        self.sigma, self.mu = self.matrix(nodes)
        self.z = self.mu + 1j * nodes

    def matrix(self, freqs):
        """(Sigma_c,pq(mu + i freqs), mu) of the route, (nfreq, nmo, nmo)."""
        if self.mode_key == 'space-time':
            return self_energy_matrix_space_time(self.view, self.mol, self.nocc, freqs,
                                                 self.numerics, **self.route_kwargs)
        return self_energy_matrix_imaginary_axis(self.view, self.mol, self.nocc, freqs,
                                                 self.numerics)

    def imaginary_axis(self, freqs):
        """(Sigma_c,pq(mu + i freqs), mu) of the route, (nfreq, nmo, nmo)."""
        return self.matrix(freqs)

    def project(self, U):
        """The continued fractions of Sigma_c on the window of orthonormal
        columns U (nmo, nw), one per element p <= q."""
        sw = np.einsum('mp,wmn,nq->wpq', U, self.sigma, U, optimize=True)
        nw = U.shape[1]
        self._fits = {(p, q): PadeFit(self.z, sw[:, p, q])
                      for p in range(nw) for q in range(p, nw)}
        self._nw = nw

    def __call__(self, w):
        """(Sigma_c(w), dSigma_c/dw) on the window, real parts on the real axis."""
        h = QP_Z_DERIV_STEP
        at = np.array([w - h, w, w + h], dtype=complex)
        out = np.empty((3, self._nw, self._nw))
        for (p, q), fit in self._fits.items():
            out[:, p, q] = out[:, q, p] = fit(at).real
        return out[1], (out[2] - out[0]) / (2.0 * h)

    def dlin_blocks(self, reference):
        """The per-spin (oo, ov, vv) of D_lin from the route's own
        `*_unrelaxed_blocks` in the reference's basis, with its singles term."""
        if self.mode_key == 'space-time':
            return space_time_unrelaxed_blocks(self.view, self.mol, self.e, self.nocc,
                                               self.numerics,
                                               static_ov=reference.static_ov,
                                               **self.route_kwargs)
        return imagfrequency_unrelaxed_blocks(self.view, self.mol, self.e, self.nocc,
                                              self.numerics,
                                              static_ov=reference.static_ov)


def refuse_unsupported(mode_key, continuation, selfenergy, polarizability, df, tda,
                       eta, dm_correction, self_consistency, eps_anchor, return_z,
                       printSpectralFunction, route_kwargs, numerics):
    """Everything the mode does not run, refused by name before any build."""
    where = 'numerics.qp f_ov/static_update (the window problem)'
    subspace = (mode_key == 'space-time'
                and qp_energy.space_time_route(selfenergy, polarizability) == 'subspace')
    if numerics.qp.static_update not in UPDATES:
        raise NotImplementedError(
            f'{where}: static_update={numerics.qp.static_update!r} is not built; '
            f'choose one of {UPDATES}')
    if mode_key not in ROUTES:
        raise NotImplementedError(f'{where} runs on mode={ROUTES}, not {mode_key!r}')
    if subspace:
        _refuse_subspace(numerics, route_kwargs, where)
    elif continuation != qp_energy.MODE_CONTINUATIONS[mode_key][0]:
        raise NotImplementedError(
            f'{where} continues Sigma_c by the default of mode={mode_key!r}, not '
            f'continuation={continuation!r}')
    if isinstance(selfenergy, list):
        raise NotImplementedError(f'{where} solves one self-energy per call, not '
                                  f'{selfenergy!r}')
    if mode_key != 'casida' and not subspace and (str(selfenergy).upper() != 'GW'
                                                  or str(polarizability).upper() != 'RPA'):
        raise NotImplementedError(
            f'{where} on mode={mode_key!r} is GW@RPA on its chi0 route and '
            f'{sorted(qp_energy.SPACE_TIME_SUBSPACE_PAIRS)} on its grid-subspace '
            f'route; selfenergy={selfenergy!r} polarizability={polarizability!r} '
            f"needs mode='casida'")
    if mode_key != 'casida' and not df:
        raise ValueError(f'mode={mode_key!r} requires density fitting (df=True)')
    if mode_key != 'casida' and tda:
        raise ValueError(f'tda has no meaning for mode={mode_key!r}')
    if (mode_key == 'casida' and numerics.qp.static_update == 'dlin'
            and get_method_info(selfenergy)['vertex_mode'] not in DLIN_VERTEX_MODES):
        raise NotImplementedError(
            f"static_update='dlin' on mode='casida' builds the linearized "
            f'density of {DLIN_VERTEX_MODES}, not of {selfenergy!r}: its '
            f'self-energy has more than one pole sum')
    if str(polarizability).upper() in ('CCSD', 'CCSDT'):
        raise NotImplementedError(f'{where} has no CC polarizability')
    if eta is not None:
        raise ValueError(f'{where} sums the exact poles at eta = 0; eta={eta!r} '
                         f'would not reach it')
    for name, value in (('dm_correction', dm_correction), ('eps_anchor', eps_anchor)):
        if value is not None:
            raise NotImplementedError(
                f'{where}: the static part is the update of numerics.qp, so '
                f'{name} has no place in it')
    if str(self_consistency).lower() != 'g0w0':
        raise NotImplementedError(f'{where} is one-shot; self_consistency='
                                  f'{self_consistency!r} is refused')
    if return_z:
        raise NotImplementedError(f'{where} returns the energies; return_z is refused')
    if printSpectralFunction:
        raise NotImplementedError(f'{where} prints no spectral function')
    allowed = (SUBSPACE_KEYWORDS if subspace
               else SPACE_TIME_KEYWORDS if mode_key == 'space-time' else set())
    extra = sorted(set(route_kwargs) - {'numerics'} - allowed)
    if extra:
        raise TypeError(f'{where} on mode={mode_key!r} does not read {extra}')


def _refuse_subspace(numerics, route_kwargs, where):
    """What the grid-subspace route does not build in the window problem."""
    if numerics.qp.static_update == 'dyson':
        raise NotImplementedError(
            f"{where}: static_update='dyson' needs Sigma_c,pq on the imaginary "
            f"axis, which the grid-subspace route of mode='space-time' does not "
            f"build; 'dlin' and 'none' run there, 'dyson' on mode='casida'")
    if (route_kwargs.get('dlin_checkpoint') is not None
            and numerics.qp.static_update != 'dlin'):
        raise ValueError(f"{where}: dlin_checkpoint restarts the linearized density "
                         f"of static_update='dlin', not of "
                         f"{numerics.qp.static_update!r}")


def qp_energies(mf, mol, mode_key, selfenergy, polarizability, df, state, tda,
                numerics, route_kwargs=None, out=None):
    """Quasiparticle energies (eV) of the window problem `numerics.qp` sets,
    `state` as `calc_qp_energy` takes it, returned as that mode returns it.
    `out` (a dict) receives 'fov_mode': f_ov, static_update, max |f_ov| (Ha,
    'rotated'), the electron count 2 tr D of the static density (of G1 under
    'dyson') and the window's orbital indices."""
    numerics = required_numerics(numerics, 'the window problem')
    qp = numerics.qp
    reference = Reference(mf, mol, qp.f_ov)
    nocc, e = reference.nocc, reference.e
    states = qp_energy.resolve_states(state, nocc)
    kwargs = {k: v for k, v in (route_kwargs or {}).items() if k != 'numerics'}
    if mode_key == 'casida':
        sigma = CasidaWindowSigma(reference.view, mol, nocc, selfenergy,
                                  polarizability, df, tda)
    elif (mode_key == 'space-time'
          and qp_energy.space_time_route(selfenergy, polarizability) == 'subspace'):
        sigma = SubspaceWindowSigma(reference.view, mol, nocc, selfenergy,
                                    polarizability, numerics,
                                    points_file=kwargs.get('subspace_points'),
                                    checkpoint=kwargs.get('dlin_checkpoint'))
    else:
        mode_key = 'imagfrequency' if mode_key == 'imag-frequency' else mode_key
        sigma = ContinuedWindowSigma(reference.view, mol, nocc, mode_key, numerics,
                                     kwargs)
    zero = (np.zeros((nocc, nocc)), np.zeros((nocc, len(e) - nocc)),
            np.zeros((len(e) - nocc, len(e) - nocc)))
    if qp.static_update == 'dyson':
        D, _ = dyson_density(reference, sigma)
    else:
        if qp.static_update == 'dlin':
            blocks = sigma.dlin_blocks(reference)
        elif qp.f_ov == 'rotated':
            blocks = (zero[0], reference.singles_density(), zero[2])
        else:
            blocks = zero
        D = density_matrix(nocc, len(e), blocks)
    levels, vecs = np.linalg.eigh(np.diag(e) + reference.static(D))
    keep = window_levels(levels, nocc, qp)
    record = {'f_ov': qp.f_ov, 'static_update': qp.static_update,
              'fov_max': (None if reference.static_ov is None
                          else float(np.abs(reference.static_ov).max())),
              'nelec': float(2.0 * np.trace(D)), 'window': [int(k) for k in keep]}
    outside = [p for p in states if p not in keep]
    if outside:
        raise ValueError(
            f'states {outside} lie outside the window {record["window"]} of '
            f'numerics.qp (matrix_levels {qp.matrix_levels}, matrix_valence '
            f'{qp.matrix_valence} Ha)')
    sigma.project(vecs[:, keep])
    where = {int(k): i for i, k in enumerate(keep)}
    energies = {p: solve_window_qp(levels[keep], sigma, where[p],
                                   label=f'orbital {p} ({selfenergy}, f_ov {qp.f_ov}, '
                                         f'{qp.static_update})')[0]
                for p in states}
    if out is not None:
        out['fov_mode'] = record
        if isinstance(sigma, SubspaceWindowSigma):
            out['space_time_route'] = 'subspace'
            out['space_time_subspace'] = sigma.record
    if mode_key != 'casida':
        # as the imaginary-axis routes return: a list for a list of states
        values = [energies[p] * HARTREE_TO_EV for p in states]
        return values if isinstance(state, list) else values[0]
    results = {p: {selfenergy: energies[p] * HARTREE_TO_EV} for p in states}
    if not isinstance(state, list):
        return results[states[0]][selfenergy]
    return results
