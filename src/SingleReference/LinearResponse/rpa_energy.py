"""The dRPA correlation energy, and the ground-state total energy it completes.

    E_0 = E_ref + (E_x^HF[rho] - E_xc[rho]) + E_c^dRPA

is the plasmon (Klein) ground state of Toelle, Kitsaras and Loos
(arXiv:2507.02160) Eq. (15), and every quasiparticle, BSE or embedded surface
sits on it: a total energy is only comparable with another when the two share
this functional, which is what `src.Base.declaration.GroundState` declares and
`ground_state_energy` here is the ONE assembly of. The middle term is the
exact-exchange double counting that turns E_KS into E_HF at the same density
-- identically zero on a Hartree-Fock reference, 10.8 eV on B3LYP/water -- so
every starting point reaches the same E_0.

The exchange decomposition of the reference (`xc_hybrid_coeff`, `rsh_split`,
`exchange_channels`) and the double-counting energy live here, with the energy
they belong to, rather than beside the nuclear derivatives that differentiate
them: a forward energy that can only be reached through a gradient module is a
forward energy the gradient module owns.
"""
from dataclasses import dataclass

import numpy as np
from pyscf import scf as pyscf_scf

from src.Base.declaration import GroundState
from src.Base.numerics.numerics import numerics_or_default, rpa_quadrature
from src.Base.factorization.distributed_df import distributed_fock, share_distributed
from src.Base.factorization.isdf_jk import interpolated_exchange
from src.Base.utils.grids.grids import gauss_legendre_grid, gap_scaled_w0, minimax_frequency_grid
from src.Base.utils.parallel.mpi_grid import lockstep
from src.Base.orbital_spaces import response_range, transition_range
from src.SingleReference.LinearResponse.casida import CasidaSolver
from src.SingleReference.LinearResponse.space_time import \
    dielectric_log_determinant
from src.Base.pyscf.pyscf_interface import exchange_channels, xc_hybrid_coeff


@dataclass(frozen=True)
class GroundStateEnergy:
    """E_0 in Hartree with the additive terms its declaration names.

    `terms` is name -> Hartree in the order of `GroundState.terms()` and sums
    to `total`. An E_0 reported as one number cannot be checked against another
    route's: the terms are what say WHICH functional the number belongs to.
    """
    total: float
    terms: dict
    declaration: GroundState


def rpa_correlation_energy_casida(lr_solver, nocc):
    """dRPA/ring-CCD correlation energy from the RPA (Casida) spectrum: E_c = 1/2(sum_s Omega_s - Tr[A]) (Furche's trace formula).

    Works with either DF or full-ERI LinearResponseSolver (dispatched inside build_casida_matrices).
    """
    A, B = lr_solver.build_casida_matrices(nocc, lBSE=False)
    trace_a = np.trace(A)
    solver = CasidaSolver(A, B)
    del A, B
    omega, _, _ = solver.solve()
    return 0.5 * (np.sum(omega) - trace_a)


def solve_polarizability_imaginary_axis(lr_solver, nocc, freq_points):
    """Z(i*omega_k) = P^(0)(i*omega_k).v in the whitened DF/RI-V basis (eq 27, Spadetto et al., JCTC 2023, 19, 1499).

    DF only; for an unrestricted solver (nocc the pair of occupied counts) Z
    is the sum of the two spins' responses. Recovered as Z = I - W^-1 from
    the already-computed screened interaction W(iw), rather than rebuilding
    chi0 from scratch.
    """
    W_grid = lr_solver.solve_rpa_screening(freq_points, nocc, is_imaginary=True)
    naux = W_grid.shape[-1]
    eye = np.eye(naux)
    return np.array([eye - np.linalg.inv(W) for W in W_grid])


def imaginary_axis_energy_grid(eps, nocc, numerics=None, grid='minimax'):
    """(points, weights) of the frequency quadrature the imaginary-axis dRPA
    correlation energy integrates on: `rpa_quadrature`'s count for `grid`,
    'minimax' over the particle-hole window of eps, 'gauss_legendre' scaled
    to the gap (`gap_scaled_w0`).

    eps and nocc are one spectrum and its occupied count, or the pairs
    (eps_alpha, eps_beta) and (nocc_alpha, nocc_beta) of an unrestricted
    reference, whose grid covers the transitions of both spins: the smallest
    gap and the largest span over the two (`response_range`).

    The one recipe of `rpa_correlation_energy_imaginary_axis` and of the RPA
    downfolding's imagfrequency route
    (`EffectiveHamiltonian.Downfolding.methods.rpa`), which integrates the
    active correlation energy on the same points so that the pair cancels."""
    nfreq = rpa_quadrature(numerics_or_default(numerics), grid)[1]
    if grid == 'minimax':
        e_min, e_max = response_range(eps, nocc)
        return minimax_frequency_grid(nfreq, e_min, e_max)
    if grid == 'gauss_legendre':
        if np.ndim(nocc) == 0:
            return gauss_legendre_grid(nfreq, w0=gap_scaled_w0(eps, nocc))
        gap = transition_range(eps, nocc)[0]
        return gauss_legendre_grid(nfreq, w0=gap_scaled_w0(gap=gap))
    raise ValueError(f"Unknown grid '{grid}'; choose 'minimax' or 'gauss_legendre'.")


def rpa_correlation_energy_imaginary_axis(lr_solver, nocc, numerics=None, grid='minimax',
                                          w0=None, flags=None):
    """dRPA correlation energy via imaginary-frequency-axis integration (eqs 26-28, Spadetto et al., JCTC 2023, 19, 1499).

    E_c = (1/2pi) int dw Tr{log(1-Z(iw)) + Z(iw)} = sum_k w_k Tr{log(1-Z(i*wk)) + Z(i*wk)},
    with Tr[log(1-Z)] from `space_time.dielectric_log_determinant`, which
    warns about a frequency whose det(1 - Z) is not positive and names it in
    flags['nonpositive_det'] when `flags` is a dict. DF only. Should agree
    with rpa_correlation_energy_casida to grid precision.

    A restricted solver takes its occupied count. An unrestricted one takes
    the pair (nocc_alpha, nocc_beta): Z is then the sum of the two spins'
    responses and the grid that of both spectra
    (`imaginary_axis_energy_grid`).

    grid: 'minimax' (default) or 'gauss_legendre' (uses w0, default gap_scaled_w0).
    numerics: the run's `Numerics`; the frequency count is `rpa_quadrature`'s
    for `grid`, the one every dRPA energy of the run reads.
    """
    if np.ndim(nocc) == 0:
        eps = lr_solver.eps
    else:
        eps = (lr_solver.eps_a, lr_solver.eps_b)

    if grid == 'gauss_legendre' and w0 is not None:
        nfreq = rpa_quadrature(numerics_or_default(numerics), grid)[1]
        freq_points, freq_weights = gauss_legendre_grid(nfreq, w0=w0)
    else:
        freq_points, freq_weights = imaginary_axis_energy_grid(eps, nocc, numerics, grid)

    Z_grid = solve_polarizability_imaginary_axis(lr_solver, nocc, freq_points)

    e_c = 0.0
    for k, Z in enumerate(Z_grid):
        e_c += freq_weights[k] * (dielectric_log_determinant(np.eye(Z.shape[-1]) - Z, k,
                                                             flags)
                                  + np.trace(Z))
    return e_c / (2.0 * np.pi)


def exx_double_counting(mf, mol=None):
    """E_x^exact[D] - E_xc[rho]: what turns E_KS into E_HF at the SAME density.

    The Klein/plasmon ground state of Toelle Eq. (15) is E_0 = E_HF + E_c^dRPA,
    with E_HF the HARTREE-FOCK energy. A Kohn-Sham mean field does not supply
    it: E_KS carries E_xc, whose correlation the dRPA term would then count a
    second time and whose exchange is not the exact one. Adding this returns
    the exact exchange and removes the double counting, so ANY starting point
    lands on the same E_0.

        E_HF[rho] = E_KS[rho] + (E_x^exact[rho] - E_xc[rho])

    A hybrid needs care: pyscf's `nr_rks` energy excludes the exact exchange
    its E_xc contains, so that term is added back -- ONE PER CHANNEL, since a
    range-separated hybrid carries an erf-attenuated term as well as a
    full-range one and adding back only alpha K_full would leave the larger
    half out. Identically zero on Hartree-Fock.
    """
    mol = mf.mol if mol is None else mol
    is_ks, _ = xc_hybrid_coeff(mf)
    dm = mf.make_rdm1()

    def e_x_at(omega):
        with mol.with_range_coulomb(omega):
            k = mf.get_k(mol, dm, hermi=1, omega=omega) if omega else \
                mf.get_k(mol, dm, hermi=1)
        return -0.25 * float(np.einsum('ij,ji->', dm, k))

    if not is_ks:
        return 0.0
    e_x = e_x_at(0.0)
    e_xc = float(mf._numint.nr_rks(mol, mf.grids, mf.xc, dm)[1])
    e_xc += sum(w * e_x_at(o) for o, w in exchange_channels(mf))
    return e_x - e_xc


def reference_energy(mf, mol=None):
    """E_0^HF of the plasmon formula: the Hartree-Fock energy AT this density.

    For a Hartree-Fock mean field this is just `mf.e_tot`. FOR A KOHN-SHAM ONE
    IT IS NOT, and the difference is not a detail:

        E_KS - E_HF[rho] = E_xc[rho] - E_x^exact[rho]

    so `mf.e_tot + E_c^dRPA` on a KS reference adds the RPA correlation on top
    of the correlation already inside E_xc -- a double count -- and carries an
    approximate exchange where the Klein functional wants the exact one.
    Toelle/Kitsaras/Loos 2025 Eq. (15) writes E_0 = E_0^HF + (1/2) sum_beta
    Omega_beta^RPA - (1/2) Tr(A^RPA) and says E_0^HF is the HF ground-state
    energy; RPA@KS therefore means E_HF[rho_KS] + E_c^RPA, which is what this
    returns.

    E_HF IS REASSEMBLED, not corrected: a Hartree-Fock mirror at this density
    on the mean field's own interaction. A density-fitted mean field gets a
    fresh fit on the same auxiliary basis; an ISDF one gets ITS OWN `ISDFJK`
    -- the interpolation points, collocation and fit matrix the SCF converged
    with, J from the same integral-direct DF-J -- which is the Hartree-Fock
    partner `exx_double_counting_skeleton` differentiates. A fresh density fit
    there is a different functional: 5.5e-4 Ha off on a C1 water/cc-pVDZ at
    148 points per atom, PBE0 and LRC-wPBEh alike, and the dRPA force missed a
    difference of it by 9.46e-4 Ha/Bohr against 1.5e-8 now. `exx_double_counting`
    is the same quantity taken from the operators instead, E_x^exact - E_xc on
    the mean field's own K; the two agree to 1e-14 on either route.

    DO NOT TAKE THIS ENERGY WITHOUT ITS GRADIENT. A chain that adopts this and
    leaves `mf.Gradients()` alone is WORSE than one that adopts neither: with
    both on `mf.e_tot` the force is at least the derivative of the energy, so
    an optimizer finds a stationary point of something, while half-adopted it
    is stationary for NEITHER -- and that converges silently, looking like a
    relaxed geometry. Either refuse the Kohn-Sham gradient outright or land the
    energy, the orbital response `exx_double_counting_Y` and the skeleton
    `exx_double_counting_skeleton` together, the last with `grid_response=True`
    on the mean field's own Kohn-Sham gradient, which is differenced against
    it. All three vanish identically on Hartree-Fock, which is why that path
    stays bitwise unchanged.

    The mirror's energy is rank 0's on every rank: each rank builds it with
    pyscf's threaded J/K, whose OpenMP GEMM adds its partial sums in
    thread-arrival order, so the ranks' own mirrors differ in their last bits.
    """
    mol = mf.mol if mol is None else mol
    if not xc_hybrid_coeff(mf)[0]:
        return float(mf.e_tot)
    dm = mf.make_rdm1()
    hf = pyscf_scf.RHF(mol)
    with_df = getattr(mf, 'with_df', None)
    if with_df is not None:
        hf = hf.density_fit(auxbasis=with_df.auxbasis)
    if interpolated_exchange(mf):
        # the SCF's own factors: a new fit would carry its own interpolation,
        # and under ranks the distributed SCF's slices with them, which answer
        # the mirror's J and K inside `distributed_fock` (the fit itself is
        # never built whole there)
        hf.with_df = with_df
        share_distributed(mf, hf, quadrature=False)
    # the mean field's own one-electron Hamiltonian and nuclear energy: point
    # charges (`qmmm.mm_charge`) and a solvation loop's held charges
    # (`state_models.HFState`) live there, and a mirror on the gas phase's
    # would drop Tr[h D] from E_HF while E_KS keeps it
    h1 = mf.get_hcore(mol)
    with distributed_fock(hf, build=False):
        e_hf = lockstep(float(hf.energy_elec(dm=dm, h1e=h1)[0]
                              + mf.energy_nuc()))
    if not hasattr(mf, 'with_solvent'):
        return e_hf
    # The reaction field is the same functional of the same density in both
    # members, so it survives the exchange substitution untouched and is taken
    # as what the continuum added to THIS mean field. Omitting it would leave a
    # surface with no solvation energy under a force that has one, which is
    # stationary for neither.
    gas = mf.undo_solvent()
    share_distributed(mf, gas)
    with distributed_fock(gas, build=False):
        e_gas = float(gas.energy_tot(dm=dm))
    return e_hf + lockstep(float(mf.e_tot) - e_gas)


def declared_ground_state(mf, kind='rpa'):
    """The `GroundState` a mean field carries: its functional, 'hf' for Hartree-Fock."""
    return GroundState(kind, getattr(mf, 'xc', None) or 'hf')


def ground_state_energy(ground_state, mf, mol=None, e_corr=None,
                        environment=None):
    """E_0 and its terms, as the declaration says. THE ONE ASSEMBLY OF E_0.

    kind='dft'  E_0 = E_KS[xc], the mean field's own energy. There is no
                correlation term to add, so an `e_corr` is refused rather than
                dropped: a caller holding one means a different functional.
    kind='rpa'  E_0 = E_HF[rho] + E_c^dRPA (Toelle Eq. 15), reported as
                E_ref + (E_x^HF - E_xc) + E_c^dRPA. The middle term is taken as
                E_HF[rho] - E_ref, the double counting AS THE TOTAL CARRIES IT,
                so the three terms sum to `total` exactly; it is the quantity
                `exx_double_counting` builds from the operators, and is
                identically zero on a Hartree-Fock reference.

    e_corr: E_c^dRPA in Hartree, the caller's -- built on whatever interaction
        the caller's route screens with, which is what makes this assembly and
        not the correlation energy the shared thing.
    environment: the environment the caller's declaration names. It reaches E_0
        through the mean field, whose `e_tot` already carries the reaction
        field, and through `e_corr`, built on the dressed interaction; nothing
        here applies it, so the only thing to do with it is refuse one that is
        not the mean field's, which would be a number and a declaration that
        describe different surfaces.
    """
    attached = getattr(mf, 'with_screening', None)
    if environment is not None and environment is not attached:
        raise ValueError(
            f'{ground_state.label()} was declared in {environment!r}, but the '
            f'mean field carries {attached!r}: E_0 reaches the environment '
            f'through the mean field and through E_c, so the number would be '
            f'one surface and the declaration another.')
    if ground_state.kind == 'dft':
        if e_corr is not None:
            raise ValueError(
                f"{ground_state.label()} is the mean field's own energy and has "
                f'no correlation term, so e_corr={e_corr!r} belongs to a '
                f"different functional: declare GroundState('rpa', "
                f'{ground_state.xc!r}) to carry it.')
        total = float(mf.e_tot)
        return GroundStateEnergy(total, {'E_ref': total}, ground_state)
    if e_corr is None:
        raise ValueError(
            f'{ground_state.label()} is E_HF + E_c^dRPA and e_corr is None: '
            f'dropping E_c moves the surface rather than its zero, since E_c '
            f'is a functional of the geometry (6.3 eV on water/cc-pVDZ). '
            f"Declare GroundState('dft', {ground_state.xc!r}) for the mean "
            f"field's own surface.")
    e_ref = float(mf.e_tot)
    e_hf = reference_energy(mf, mol)
    e_c = float(e_corr)
    return GroundStateEnergy(e_hf + e_c,
                             {'E_ref': e_ref, 'E_x^HF - E_xc': e_hf - e_ref,
                              'E_c^dRPA': e_c},
                             ground_state)
