"""The mean field's response to a gradient's adjoint, on every route.

A force reaches the nuclei through the orbitals as well as through its own
factors. This module carries that part: the orbital-rotation gradient of a
Fock partial (`fock_partial_Y`), the multiplier solve that makes it
stationary (`solve_lambda`), and the skeleton derivatives it folds into, with
the coefficients held fixed (`fock_partial_skeleton`, `xc_skeleton`,
`reaction_field_skeleton`). A method's own one-electron operators join through
the same pieces: the quasiparticle correction Sigma_x - v_xc in
`gradients.gwbse.static_correction`, the dRPA ground state's E_x - E_xc in
`gradients.rpa.exchange_double_counting`.
`eps_chain_gradient` assembles them into the force of an adjoint on the
orbital energies, and `relaxed_density_mo` stops before the skeleton and
returns the relaxed density instead.

Every piece is built from Coulomb and exchange builds, so no norb^4 tensor
appears on the dense, density-fitted or ISDF-K mean field. Each route picks
its skeleton here: four-centre derivative integrals on a dense mean field,
the fitted adjoints on a density-fitted one (`fock_partial_skeleton_df`),
and the interpolated exchange of `isdf_derivatives` on an ISDF-K one.

Every gradient route reads it: the dense, cubic and space-time chains
(`grad_engine`, `dense_surfaces`, `factor_chain`, `excited_state`,
`derivative_coupling`) and the correlated forces' multiplier
(`multipliers.rotation_gradient`).
"""
from dataclasses import dataclass

import numpy as np
from pyscf.grad import rhf as grad_rhf

from src.Base.factorization.isdf_jk import exchange_realization, interpolated_exchange
from src.environments.pcm_derivatives import reaction_field_fock_skeleton
from src.Base.pyscf.pyscf_interface import fock_mo, response_kernel
from src.Base.utils.parallel.mpi_grid import current_comm, lockstep
from src.Base.utils.timing import stage
from src.Base.factorization.shell_runs import functions_to_atoms
from src.gradients.skeleton_tiles import (exchange_skeleton_pass, exchange_skeleton_tiled,
                                         fitted_fock_skeleton, one_electron_skeleton_split,
                                         tile_sums, xc_grid_pass, xc_grid_skeleton)
from src.gradients.isdf_derivatives import (isdf_fock_partial_exchange,
                                            require_fitted_coulomb)
from src.gradients.multipliers import (antisym_to_vec, close_lagrangian,
                                       lagrangian_ao_densities,
                                       rotation_gradient, solve_orbital_multipliers)
from src.Base.pyscf.pyscf_interface import (auxmol_of, exchange_channels, rsh_split,
                                            xc_hybrid_coeff)


# ---------------------------------------------------------------------------
# the orbital-energy chain, without any norb^4 tensor
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class SolvedMultiplier:
    """The canonical-condition multiplier Lambda solved on mean field `mf`
    for the right-hand side `y_e`, with the solve's residual `res`. A force
    whose own right-hand side on the same mean field is the same bits takes
    it instead of solving again (`eps_chain_gradient`)."""

    mf: object
    y_e: np.ndarray
    lam: np.ndarray
    res: object

    def serves(self, mf, y_e):
        """Whether this solve is the one `mf` and `y_e` ask for, decided
        alike on every rank."""
        same = (self.mf is mf and self.y_e.shape == y_e.shape
                and np.array_equal(self.y_e, y_e))
        return bool(lockstep(np.array([same]))[0])

class SummedMultiplier:
    """Lambda of a summed right-hand side as the sum of held solves of its
    parts (`SolvedMultiplier`s on one mean field): the solve is linear, so
    their sum solves the sum. A force whose right-hand side y_e is that sum
    takes it where one matvec shows the summed Lambda's true residual on y_e
    (the solve's own measure, `cphf.solve_operator`) within
    SUMMED_RESIDUAL_FACTOR times the parts' residuals plus the roundoff of
    the summation; anywhere else Lambda is solved (`eps_chain_gradient`).
    `res` is that measured residual."""

    #: How far above the parts' summed residuals the measured one may lie.
    SUMMED_RESIDUAL_FACTOR = 10.0

    def __init__(self, parts, nocc):
        self.parts, self.nocc = tuple(parts), int(nocc)
        self.mf = self.parts[0].mf
        self.lam = sum(p.lam for p in self.parts)
        self.res = None

    def serves(self, mf, y_e):
        """Whether the summed Lambda solves (mf, y_e), decided alike on
        every rank."""
        same = all(p.mf is mf for p in self.parts)
        if same:
            iu = np.triu_indices(len(mf.mo_energy), k=1)
            rhs = antisym_to_vec(y_e, iu)
            res = float(np.linalg.norm(
                rhs + antisym_to_vec(fock_partial_Y(mf, self.lam, self.nocc),
                                     iu)))
            bar = (self.SUMMED_RESIDUAL_FACTOR
                   * sum(float(p.res) for p in self.parts)
                   + np.finfo(float).eps * max(1.0, np.linalg.norm(rhs))
                   * 1e3)
            same = res <= bar
            self.res = res
        return bool(lockstep(np.array([same]))[0])


def require_no_range_separation(mf, what):
    """Refuse a derivative that would silently drop the long-range exchange.

    The skeletons in this module (`fock_partial_skeleton`, its fitted twin,
    `qp_xc_correction_skeleton`) and `isdf_derivatives.isdf_exchange_skeleton`
    carry every channel and do not need it; it is the refusal a
    single-channel route owes its caller.

    The forward quantities are safe on a range-separated hybrid, since `v_xc` is
    the SCF's own `get_veff - get_j`. A skeleton that weights one full-range K
    build by `xc_hybrid_coeff` is not, because that scalar is alpha and the
    whole beta K_lr(omega) term goes missing without announcing itself.
    """
    omega, alpha, beta = rsh_split(mf)
    if omega != 0.0 and beta != 0.0:
        raise NotImplementedError(
            f'{what} does not support the range-separated hybrid '
            f'{mf.xc!r} (omega={omega:g}, alpha={alpha:g}, beta={beta:g}): '
            f'the skeleton derivative carries one full-range exchange build '
            f'weighted by alpha, so the beta K_lr(omega) term would be '
            f'silently dropped. ENERGIES on this reference are correct -- '
            f'v_xc comes from the SCF itself -- so use them, or finite '
            f'differences of them, until the split lands.')


def fock_partial_Y(mf, gamma, nocc, environment=True):
    """Orbital-rotation gradient of Tr[gamma F], gamma a symmetric MO partial,
    on this mean field: `multipliers.rotation_gradient` with its MO Fock
    matrix and its response kernel G. Tr[gamma F] depends on the coefficients
    through the two-sided transform and through the density inside F; with a
    fitted or ISDF mean field it is cubic and no norb^4 tensor appears.

    environment=False takes G without the continuum's response (the ground
    state's surface charges frozen), for a density response in the frozen
    field (`relaxed_density_mo`).
    """
    return rotation_gradient(mf.mo_coeff, fock_mo(mf), gamma, nocc,
                             response_kernel(mf, environment=environment))


def solve_lambda(mf, Y_E, nocc, numerics, verbose=False,
                 environment=True, flags=None, free=None):
    """Symmetric zero-diagonal Lambda with antisym(Y_E + Y[Lambda]) = 0.

    The cubic route's entry to `solve_orbital_multipliers`: the matvec is
    `fock_partial_Y` -- a Coulomb and an exchange build -- instead of the
    four-index tensor, and the orbital energies come from the mean field.
    numerics: the run's `Numerics` (the solve's tolerances), required;
    flags: a list a solve left short appends its flag to (`multipliers`);
    free: the pairs solved (`solve_orbital_multipliers`), None every pair.
    """
    return solve_orbital_multipliers(
        lambda Lam: fock_partial_Y(mf, Lam, nocc, environment=environment),
        Y_E, mf.mo_energy, numerics=numerics, verbose=verbose, flags=flags,
        free=free)


def reaction_field_skeleton(mf, gamma):
    """(natm, 3) the ground-state continuum's entry in the skeleton of Tr[gamma F].

    V_PCM(eps_static) is part of this mean field's Fock, so a folded Fock
    partial owes it a derivative term of the same kind as the Coulomb one, with
    the relaxed density on one side and the SCF density on the other. Zero
    without a continuum, which is why callers add it unconditionally. The
    cavity blocks are divided over the enclosing distribution's ranks, every
    rank calling.
    """
    pcm = getattr(mf, 'with_solvent', None)
    if pcm is None:
        return 0.0
    C = mf.mo_coeff
    g_ao = C @ (0.5 * (gamma + gamma.T)) @ C.T
    return reaction_field_fock_skeleton(pcm, mf.make_rdm1(), g_ao,
                                        comm=current_comm())


def fock_partial_skeleton(mf, gamma, nocc, pending=None, numerics=None):
    """(natm, 3) two-electron skeleton for a folded Fock partial, tensor-free.

    Folding Tr[gamma F] gives the separable two-particle density

        Gamma_abcd = gamma_ab D_cd - (1/2) gamma_ac D_bd,   D the SCF density,

    whose four-permutation sum contracts against derivative integrals as
    Coulomb- and exchange-shaped terms only,

        dE_2/dR_A = sum_{a in A} [ 2 (gamma.vj[D] + D.vj[gamma])
                                   - (gamma.vk[D] + D.vk[gamma]) ]_a

    gamma and D enter E_2 symmetrically, which forces one coefficient per
    channel. A free least-squares fit cannot recover them, since the four
    contractions are linearly dependent and return unphysical weights that
    still fit exactly. Constraining by that symmetry gives 2 and -1 exactly.

    A density-fitted mean field is routed to `fock_partial_skeleton_df`
    instead, and must be. pyscf's conventional and density-fitted derivative
    J/K do not share a convention, and feeding the latter through the weights
    below gives a gradient large enough to ruin a geometry while looking
    plausible.

    pending: an open `isdf_derivatives.PendingFitAdjoint` of the force this
    skeleton joins. Its four-centre exchange channels and its grid skeleton
    are then held there (`exchange_channel_skeleton`, `xc_skeleton`) and
    evaluated by the assembly together with the other terms it holds
    (`held_skeletons`); the value returned leaves them out.
    """
    is_ks, _ = xc_hybrid_coeff(mf)
    grad = exchange_skeleton(mf, gamma, nocc, pending=pending,
                             what='the folded Fock partial skeleton',
                             numerics=numerics)
    if is_ks:
        grad = grad + xc_skeleton(mf, gamma, pending=pending)
    return grad + reaction_field_skeleton(mf, gamma)


def exchange_skeleton(mf, gamma, nocc, channels=None, coulomb=True,
                      pending=None, what='an exchange skeleton', numerics=None):
    """(natm, 3) skeleton of the folded Fock partial's two-electron part,
    Coulomb (where `coulomb`) and the exchange `channels` [(omega, weight)]
    (None: the reference's own), on the realization mf's SCF built them with
    (`isdf_jk.exchange_realization`), the one dispatch for every skeleton of
    this kind:

      * 'isdf': the Coulomb half from the density-fitted skeleton (refused
        unless the SCF's J is fitted, `require_fitted_coulomb`), the exchange
        from the ISDF factors (`isdf_fock_partial_exchange`), which the
        auxiliary-basis skeleton knows nothing about;
      * 'df': both halves from `fock_partial_skeleton_df`;
      * 'exact': four-centre Coulomb and one `exchange_channel_skeleton` per
        channel, so a range-separated hybrid carries its erf-attenuated term.

    pending: as `fock_partial_skeleton`'s, on the 'df' and 'exact' routes; on
    'isdf' the Coulomb half leaves the mean field's own there
    (`fock_partial_skeleton_df`).
    No exchange-correlation and no continuum term: the caller's.
    """
    realization = exchange_realization(mf)
    if realization == 'isdf':
        require_fitted_coulomb(mf, what)
        exchange = isdf_fock_partial_exchange(mf, gamma, channels=channels)
        if not coulomb:
            return exchange
        return fock_partial_skeleton_df(mf, auxmol_of(mf), gamma, nocc,
                                        channels=(), coulomb=True,
                                        pending=pending,
                                        numerics=numerics) + exchange
    if realization == 'df':
        return fock_partial_skeleton_df(
            mf, auxmol_of(mf), gamma, nocc, coulomb=coulomb, pending=pending,
            channels=exchange_channels(mf) if channels is None else channels,
            numerics=numerics)
    if channels is None:
        channels = exchange_channels(mf) if xc_hybrid_coeff(mf)[0] else [(0.0, 1.0)]
    C = mf.mo_coeff
    g_ao = C @ (0.5 * (gamma + gamma.T)) @ C.T
    D = mf.make_rdm1()
    grad = np.zeros((mf.mol.natm, 3))
    if coulomb:
        vj_D = grad_rhf.get_jk(mf.mol, D)[0]
        vj_g = grad_rhf.get_jk(mf.mol, g_ao)[0]
        # The Coulomb half is never range-separated and is built once.
        t = 2.0 * (np.einsum('ab,xab->xa', g_ao, vj_D, optimize=True)
                   + np.einsum('ab,xab->xa', D, vj_g, optimize=True))
        grad = functions_to_atoms(t, mf.mol)
    for omega, weight in channels:
        if weight != 0.0:
            grad = grad + exchange_channel_skeleton(mf, g_ao, D, omega, weight,
                                                    pending=pending)
    return grad


def xc_skeleton(mf, gamma, weight=1.0, pending=None):
    """(natm, 3) of weight * d/dR Tr[gamma v_xc^DFT], MO coefficients held
    fixed and the Becke grid moving with the atoms, as the energy's grid does.

    The exchange-correlation half of the Kohn-Sham Fock partial. It appears
    once, not twice. The Coulomb and exchange terms come from a four-index
    object in which gamma and the density enter symmetrically, while v_xc is
    not bilinear in the density.

    The grid's own motion is part of it. The fixed-grid derivative (the AOs
    and the density moving through the kernel) misses the points riding with
    their atoms and the Becke weights' response, which is the whole of an
    excitation force's translation residual on a Kohn-Sham reference, larger
    on a range-separated functional than on a global hybrid;
    `skeleton_tiles.xc_grid_skeleton` carries all three terms.

    It is linear in gamma, so with an open `pending` window the density is
    held there (`PendingFitAdjoint.hold_skeleton`) and zero is returned: the
    assembly takes every held density of the force through one grid pass
    (`held_skeletons`).
    """
    if mf.do_nlc():
        raise NotImplementedError(
            f'{mf.xc!r} carries a VV10 kernel, whose skeleton is not built')
    C = mf.mo_coeff
    g_ao = weight * (C @ (0.5 * (gamma + gamma.T)) @ C.T)
    D = np.asarray(mf.make_rdm1())
    if pending is not None and pending.open:
        pending.hold_skeleton(('xc', None), g_ao, D)
        return np.zeros((mf.mol.natm, 3))
    return xc_grid_skeleton(mf.mol, mf.grids, mf._numint, mf.xc, g_ao, D,
                            max_memory=mf.max_memory)


def held_skeletons(mf, pending):
    """(natm, 3) of the skeleton channels the window `pending` holds
    (`PendingFitAdjoint.hold_skeleton`): one four-centre pass per exchange
    attenuation and one grid pass, each on the summed density of every term
    that held it, added in the order they were held; 0.0 when it holds none.
    The passes' tiles are claimed from one pool (`skeleton_tiles.tile_sums`),
    so the grid's small tiles fill the time ranks would wait for the last
    four-centre tiles; each pass's sum is its own call's bits."""
    natm = mf.mol.natm
    passes, parts = [], []
    for (kind, omega), (g_ao, D) in pending.take_skeletons().items():
        if kind == 'exchange':
            passed = exchange_skeleton_pass(mf.mol, g_ao, D, omega, 1.0)
        else:
            passed = xc_grid_pass(mf.mol, mf.grids, mf._numint, mf.xc, g_ao,
                                  D, max_memory=mf.max_memory)
        # a functional without a grid part holds a pass of no tiles
        parts.append(len(passes) if passed is not None else None)
        if passed is not None:
            passes.append(passed)
    sums = tile_sums(passes, natm)
    grad = 0.0
    for p in parts:
        grad = grad + (np.zeros((natm, 3)) if p is None else sums[p])
    return grad


def fock_partial_of(eps_bar):
    """The symmetric MO Fock partial of an adjoint: diag(eps_bar) of one on
    the orbital energies, or the symmetric part of a full (norb, norb) one."""
    eps_bar = np.asarray(eps_bar, float)
    return np.diag(eps_bar) if eps_bar.ndim == 1 else 0.5 * (eps_bar + eps_bar.T)


def eps_chain_gradient(mf, eps_bar, nocc, Y_extra=None, verbose=False, *,
                       numerics, pending=None, multiplier=None, free=None,
                       timer=None):
    """(natm, 3) of sum_pq gamma_pq dF_pq/dR, with no norb^4 tensor anywhere.

    The dense engine's Lagrangian, rebuilt on Coulomb/exchange builds. Fold the
    adjoint into a Fock partial, solve for the canonical-condition multiplier,
    read the orthonormality multiplier off the stationary orbital gradient, and
    contract the skeleton. `Y_extra` carries any orbital-rotation dependence
    that is not expressible as an (F, ERI) partial.

    eps_bar: the adjoint on the orbital energies, gamma = diag(eps_bar), or a
        full symmetric MO Fock partial gamma_pq = dE/dF_pq.
    pending: the force's open fit-adjoint window, which then holds the
        skeleton's linear channels for the assembly (`fock_partial_skeleton`).
    multiplier: a `SolvedMultiplier` of an earlier solve (a relaxed density
        of the same target); taken where it serves this right-hand side,
        else Lambda is solved here.
    free: the pairs the multiplier solve solves (`solve_orbital_multipliers`);
        the others keep Lambda at zero. None solves every pair.
    timer: the chain's stage timer (`timing.stage`): the multiplier solve
        is 't_multiplier', the skeleton contraction 't_fock_skeleton'.
    """
    gamma = fock_partial_of(eps_bar)
    Y_E = fock_partial_Y(mf, gamma, nocc)
    if Y_extra is not None:
        Y_E = Y_E + Y_extra
    with stage(timer, 't_multiplier'):
        solved = (multiplier.lam, multiplier.res) if (
            multiplier is not None and free is None
            and multiplier.serves(mf, Y_E)) else solve_lambda(
                mf, Y_E, nocc, numerics, verbose=verbose, free=free)
        c = close_lagrangian(lambda Lam: fock_partial_Y(mf, Lam, nocc), Y_E,
                             mf.mo_energy, gamma, numerics=numerics,
                             verbose=verbose, solved=solved)
    with stage(timer, 't_fock_skeleton'):
        g2 = fock_partial_skeleton(mf, c.gamma, nocc, pending=pending,
                                   numerics=numerics)
        g1 = one_electron_skeleton_split(mf.mol, mf,
                                         *lagrangian_ao_densities(mf, [c]),
                                         comm=current_comm())[0]
    return g1 + g2, {'stationarity': c.stationarity, 'multiplier_res': c.res}


def relaxed_density_mo(mf, eps_bar, nocc, Y_extra=None, environment=False, *,
                       numerics):
    """The orbital-relaxed density of a target, gamma + Lambda in the MO basis
    of `mf`: d target / d h = Tr[C (gamma + Lambda) C^T h] for any one-electron
    perturbation h, from the same Fock partial and orbital-rotation gradient
    `eps_chain_gradient` folds into a force.

    environment=False solves the multiplier with the response kernel of the
    gas phase on the mean field's orbitals: the continuum's surface charges
    stay those of the ground state, as a state-specific term needs (the
    classical E_SS already holds the solvent's whole linear answer to the
    density, and a responding kernel would count the mutual polarization a
    second time). environment=True is the force's own multiplier.
    """
    gamma, solved = relaxed_multiplier(mf, eps_bar, nocc, Y_extra=Y_extra,
                                       environment=environment,
                                       numerics=numerics)
    return gamma + solved.lam, solved.res


def relaxed_multiplier(mf, eps_bar, nocc, Y_extra=None, environment=False, *,
                       numerics):
    """(gamma, `SolvedMultiplier`) of `relaxed_density_mo`: the MO Fock
    partial and the multiplier solved for it, whose sum is the relaxed
    density."""
    gamma = fock_partial_of(eps_bar)
    Y_E = fock_partial_Y(mf, gamma, nocc, environment=environment)
    if Y_extra is not None:
        Y_E = Y_E + Y_extra
    Lam, res = solve_lambda(mf, Y_E, nocc, numerics=numerics,
                            environment=environment)
    return gamma, SolvedMultiplier(mf, Y_E, Lam, res)


def exchange_channel_skeleton(mf, g_ao, D, omega, weight, pending=None):
    """(natm, 3) of weight * d/dR of one exchange channel, four-centre.

    omega = 0 is the ordinary full-range build, and a nonzero one is the
    erf-attenuated channel of a range-separated hybrid.

    The long-range channel is not density fitted, and that is forced. Its
    auxiliary metric (P|erf(omega r)/r|Q) goes rank-deficient, and the
    derivative of a truncated pseudo-inverse is not -V^-1 dV V^-1, so a fitted
    skeleton is wrong there at any threshold. Four-centre derivative integrals
    have no metric and no such failure.

    `skeleton_tiles.exchange_skeleton_tiled` takes both densities through
    one direct pass of pyscf's derivative exchange (`pyscf.grad.rhf.get_jk`'s
    K, not `mf.Gradients()`, which on a fitted mean field returns the fitted
    derivative J/K), its rows in fixed shell tiles dealt over the ranks of
    the current region.

    The pass is linear in g_ao at fixed D, so with an open `pending` window
    weight * g_ao is held there and zero is returned (`held_skeletons` makes
    the one pass of every term of the force on this channel).
    """
    if pending is not None and pending.open:
        pending.hold_skeleton(('exchange', float(omega)), weight * g_ao, D)
        return np.zeros((mf.mol.natm, 3))
    return exchange_skeleton_tiled(mf.mol, g_ao, D, omega, weight)


def fock_partial_skeleton_df(mf, auxmol, gamma, nocc, channels=((0.0, 1.0),),
                             coulomb=True, pending=None, numerics=None):
    """(natm, 3) two-electron skeleton for a density-fitted mean field.

    pyscf's conventional derivative J/K and its density-fitted one do not share
    a convention, so this skeleton is built from the three- and two-centre
    adjoints directly, both gated against finite differences of the integrals.

    With (ab|cd) = sum_PQ J[ab,P] Vinv[P,Q] J[cd,Q] and the folded density
    Gamma_abcd = gamma_ab D_cd - gamma_ac D_bd / 2,

        E_2 = a^T Vinv b - (1/2) sum_PQ Vinv[P,Q] T[P,Q]
        a_P = sum_ab gamma_ab J[ab,P],   b_P = sum_cd D_cd J[cd,P]
        T_PQ = tr[gamma J^P D J^Q]      (symmetric)

    whose adjoints are

        Jbar[ab,P] = gamma_ab (Vinv b)_P + D_ab (Vinv a)_P - [gamma K^P D]_ab
        Vbar       = -(Vinv a)(Vinv b)^T + (1/2) Vinv T Vinv      (symmetrized)

    with K^P = sum_Q Vinv[P,Q] J^Q. Nothing of the (nao, nao, naux) shape is
    formed: `skeleton_tiles.fitted_fock_skeleton` streams the three-centre
    integrals and their derivatives over fixed auxiliary tiles, the tiles
    divided over the current ranks and their (natm, 3) addends reduced once.
    Every omega = 0 channel is one exchange at the channels' summed weight;
    a long-range one is the four-centre `exchange_channel_skeleton`, its
    derivative pass dealt over the current ranks in fixed shell tiles. The exchange term costs naux nao^2 nocc, what
    density-fitted exchange costs anywhere.

    `channels` is `exchange_channels(mf)`, and a range-separated hybrid's
    second channel carries its own density fit. `coulomb=False` leaves the
    exchange alone, which is what the Sigma_x - v_xc correction needs. On a
    Kohn-Sham reference the XC half comes from `xc_skeleton`, which the caller
    adds. pending: the force's open fit-adjoint window, which then holds the
    long-range channels (`exchange_channel_skeleton`). Where the mean field's
    own force follows in that window and takes its fitted Coulomb term alone
    (an interpolated exchange), this pass makes that term beside its own and
    leaves it there (`PendingFitAdjoint.hold_coulomb`).
    """
    C = mf.mo_coeff
    g_ao = C @ (0.5 * (gamma + gamma.T)) @ C.T
    D = mf.make_rdm1()
    full = 0.0
    for omega, weight in channels:
        if omega == 0.0:
            full += weight
    occ = mf.mo_occ
    with_own = (coulomb and pending is not None and pending.open
                and pending.mean_field and interpolated_exchange(mf))
    grad = fitted_fock_skeleton(
        mf.mol, auxmol, g_ao, D,
        occ=C[:, occ > 0] * np.sqrt(occ[occ > 0]) if full else None,
        coulomb=coulomb, exchange=full, numerics=numerics,
        coulomb_energy=with_own)
    if with_own:
        grad, own = grad
        pending.hold_coulomb(auxmol, D, own)
    for omega, weight in channels:
        if omega != 0.0 and weight != 0.0:
            grad = grad + exchange_channel_skeleton(mf, g_ao, D, omega,
                                                    weight, pending=pending)
    return grad
