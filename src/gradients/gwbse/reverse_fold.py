"""The reverse fold of the excited-state chain: Casida-level adjoints to nuclei.

Everything below the Casida step is linear in its seed, so the quasiparticle,
screening, reaction-field and Kohn-Sham stages carry dOmega_n or an interstate
element alike. `ExcitedStateChain` inherits these methods.
"""
from dataclasses import dataclass

import time
import numpy as np

from src.Base.numerics.constants import (FIT_CHOLESKY_BLOCK,
                                         ZERO_FREQUENCY_ROUTES)
from src.Base.utils.parallel.mpi_grid import current_comm
from src.Base.utils.timing import stage
from src.environments.environment import dresses_interaction
from src.gradients.mean_field_response import SummedMultiplier
from src.gradients.gwbse.bse_isdf import screening_backward
from src.gradients.gwbse.bse_df import df_screening_backward
from src.gradients.gwbse.element_derivative import extra_bra
from src.gradients.gwbse.qp_factors import is_density_fitted
from src.gradients.gwbse.reaction_field_adjoint import (
    added_reaction_field_adjoint, offdiagonal_reaction_field_seeds,
    reaction_field_backward, reaction_field_matrix_seeds)
from src.gradients.isdf_adjoint_pieces import GaugeAdjoint
from src.gradients.rpa.space_time_adjoint import chi0_backward, chi0_backward_rows
from src.Base.factorization.factor_storage import as_tiles, is_tiled


@dataclass(eq=False)
class ReverseState:
    """The adjoints one reverse pass accumulates stage by stage: the seeds of
    X_mo, D and eps, the bare-factor and screening-gauge adjoints, and what
    the stages hand each other (set solve output, static weights, split)."""

    xc: object
    block: object
    x_bar: object
    d_bar: object
    d_sigma: object
    d_bar_bare: object
    eps_bar: np.ndarray
    mask: np.ndarray
    lam: object
    qp_h: object
    seed_set: np.ndarray
    pairs: tuple
    h_bar: object = None
    seed_roots: np.ndarray = None
    seed_outside: np.ndarray = None
    qp_out: dict = None
    split: object = None
    d_w: object = None
    d_bar_w: object = None
    t_bar: object = None
    chi0_bar: object = None
    w_corr: np.ndarray = None
    y_extra: np.ndarray = None


@dataclass(eq=False)
class HeldReverse:
    """A root's reverse pass a relaxed density stopped at the integrals:
    its `ReverseState`, the Casida `solution` it was taken off, and the
    multiplier the density solved (`SolvedMultiplier`), which a force on
    the same solution finishes (`ExcitedStateChain.excitation_gradient`)."""

    state: ReverseState
    solution: object
    multiplier: object


@dataclass(eq=False)
class BareScreeningTerm:
    """The adjoints of a term beside the excitation energy that reads the
    static screening W, the factor D and X_mo in the BARE auxiliary gauge
    (`one_shot_solvation`): `w_bar` (naux, naux) symmetric, `x_bar` and
    `d_bar` laid out as the reverse pass's own (`ReversePass.adjoint_rows`; on
    the density-fitted factor x_bar on B and no d_bar), `bra`, None or the
    (X, Y) that stands for the root on one side of its element, its
    amplitudes' response added, and `y_extra`, None or the (norb, norb)
    orbital-rotation gradient of a further functional of the mean field's
    density. They ride the excitation's own reverse pass:
    one screening sweep, one self-energy sweep, one orbital response."""

    w_bar: np.ndarray
    x_bar: object
    d_bar: object = None
    bra: tuple = None
    y_extra: np.ndarray = None


class ReversePass:
    """The reverse pass from the Casida adjoints to the nuclear gradient."""

    def __init__(self, chain):
        self.chain = chain

    def adjoint_rows(self, x_mo):
        """The tile edge the factors' adjoints are held in over the ranks,
        or None serially, where they are whole.

        Over more than one rank every adjoint of X_mo and D is `GridTileRows`
        in the row fit's tiles (`fit_block`, `FIT_CHOLESKY_BLOCK` on the
        replicated fit), owned t % size: the sweeps are tile-major and the
        fit adjoint reads the same tiles, so no rank holds a whole pair. The
        factors' own layout, sliced or whole, reaches the same calls, so the
        two layouts keep one force.
        """
        comm = current_comm()
        if comm is None or comm.Get_size() < 2:
            return None
        return FIT_CHOLESKY_BLOCK if self.chain.fit_block is None else self.chain.fit_block

    @staticmethod
    def as_rows(a, block):
        """`a` as `GridTileRows` in tiles of `block`: a whole array cut to
        this rank's tiles, verbatim, and tiles handed back as they are."""
        return as_tiles(a, block, current_comm())

    def fold_to_nuclei(self, shared, eqp_bar, x_bar, d_bar, w_bar,
                       release_tape=True, h_bar=None, term=None):
        """(natm, 3) from the four Casida-level adjoints, and diagnostics.

        Everything below the Casida step is LINEAR in the seed, so the same
        sequence -- quasiparticle, screening, reaction field, Kohn-Sham
        correction, integrals -- carries dOmega_n and the interstate element
        <m| dH |n> without knowing which it is holding.

        x_bar and d_bar are CONSUMED: every stage's adjoint is added into them
        in place, in the order the sums always ran, and dropped, so the
        reverse pass holds one pair of the factors' shape beside the stage
        at work however many stages feed it.

        Over ranks the pair is `GridTileRows` (`adjoint_rows`): the
        seeds are cut to this rank's tiles, and the quasiparticle and chi0
        sweeps return their adjoints in the same tiles, tile-major.

        release_tape: drop the forward's quasiparticle tape after reading it.
        False where more reverse passes follow off the same forward
        (`StateManifold.evaluate`), which releases it once at the end; each
        of them then reads proj(tau) and the slices instead of sweeping them.
        `shared` is the forward the seeds are of (`SharedForward`); the
        static correction it read is reused.

        h_bar: the adjoint on the quasiparticle Hamiltonian's off-diagonal
        elements (`one_body_seed`), None on the diagonal route.
        term: a `BareScreeningTerm` whose adjoints join the screening stage's,
        or None.
        """
        return self._fold_integrals(shared, self.fold_to_integrals(
            shared, eqp_bar, x_bar, d_bar, w_bar, release_tape=release_tape,
            h_bar=h_bar, term=term))

    def fold_to_integrals(self, shared, eqp_bar, x_bar, d_bar, w_bar,
                          release_tape=True, h_bar=None, term=None):
        """The `ReverseState` of `fold_to_nuclei` at its integrals: the
        quasiparticle, screening and reaction-field stages folded."""
        if self.chain.residue_route in ZERO_FREQUENCY_ROUTES:
            return self._fold_zero_frequency(shared, eqp_bar, x_bar, d_bar,
                                             w_bar, release_tape, h_bar, term)
        switched = None if shared.qp_h is None else shared.qp_h.switch
        block = None if shared.qp_h is None else shared.qp_h.ks_block
        ks_adj, w_seed = None, None
        if block is not None and h_bar is not None:
            # a Kohn-Sham pair's elements at one energy (`qp_ks_block`): its
            # diagonal and coupling consumed, the mode B element's adjoint
            # passed on, and its switch's seed on the units' energies
            start = time.perf_counter()
            h_bar, w_seed, ks_adj = block.backward(h_bar)
            self.chain.qp_ks_block_backward_seconds = (
                getattr(self.chain, 'qp_ks_block_backward_seconds', 0.0)
                + time.perf_counter() - start)
            eqp_bar = np.asarray(eqp_bar, float) + w_seed
        if switched is not None and switched.blend is not None:
            # the inside-scissor members' shared shifts move with s
            eqp_bar = (np.asarray(eqp_bar, float)
                       + switched.blend.seeds(np.asarray(eqp_bar, float)))
        if switched is not None and h_bar is not None:
            # the switched elements are s times the window's: their adjoint
            # is h_bar scaled, and s moves with the units' energies, a seed
            # on a lone root's eps^QP and on a group's H (`qp_switch`)
            h_bar, m = switched.seeds(h_bar)
            eqp_bar = np.asarray(eqp_bar, float) + np.diag(m)
            if switched.energy_blend is not None:
                # a Kohn-Sham near-degenerate set's links read its blended
                # energies (`KSEnergyBlend`): their seeds (the switch's and
                # the pairs' s) pass back onto every member's root and, by
                # the blend's weights, onto the Kohn-Sham energies
                ks_adj = self._energy_blend_backward(
                    switched, m, w_seed, eqp_bar, ks_adj, len(eqp_bar))
            np.fill_diagonal(m, 0.0)
            h_bar = h_bar + m
        st = self._fold_seeds(shared, eqp_bar, x_bar, d_bar, h_bar, ks_adj)
        self._fold_quasiparticle(shared, st, eqp_bar, release_tape)
        self._fold_screening(shared, st, w_bar, term)
        self._fold_reaction_field(shared, st, eqp_bar)
        return st

    def _fold_zero_frequency(self, shared, eqp_bar, x_bar, d_bar, w_bar,
                             release_tape, h_bar, term=None):
        """The `ReverseState` at the integrals of a chain whose
        quasiparticle Hamiltonian is taken at zero imaginary frequency
        (`qp_zero_frequency`): the adjoint on the whole H through its tape,
        and the static screening's. The adjoint on F is the weight matrix of
        the static correction and, on its diagonal, part of eps_bar. In a
        continuum the self-energy's D adjoint lands on the bare factor it
        screened with, and the reaction field, added to the solved H, takes
        the seed on H itself."""
        x_mo, eps, d_bare = shared.x_mo, shared.eps, shared.d_bare
        if shared.resolved is not None:
            self.chain.resolved_view = shared.resolved
        block = self.adjoint_rows(x_mo)
        if block is not None:
            x_bar = self.as_rows(x_bar, block)
            d_bar = self.as_rows(d_bar, block)
        d_bar_bare = (None if d_bare is None
                      else self.chain.zero_adjoint(d_bare, block))
        if d_bar_bare is not None and block is not None:
            d_bar_bare = self.as_rows(d_bar_bare, block)
        seed = np.diag(np.asarray(eqp_bar, float))
        if h_bar is not None:
            seed = seed + h_bar
        with self.chain.phase('t_qp_backward'):
            (eps_bar, x_qp, d_qp), f_bar = shared.qp_tape.backward(seed, block)
        if release_tape:
            shared.qp_tape.release()
        x_bar += x_qp
        if d_qp is None:
            pass
        elif d_bare is None:
            d_bar += d_qp
        else:
            d_bar_bare += d_qp
        del x_qp, d_qp
        st = ReverseState(
            xc=None, block=block, x_bar=x_bar, d_bar=d_bar,
            d_sigma=shared.d if d_bare is None else d_bare,
            d_bar_bare=d_bar_bare, eps_bar=eps_bar, mask=np.zeros(len(eps), bool),
            lam=f_bar, qp_h=shared.qp_h, seed_set=np.zeros(0), pairs=(),
            h_bar=h_bar, w_corr=np.diag(f_bar).copy())
        self._fold_screening(shared, st, w_bar, term)
        if shared.shift is not None:
            self._fold_reaction_matrix(shared, st, eqp_bar)
        return st

    def _fold_reaction_matrix(self, shared, st, eqp_bar):
        """The adjoint of the reaction field on every element of a
        zero-frequency Hamiltonian (`QuasiparticleSet.zero_frequency_solve`):
        Eq. (18) at the seed on the diagonal and the matrix between the
        near-degenerate orbitals at h_bar times their weight, whose own
        slope lands on eps; the chi0 seeds ride in the sweep that carries
        the kernel's (`_fold_reaction_field`)."""
        from src.gradients.gwbse.qp_zero_frequency import (
            near_degenerate_weights)
        factors = (shared.x_mo, st.d_w, shared.d_bare, shared.eps,
                   self.chain.nocc)
        with self.chain.phase('t_reaction_field_backward'):
            dressed, bare = st.chi0_bar, None
            if st.h_bar is not None and shared.qp_h.reaction is not None:
                h_bar = 0.5 * (st.h_bar + st.h_bar.T)
                weights, slopes = near_degenerate_weights(
                    shared.eps, self.chain.nocc, self.chain.qp_ks_block)
                st.eps_bar = st.eps_bar + 2.0 * np.sum(
                    h_bar * shared.qp_h.reaction * slopes, axis=1)
                terms, (seed, bare) = reaction_field_matrix_seeds(
                    h_bar * weights, *factors, shared.screening, block=st.block)
                st.eps_bar = added_reaction_field_adjoint(
                    st.eps_bar, st.x_bar, st.d_bar_w, st.d_bar_bare, terms)
                dressed = seed if dressed is None else dressed + seed
            st.eps_bar = added_reaction_field_adjoint(
                st.eps_bar, st.x_bar, st.d_bar_w, st.d_bar_bare,
                reaction_field_backward(
                    np.asarray(eqp_bar, float), *factors,
                    grid=self.chain.w_grid, screening=shared.screening,
                    block=st.block, dressed_chi0_bar=dressed,
                    bare_chi0_bar=bare))

    @staticmethod
    def _energy_blend_backward(switched, m, w_seed, eqp_bar, ks_adj, norb):
        """Move the seeds on the blended energies of `switched` onto the
        members' roots (eqp_bar, in place) and the Kohn-Sham energies
        (ks_adj.eps, a fresh `KSBlockAdjoint` when there is none)."""
        from src.gradients.gwbse.qp_ks_block import KSBlockAdjoint
        blend = switched.energy_blend
        seed = {p: float(m[p, p]) + (0.0 if w_seed is None
                                     else float(w_seed[p]))
                for p in blend.rows}
        w_bar, eps_bar = blend.backward(seed, switched.roots, norb)
        for p in set(seed) | set(w_bar):
            eqp_bar[p] += w_bar.get(p, 0.0) - seed.get(p, 0.0)
        if ks_adj is None:
            ks_adj = KSBlockAdjoint(norb)
        ks_adj.eps += eps_bar
        return ks_adj

    def _fold_seeds(self, shared, eqp_bar, x_bar, d_bar, h_bar, ks_adj=None):
        """The reverse pass's state: the seeds cut to tiles, the shared
        correction and the quasiparticle Hamiltonian's backward."""
        x_mo, d, eps, d_bare = shared.x_mo, shared.d, shared.eps, shared.d_bare
        # the conventions in the indices the forward read them in
        if shared.resolved is not None:
            self.chain.resolved_view = shared.resolved
        xc = shared.xc_correction
        block = self.adjoint_rows(x_mo)
        if block is not None:
            x_bar, d_bar = self.as_rows(x_bar, block), self.as_rows(d_bar,
                                                                      block)
        d_sigma = d if d_bare is None else d_bare
        d_bar_bare = (None if d_bare is None
                      else self.chain.zero_adjoint(d_bare, block))
        if d_bar_bare is not None and block is not None:
            d_bar_bare = self.as_rows(d_bar_bare, block)
        eps_bar = np.zeros_like(eps)
        mask = self.chain.quasiparticles.outside_window(len(eps))
        lam = None
        qp_h = shared.qp_h
        # a near-degenerate block's shared correction: the mean seed on
        # its roots, the remainder straight onto its eigenvalues
        seed_set, eps_direct = self.chain.quasiparticles.block_seeds(eqp_bar)
        eps_bar += eps_direct
        pairs = ()
        roots = outside = None
        if qp_h is not None:
            # a group's members are H's diagonal, not their own roots
            grouped, eps_h, pairs, lam, roots, outside = (
                self.chain.quasiparticles.qp_hamiltonian_backward(
                    qp_h, h_bar, eqp_bar, eps, ks_adj))
            seed_set[grouped] = 0.0
            eps_bar += eps_h
        return ReverseState(
            xc=xc, block=block, x_bar=x_bar, d_bar=d_bar, d_sigma=d_sigma,
            d_bar_bare=d_bar_bare, eps_bar=eps_bar, mask=mask, lam=lam,
            qp_h=qp_h, seed_set=seed_set, pairs=pairs, h_bar=h_bar,
            seed_roots=roots, seed_outside=outside)

    @staticmethod
    def root_seeds(st):
        """The seeds on the set's roots: the BSE diagonal's, and the
        off-diagonal window's on the lone orbitals' roots (`seed_roots`),
        which ride the root's Z but not the reaction field added after."""
        return (st.seed_set if st.seed_roots is None
                else st.seed_set + st.seed_roots)

    def _fold_quasiparticle(self, shared, st, eqp_bar, release_tape):
        """The set's proj(tau) sweep and the seed outside it, added into the
        adjoints."""
        mf, x_mo, eps, mu = shared.mf, shared.x_mo, shared.eps, shared.mu
        d_bare, shift, qp_tape = shared.d_bare, shared.shift, shared.qp_tape
        # the whole set folds through ONE proj(tau) sweep
        with self.chain.phase('t_qp_backward'):
            if st.xc is None:
                st.xc = self.chain.xc_correction(mf, self.chain.resolved.qp_set, shift)
            (_, e_qp, x_qp, d_qp), st.qp_out = self.chain.quasiparticles.qp_set_solve(
                x_mo, st.d_sigma, eps, mu, st.xc, self.root_seeds(st),
                tape=qp_tape, rows_block=st.block, pairs=st.pairs)
        # read once: its proj(tau) rows and slices are not held through
        # the rest of the reverse pass unless another reverse follows; the
        # solve may hand back the forward's own tape (the continued
        # self-energy), which then stays for that reverse
        for tape in (qp_tape, st.qp_out.pop('tape', None)):
            if tape is not None and (release_tape or tape is not qp_tape):
                tape.release()
        st.eps_bar += e_qp
        # Outside the set eps^QP_p is eps_p, or eps_p plus a FROZEN
        # tier scissor: a constant either way, so the seed passes straight
        # to the mean-field eigenvalue and the shift adds no term of its own.
        # The off-diagonal window's seed on the scissored energies rides
        # with it (`seed_outside`), never with the reaction field.
        outside = (eqp_bar if st.seed_outside is None
                   else eqp_bar + st.seed_outside)
        st.eps_bar[st.mask] += outside[st.mask]
        # a curve's Delta(eps_p) moves with eps_p: its slope rides too
        for idx, _, slope in self.chain.quasiparticles.curve_at(eps):
            st.eps_bar[idx] += outside[idx] * slope
        st.x_bar += x_qp
        # Sigma screened with the BARE factor, so its adjoint lands there;
        # the density-fitted factor has no second one (d_qp None)
        if d_qp is None:
            pass
        elif d_bare is None:
            st.d_bar += d_qp
        else:
            st.d_bar_bare += d_qp
        del x_qp, d_qp

    def _fold_screening(self, shared, st, w_bar, term=None):
        """The static screening's adjoint through chi0, and a split
        continuum's T W_s T^T.

        In a continuum the kernel's W is the dressed screening Eq. (18)
        reads as well, on the same factors and grid: its chi0 adjoint is
        handed to the reaction field (`st.chi0_bar`) and swept there with
        Eq. (18)'s own, one sweep for both.

        term: a `BareScreeningTerm`, whose screening is the one swept here
        (its caller made sure that one is bare)."""
        x_mo, d, eps, w_aux = shared.x_mo, shared.d, shared.eps, shared.w_aux
        shift, split = shared.shift, shared.split
        d_w, d_bar_w, t_bar = d, st.d_bar, None
        if split is not None:
            # W' = T W_s T^T: W_s's adjoint, and T's for the two roots
            d_w = split.d
            d_bar_w = self.chain.zero_adjoint(d_w, st.block)
            if st.block is not None:
                d_bar_w = self.as_rows(d_bar_w, st.block)
            t_bar = (w_bar + w_bar.T) @ split.t @ split.w
            w_aux, w_bar = split.w, split.t.T @ w_bar @ split.t
        if term is not None:
            w_bar = w_bar + term.w_bar
        with self.chain.phase('t_screening_backward'):
            chi0_bar = screening_backward(w_aux, w_bar)
            if shift is not None:
                st.chi0_bar = chi0_bar
            elif is_density_fitted(x_mo):
                e2, x2 = df_screening_backward(w_aux, w_bar, x_mo.B, eps,
                                               self.chain.nocc,
                                               self.chain.static_grid)
                d2 = None
            elif st.block is None:
                e2, x2, d2 = chi0_backward(chi0_bar[None, :, :], x_mo, d_w,
                                           eps, self.chain.nocc, self.chain.w_grid)
            else:
                e2, x2, d2 = chi0_backward_rows(chi0_bar[None, :, :], x_mo,
                                                d_w, eps, self.chain.nocc,
                                                self.chain.w_grid, block=st.block)
        if shift is None:
            st.eps_bar = st.eps_bar + e2
            st.x_bar += x2
            if d2 is not None:
                d_bar_w += d2
            del x2, d2
        if term is not None:
            st.x_bar += term.x_bar
            if term.d_bar is not None:
                d_bar_w += term.d_bar
            st.y_extra = term.y_extra
        st.split, st.d_w, st.d_bar_w, st.t_bar = split, d_w, d_bar_w, t_bar

    def _fold_reaction_field(self, shared, st, eqp_bar):
        """The reaction field's adjoint and the static weights each
        orbital's correction rides at."""
        x_mo, eps, d_bare = shared.x_mo, shared.eps, shared.d_bare
        shift, screening = shared.shift, shared.screening
        d_w, qp_h, lam = st.d_w, st.qp_h, st.lam
        w_corr = np.zeros(len(eps))
        # Z PER STATE, as on the single-quasiparticle path: each orbital in
        # the set has its own pole strength and its own correction, so one
        # shared factor would be as wrong as none.
        w_corr[self.chain.resolved.qp_set] = st.qp_out['z'] * self.root_seeds(st)
        if lam is not None:
            # inside a group the static term is e0's, at Lambda's weight
            for g in qp_h.groups:
                w_corr[list(g.orbitals)] = np.diag(lam)[list(g.orbitals)]
        # Sigma^env is added after every G0W0 solve, whole
        # (`add_reaction_field`): no Newton equation renormalizes it, so it
        # rides at the bare adjoint everywhere -- the set's own seed (a
        # degenerate block's mean), H's on a group, and eqp_bar outside the
        # window, where `env_static_outside` put it on the BSE diagonal.
        w_env = np.zeros(len(eps))
        w_env[self.chain.resolved.qp_set] = st.seed_set
        for g in (qp_h.groups if qp_h is not None else ()):
            w_env[list(g.orbitals)] = eqp_bar[list(g.orbitals)]
        w_env[st.mask] = eqp_bar[st.mask]
        if shift is not None:
            with self.chain.phase('t_reaction_field_backward'):
                seeds = (st.chi0_bar, None)
                if lam is not None and st.h_bar is not None:
                    # the quasiparticle Hamiltonian's <p|Sigma^env|q>, added
                    # to the solved H, at the seed H_bar itself (zero without
                    # one); its chi0 seeds ride on Eq. (18)'s sweep
                    terms, (dressed, bare) = offdiagonal_reaction_field_seeds(
                        [2.0 * st.h_bar[p, q] for _, _, p, q in qp_h.pairs],
                        [(p, q) for _, _, p, q in qp_h.pairs], x_mo, d_w,
                        d_bare, eps, self.chain.nocc, grid=self.chain.w_grid,
                        screening=screening, block=st.block)
                    st.eps_bar = added_reaction_field_adjoint(
                        st.eps_bar, st.x_bar, st.d_bar_w, st.d_bar_bare, terms)
                    seeds = (dressed if st.chi0_bar is None
                             else st.chi0_bar + dressed, bare)
                st.eps_bar = added_reaction_field_adjoint(
                    st.eps_bar, st.x_bar, st.d_bar_w, st.d_bar_bare,
                    reaction_field_backward(
                        w_env, x_mo, d_w, d_bare, eps, self.chain.nocc,
                        grid=self.chain.w_grid, screening=screening,
                        block=st.block, dressed_chi0_bar=seeds[0],
                        bare_chi0_bar=seeds[1]))
        st.w_corr = w_corr

    def _fock_partial(self, st):
        """The adjoint on the Kohn-Sham Fock matrix: the orbital energies'
        (st.eps_bar), and where the multiplier solve holds pairs
        (`interstate_gradient_of`'s `held`) a held pair's off-diagonal one,
        a group's Lambda there. A held pair takes no canonical rotation, so
        its Fock element is not held at zero, and Lambda, the adjoint on the
        group's e0 = F + Sigma_x - v_xc, is the adjoint on it; a canonical
        pair's element stays zero and takes none."""
        free = getattr(self.chain, '_multiplier_free', None)
        if free is None or st.lam is None:
            return st.eps_bar
        held = ~np.asarray(free, bool)
        np.fill_diagonal(held, False)
        return np.diag(st.eps_bar) + np.where(held, st.lam, 0.0)

    def _fold_integrals(self, shared, st):
        """The integrals' and the fit's adjoint into the nuclei, with the
        gauge adjoints of a split continuum."""
        mol, mf, auxmol, crd = shared.mol, shared.mf, shared.auxmol, shared.crd
        x_mo = shared.x_mo
        split, lam, t_bar = st.split, st.lam, st.t_bar
        root_bar, gauges = None, ()
        if split is None:
            d_bar = st.d_bar_w
        else:
            d_bar = st.d_bar
            # T = R_inf^-1 R_s: each root's adjoint joins its own gauge
            root_bar = -np.linalg.solve(split.root_inf.T, t_bar @ split.t.T)
            gauges = (GaugeAdjoint(st.d_bar_w, split.environment,
                                   root_bar=np.linalg.solve(split.root_inf.T,
                                                            t_bar)),)
        # the Sigma_x - v_xc skeleton's fit adjoint rides the assembly's
        with self.chain.one_fit_adjoint(mf) as pending:
            # the Hamiltonian's off-diagonal static term rides at its own
            # weight beside the Z-renormalized diagonal
            static = st.w_corr
            if lam is not None and self.chain.is_ks:
                static = np.diag(st.w_corr) + lam - np.diag(np.diag(lam))
            with stage(None, 't_xc_chain'):
                y_xc, g_xc = self.chain.xc_chain(mf, static, pending=pending)
            y_xc = summed_adjoint(y_xc, st.y_extra)
            fock, x_bar = self._fock_partial(st), st.x_bar
            riding = getattr(self.chain, '_riding', None)
            d_bar_bare = st.d_bar_bare
            if riding is not None:
                fock, x_bar, d_bar, d_bar_bare, y_xc = riding_sums(
                    riding, x_mo, fock, x_bar, d_bar, d_bar_bare, y_xc,
                    split, root_bar,
                    dresses_interaction(self.chain.environment_at(mol),
                                        auxmol))
            held = getattr(self.chain, '_held_multiplier', None)
            if (riding is not None and held is not None
                    and riding.multiplier is not None):
                # both relaxed densities solved their parts: their sum
                # serves the summed right-hand side (`SummedMultiplier`)
                self.chain._held_multiplier = SummedMultiplier(
                    (held, riding.multiplier), self.chain.nocc)
            try:
                grad, diags = self.chain.nuclear_gradient(
                    mol, mf, auxmol, crd, x_mo, fock, x_bar, d_bar,
                    y_extra=y_xc, g_extra=g_xc, d_bar_bare=d_bar_bare,
                    root_bar=root_bar, gauges=gauges)
            finally:
                self.chain._held_multiplier = held
        return grad, dict(diags, **self.chain.conventions.outside_record())

    def root_gradient(self, shared, solution, root, release_tape=True):
        """(dOmega_root/dR, diagnostics) off one forward and its Casida
        solution. Clocked as `excitation_gradient` (once, where a caller's
        clock of that name is open already)."""
        with stage(None, 'excitation_gradient'):
            with self.chain.phase('t_bse_backward'):
                seeds = self.chain.follower.casida_seeds(shared, solution, root)
                h_bar = self.chain.quasiparticles.one_body_seed(shared, solution,
                                                                root)
            grad, diags = self.fold_to_nuclei(shared, *seeds,
                                              release_tape=release_tape,
                                              h_bar=h_bar)
        return grad, self._root_record(diags, solution, root)

    def gradient_with(self, shared, solution, root, term, release_tape=True):
        """(d(Omega_root + term)/dR, diagnostics) with the explicit nuclear
        dependence of `term` (a `BareScreeningTerm`) left out: `root_gradient`
        with the term's adjoints riding and, where its amplitudes respond, the
        term's bra on one side of the root's element."""
        solved, bra = solution, None
        if term.bra is not None:
            solved, bra = extra_bra(solution, *term.bra)
        with stage(None, 'excitation_gradient'):
            with self.chain.phase('t_bse_backward'):
                seeds = self.chain.follower.casida_seeds(shared, solved, root,
                                                         bra)
                h_bar = self.chain.quasiparticles.one_body_seed(
                    shared, solved, root, bra)
            grad, diags = self.fold_to_nuclei(shared, *seeds,
                                              release_tape=release_tape,
                                              h_bar=h_bar, term=term)
        return grad, self._root_record(diags, solution, root)

    def root_state(self, shared, solution, root, release_tape=True):
        """The `ReverseState` of dOmega_root at the integrals
        (`fold_to_integrals`), off one forward and its Casida solution.
        Clocked as `excitation_gradient`: the first part of the pass a
        relaxed density runs and its force finishes."""
        with stage(None, 'excitation_gradient'):
            with self.chain.phase('t_bse_backward'):
                seeds = self.chain.follower.casida_seeds(shared, solution, root)
                h_bar = self.chain.quasiparticles.one_body_seed(shared, solution,
                                                                root)
            return self.fold_to_integrals(shared, *seeds,
                                          release_tape=release_tape,
                                          h_bar=h_bar)

    def integrals_gradient(self, shared, solution, root, st):
        """(dOmega_root/dR, diagnostics) from the root's reverse state `st`
        at the integrals (`root_state`), which it consumes. Clocked as
        `excitation_gradient`, as `root_gradient` is."""
        if shared.resolved is not None:
            self.chain.resolved_view = shared.resolved
        with stage(None, 'excitation_gradient'):
            grad, diags = self._fold_integrals(shared, st)
        return grad, self._root_record(diags, solution, root)

    @staticmethod
    def _root_record(diags, solution, root):
        return dict(diags, omega=float(solution.omega[root]), root=int(root))

    def interstate_gradient_of(self, shared, solution, m, n,
                               release_tape=True, held=None):
        """(d<m|H|n>/dR, diagnostics) off one forward and its Casida
        solution.

        held: (norb, norb) booleans, the orbital pairs whose rotation the
        multiplier solve holds at zero (a derivative coupling's degenerate
        pairs, `orbital_coupling.coupling_degenerate_pairs`, which its
        configuration term holds too); None solves every pair."""
        with self.chain.phase('t_bse_backward'):
            seeds = self.chain.follower.casida_seeds(shared, solution, n, m)
            h_bar = self.chain.quasiparticles.one_body_seed(shared, solution, n, m)
        if held is not None:
            self.chain._multiplier_free = ~np.asarray(held, bool)
        try:
            grad, diags = self.fold_to_nuclei(shared, *seeds,
                                              release_tape=release_tape,
                                              h_bar=h_bar)
        finally:
            self.chain._multiplier_free = None
        om = solution.omega
        return grad, dict(diags, omega_m=float(om[m]), omega_n=float(om[n]),
                          gap=float(om[n] - om[m]))


def summed_adjoint(a, b):
    """a + b of two adjoints on one grid array, either whole or in an
    adjoint's grid tiles (`GridTileRows`, which adds a whole array's rows or
    another of its layout in place); b None is a."""
    if b is None:
        return a
    if a is None:
        return b
    if is_tiled(a):
        a += b
        return a
    if is_tiled(b):
        b += a
        return b
    return np.asarray(a) + np.asarray(b)


def negated_adjoint(a):
    """-a of an adjoint, whole or in grid tiles (`GridTileRows`, turned over
    in place); None stays None."""
    if a is None:
        return None
    if is_tiled(a):
        a.rows *= -1.0
        return a
    return -np.asarray(a)


def riding_sums(riding, x_mo, fock, x_bar, d_bar, d_bar_bare, y_extra,
                split, root_bar, dressed):
    """(Fock partial, X_bar, D_bar, bare D_bar, Y_extra) of a force's nuclear
    assembly with another target's adjoints (`riding`, a `GroundAdjoints`)
    added: its orbital-energy adjoint onto the Fock partial's diagonal, its
    X adjoint onto this force's, its D adjoint onto the bare gauge's (this
    force's D where it dresses nothing, its `d_bar_bare` where it dresses
    the interaction), its orbital-rotation gradient onto Y_extra.

    Only where the riding D is on the bare factor of the same fit: no
    dressed interaction or fold there, the same X_mo (one factorization, one
    mean field). A split continuum here (`split`, `root_bar`) dresses two
    gauges and keeps the bare one, which takes the riding D."""
    if (split is not None or root_bar is not None) and not dressed:
        raise ValueError('a split continuum dresses the interaction')
    if riding.root_bar is not None or riding.kernel_bar is not None:
        raise ValueError('the riding adjoints carry the fold\'s bars on a '
                         'dressed metric this force does not read')
    if dresses_interaction(riding.environment, riding.auxmol):
        raise ValueError('the riding adjoints are on a dressed gauge of '
                         'their own')
    if riding.x_mo is not x_mo and np.shape(riding.x_mo) != np.shape(x_mo):
        raise ValueError('the riding adjoints are on other factors')
    eps_g = np.asarray(riding.eps_bar, float)
    fock = np.asarray(fock, float)
    if fock.ndim == eps_g.ndim:
        fock = fock + eps_g
    elif fock.ndim == 2:
        fock = fock + np.diag(eps_g)
    else:
        fock = np.diag(fock) + eps_g
    if dressed:
        d_bar_bare = summed_adjoint(d_bar_bare, riding.d_bar)
    else:
        d_bar = summed_adjoint(d_bar, riding.d_bar)
    return (fock, summed_adjoint(x_bar, riding.x_bar), d_bar, d_bar_bare,
            summed_adjoint(y_extra, riding.y_extra))
