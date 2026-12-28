"""The Casida step of the excited-state chain and the following of its states.

One forward shared by several states (`SharedForward`), the dense or Davidson
Casida solve on it (`CasidaSolution`), which together are everything a reverse
pass reads, and the root-following that keeps one excited state on one surface
along a walk. `ExcitedStateChain` inherits these methods; `forward`,
`shared_forward`, `solve_casida` and `tracked_root` are its public stages.
"""
from dataclasses import dataclass
import weakref

import numpy as np

from src.Base import progress
from src.Base.stability_record import measuring, record_min_eig_amb
from src.Base.utils.timing import clocked, stage as timed_stage
from src.Base.factorization.sliced_factors import GridTileRows
from src.Base.numerical_flags import flag
from src.Base.step_failed import StepFailed
from src.Base.numerics.constants import (QP_KS_BLOCK_SWITCH, ROOT_FOLLOW_MARGIN_MIN,
                                         ROOT_ANCHOR_MARGIN_MIN,
                                         ROOT_PAIR_OVERLAP_MIN,
                                         HOLD_IRREP_PURITY_MIN,
                                         ROOT_FOLLOW_RESOLVE_FACTOR,
                                         ROOT_FOLLOW_WEIGHT_MIN, BSE_FORCE_RESIDUAL_TOL,
                                         CASIDA_PHASE_TIE_TOL, CONTINUATION_ROUTE,
                                         ZERO_FREQUENCY_ROUTES)
from src.Base.numerical_flags import collecting, gathered
from src.Base.utils.parallel.mpi_grid import current_comm
from src.SingleReference.GW.qp_solve import add_reaction_field
from src.SingleReference.GW.qp_states import frozen_scissor
from src.SingleReference.LinearResponse.davidson import (casida_action,
                                                    solve_casida_davidson,
                                                    with_one_body)
from src.gradients.gwbse.isdf_bse_adjoint import (
    isdf_bse_backward, isdf_bse_backward_rows, isdf_interstate_backward)
from src.SingleReference.LinearResponse.linear_response import (
    LinearResponseSolver)
from src.gradients.gwbse.bse_isdf import (bse_backward, bse_blocks, bse_cache,
                                          bse_solve, interstate_backward)
from src.gradients.evaluation import Evaluation
from src.gradients.gwbse.reaction_field_adjoint import (static_screening,
                                                        static_screenings)
from src.gradients.gwbse.bse_df import (df_bse_backward, df_bse_blocks,
                                        df_interstate_backward,
                                        df_static_screening)
from src.gradients.gwbse.qp_factors import is_density_fitted
from src.gradients.gwbse.qp_set import QPGroupsDemoted
from src.gradients.gwbse.qp_ks_block import flag_diagonal_near_degenerate
from src.gradients.state_identity import ORBITAL_IDENTITY
from src.gradients.state_identity import follow_state, transported_overlap
from src.gradients.surface import driven_chain
from src.Base.factorization.factor_storage import grid_size, paired_factors
from src.Base.geometry.point_group import held, transition_characters


@dataclass(eq=False)
class SplitResponse:
    """The static half of a split equilibrium continuum at one geometry
    (`split_equilibrium`): D_s, its static screening W_s, the metric roots
    R_inf and R_s, and T = R_inf^-1 R_s, which carries W_s into the optical
    gauge of the kernel's factor as T W_s T^T."""

    d: np.ndarray
    root_inf: np.ndarray
    root_s: np.ndarray
    t: np.ndarray
    environment: object
    w: np.ndarray = None


@dataclass(eq=False)
class SharedForward:
    """What one geometry's forward pass holds before the Casida step: the
    factors, eps, eps^QP, the static W_aux, mu, the bare factor, the Eq. (18)
    shift and its screening pair, the quasiparticle set's tape and the static
    correction it read, and the conventions in this geometry's indices. No
    spin and no root enters any of them."""

    mol: object
    mf: object
    auxmol: object
    crd: object
    x_mo: object
    d: object
    eps: np.ndarray
    eps_qp: np.ndarray
    w_aux: np.ndarray
    mu: float
    d_bare: object
    shift: object
    screening: object
    qp_tape: object
    xc_correction: object
    split: object = None
    qp_h: object = None
    resolved: object = None

    def release(self):
        """Drop the quasiparticle tape's proj(tau) rows and slices."""
        if self.qp_tape is not None:
            self.qp_tape.release()


@dataclass(eq=False)
class CasidaSolution:
    """One spin's Casida step on a `SharedForward`: every excitation energy
    solved, ascending (`omega`), the eigenvectors X and Y (n_ov, nroots),
    phase-fixed (`casida_phase`), and the explicit adjoint's block cache,
    filled at the first reverse call where the solve left it empty."""

    omega: np.ndarray
    x: np.ndarray
    y: np.ndarray
    cache: dict


class VerticalCheck:
    """Which mean fields a chain marked by `check_vertical_roots` checks its
    roots on: the first one it solves on, whatever its spin. The next cycle
    of a solvation loop and the next geometry of a walk come with another. A
    chain that takes its root by index picks its state again in every cycle,
    so it checks each mean field at the first one's geometry."""

    def __init__(self):
        self._mf = self._coords = None

    def covers(self, mf, by_index=False):
        coords = mf.mol.atom_coords()
        if self._mf is None:
            self._mf, self._coords = weakref.ref(mf), np.array(coords)
        return self._mf() is mf or (by_index
                                    and np.array_equal(coords, self._coords))


def check_vertical_roots(surface):
    """Mark `surface` for a vertical evaluation: on the next mean field its
    excited-state chain solves on, and on no later one unless it takes its
    root by index (`VerticalCheck`), a matrix-free Tamm-Dancoff solve for more
    than one root checks that the roots are the lowest (`run_davidson`'s
    complete_lowest). The spin views of the chain share the mark; its record
    does not keep it, so a chain rebuilt for a walk checks nothing. Any other
    surface is left as it is."""
    chain = driven_chain(surface)
    if getattr(chain, 'bse_tda', False):
        chain.vertical_check = VerticalCheck()


class RootFollowingLost(StepFailed):
    """The followed excited state has no counterpart among the roots solved
    at this geometry, even after solving for more of them."""


class IrrepChanged(RuntimeError):
    """In a walk held in a point group (`Base.geometry.point_group.holding`),
    the root followed has left the irrep the walk started on. Not a
    `StepFailed`: a shorter step in the same group cannot bring it back, so
    the walk ends here rather than retrying."""


class StateFollower:
    """The forward, the Casida solve and the following of states."""

    def __init__(self, chain):
        self.chain = chain

    def _casida(self, x_mo, d, eps_qp, w_aux, qp_h=None, at=None,
                kernel=None, complete_lowest=False):
        """(Omega, X, Y, cache): every root densely, or the lowest `nroots`
        matrix-free on the SAME static W, sorted.

        at: (mol, mf) of the geometry solved. The matrix-free solve then
        starts from the roots of the last geometry a walk accepted, carried
        into these orbitals through the MO overlap (`davidson_warm_start`, a
        `DavidsonWarmStart`; None: always cold), and offers its own roots for
        `commit` to hold. A single point, which commits nothing, is cold.

        kernel: a `ScreenedKernel` the matrix-free grid route takes its
        screened kernel from (`solve_casida`).

        complete_lowest: a matrix-free Tamm-Dancoff solve checks that its
        roots are the lowest (`run_davidson`'s).

        The cache is what the explicit adjoint reads. The dense route's blocks
        are the ones its Casida matrices were built from and ride along on the
        explicit route; the matrix-free route returns it empty and
        `casida_seeds` fills it at the first reverse call, so an energy
        never builds a three-index block. On the grid route it stays empty.
        """
        n_ov = self.chain.nocc * (len(eps_qp) - self.chain.nocc)
        one_body = None if qp_h is None else qp_h.one_body(self.chain.nocc)
        if self.chain.solver_used(n_ov) == 'dense':
            blocks = df_bse_blocks if is_density_fitted(x_mo) else None
            if blocks is not None:
                a, b, cache = blocks(x_mo.B, eps_qp, w_aux, self.chain.nocc,
                                     spin=self.chain.spin,
                                     bse_tda=self.chain.bse_tda)
            else:
                a, b, cache = bse_blocks(x_mo, d, eps_qp, w_aux,
                                         self.chain.nocc, spin=self.chain.spin,
                                         bse_tda=self.chain.bse_tda)
            if one_body is not None:
                a = dense_one_body(a, one_body, self.chain.nocc,
                                   len(eps_qp) - self.chain.nocc)
            if b is not None and measuring():
                # a loop asked for it: one more eigenvalue problem on (A - B)
                record_min_eig_amb(float(np.linalg.eigvalsh(
                    0.5 * ((a - b) + (a - b).T))[0]))
            om, xn, yn = casida_phase(*bse_solve(a, b))
            return om, xn, yn, (cache if self.chain.bse_adjoint == 'explicit'
                                else {})
        if self.chain.nroots <= self.chain.state:
            raise ValueError(f'nroots={self.chain.nroots} does not reach state {self.chain.state}')
        if is_density_fitted(x_mo):
            # the density-fitted block action reads B as pyscf's factor
            lr = LinearResponseSolver(np.asarray(eps_qp, float),
                                      coeff_df=x_mo.B, spin_mode='restricted')
            factors = None
        else:
            lr = LinearResponseSolver(np.asarray(eps_qp, float),
                                      spin_mode='restricted')
            # Sliced, the block action reads the rows themselves: D and X_o
            # are gathered once per build, never per trial vector.
            factors = paired_factors(x_mo, d)
        # Hellmann-Feynman reads the eigenvectors, so an unconverged root is a
        # wrong force by its residual -- but only a root the force reads (the
        # state and those below it, every root when the state is followed by
        # overlap), and only above the residual the force needs,
        # BSE_FORCE_RESIDUAL_TOL. Such a root is kept as solved, warned about
        # and logged in `casida_log` (the policy: refuse inputs, warn
        # numerics); the timings always ride along, since the per-root
        # residuals the verdict reads are recorded there.
        solve = ({'stats': {}, 'timings': {}} if self.chain.timer is not None
                 else {'stats': None, 'timings': {}})
        if self.chain.timer is not None:
            self.chain.davidson_solves.append(solve)
        read = None if self.chain.track is not None else self.chain.state + 1
        read_tol = max(self.chain.bse_conv_tol, BSE_FORCE_RESIDUAL_TOL)
        holder = self.chain.__dict__.get('davidson_warm_start')
        warm = holder is not None and at is not None
        guess = (holder.guess(at[0], at[1].mo_coeff, self.chain.nocc, self.chain.spin)
                 if warm else None)
        tracked = {} if warm else None
        om, xn, yn = solve_casida_davidson(
            lr, self.chain.nocc, numerics=self.chain.settings, polarizability='BSE',
            W_aux=w_aux, isdf_factors=factors, spin=self.chain.spin,
            stats=solve['stats'], timings=solve['timings'],
            refuse_unconverged=False, read_roots=read, read_tol=read_tol,
            tda=self.chain.bse_tda, one_body=one_body, probe=self.chain.probe,
            guess=guess, tracked=tracked, kernel=kernel,
            complete_lowest=complete_lowest and self.chain.bse_tda)
        if warm:
            holder.offer(at[0], at[1].mo_coeff, self.chain.nocc, self.chain.spin,
                         tracked.get('X', xn), tracked.get('Y', yn))
        self._flag_casida(solve['timings'], read, read_tol)
        order = np.argsort(om)
        om, xn, yn = casida_phase(om[order], xn[:, order], yn[:, order])
        return om, xn, yn, {}

    def _flag_casida(self, timings, read, read_tol):
        """Warn about, and log in `casida_log`, the roots of one matrix-free
        Casida solve the force reads (the lowest `read`, None: all) that
        Davidson left unusable for a force, from the flags and residuals it
        recorded in `timings`: 'not_converged', a read root above `read_tol`
        (its |r| recomputed from the returned vectors), or 'unconfirmed', a
        read root an unsettled extra Ritz pair may lie below or whose check
        for a lower root failed (Tamm-Dancoff; its residual within
        conv_tol). Once per kind, roots, spin, state and geometry; the
        roots and vectors are kept as solved."""
        flags = timings.get('davidson_converged')
        if flags is None or all(flags):
            return
        every = timings.get('davidson_residuals')
        # each root's own unconfirmed flag, where Davidson records it apart
        # (`_record_verdict`): a root both unconverged and unconfirmed is
        # then logged as unconfirmed whatever its residual
        doubted = timings.get('davidson_unconfirmed')
        n = len(flags) if read is None else min(int(read), len(flags))
        events = {'not_converged': [], 'unconfirmed': []}
        for k in range(n):
            if flags[k]:
                continue
            r = None if every is None else float(every[k])
            if doubted is not None:
                if doubted[k]:
                    events['unconfirmed'].append((k, r))
                if r is not None and r > read_tol:
                    events['not_converged'].append((k, r))
            elif r is None or r <= self.chain.bse_conv_tol:
                # converged in the loop, yet flagged: unconfirmed
                events['unconfirmed'].append((k, r))
            elif r > read_tol:
                events['not_converged'].append((k, r))
        geometry = self.chain.resolved.geometry
        log = self.chain.__dict__.setdefault('casida_log', [])
        for kind, hit in events.items():
            if not hit:
                continue
            entry = {'kind': kind, 'spin': self.chain.spin, 'state': int(self.chain.state),
                     'roots': [k for k, _ in hit],
                     'residuals': [r for _, r in hit],
                     'read_tol': float(read_tol), 'geometry': geometry}
            if any(all(e.get(key) == entry[key] for key in
                       ('kind', 'spin', 'state', 'roots', 'geometry'))
                   for e in log):
                continue
            log.append(entry)
            detail = (
                'left above read_tol = %g at |r| = %s' % (
                    read_tol, ', '.join(f'{r:.2e}' for _, r in hit))
                if kind == 'not_converged' else
                'not confirmed as the lowest (' + (
                    timings.get('davidson_lowest_check_why')
                    or 'an extra Ritz pair was still unsettled') + ')')
            text = (f'excited-state chain ({self.chain.spin}, state {self.chain.state}): the '
                    f'Casida roots {entry["roots"]} the force reads were {detail}; '
                    'kept as solved, so the energy and force carry their error, '
                    f'and logged in casida_log (geometry {str(geometry)[:12]})')
            if kind == 'not_converged':
                flag('chain_roots_not_converged', text, RuntimeWarning, stacklevel=3)
            else:
                flag('chain_roots_unconfirmed', text, RuntimeWarning, stacklevel=3)

    def forward(self, mol, mf):
        """(`SharedForward`, `CasidaSolution`) at `mol` on `mf`: the
        evaluation held there when it is whole, else one forward pass, held
        in its place.

        Only the newest geometry keeps its forward: an older one keeps its
        roots and forces, and asked for its forward again it is evaluated
        again on the same mean field. The held forwards are dropped before
        the new pass runs, so a solvation loop's cycle never holds the last
        cycle's factors and quasiparticle tape beside its own.
        """
        # the roots a matrix-free solve checks for a force: all of them for
        # a followed state, else the state and those below it (`_casida`)
        read = None if self.chain.track is not None else self.chain.state + 1
        held = self.chain.evaluations.get(mol)
        if (held is not None and held.mf is mf and held.shared is not None
                and (held.read is None or (read is not None
                                           and read <= held.read))):
            return held.shared, held.solution
        self.release_forwards()
        raised = []
        with collecting(raised):
            shared, solution = self._forward_pass(mol, mf)
        self._log_flags(gathered(raised))
        if held is None or held.mf is not mf:
            held = self.chain.evaluations.put(mol, Evaluation(mf))
        held.shared, held.solution, held.read = shared, solution, read
        return shared, solution

    def release_forwards(self):
        """Drop the forward passes held, and with them the relaxed densities'
        reverse passes, finished on their own forward only."""
        for held in self.chain.evaluations.values():
            held.shared = None
            held.reverse.clear()

    def _log_flags(self, raised):
        """Log in `numerical_flag_log` the named flags (`numerical_flags`)
        a forward pass raised on any thread or rank, each once, at the
        geometry it was first raised at; each was warned about where it
        was raised."""
        geometry = self.chain.resolved.geometry
        log = self.chain.__dict__.setdefault('numerical_flag_log', [])
        held = {(e['flag'], e['message']) for e in log}
        log.extend(dict(e, geometry=geometry) for e in raised
                   if (e['flag'], e['message']) not in held)

    def _forward_pass(self, mol, mf):
        """One forward pass: the shared forward and this spin's Casida step,
        with an adaptive set checked on the production eigenvectors."""
        shared = self.chain.shared_forward(mol, mf)
        shared, solved = self.chain.follower.verified(
            mol, mf, shared, {self.chain.spin: self.chain.follower.solve_casida(shared)},
            lambda fresh: {self.chain.spin: self.chain.follower.solve_casida(fresh)})
        return shared, solved[self.chain.spin]

    def verified(self, mol, mf, shared, solved, solve):
        """(shared, solved) once the adaptive set holds: the set is checked
        on the production eigenvectors `solved` ({spin: `CasidaSolution`}) at
        the reference geometry (`verify_selection`), and while it grows the
        shared forward is built again at (mol, mf) and `solve(shared)` solves
        it again. The one re-check for a chain's own pass and a manifold's."""
        while self.chain.selection.verify_selection(shared, solved):
            shared.release()
            shared = self.chain.shared_forward(mol, mf)
            solved = solve(shared)
        return shared, solved

    def solve_casida(self, shared, warm=True, kernel=None):
        """The `CasidaSolution` of this chain's spin on `shared`.

        kernel: a `ScreenedKernel` the caller keeps while it solves both
        spins on `shared`, whose screened grid kernel is one; None forms it
        for this solve alone.

        warm: the matrix-free solve starts from the roots of the last
        geometry a walk committed (`_casida(at=)`); False solves cold, as a
        second spin read off another spin's forward does.

        On the mean fields a vertical evaluation marked
        (`check_vertical_roots`) the roots are checked to be the lowest.
        """
        check = getattr(self.chain, 'vertical_check', None)
        with self.chain.phase('t_casida'), progress.stage(
                'bse', f'{self.chain.nroots} roots'):
            x_mo, d, w_aux = self.chain.kernel_factors(shared)
            om, xn, yn, cache = self._casida(
                x_mo, d, shared.eps_qp, w_aux, **coupled(shared.qp_h),
                at=(shared.mol, shared.mf) if warm else None, kernel=kernel,
                complete_lowest=check is not None and check.covers(
                    shared.mf, by_index=self.chain.track is None))
        return CasidaSolution(om, xn, yn, cache)

    def pair_action(self, shared):
        """(apply, diag): the Tamm-Dancoff A of this chain's spin on `shared`,
        apply(V) = A V on (n_ov, k) columns, and its diagonal (n_ov,): the
        operator `_casida` solved, built the same way (dense: its matrix with
        the one-body blocks; matrix-free: the Davidson's block action on the
        same factors, W_aux and one-body blocks), solving nothing. Under
        ranks the matrix-free action is collective and returns the same bits
        on every rank. Full BSE is refused: its response needs the (A, B)
        pair, not A (`full_pair_action`)."""
        if not self.chain.bse_tda:
            raise ValueError('the pair action is the Tamm-Dancoff A; this '
                             'chain solves the full BSE')
        blocks, apply_ab, diag = self._pair_operator(shared)
        if blocks is not None:
            a = blocks[0]
            return (lambda v: a @ v), diag
        no = self.chain.nocc

        def apply(v):
            k = v.shape[1]
            out = apply_ab(_as_trials(v, no))[0]
            return np.asarray(out).reshape(k, -1).T
        return apply, diag

    def full_pair_action(self, shared):
        """(apply, diag): `pair_action` for a chain that solves the full BSE,
        apply(X, Y) = (A X + B Y, B X + A Y) on (n_ov, k) columns each and the
        diagonal of A (n_ov,)."""
        if self.chain.bse_tda:
            raise ValueError('the full pair action has the coupling block B; '
                             'this chain solves the Tamm-Dancoff form')
        blocks, apply_ab, diag = self._pair_operator(shared)
        if blocks is not None:
            a, b = blocks
            return (lambda x, y: (a @ x + b @ y, b @ x + a @ y)), diag
        no = self.chain.nocc

        def apply(x, y):
            k = x.shape[1]
            xs, ys = _as_trials(x, no), _as_trials(y, no)
            if hasattr(apply_ab, 'pair'):
                out = apply_ab.pair(xs, ys)
            else:
                (ax, bx), (ay, by) = apply_ab(xs), apply_ab(ys)
                out = ax + by, bx + ay
            return tuple(np.asarray(u).reshape(k, -1).T for u in out)
        return apply, diag

    def _pair_operator(self, shared):
        """((A, B) or None, the matrix-free block action or None, A's
        diagonal (n_ov,)) of the operator `_casida` solves on `shared`: the
        dense blocks where the chain solves densely, else the Davidson's
        action; B is None on a Tamm-Dancoff chain."""
        tda = self.chain.bse_tda
        x_mo, d, w_aux = self.chain.kernel_factors(shared)
        eps_qp = shared.eps_qp
        no = self.chain.nocc
        nv = len(eps_qp) - no
        one_body = None if shared.qp_h is None else shared.qp_h.one_body(no)
        if self.chain.solver_used(no * nv) == 'dense':
            a, b = (df_bse_blocks(x_mo.B, eps_qp, w_aux, no,
                                  spin=self.chain.spin, bse_tda=tda)[:2]
                    if is_density_fitted(x_mo)
                    else bse_blocks(x_mo, d, eps_qp, w_aux, no,
                                    spin=self.chain.spin, bse_tda=tda)[:2])
            if one_body is not None:
                a = dense_one_body(a, one_body, no, nv)
            return (a, b), None, np.diag(a).copy()
        comm = current_comm()
        if is_density_fitted(x_mo):
            lr = LinearResponseSolver(np.asarray(eps_qp, float),
                                      coeff_df=x_mo.B, spin_mode='restricted')
            pair = None
        else:
            lr = LinearResponseSolver(np.asarray(eps_qp, float),
                                      spin_mode='restricted')
            pair = paired_factors(x_mo, d)
        apply_ab, diag = casida_action(lr, no, 'BSE', w_aux, pair,
                                       self.chain.bse_conv_tol, spin=self.chain.spin,
                                       comm=comm, tda=tda)
        return (None, with_one_body(apply_ab, one_body, comm),
                np.asarray(diag, float).ravel())

    @clocked('forward')
    def shared_forward(self, mol, mf):
        """The `SharedForward` at one geometry: everything before the Casida
        step, which reads neither `spin` nor `state`, on the conventions
        resolved in this geometry's orbital indices; a first one elsewhere
        than the reference geometry is preceded by the reference's
        (`anchored_first`). The quasiparticle set's tape rides with it: the
        reverse solve reads proj(tau) and the slices from it instead of
        sweeping them again, bitwise. A quantity that needs the kernel but
        not the supermolecular roots -- the fragment-diabatic elements
        (`fragments.partition`) -- starts here, and so does its gradient
        (`fold_to_nuclei` reads nothing from the roots). With no roots there
        is no eigenvector check of an adaptive set (`verify_selection`)."""
        self.anchored_first(mol, lambda: self.chain.follower.forward(self.chain.mol0, self.chain.mf0))
        resolved = self.chain.resolve_at(mol, mf)
        x_mo, d, eps, mu, auxmol, crd, _, d_bare = self.chain.factors_for(mol, mf)
        # A SPLIT EQUILIBRIUM continuum screens the density terms -- the
        # direct W and Eq. (18) -- with the static-dressed D_s, while the
        # kernel's exchange keeps the optical D (`split_equilibrium`).
        split = self.chain.split_factor(mol, auxmol, crd)
        if split is not None:
            split = SplitResponse(*split)
        d_w = d if split is None else split.d
        # ONE STATIC SCREENING. The BSE kernel's W and the dressed half of
        # Eq. (18) are the same [1 - chi0(0)]^-1 on the same axis; the orbital
        # densities are Eq. (18)'s alone.
        pair = None
        with self.chain.phase('t_screening'):
            if is_density_fitted(x_mo):
                # the gas phase: no orbital densities for Eq. (18)
                dressed = (None, df_static_screening(
                    x_mo.B, eps, self.chain.nocc, self.chain.static_grid))
            elif d_bare is None:
                dressed = static_screening(x_mo, d_w, eps, self.chain.nocc,
                                           self.chain.w_grid, densities=False)
            else:
                # both gauges off the one grid polarizability
                pair = tuple(static_screenings(x_mo, (d_w, d_bare), eps,
                                               self.chain.nocc,
                                               self.chain.w_grid))
                dressed = pair[0]
            w_aux = dressed[1]
        if split is not None:
            split.w = w_aux
            w_aux = split.t @ w_aux @ split.t.T
        # THE SELF-ENERGY SCREENS BARE. Eq. (18) is the static approximation to
        # Sigma[W_solv] - Sigma[W_gas], so screening Sigma dynamically as well
        # counts the reaction field twice; the kernel below keeps D.
        shift, screening = self.chain.reaction_field(x_mo, d_w, d_bare, eps,
                                                screening=pair)
        d_sigma = d if d_bare is None else d_bare
        if self.chain.residue_route in ZERO_FREQUENCY_ROUTES:
            with self.chain.phase('t_qp'):
                eps_qp, qp_h, tape = (
                    self.chain.quasiparticles.zero_frequency_solve(
                        mf, x_mo, d_sigma, eps,
                        None if shift is None
                        else (x_mo, d_w, d_bare, screening, shift)))
            self.chain.conventions.anchor(mol)
            return SharedForward(mol, mf, auxmol, crd, x_mo, d, eps, eps_qp,
                                 w_aux, mu, d_bare, shift, screening, tape,
                                 None, split, qp_h, resolved)
        qp_h = None
        self.chain.qp_ks_block_pairs = None
        self.chain.qp_ks_diagonal_pairs = None
        # A GROUP THAT FAILS WHERE ITS SEED IS FROZEN LEAVES THE SET. Its
        # members go to the outside treatment and the set is solved again,
        # once (`QuasiparticleSet.demote_failed_groups`).
        while True:
            with self.chain.phase('t_qp'):
                if (self.chain.qp_select is not None and self.chain.selecting is None
                        and self.chain.resolved.qp_partition is None):
                    self.chain.selection.select_qp_set(mol, mf, x_mo, d, d_sigma, eps,
                                        w_aux, shift)
                while True:
                    xc = self.chain.xc_correction(mf, self.chain.resolved.qp_set, shift)
                    if self.chain.residue_route == CONTINUATION_ROUTE:
                        out, route_out = self.chain.quasiparticles.continued_set_solve(
                            mol, mf, x_mo, d_sigma, eps, xc, shift)
                    else:
                        out, route_out = self.chain.quasiparticles.qp_set_solve(
                            x_mo, d_sigma, eps, mu, xc,
                            np.zeros(len(self.chain.resolved.qp_set)))
                    # the set the roots belong to: settling may have shrunk it
                    xc = route_out['xc_correction']
                    # G0W0: Eq. (18) whole on each root, never Z x shift inside
                    ws = add_reaction_field(np.asarray(out[0], float), shift,
                                            self.chain.resolved.qp_set)
                    if not self.chain.selection.refine_selection(eps, ws, shift):
                        break
                    tape = route_out.get('tape')
                    if tape is not None:
                        tape.release()
            qp_tape = route_out.get('tape')
            # a window edge on a root the pole fit does not carry leaves the
            # set and it is solved again (`QuasiparticleSet.demote_edges`)
            if self.chain.quasiparticles.demote_edges(
                    mol, mf, x_mo, d_sigma, eps, ws, shift):
                if qp_tape is not None:
                    qp_tape.release()
                continue
            eps_qp = eps.copy()
            eps_qp[self.chain.resolved.qp_set] = self.chain.quasiparticles.block_shared(eps, ws)
            continuum = (None if shift is None
                         else (x_mo, d_w, d_bare, screening, shift))
            if self.chain.qp_hamiltonian:
                # mode B: every member on its own root, its couplings at
                # mid-gap, and no group solved but a pair a walk tied
                # (`QuasiparticleSet.solves_groups`)
                try:
                    with timed_stage(None, 'qp_grouped_hamiltonian'):
                        qp_h = (self.chain.quasiparticles.grouped_hamiltonian(
                            mf, eps, ws, route_out, continuum)
                            if self.chain.quasiparticles.solves_groups()
                            else None)
                except QPGroupsDemoted as demoted:
                    if qp_tape is not None:
                        qp_tape.release()
                    self.chain.quasiparticles.demote_failed_groups(
                        demoted.failed)
                    continue
                if self.chain.qp_switch is not None:
                    with timed_stage(None, 'switched_pairs'):
                        qp_h = self.chain.quasiparticles.switched_hamiltonian(
                            qp_h, mf, eps, ws, route_out, continuum)
            break
        if (self.chain.qp_hamiltonian and self.chain.qp_switch is None
                and self.chain.qp_ks_block is not None):
            # no switch (F1): the orbitals the Kohn-Sham pair rule can take
            # at one energy are matched as one unit, as the switch's chains
            # are (`FrozenConventions.hold_ks_pairs`)
            self.chain.conventions.hold_ks_pairs(
                self.chain.resolved, eps, self.chain.qp_ks_block[1])
        if self.chain.qp_offdiagonal is None and not (
                self.chain.qp_hamiltonian and self.chain.qp_switch is not None):
            # no off-diagonal element: a Kohn-Sham near-degenerate pair of the
            # set is where the diagonal scheme is not invariant (`qp_ks_block`)
            self.chain.qp_ks_diagonal_pairs = [
                {'pair': [p, q], 'ks_gap_Ha': g}
                for p, q, g in flag_diagonal_near_degenerate(
                    eps, self.chain.resolved.qp_set, self.chain.nocc,
                    QP_KS_BLOCK_SWITCH[1])]
        # inside a group the quasiparticle energy is H's diagonal
        ws = np.array(ws, float)
        pos = {int(p): i for i, p in enumerate(self.chain.resolved.qp_set)}
        for group in (qp_h.groups if qp_h is not None else ()):
            diagonal = np.diag(group.hamiltonian)
            eps_qp[list(group.orbitals)] = diagonal
            ws[[pos[p] for p in group.orbitals]] = diagonal
        # close inside-scissor members share their frozen shifts (`qp_switch`)
        blend = None if qp_h is None or qp_h.switch is None else qp_h.switch.blend
        for p, shared_shift in (blend.delta.items() if blend is not None else ()):
            eps_qp[p] += shared_shift
        # OUTSIDE THE SET, THE FROZEN SCISSOR. Calibrated on these roots
        # at the reference geometry and spent unchanged afterwards; the
        # environment's static term below is added on top of it, not
        # instead of it.
        with timed_stage(None, 'outside_scissor'):
            if self.chain.outside_scissor != 'tiers':
                self.chain.quasiparticles.freeze_outside_curve(
                    mol, mf, x_mo, d_sigma, eps, eps_qp, shift, qp_tape)
            self.chain.quasiparticles.freeze_outside_shift(eps, ws, shift)
            for p in np.flatnonzero(self.chain.quasiparticles.outside_window(len(eps))):
                scissor_p = frozen_scissor(self.chain.resolved.outside_shift, p)
                if scissor_p is not None:
                    eps_qp[p] = eps[p] + scissor_p
            # beyond the window, Delta(eps_p) at this geometry's eps_p
            for idx, delta, _ in self.chain.quasiparticles.curve_at(eps):
                eps_qp[idx] = eps[idx] + delta
        # the off-diagonal window, at the scissored energies outside the set
        if self.chain.qp_offdiagonal is not None:
            with timed_stage(None, 'offdiag_window'):
                qp_h = self.chain.quasiparticles.window_hamiltonian(
                    qp_h, mf, eps, ws, route_out, eps_qp, continuum)
        env_outside = self.chain.quasiparticles.env_static_outside(shift, len(eps))
        if env_outside is not None:
            eps_qp = eps_qp + env_outside
        if self.chain.resolved.qp_partition is not None:
            # what the check at a walk's end reads at this geometry
            self.chain.last_forward = {'coords': np.array(mol.atom_coords()),
                                 'eps': eps, 'eps_qp': eps_qp, 'shift': shift}
        self.chain.conventions.anchor(mol)
        return SharedForward(mol, mf, auxmol, crd, x_mo, d, eps, eps_qp, w_aux,
                             mu, d_bare, shift, screening, qp_tape, xc, split,
                             qp_h, resolved)

    def anchored_first(self, mol, at_reference):
        """Run `at_reference`, an evaluation at (mol0, mf0), before the first
        one at `mol` when that is another geometry: what the first forward
        freezes -- the set, the scissor, the quadrature, the seeds -- is the
        reference's, never that of where a walk happens to start (a nudged
        start is 0.02 Bohr away)."""
        if self.chain.conventions.anchored or np.array_equal(
                np.asarray(mol.atom_coords()),
                np.asarray(self.chain.mol0.atom_coords())):
            return
        at_reference()

    def tracked(self, mol, mf):
        """(root, `SharedForward`, `CasidaSolution`) of the followed state at
        `mol` on `mf`, off the evaluation held there (`forward`); a wider
        re-solve (`tracked_root`) replaces the solution held."""
        shared, solution = self.chain.follower.forward(mol, mf)
        root, wider = self.chain.follower.tracked_root(mol, mf, shared, solution)
        held = self.held(mol, mf)
        if wider is not solution and held is not None:
            held.solution = wider
        return root, shared, wider

    def held(self, mol, mf):
        """The `Evaluation` held at `mol` on `mf`, or None."""
        held = self.chain.evaluations.get(mol)
        return held if held is not None and held.mf is mf else None

    def _matched_at(self, mol, mf, followed):
        """Hold `followed`, the state this chain matched at `mol` on `mf`,
        in that geometry's `Evaluation` until `commit` adopts it."""
        held = self.held(mol, mf)
        if held is None:
            held = self.chain.evaluations.put(mol, Evaluation(mf))
        held.followed[self.chain.selection_owner] = followed

    def tracked_state(self, mol, mf, solution):
        """Which root of THIS geometry is the state being followed, among the
        roots `solution` holds; `tracked_root` without the wider re-solve."""
        return self.chain.follower.tracked_root(mol, mf, None, solution, widen=False)[0]

    def tracked_root(self, mol, mf, shared, solution, widen=True):
        """(root, `CasidaSolution`): the state being followed at THIS
        geometry, and the solve it was found in (`shared` is what a wider
        solve is taken on).

        `self.state` is an index into an energy-ordered manifold, and an
        optimizer that keeps it follows whatever is n-th at each step rather
        than one state. Following the overlap with the previous step keeps the
        identity through a crossing, where the index is exactly what changes.

        Propagates from ACCEPTED geometry to accepted geometry rather than
        against the first one: the overlap with a distant reference decays,
        and a relaxation moves far. Every evaluation is matched against the
        last geometry `commit` accepted and moves nothing itself, so a
        rejected trial step, a Hessian displacement or an energy read at
        another geometry is never what the next step is matched against.
        The first evaluation of a chain that follows nothing yet is its
        anchor, committed as it is made. The price of propagating is that a
        sequence of small misassignments can ratchet onto a different state,
        so the overlap with the ORIGINAL anchor is logged beside each match
        and is what shows that if it happens.

        A best overlap below ROOT_FOLLOW_WEIGHT_MIN means the state is not
        among the roots solved. With `widen` the same forward is solved again
        for ROOT_FOLLOW_RESOLVE_FACTOR times the roots (at most the pair
        space) and matched again, and the wider solve is what comes back;
        still below, `RootFollowingLost` is raised. Continuing on the best of
        the wrong roots puts another state's force into the walk. A best
        overlap within ROOT_FOLLOW_MARGIN_MIN of the runner-up is two mixed
        roots: warned about, and flagged as 'mixed' in `follow_log`; the walk
        carries on.

        `track='anchor'` decides by the ANCHOR instead, the state chosen at
        the first evaluation (carried through a refreeze by `hand_over`): the
        candidates are the roots whose overlap with it is within
        ROOT_ANCHOR_MARGIN_MIN of the largest, and among them the one with the
        largest overlap with the last committed step is the state. The walk
        follows the adiabatic root while it keeps the start state through a
        gradual mixing (at least ROOT_PAIR_OVERLAP_MIN of it); at an abrupt
        crossing, where no root continues the last step, it takes the
        anchor's root, so small steps cannot ratchet it onto another state;
        below the floor it drops to a lower anchor root, or refuses an upper
        one with the remedies. Where the starting character has spread over
        two roots about evenly, the walk stays on the branch it is on rather
        than alternating between them. The step overlap of the root taken is
        logged (`step`, and `step_best` where the step's best root is
        another; `anchor_best` where the anchor's is). The root that plainly
        continues the last step (step overlap at least ROOT_FOLLOW_WEIGHT_MIN,
        ahead of the runner-up by ROOT_FOLLOW_MARGIN_MIN) stays in the band
        while its anchor overlap is at least ROOT_PAIR_OVERLAP_MIN, logged
        'pair_kept' and flagged 'pair_followed': where the start state is
        spread over a pair of roots whose anchor margin hovers at the band's
        edge, the walk stays on the adiabatic root it is on instead of
        jumping to the other one across the edge, a jump a trust-region walk
        rejects step after step. Below ROOT_PAIR_OVERLAP_MIN the continuing
        root has lost the start state: the anchor's root is taken when it
        lies below it, and a jump up to it is refused (`RootFollowingLost`,
        naming both roots and the remedies, --hold-point-group or --track
        overlap). Weight and margin are the anchor's: the
        weight is the root taken, or in a band of two or more roots the
        start state's weight in all of them, sqrt(sum |S|^2) (`pair_weight`),
        and the margin the anchor's best minus its runner-up. Below
        ROOT_FOLLOW_WEIGHT_MIN the solve is widened and then refused as above;
        a margin below ROOT_ANCHOR_MARGIN_MIN, a choice the step decided, is
        warned about and flagged 'anchor_margin_small'. Every entry carries
        the root's leading occupied-virtual pairs (`character`,
        `transition_character`). Overlaps between irreps of a point group the
        geometry keeps vanish (the orbitals of both geometries are symmetry
        adapted in the same frame), so the anchor holds the starting irrep, and
        on a linear molecule its Lambda, wherever the walk keeps the symmetry.
        """
        xn = solution.x
        if self.chain.track is None:
            return self.chain.state, solution
        here = (mol, np.asarray(mf.mo_coeff, float))
        if self.chain.followed is None:
            self.chain.followed = here + (xn[:, [self.chain.state]].copy(),
                                     solution.y[:, [self.chain.state]].copy())
            self.chain.anchor = self.chain.followed
            self._matched_at(mol, mf, self.chain.followed)
            first = dict(index=self.chain.state, weight=1.0, margin=1.0,
                         anchor=1.0, identity=ORBITAL_IDENTITY,
                         character=transition_character(
                             xn[:, self.chain.state],
                             solution.y[:, self.chain.state], self.chain.nocc))
            changed = self._held_irrep(mol, here, solution, self.chain.state,
                                       first)
            self.chain.follow_log.append(first)
            self.chain.follow_coords.append(np.array(mol.atom_coords(), float))
            if changed is not None:
                raise changed
            return self.chain.state, solution
        counted = self._orbital_count_change(here)
        anchored = self.chain.track == 'anchor'
        match = self._match_followed(here, solution)
        index, weight, margin = match['decided']
        solved = xn.shape[1]
        if weight < ROOT_FOLLOW_WEIGHT_MIN and widen and solved < xn.shape[0]:
            solution = self._wider_solve(shared, solution)
            match = self._match_followed(here, solution)
            index, weight, margin = match['decided']
        xn, yn = solution.x, solution.y
        band, paired = {}, False
        if anchored:
            index, band = self._band_rank(mol, mf, match, index)
            paired = int(np.count_nonzero(match['tied'])) > 1
            # in a band the start state is read in its roots together
            weight = (match['pair_weight'] if paired
                      else float(match['anchor'][index]))
        if weight < ROOT_FOLLOW_WEIGHT_MIN:
            against = 'the state it started on' if anchored else \
                'its own previous step'
            held_by = ('the roots of its band together hold'
                       if anchored and paired else 'the tracked state overlaps')
            raise RootFollowingLost(
                f'{held_by} {against} by only '
                f'{weight:.2f} among the {xn.shape[1]} roots solved here '
                f'(first {solved}): it is not in the manifold, and the walk '
                f'is refused rather than continued on another state. Shorten '
                f'the step or raise nroots.')
        going = int(match['step_best'])
        if (anchored and match['continuing'] and going != index
                and not match['tied'][going]
                and solution.omega[index] > solution.omega[going]):
            # the walk's root has lost the start state; the anchor's root is
            # above it, a jump up that a trust-region walk rejects at every
            # trial: refused, with what it is
            raise RootFollowingLost(
                f'the walk is on root {going} (Omega '
                f'{solution.omega[going]:.6f} Ha), which continues its last '
                f'step (overlap {match["step"][going]:.2f}) but holds only '
                f'{match["anchor"][going]:.2f} of the state it started on, '
                f'below {ROOT_PAIR_OVERLAP_MIN}; the start state is now root '
                f'{index} (overlap {match["anchor"][index]:.2f}, Omega '
                f'{solution.omega[index]:.6f} Ha), above it. The pair has '
                f'exchanged its character along the walk, and a jump up to '
                f'root {index} is refused rather than taken. Walk in the '
                f'point group of the start geometry (--hold-point-group), '
                f'where the two do not mix, or follow the adiabatic root '
                f'(--track overlap).')
        if anchored and match['pair_kept']:
            flag('pair_followed',
                 f'the state the walk started on is spread over roots '
                 f'{going} and {int(match["anchor_best"])} (overlaps '
                 f'{match["anchor"][going]:.2f} and '
                 f'{match["anchor"][match["anchor_best"]]:.2f}); the walk '
                 f'stays on root {going}, which continues its last step '
                 f'(overlap {match["step"][going]:.2f}), so its energy stays '
                 f'one adiabatic root of the pair', RuntimeWarning,
                 stacklevel=2)
        mixed = bool(margin < (ROOT_ANCHOR_MARGIN_MIN if anchored
                               else ROOT_FOLLOW_MARGIN_MIN))
        if mixed and anchored:
            flag('anchor_margin_small',
                f'two roots share the state the walk started on: their '
                f'overlaps with it differ by only {margin:.2f}. They have '
                f'mixed; the walk keeps the energy rank it entered the band '
                f'on, or else the one that continues its last step, and the '
                f'state carried past this geometry may not be the one asked '
                f'for.', RuntimeWarning, stacklevel=2)
        elif mixed:
            flag('tracked_state_mixed',
                f'two roots share the tracked state: overlaps differ by only '
                f'{margin:.2f}. They have mixed, so which one is followed is '
                f'decided by that difference and the state carried past this '
                f'geometry may not be the one asked for.',
                RuntimeWarning, stacklevel=2)
        if anchored:
            anchor = float(match['anchor'][index])
        else:
            anchor = float(np.abs(transported_overlap(
                self.chain.anchor[:2], here, self.chain.nocc,
                self.chain.anchor[2], self.chain.anchor[3], xn[:, [index]],
                yn[:, [index]])[1, 1]))
        self._matched_at(mol, mf, here + (xn[:, [index]].copy(),
                                          yn[:, [index]].copy()))
        step = dict(index=int(index), weight=weight, margin=margin,
                    anchor=anchor, omega=float(solution.omega[index]),
                    identity=ORBITAL_IDENTITY,
                    character=transition_character(xn[:, index], yn[:, index],
                                                   self.chain.nocc))
        if anchored:
            step['rule'] = 'anchor'
            step['step'] = float(match['step'][index])
            if match['step_best'] != index:
                step['step_best'] = int(match['step_best'])
            if match['anchor_best'] != index:
                step['anchor_best'] = int(match['anchor_best'])
        if xn.shape[1] > solved:
            step['widened_to'] = int(xn.shape[1])
        if mixed:
            step['mixed'] = True
        if counted is not None:
            step['orbital_count'] = counted
        if anchored:
            step.update(band)
            if paired:
                step['pair_weight'] = float(match['pair_weight'])
            if match['pair_kept']:
                step['pair_kept'] = True
            step['crossings'] = self._crossings(match, index)
        changed = self._held_irrep(mol, here, solution, index, step)
        self.chain.follow_log.append(step)
        self.chain.follow_coords.append(np.array(mol.atom_coords(), float))
        if changed is not None:
            # raised once the evaluation that refused is in the log
            raise changed
        return int(index), solution

    def following(self):
        """(followed, anchor) -- the last committed state and the first, each
        (mol, mo_coeff, X, Y) -- that a surface built afresh carries on
        (`hand_over`); None when this chain follows nothing (by index, or
        nothing committed yet)."""
        if self.chain.track is None or self.chain.followed is None:
            return None
        return self.chain.followed, self.chain.anchor

    def hand_over(self, held):
        """Follow on from `held`, another chain's `following()`: its first
        evaluation is matched against that state by overlap, not by index."""
        self.chain.followed, self.chain.anchor = held
        state = getattr(self.chain, 'anchor_follow', None)
        if state is not None:
            # a new round: no band held, no crossing counted yet
            state.update(rank=None, crossings=0)

    def commit(self, mol):
        """Accept `mol`: the state matched there is what every later geometry
        is matched against, and the orbitals the conventions were matched to
        there become their keys (`FrozenConventions.commit`), both read off
        the evaluation held at `mol` whatever was evaluated since, and the
        Davidson roots solved there are what the next geometry's solve starts
        from (`DavidsonWarmStart.accept`). True when
        a followed state was adopted, False for a chain that follows none
        yet or follows by index.

        A chain following a state with no match held at `mol` -- none made
        there, or dropped from the cache since -- refuses (`RuntimeError`):
        walking on would match the next step against a geometry the walk
        left. Committing the geometry already followed adopts nothing."""
        held = self.chain.evaluations.get(mol)
        following = self.chain.track is not None and self.chain.followed is not None
        matched = None if held is None else held.followed.get(self.chain.selection_owner)
        if following and matched is None and not np.array_equal(
                np.asarray(self.chain.followed[0].atom_coords()),
                np.asarray(mol.atom_coords())):
            raise RuntimeError(
                'commit: no state matched at this geometry is held (it was '
                'not evaluated here with the state followed, or is older '
                f'than the last {self.chain.evaluations.size} geometries); the '
                'followed state and the keys stay where they were last '
                'committed')
        conventions = getattr(self.chain, 'conventions', None)
        if held is not None and conventions is not None:
            # a surface that keys no conventions (the dense quasi-boson
            # surface freezes its set by index) has only its state to adopt
            conventions.commit(mol, held.mf)
        holder = self.chain.__dict__.get('davidson_warm_start')
        if holder is not None:
            # the next geometry's Davidson starts from the roots solved here
            holder.accept(mol)
        if not following or matched is None:
            return False
        self.chain.followed = matched
        state = getattr(self.chain, 'anchor_follow', None)
        if state is not None and held is not None:
            bands = held.__dict__.get('band_rank', {})
            if self.chain.selection_owner in bands:
                state['rank'] = bands[self.chain.selection_owner]
        return True

    def _anchor_state(self):
        """The chain's anchored-following state (`anchor_follow`), made on
        first use."""
        state = getattr(self.chain, 'anchor_follow', None)
        if state is None:
            state = {'rank': None, 'crossings': 0, 'irrep': None}
            self.chain.anchor_follow = state
        return state

    def _band_rank(self, mol, mf, match, index):
        """(index, entry): the root the anchor rule takes once the energy rank
        in its band is held, and what `follow_log` records of it.

        Inside the band (two or more roots within ROOT_ANCHOR_MARGIN_MIN of
        the anchor's best) the step overlap picks the root the walk enters
        on, and its energy rank among the band's roots is held while the
        band keeps the same roots (a band that swaps a member is entered
        anew): across a narrow avoided crossing the state's
        character passes from one root to the other within a fraction of a
        step, and "most like the last step" would hop between the two
        energy surfaces, so the walk's energy would not be one function of
        the geometry. Held, it is one adiabatic root with its own force.
        Out of the band the rule is as before. The rank is what the last
        committed geometry held (`commit`); a step whose choice the held
        rank decided is warned about and flagged 'rank_held_in_band'."""
        tied = np.flatnonzero(match['tied'])
        state = self._anchor_state()
        committed = state['rank']
        if len(tied) < 2:
            pending, entry = None, ({'band': 'left'} if committed else {})
        elif committed is not None and tuple(committed[1]) == tuple(
                int(k) for k in tied):
            held_index = int(tied[committed[0]])
            pending = (int(committed[0]), [int(k) for k in tied])
            entry = {'band': 'held', 'held_rank': int(committed[0])}
            if held_index != index:
                flag('rank_held_in_band',
                     f'two or more roots share the anchored state; the walk '
                     f'keeps the energy rank {committed[0]} of the '
                     f'{len(tied)} it entered the band on (root '
                     f'{held_index}, where the last step points to root '
                     f'{index}), so its energy stays on one root',
                     RuntimeWarning, stacklevel=3)
            index = held_index
        else:
            rank = int(np.flatnonzero(tied == index)[0])
            pending = (rank, [int(k) for k in tied])
            entry = {'band': 'entered', 'held_rank': rank}
        held = self.held(mol, mf)
        if held is not None:
            held.__dict__.setdefault('band_rank', {})[
                self.chain.selection_owner] = pending
        return int(index), entry

    def _crossings(self, match, index):
        """The round's count of evaluations whose root the anchor took off
        the step's best one, the step's best outside the anchor's band (a
        crossing passed between two evaluations; rejected trials included):
        recorded, never refused on."""
        state = self._anchor_state()
        if match['step_best'] != index and not match['tied'][match['step_best']]:
            state['crossings'] += 1
        return int(state['crossings'])

    def _held_irrep(self, mol, here, solution, index, entry):
        """In a walk held in a point group, the irrep of root `index`, by the
        held group's own operations on its transition density at this
        geometry (`transition_characters`), into `entry`; the first one
        labelled is the walk's. A root of another irrep, or of none
        (purity below HOLD_IRREP_PURITY_MIN), comes back as the
        `IrrepChanged` the caller raises once `entry` is logged; None
        otherwise, and outside a held walk."""
        hold = held()
        if hold is None:
            return None
        chars, purity = transition_characters(
            hold, mol, here[1], self.chain.nocc, solution.x[:, index],
            solution.y[:, index])
        name = hold.irrep_name(chars)
        state = self._anchor_state()
        if state['irrep'] is None:
            state['irrep'] = name
        entry.update(irrep=name, irrep_purity=purity)
        if name != state['irrep'] or purity < HOLD_IRREP_PURITY_MIN:
            return IrrepChanged(
                f'the followed root {index} is {name} (purity {purity:.3f}) '
                f'in {hold.group}, where the walk started on '
                f'{state["irrep"]}: held in its point group, the state has '
                f'left its irrep, and the walk ends here')
        return None

    def _orbital_count_change(self, here):
        """[followed, here]: the orbital counts of the followed state and of
        this geometry where they differ (a basis cut to another count of
        overlap eigenvectors here), warned about and flagged
        'orbital_count_changed'; None where they agree. The state is matched
        in the space the two share (`state_overlap`)."""
        before = int(np.shape(self.chain.followed[1])[-1])
        now = int(np.shape(here[1])[-1])
        if before == now:
            return None
        flag('orbital_count_changed',
             f'the followed state was solved in {before} orbitals and this '
             f'geometry has {now}: its basis was cut to another count of '
             f'overlap eigenvectors here. The state is matched in the '
             f'orbital space the two share.', RuntimeWarning, stacklevel=3)
        return [before, now]

    def _match_followed(self, here, solution):
        """{'decided': (index, weight, margin), 'anchor', 'step',
        'step_best'}: the state among the roots of `solution` (`follow_state`)
        by the one rule for the same state at another geometry
        (`transported_overlap`): its orbitals matched by `body_overlap`, in
        which the core rides with its atoms, relative to the overlap of the
        two reference determinants, which it keeps near 1. 'decided' is read
        off the last committed state (`track='overlap'`; 'anchor' and 'step'
        None) or by the anchor rule of `tracked_root` (`track='anchor'`;
        'anchor' and 'step' every root's |overlap| with the anchor and with the
        last committed state, 'anchor_best' the anchor's best root);
        'step_best' is the last committed state's best root."""
        def against(held):
            mol0, mo0, x0, y0 = held
            return transported_overlap((mol0, mo0), here, self.chain.nocc,
                                       x0, y0, solution.x, solution.y)
        s_step = against(self.chain.followed)
        by_step = follow_state(s_step, 0)
        if self.chain.track != 'anchor':
            return {'decided': by_step, 'step_best': by_step[0],
                    'anchor': None, 'step': None}
        s_anchor = s_step if self.chain.anchor is self.chain.followed \
            else against(self.chain.anchor)
        anchor = np.abs(np.asarray(s_anchor, float)[1, 1:])
        step = np.abs(np.asarray(s_step, float)[1, 1:])
        best, _, margin = follow_state(s_anchor, 0)
        # the roots the anchor cannot tell apart; the step picks among them
        tied = anchor >= anchor[best] - ROOT_ANCHOR_MARGIN_MIN
        # the root that plainly continues the last step stays in the band
        # while it still holds a share of the start state: the pair keeps it
        going, going_weight, going_margin = by_step
        continuing = bool(going_weight >= ROOT_FOLLOW_WEIGHT_MIN
                          and going_margin >= ROOT_FOLLOW_MARGIN_MIN)
        kept = bool(continuing and not tied[going]
                    and anchor[going] >= ROOT_PAIR_OVERLAP_MIN)
        if kept:
            tied = tied.copy()
            tied[going] = True
        index = int(np.argmax(np.where(tied, step, -1.0)))
        # the start state's weight in the band's roots together
        pair_weight = float(np.sqrt(np.sum(anchor[tied] ** 2)))
        weight = pair_weight if tied.sum() > 1 else float(anchor[index])
        return {'decided': (index, weight, margin),
                'step_best': going, 'anchor_best': int(best),
                'anchor': anchor, 'step': step, 'tied': tied,
                'pair_kept': kept, 'pair_weight': pair_weight,
                'continuing': continuing}

    def _wider_solve(self, shared, solution):
        """The `CasidaSolution` of the same forward's Casida step solved for
        ROOT_FOLLOW_RESOLVE_FACTOR times the roots of `solution`, at most
        all (cold, as before)."""
        return self._solve_roots(shared, min(
            ROOT_FOLLOW_RESOLVE_FACTOR * solution.x.shape[1],
            solution.x.shape[0]))

    def with_the_next_root(self, shared, solution, root):
        """(root, `CasidaSolution`) holding the root above `root` as well,
        whose distance a second derivative divides by: `solution` itself
        where it already does, or where `root` is the last there is; else
        the same forward's Casida step solved (cold) for one root more, in
        which the root is found again by its overlap."""
        if root + 1 < solution.x.shape[1] or (
                solution.x.shape[1] == solution.x.shape[0]):
            return root, solution
        wider = self._solve_roots(shared, solution.x.shape[1] + 1)
        overlap = solution.x[:, root] @ wider.x
        if not self.chain.bse_tda:
            overlap = overlap - solution.y[:, root] @ wider.y
        return int(np.argmax(np.abs(overlap))), wider

    def _solve_roots(self, shared, count):
        """The `CasidaSolution` on `shared` solved cold for `count` roots."""
        nroots, self.chain.nroots = self.chain.nroots, count
        try:
            return self.chain.follower.solve_casida(shared, warm=False)
        finally:
            self.chain.nroots = nroots

    def casida_seeds(self, shared, solution, n, m=None):
        """(eps_qp_bar, X_bar, D_bar, W_aux_bar) of Omega_n, or of the
        interstate element <m| dH |n>, by the realization `bse_adjoint` names.

        The explicit route fills the forward pass's cache in place the first
        time it is asked, so every root reversed off one held forward pass
        reads the same blocks and builds them once.
        """
        x_mo, d, eps_qp, w_aux = shared.x_mo, shared.d, shared.eps_qp, shared.w_aux
        nocc, cache, xn, yn = self.chain.nocc, solution.cache, solution.x, solution.y
        if is_density_fitted(x_mo):
            # Hellmann-Feynman onto B itself: one adjoint, no second factor
            if m is None:
                e_bar, b_bar, w_bar = df_bse_backward(
                    n, x_mo.B, eps_qp, w_aux, nocc, xn, yn,
                    spin=self.chain.spin)
            else:
                e_bar, b_bar, w_bar = df_interstate_backward(
                    m, n, x_mo.B, eps_qp, w_aux, nocc, xn, yn,
                    spin=self.chain.spin)
            return e_bar, b_bar, None, w_bar
        block = self.chain.reverse.adjoint_rows(x_mo)
        if self.chain.bse_adjoint == 'grid' and block is not None:
            # the grid adjoint's own rows, moved into the adjoint's tiles:
            # X_bar and D_bar are never whole on any rank
            comm = current_comm()
            e_bar, x_rows, d_rows, w_bar = isdf_bse_backward_rows(
                n, x_mo, d, eps_qp, w_aux, nocc, xn, yn, spin=self.chain.spin,
                bse_tda=self.chain.bse_tda, bra=m, comm=comm)
            npts = grid_size(x_mo)
            return (e_bar,
                    GridTileRows.from_blocks(x_rows, npts, block, comm),
                    GridTileRows.from_blocks(d_rows, npts, block, comm),
                    w_bar)
        if self.chain.bse_adjoint == 'grid':
            kw = dict(spin=self.chain.spin, bse_tda=self.chain.bse_tda)
            if m is None:
                return isdf_bse_backward(n, x_mo, d, eps_qp, w_aux, nocc, xn,
                                         yn, **kw)
            return isdf_interstate_backward(m, n, x_mo, d, eps_qp, w_aux, nocc,
                                            xn, yn, **kw)
        if not cache:
            cache.update(bse_cache(x_mo, d, eps_qp, nocc,
                                   spin=self.chain.spin, bse_tda=self.chain.bse_tda))
        if m is None:
            return bse_backward(n, x_mo, d, eps_qp, w_aux, nocc, cache, xn, yn,
                                **self.chain.quasiparticles.tile_kw())
        return interstate_backward(m, n, x_mo, d, eps_qp, w_aux, nocc, cache,
                                   xn, yn, **self.chain.quasiparticles.tile_kw())


def _as_trials(v, nocc):
    """Columns (n_ov, k) as the block action's trial vectors (k, nocc, nvir)."""
    k = v.shape[1]
    return np.ascontiguousarray(np.asarray(v, float).T).reshape(k, nocc, -1)


def transition_character(x, y, nocc, leading=3):
    """The leading occupied-virtual pairs of one root, [[i, a, w], ...] by
    weight w = X^2 - Y^2 (the pair's share of the root under the Casida
    normalisation), i counted down from the HOMO (0, -1, ...) and a up
    from the LUMO (0, 1, ...)."""
    x = np.asarray(x, float).ravel()
    y = np.zeros_like(x) if y is None else np.asarray(y, float).ravel()
    w = (x ** 2 - y ** 2).reshape(nocc, -1)
    top = np.argsort(np.abs(w), axis=None)[::-1][:leading]
    return [[int(k // w.shape[1]) - (nocc - 1), int(k % w.shape[1]),
             round(float(w.flat[k]), 4)] for k in top]


def coupled(qp_h):
    """`_casida`'s keyword for a quasiparticle Hamiltonian, none without one."""
    return {} if qp_h is None else {'qp_h': qp_h}


def dense_one_body(a, one_body, no, nv):
    """The dense A with a quasiparticle Hamiltonian's off-diagonal one-body
    blocks added, A_ia,jb += delta_ij H_ab - delta_ab H_ij (`with_one_body`)."""
    (o, h_oo), (v, h_vv) = one_body
    full_o = np.zeros((no, no))
    full_o[np.ix_(o, o)] = h_oo
    full_v = np.zeros((nv, nv))
    full_v[np.ix_(v, v)] = h_vv
    return a + np.kron(np.eye(no), full_v) - np.kron(full_o, np.eye(nv))


def casida_phase(om, xn, yn):
    """(Omega, X, Y) with each root's sign fixed by its largest |X| element,
    made positive; elements within CASIDA_PHASE_TIE_TOL of it are a tie,
    broken by the lowest index.

    An eigensolver returns each root with whatever sign its last Rayleigh-Ritz
    step produced, and a Davidson's path follows the last bits of its input:
    on water/cc-pVDZ Hartree-Fock, 34 of 48 one-ulp moves of a single eps_QP
    flip at least one of four roots. Energies and state gradients do not see
    it; a coupling between two roots, d<m|H|n>/dR and the derivative
    coupling, and a spin-orbit element and its derivative change sign with
    it, so the sign is a convention of the vector alone.
    """
    xn, yn = np.array(xn, copy=True), np.array(yn, copy=True)
    for k in range(xn.shape[1]):
        mag = np.abs(xn[:, k])
        lead = int(np.flatnonzero(mag >= (1.0 - CASIDA_PHASE_TIE_TOL)
                                  * mag.max())[0])
        if xn[lead, k] < 0.0:
            xn[:, k] = -xn[:, k]
            yn[:, k] = -yn[:, k]
    return om, xn, yn
