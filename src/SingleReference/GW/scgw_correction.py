"""Self-consistent GW with a correction to its self-energy.

A self-energy Sigma[G] beyond GW enters the scGW cycle (`GW.scgw`) through

    Delta[G] = Sigma[G] - Sigma^GW[G].

Delta is rebuilt in every iteration of the scGW cycle, inside its DIIS; or, where a build is
expensive and Delta small, scGW is converged with Delta held, Delta is rebuilt from the
converged G, and so on until neither the energy nor Delta changes (`SelfEnergyCorrection.rebuild`).
The scGW cycle itself is the one of `scgw.py`, handed in as a callable. At the fixed point,
the same for both, the self-energy is Sigma[G], and the Galitskii-Migdal energy is that of
this Sigma.

    SelfEnergyCorrection    what a new Sigma provides: Delta(i.omega) of one G
    CorrectionInputs        what it is given: grids, factors, Sigma^GW, W
    CorrectionBuild         one build of Delta on the grids and factors of the cycle
    solve_corrected_scgw    the self-consistent solution, with its checkpoint

`scgw_vertex.ScGWVertex` is the correction of this kind for the GWGammaInf vertex.
"""
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from pyscf import lib

from src.Base.basis.ri_fallback import paired_auxbasis
from src.Base.numerical_flags import flag, flags_into_out
from src.Base.numerics.constants import SURFACE_GRID_ACCURACY
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import get_orbital_energies
from src.Base.utils.choices import require_choice
from src.Base.utils.grids.ir_pair import IRPair
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.Base.utils.parallel.mpi_grid import (broadcast, current_comm, distributed, is_root,
                                              lockstep, lockstep_mean_field,
                                              on_root_with_node_cpus)
from src.SingleReference.GW.dyson import build_G_from_F, ir_grid_rule
from src.SingleReference.GW.scgw_dyson import build_new_F
from src.SingleReference.GW.scgw_sigma import build_B_ri, calc_new_sigma, ri_blocks
from src.SingleReference.GW.space_time import separable_factors

# What of the screened interaction a correction asks for
NEEDS = (None, 'W0', 'W')
# When it is rebuilt: in every scGW iteration, or from each converged scGW
REBUILDS = ('iteration', 'converged')

# A decaying Delta passes through imaginary time unchanged to rounding, a static matrix loses
# several percent of itself: Delta is refused when it loses more than this part of itself ...
STATIC_PART_TOL = 1e-3
# ... and more than this, in Ha: of a Delta that is zero by symmetry only the rounding is left
STATIC_PART_FLOOR = 1e-7

# A checkpoint belongs to the molecule and basis at hand when its orbitals span the same space:
# C_old^T S C_new orthogonal to this
CHECKPOINT_SPAN_TOL = 1e-6
# ... and to the grid asked for when beta and omega_max agree to this relative difference
CHECKPOINT_GRID_TOL = 1e-6
# ... and to the Hamiltonian when the Fock matrix of its reference density agrees to this, in Ha
CHECKPOINT_FOCK_TOL = 1e-7


class ScGWVertexNotConverged(RuntimeWarning):
    """The nested scGW + vertex cycle stopped before the vertex correction settled."""


def three_index_from_isdf(X, D):
    """B^P_pq = sum_k X_kp X_kq D_kP, (naux, n, n)."""
    naux, n = D.shape[1], X.shape[1]
    B = np.empty((naux, n, n))
    for blk in ri_blocks(naux, n):
        B[blk] = np.stack([(X.T * d) @ X for d in D[:, blk].T])
    return B


def natural_orbitals(grid, G):
    """(occupations, orbitals as columns) of G(tau), the largest occupation first."""
    occ, U = np.linalg.eigh(-grid.at_beta(G))
    return lockstep((occ[::-1].copy(), U[:, ::-1].copy()))


@dataclass
class CorrectionInputs:
    """
    What a correction is built from, besides G, all in the MO basis.

    ir: the `IRPair` of the cycle: `to_tau`, `to_matsubara`, the points `tau` and `iw`.
    three_index: B (naux, n, n) with (pq|rs) = sum_P B_P,pq B_P,rs. isdf: (X_mo, D) on ISDF
        factors, else None.
    gw: Sigma^GW[G](i.omega), (nfreq, n, n). W0: W(Omega = 0) in the auxiliary basis, v being
        the identity; W_iw: W - v on the boson points. Both None unless `needs` names them.
        Read them only: Delta is added to gw afterwards.
    settings: `Numerics.scgw_vertex`. state: a dict kept from one build to the next. In the
        cycle it holds from the first build on the (occupations, natural orbitals) of plain
        scGW under 'natural', also after a restart: what a truncation can stay on.
    """
    ir: IRPair
    three_index: np.ndarray
    isdf: Optional[tuple]
    gw: np.ndarray
    W0: Optional[np.ndarray]
    W_iw: Optional[np.ndarray]
    settings: object
    state: dict = field(default_factory=dict)


class SelfEnergyCorrection(ABC):
    """
    Delta[G] = Sigma[G] - Sigma^GW[G] of a self-energy beyond GW: a new one provides `delta`.

    It has to be a functional of the dressed G on the imaginary axis (no orbital energies), and
    to decay at large i.omega. The static part of a self-energy expanded in the dressed G is that
    of Hartree-Fock, which F holds. A static Delta is refused: `correction_change` and a restart on
    other points take Delta through imaginary time, where it would lose part of itself.

    needs: None, 'W0' (static W) or 'W' (W0 and W(i.Omega)), what `CorrectionInputs` carries.
    rebuild: 'iteration' builds Delta from the G of every scGW iteration; its convergence is the
        cycle's, and `max_builds`, `energy_tol` and `correction_tol` are not read. Sigma^GW and
        the W it `needs` come from one build per iteration. 'converged' holds Delta while scGW
        converges: fewer builds, for a small and expensive correction. A held Delta does not
        follow G, so Tr[gamma] in the gap is slightly off an integer and the mu search
        compensates; a large one drives mu from band edge to band edge and never settles.
    """
    needs = None
    rebuild = 'iteration'

    @abstractmethod
    def delta(self, G_tau, inputs):
        """Delta(i.omega) (nfreq, n, n) on the fermion points of `inputs.ir`, from the per-spin
        G(tau) = -<T c c^+> (ntau, n, n) and `CorrectionInputs`. With rebuild='iteration' it is
        called on rank 0 alone, with 'converged' on every rank; rank 0's result is used, and the
        others may return None."""

    def check(self, settings):
        """Refuse the truncations of the GWGammaInf vertex, which this correction does not read."""
        for name in ('window', 'rows', 'line_rank'):
            if getattr(settings, name) is not None:
                raise ValueError(f'scgw_vertex.{name} truncates the GWGammaInf vertex; '
                                 f'{type(self).__name__} does not read it')
        if settings.pair_tol > 0:
            raise ValueError('scgw_vertex.pair_tol truncates the GWGammaInf vertex; '
                             f'{type(self).__name__} does not read it')

    def scheme(self, settings):
        """None: a checkpoint only starts a run, which builds this correction before it can end, and
        the checkpoints this one writes do not hold its Delta. Or a string that differs whenever
        Delta[G] does: the Delta of a checkpoint with the same string is taken for this one, which
        saves a build at a restart with rebuild='converged'."""
        return None

    def record(self):
        """What the .h5 stores of the correction besides its energies."""
        return {}


class CorrectionBuild:
    """
    Delta(i.omega) of a `SelfEnergyCorrection` on the fermion points of the scGW cycle.

    grids: the cycle's (grid_f, grid_b), None on the ranks that do not run it. method: 'ISDF'
    with (X_mo, D) or 'RI' with B, as `calc_new_sigma` takes them. A collective call: the GW
    part runs on rank 0, the correction on every rank of `current_comm()`.
    """

    def __init__(self, correction, grids, settings, method='ISDF', X_mo=None, D=None, B=None):
        self.correction, self.grids, self.settings = correction, grids, settings
        self.needs = correction.needs
        if self.needs not in NEEDS:
            raise ValueError(f'needs={self.needs!r} not in {NEEDS}')
        self.method, self.X_mo, self.D, self.B = method.upper(), X_mo, D, B
        self.ir = IRPair(*grids) if is_root() else IRPair(None, None)
        self.isdf = (X_mo, D) if self.method == 'ISDF' else None
        self.three_index = three_index_from_isdf(X_mo, D) if self.method == 'ISDF' else B
        self.state = {}

    def _to_tau(self, G):
        G_tau = self.ir.to_tau(G, 'fermion')
        return 0.5 * (G_tau + G_tau.transpose(0, 2, 1))

    def truncate_on(self, G):
        """Let the truncations stay on the natural orbitals of G(i.omega)."""
        self.state['natural'] = natural_orbitals(self.ir, self._to_tau(G))

    def __call__(self, G):
        """(Delta(i.omega), Sigma^GW(i.omega), W(Omega = 0)) of G(i.omega) (nfreq, n, n), with one
        build of Sigma^GW."""
        G_tau = self._to_tau(G)
        gw, W0, W_iw = _from_root(self._on_root(lambda: self._gw(G)))
        delta = self.correction.delta(G_tau, CorrectionInputs(
            self.ir, self.three_index, self.isdf, gw, None if self.needs is None else W0, W_iw,
            self.settings, self.state))
        delta, = _from_root((self._accepted(delta, gw.shape),) if is_root() else None)
        return delta, gw, W0

    def _accepted(self, delta, shape):
        """Delta as a complex array of its own; refused with another shape, values that are no
        numbers, or a static part."""
        name = type(self.correction).__name__
        if np.shape(delta) != shape:
            raise ValueError(f'{name}.delta returned the shape {np.shape(delta)}, expected {shape}')
        delta = np.array(delta, dtype=complex, order='C')
        if not np.isfinite(delta).all():
            raise ValueError(f'{name}.delta returned values that are not finite')
        kept = self.ir.to_matsubara(self.ir.to_tau(delta, 'fermion'), 'fermion')
        lost, largest = np.abs(kept - delta).max(), np.abs(delta).max()
        if lost > max(STATIC_PART_TOL * largest, STATIC_PART_FLOOR):
            raise ValueError(f'{name}.delta does not decay at large i.omega: it has a static part, '
                             'which has no place in the correction, or poles beyond omega_max')
        return delta

    @staticmethod
    def _on_root(fn):
        comm = current_comm()

        def serial():
            with distributed(None):
                return fn()
        return on_root_with_node_cpus(serial, comm)

    def _gw(self, G):
        """(Sigma^GW, W0, W~(iW) or None) of G."""
        grid_f, grid_b = self.grids
        factors = dict(X_mo=self.X_mo, D=self.D, B=self.B, method=self.method)
        if self.needs == 'W':
            _, _, W, gw = calc_new_sigma(G, grid_f, grid_b, return_all=True, **factors)
            W0 = W[0].copy()                                     # Omega = 0 comes first
            W[:, np.arange(W.shape[1]), np.arange(W.shape[1])] -= 1.0
            return gw, 0.5 * (W0 + W0.T), W
        gw, W0 = calc_new_sigma(G, grid_f, grid_b, return_W0=True, **factors)
        return gw, 0.5 * (W0 + W0.T), None


def _from_root(arrays):
    """Rank 0's tuple of arrays (or None entries) on every rank of `current_comm()`; the other
    ranks pass None."""
    comm = current_comm()
    if comm is None or comm.Get_size() == 1:
        return arrays
    shapes = broadcast(None if arrays is None else
                       [None if a is None else (a.shape, a.dtype.str) for a in arrays], comm)
    if arrays is None:
        arrays = [None if s is None else np.empty(s[0], dtype=np.dtype(s[1])) for s in shapes]
    return tuple(None if a is None else lockstep(a, comm) for a in arrays)


# --------------------------------------------------------------------- the nested cycle
def correction_change(ir, new, old, dmu):
    """max |new - old| (Ha) of two corrections on the fermion points, the second built at a
    chemical potential lower by dmu, at the same physical energies.

    A correction is a function of z = mu + i.omega. In a gapped system every mu in the gap
    gives the same G(z) at T -> 0, and with a vertex that does not conserve the electron count
    exactly mu moves a little at every build: the values at fixed i.omega then change by
    dmu dDelta/dz for ever, while Delta(z) has converged. In imaginary time the move is the
    factor e^{dmu tau} on the particle side and e^{-dmu (beta - tau)} on the hole side."""
    side = np.where(ir.tau < 0.5 * ir.beta, ir.tau, ir.tau - ir.beta)
    moved = np.exp(dmu * side)[:, None, None] * ir.to_tau(old, 'fermion')
    return float(np.abs(ir.to_matsubara(ir.to_tau(new, 'fermion') - moved, 'fermion')).max())


def _definition(mol, nocc, method, auxbasis, grid_level, factors):
    """What defines plain scGW beside the molecule, the basis and the IR grid, as strings under
    the names of the arguments. Factors the caller hands in do not say what they were built
    from: they are described by their size."""
    if method == 'RI':
        grid_level = 'none'
    elif factors is not None:
        points, naux = factors[1].shape
        auxbasis = f'{naux} functions of the factors handed in'
        grid_level = f'{points} points of the factors handed in'
    else:
        auxbasis = auxbasis or paired_auxbasis(mol.basis)
    return {'nocc': str(int(nocc)), 'method': method,
            'auxbasis': str(auxbasis).strip().lower(),
            'grid_accuracy': str(grid_level).strip().lower()}


def _check_definition(path, held, definition):
    """Refuse a checkpoint whose plain scGW is not the one of this run."""
    for name, asked in definition.items():
        written = str(held.get(name, 'not recorded'))
        if written != asked:
            raise ValueError(f'{path}: {name} is {asked!r} in this run, but {written!r} in the '
                             'checkpoint')


def _reference_fock(mf, gamma):
    """h + 2J[gamma] - K[gamma] in the orbitals of `mf`: with the density of a determinant, what
    tells the Hamiltonian that plain scGW takes from `mf`."""
    return build_new_F(gamma, mf, mf.mo_coeff.T @ mf.get_hcore(mf.mol) @ mf.mo_coeff)


def _check_hamiltonian(path, written, here, gamma):
    """Refuse a checkpoint written with another Hamiltonian in the same basis: other nuclei, an
    exact and a density-fitted J and K, a relativistic core Hamiltonian or an external field.
    Compared is F gamma, the Fock matrix on the occupied orbitals of the reference: an energy
    does not see a field that symmetry forbids, and between two virtual orbitals of a nearly
    linearly dependent basis the rounding of J and K is amplified."""
    off = np.inf if written is None else np.abs((here - written) @ gamma).max()
    if not off < CHECKPOINT_FOCK_TOL:
        raise ValueError(f'{path}: the checkpoint is of another Hamiltonian: the Fock matrices of '
                         f'its reference density, on the occupied orbitals, differ by {off:.1e} Ha')


def _save_checkpoint(path, ir, mf, sigma, F, mu, delta, energies, change, scheme, definition,
                     natural):
    """The nested cycle's state, written by rank 0 and moved into place in one step. natural:
    the (occupations, orbitals) of plain scGW, on which a truncation stays."""
    if not is_root():
        return
    data = dict(sigma=sigma, F=F, mu=mu, mo_coeff=mf.mo_coeff, n=ir.n['fermion'],
                beta=ir.beta, omega_max=ir.omega_max, energies=np.asarray(energies),
                change=change, scheme=scheme, natural_occupations=natural[0],
                natural_orbitals=natural[1], **definition)
    if delta is not None:
        data['delta'] = delta
    tmp = path + '.tmp.npz'
    np.savez(tmp, **data)
    os.replace(tmp, path)


def _read_checkpoint(path, mf):
    """The state of `_save_checkpoint` as a dict, its matrices in the orbitals of `mf`."""
    with np.load(path) as f:
        c = {key: f[key] for key in f.files}
    C = c.pop('mo_coeff')
    same = C.shape == mf.mo_coeff.shape
    if same:
        R = C.T @ mf.get_ovlp() @ mf.mo_coeff
        same = np.abs(R.T @ R - np.eye(len(R))).max() < CHECKPOINT_SPAN_TOL
    if not same:
        raise ValueError(f'{path}: the checkpoint is of another molecule, geometry or basis')
    for key in ('sigma', 'F', 'delta', 'reference_gamma', 'reference_fock'):
        if key in c:
            c[key] = R.T @ c[key] @ R
    c['natural_orbitals'] = R.T @ c['natural_orbitals']          # (n, n), one per column
    return c


def _grid_parameters(eps, nocc, held, beta, omega_max):
    """(beta, omega_max, n_matsubara_factor): the checkpoint's grid where there is one."""
    if held is not None:
        for name, asked in (('beta', beta), ('omega_max', omega_max)):
            if asked is not None and abs(asked - held[name]) > CHECKPOINT_GRID_TOL * asked:
                raise ValueError(f'{name}={asked!r}, but the checkpoint was written at '
                                 f'{float(held[name])!r}')
        beta, omega_max = float(held['beta']), float(held['omega_max'])
    return ir_grid_rule(eps, nocc, beta=beta, omega_max=omega_max)


@flags_into_out
def solve_corrected_scgw(gw_cycle, mf, mol, nocc, vertex, numerics=None, checkpoint=None, out=None,
                         method='ISDF', save_file=None, factors=None, auxbasis=None,
                         beta=None, omega_max=None, **kwargs):
    """
    Self-consistent GW with a self-energy correction, up to (not including) the real axis.

    gw_cycle: the scGW cycle, `scgw._solve_qp_energy_scgw`; it is called with the
        correction as `held_sigma`, a `start` and this function's `grids`. It runs on rank 0; so
        does a correction rebuilt in every iteration, a held one on every rank of
        `current_comm()`.
    vertex: a `SelfEnergyCorrection`. numerics: a `Numerics`; its scgw_vertex section is read.
    checkpoint: an .npz path, written when plain scGW has converged and after every vertex
        build, or once at the end where Delta is rebuilt in every iteration. An existing file is
        resumed from, on its own beta and omega_max: one of the same `scheme` is continued, any
        other only starts the cycle, before the first of the `max_builds` builds. Either way a
        truncation (window, pair_tol) stays on the natural orbitals of plain scGW, which the file
        holds. It is refused for another
        molecule, basis, Hamiltonian (`mf.get_hcore`, `mf.get_jk`), electron count, method,
        auxiliary basis or ISDF grid level (of `factors` handed in, their size is compared).
    out: a dict that receives the history: 'e_scgw' (plain scGW), 'energies' (one per vertex
        build; the last one alone with rebuild='iteration'), 'correction_change', 'converged',
        'correction' (the last Delta), 'timings', 'numerical_flags'.
    save_file and the remaining arguments: those of the scGW cycle; the .h5 is written once, at
        the end, with the vertex under 'scgw/vertex'.

    A cycle that has not settled after `max_builds` vertex builds warns, raises the flag
    'scgw_vertex_unconverged' and returns its last iterate.

    Returns (sigma, F, mu, omega_points, E_gm) as the scGW cycle does; sigma contains the
    correction.
    """
    settings = (Numerics() if numerics is None else numerics).scgw_vertex
    if not isinstance(vertex, SelfEnergyCorrection):
        raise TypeError(f'vertex={vertex!r}: expected a SelfEnergyCorrection, such as ScGWVertex')
    rebuild = require_choice(vertex.rebuild, REBUILDS, 'rebuild')
    vertex.check(settings)
    comm = current_comm()
    lockstep_mean_field(mf, comm)
    out = {} if out is None else out
    method = require_choice(method, ('ISDF', 'RI'), 'method')

    grid_level = kwargs.get('grid_accuracy', SURFACE_GRID_ACCURACY)
    definition = _definition(mol, nocc, method, auxbasis, grid_level, factors)

    def on_root(step):
        """step() on rank 0, outside the communicator; its value on every rank."""
        def run():
            with distributed(None):
                return step()
        return broadcast(on_root_with_node_cpus(run, comm), comm)

    held = None
    if checkpoint is not None:
        held = broadcast(_read_checkpoint(checkpoint, mf)
                         if is_root() and os.path.exists(checkpoint) else None, comm)
        if held is not None:
            _check_definition(checkpoint, held, definition)
            gamma = held.get('reference_gamma')
            _check_hamiltonian(checkpoint, held.get('reference_fock'), None if gamma is None
                               else on_root(lambda: _reference_fock(mf, gamma)), gamma)
        gamma = np.diag((np.arange(mf.mo_coeff.shape[1]) < nocc).astype(float))
        definition.update(reference_gamma=gamma,
                          reference_fock=on_root(lambda: _reference_fock(mf, gamma)))

    # --- grids and factors, built once for every cycle ---
    eps = get_orbital_energies(mf, representation='spatial')
    beta, omega_max, factor = _grid_parameters(eps, nocc, held, beta, omega_max)
    grids = (tuple(TimeFrequencyGrid.ir(beta, omega_max, statistics=stat,
                                        n_matsubara_factor=factor)
                   for stat in ('fermion', 'boson')) if is_root() else None)
    X_mo = D = B = None
    if method == 'ISDF':
        if factors is None:
            factors = separable_factors(mf, mol, auxbasis=auxbasis,
                                        grid_accuracy=grid_level)
        X_mo, D = factors[0], factors[1]
    else:
        if auxbasis is None:
            raise ValueError("If method == 'RI' auxbasis must be specified")
        B = lockstep(build_B_ri(mol, mf.mo_coeff, auxbasis))
    correction = CorrectionBuild(vertex, grids, settings, method, X_mo=X_mo, D=D, B=B)
    ir = correction.ir
    scheme = broadcast(vertex.scheme(settings), comm)
    label = type(vertex).__qualname__ if scheme is None else scheme

    def run(start, held_sigma, **extra):
        return gw_cycle(
            mf, mol, nocc, method=method, factors=factors, B=B, auxbasis=auxbasis, beta=beta,
            omega_max=omega_max, grids=grids, start=start, held_sigma=held_sigma, **kwargs,
            **extra)

    def cycle(start=None, delta=None, **extra):
        return on_root(lambda: run(start, delta, **extra))

    def report(text):
        if is_root():
            print(text, flush=True)

    # --- plain scGW, or the state of an earlier run ---
    delta, delta_mu, energies, changes = None, None, [], []
    if held is None:
        sigma, F, mu, omega, energy = cycle()
        out['e_scgw'] = energy
        correction.truncate_on(build_G_from_F(mu, omega, sigma, F))
        if checkpoint is not None:
            _save_checkpoint(checkpoint, ir, mf, sigma, F, mu, None, [energy], np.inf, label,
                             definition, correction.state['natural'])
    else:
        F, mu = held['F'], float(held['mu'])
        sigma = ir.resample(held['n'], held['sigma'], 'fermion')
        omega = ir.iw['fermion']
        out['e_scgw'] = float(held['energies'][0])
        correction.state['natural'] = held['natural_occupations'], held['natural_orbitals']
        if 'delta' in held:
            delta, delta_mu = ir.resample(held['n'], held['delta'], 'fermion'), mu
        if delta is not None and scheme is not None and str(held['scheme']) == scheme:
            energies = [float(e) for e in held['energies'][1:]]
            changes = [float(held['change'])]
        report(f'scGW + vertex: resumed from {checkpoint}')

    # --- the correction rebuilt in every iteration: one cycle ---
    if rebuild == 'iteration':
        def rebuilt_cycle():
            last = []

            def held_sigma(G):
                delta, gw, W0 = correction(G)
                last[:] = [delta]
                return gw + delta, W0
            result = run((sigma, F, mu), held_sigma, save_file=save_file)
            return result, last[0], correction.state.get('timings', {})
        (sigma, F, mu, omega, energy), delta, timings = on_root(rebuilt_cycle)
        report(f'scGW + {type(vertex).__name__}: E = {energy:.10f}')
        out.update(energies=[energy], correction_change=[], converged=True, correction=delta,
                   timings=timings)
        if checkpoint is not None:
            _save_checkpoint(checkpoint, ir, mf, sigma, F, mu, None, [out['e_scgw'], energy], 0.0,
                             label, definition, correction.state['natural'])
        if save_file is not None and is_root():
            _save_record(save_file + '.h5', vertex, label, out)
        return sigma, F, mu, omega, energy

    # --- vertex builds, each followed by the scGW cycle with the correction held ---
    resumed = delta is not None
    if resumed and not changes:             # a correction of another vertex: a start only
        sigma, F, mu, omega, energy = cycle((sigma, F, mu), delta)
        resumed = False
    converged = False
    for _ in range(int(settings.max_builds)):
        t0 = time.time()
        if not resumed:
            G = build_G_from_F(mu, omega, sigma, F)
            new, gw, _ = correction(G)
            changes.append(correction_change(ir, new, delta, mu - delta_mu) if changes
                           else np.inf)
            delta, delta_mu, sigma = new, mu, gw + new
            if checkpoint is not None:
                _save_checkpoint(checkpoint, ir, mf, sigma, F, mu,
                                 None if scheme is None else delta, [out['e_scgw']] + energies,
                                 changes[-1], label, definition, correction.state['natural'])
        resumed = False
        sigma, F, mu, omega, energy = cycle((sigma, F, mu), delta)
        change = abs(energy - energies[-1]) if energies else np.inf
        energies.append(energy)
        report(f'scGW + vertex build {len(energies)}: E = {energy:.10f}, |dE| = {change:.2e}, '
               f'max |d correction| = {changes[-1]:.2e} ({time.time() - t0:.1f} s)')
        if change < settings.energy_tol and changes[-1] < settings.correction_tol:
            converged = True
            break
    if not converged:
        flag('scgw_vertex_unconverged',
             f'scGW + vertex not converged in {settings.max_builds} vertex builds (last change of '
             f'the correction: {changes[-1]:.2e} Ha, bound {settings.correction_tol:.0e}; energies '
             f'{energies[-2:]}); the last iterate is used.', ScGWVertexNotConverged)
    out.update(energies=energies, correction_change=changes, converged=converged,
               correction=delta, timings=correction.state.get('timings', {}))

    if save_file is not None:
        sigma, F, mu, omega, energy = cycle((sigma, F, mu), delta, save_file=save_file)
        if is_root():
            _save_record(save_file + '.h5', vertex, label, out)
    return sigma, F, mu, omega, energy


def _save_record(path, vertex, scheme, out):
    """The correction and its energies, next to the cycle's results."""
    lib.chkfile.save(path, 'scgw/vertex', {
        **vertex.record(), 'scheme': scheme, 'e_scgw': out['e_scgw'],
        'energies': np.asarray(out['energies']), 'converged': out['converged']})
