"""How a mean field was converged, cycle by cycle.

pyscf stops its loop when |dE| < conv_tol AND |g| < conv_tol_grad, with
|g| = ||2 F_vo||_F the orbital gradient. What a force needs of the mean field
is the second (the Lagrangian assumes F_vo = 0); what an SCF costs is the
number of cycles both take, and a rank count only shortens a cycle. So the
record of an SCF is its cycles: the energy change, |g|, the density change
and the seconds of each, read off pyscf's own `callback`, which sees every
cycle's locals and changes nothing it computes.

The callback runs on every rank of a distributed SCF (each runs pyscf's loop
against the reduced J/K), so every rank keeps a history; a record is rank
0's.

WARM STARTS. Along a walk over geometries (an optimization, a finite
difference) each SCF starts from pyscf's atomic guess unless told otherwise.
`warm_started` makes the guess the last converged density of the walk
(`WarmStart`) wherever that density belongs to the same atoms, basis and a
geometry within SCF_WARM_START_MAX_SHIFT -- pyscf's own scanners reuse the
density the same way. The guess is where the loop starts, not what it
converges to: the converged mean field is the same one to its tolerances, and
the cycles it saves are the measurement. Under ranks every rank takes the
guess its own copy holds; the first Fock build locksteps the density to rank
0's, as for any guess.

FLOOR STOP. The orbital gradient of a large mean field on a fitted exchange
and a quadrature grid can stall a few times above a tight conv_tol_grad,
flat, for the rest of the cycle cap. `GradientFloorStop`, a pyscf
`check_convergence` hook, keeps pyscf's own test and in addition accepts a
loop whose |g| and |dE| have stayed within SCF_GRAD_FLOOR_FACTOR of their
tolerances for SCF_GRAD_FLOOR_CYCLES cycles without |g| dropping
(SCF_GRAD_FLOOR_DROP); its caller names the event ('scf_grad_floor').

SECOND-ORDER FINISH. DIIS converges linearly, and the last decades of |g|
a force asks for (1e-7 to 1e-11) cost it as many cycles as the first seven.
`newton_finished` stops the DIIS loop at SCF_NEWTON_FINISH_FROM and takes
exact Newton steps on the orbital Hessian from there (`newton_finish`), each
a conjugate-gradient solve whose products are response Fock builds of the
same J/K and quadrature the loop used -- under ranks the distributed
handles, with every decision taken on lockstepped numbers. Newton converges
quadratically, so the finish lands where DIIS would have, to the tolerance.
"""
import contextvars
import os
import time
from contextlib import contextmanager

from src.Base import progress

import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import hf
from pyscf.soscf import newton_ah

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (SCF_GRAD_FLOOR_CYCLES,
                                         SCF_GRAD_FLOOR_DROP,
                                         SCF_GRAD_FLOOR_FACTOR,
                                         SCF_HISTORY_GRAD_MARKS,
                                         SCF_ENERGY_CONV_TOL,
                                         SCF_NEWTON_FINISH_FROM, SCF_NEWTON_MAX_HOPS,
                                         SCF_NEWTON_MAX_STEPS, SCF_NEWTON_PRECOND_FLOOR,
                                         SCF_NEWTON_RESIDUAL_FRACTION,
                                         SCF_WARM_START_MAX_SHIFT)
from src.Base.utils.parallel.mpi_grid import is_root, lockstep
from src.Base.factorization.distributed_df import distributed_timings


#: The list `kept_in` names for the block in flight.
_HISTORIES = contextvars.ContextVar('scf_histories', default=None)


@contextmanager
def kept_in(histories):
    """Inside the block, `current_histories()` is `histories`: the list a
    run's factory appends each mean field's `SCFHistory` to, and a stage
    counts."""
    token = _HISTORIES.set(histories)
    try:
        yield histories
    finally:
        _HISTORIES.reset(token)


def current_histories():
    """The list of the enclosing `kept_in` block, None outside one."""
    return _HISTORIES.get()


class SCFHistory:
    """Every cycle of the pyscf SCF this is the `callback` of.

    Each cycle is (cycle, E, dE, |g|, |ddm|, seconds): the energy, its change
    over the cycle, pyscf's orbital-gradient norm, the norm of the density
    change and the wall seconds since the previous cycle -- the first counts
    from the kernel's start, its guess included. A kernel run again on the
    same mean field (a second SCF, a finish) opens a new run.

    chained: a callback already on the mean field, still called after this.
    first_dm: the density the first kernel call started from.
    isdf_exchange: the exchange guard's record of the converged density of an
    ISDF-K mean field (`isdf_exchange_guard.guard_exchange`), {} otherwise.
    """

    def __init__(self, chained=None):
        self.chained = chained
        self.runs = []
        self._kernel_start = None
        self.first_dm = None
        self.not_converged = False
        self.isdf_exchange = {}

    def outcome(self):
        """How the runs ended, without their cycles: what a stage counts of
        this history, as plain values `from_outcome` reads back."""
        return {'not_converged': bool(self.not_converged),
                'runs': [{k: run[k] for k in ('phase', 'converged',
                                              'grad_floor') if k in run}
                         for run in self.runs],
                'isdf_exchange': dict(self.isdf_exchange)}

    @classmethod
    def from_outcome(cls, outcome):
        """A history that ended as `outcome` says, its cycles not known."""
        history = cls()
        history.not_converged = outcome['not_converged']
        history.runs = [dict(run, cycles=[]) for run in outcome['runs']]
        history.isdf_exchange = outcome['isdf_exchange']
        return history

    def attach(self, mf):
        """Install on `mf` as its callback, keeping any it had; returns `mf`."""
        if mf.callback is not None and mf.callback is not self:
            self.chained = mf.callback
        mf.callback = self
        return mf

    def __call__(self, envs):
        now = time.perf_counter()
        start = envs['cput0'][1]
        if self._kernel_start != start:
            # a new kernel call: its start is pyscf's own clock at entry
            self._kernel_start = start
            self.runs.append({'phase': 'diis', 'cycles': []})
            if self.first_dm is None and envs.get('dm_last') is not None:
                # the density the first kernel started from (guess or warm
                # start), for the exchange guard's null-direction growth
                self.first_dm = np.array(envs['dm_last'], copy=True)
        run = self.runs[-1]
        last = run['cycles'][-1][-1] if run['cycles'] else None
        seconds = now - (start if last is None else last)
        e_tot = float(envs['e_tot'])
        run['cycles'].append([int(envs['cycle']) + 1, e_tot,
                              e_tot - float(envs['last_hf_e']),
                              float(envs['norm_gorb']),
                              float(envs['norm_ddm']), seconds, now])
        run['converged'] = bool(envs.get('scf_conv', False))
        progress.tick('scf', int(envs['cycle']) + 1,
                      f'|g| {float(envs["norm_gorb"]):.1e}')
        if self.chained is not None:
            self.chained(envs)

    def add_run(self, phase, cycles, converged):
        """Append a run another driver made: `cycles` of
        (cycle, E, dE, |g|, |ddm|, seconds)."""
        self.runs.append({'phase': phase, 'converged': bool(converged),
                          'cycles': [list(c) + [None] for c in cycles]})

    def summary(self, marks=SCF_HISTORY_GRAD_MARKS):
        """The record of every run: cycles, seconds, the cycle each gradient
        mark was first passed, the last |g| and dE, and the history itself."""
        out = []
        for run in self.runs:
            cycles = run['cycles']
            seconds = [c[5] for c in cycles]
            grads = [c[3] for c in cycles]
            first = {}
            for mark in marks:
                below = [c[0] for c in cycles if c[3] < mark]
                first[f'{mark:.0e}'] = below[0] if below else None
            out.append({
                'phase': run['phase'],
                'converged': run.get('converged'),
                'cycles': len(cycles),
                'seconds': float(np.sum(seconds)) if seconds else 0.0,
                # the first cycle carries the guess; the rest are the loop's
                'seconds_per_cycle': (float(np.mean(seconds[1:]))
                                      if len(seconds) > 1 else None),
                'first_cycle_below': first,
                'final_grad_norm': grads[-1] if grads else None,
                'min_grad_norm': float(min(grads)) if grads else None,
                'final_delta_e': cycles[-1][2] if cycles else None,
                # |g| where the run was accepted at its floor
                # (`GradientFloorStop`), None otherwise
                'grad_floor': run.get('grad_floor'),
                'history': [[c[0], c[2], c[3], c[4], c[5]] for c in cycles]})
        return out


class SCFNotConverged(RuntimeWarning):
    """A mean field of a run whose SCF stopped short of convergence (out of
    cycles): the stage that built it carries 'scf_not_converged'."""


def report_scf_outcome(mf, history=None, where='SCF'):
    """After an SCF of a run: warn about and flag how it ended, the same on
    every route (a serial kernel, `distributed_mean_field`).

    A floor stop that ended it (`GradientFloorStop` as the mean field's
    `check_convergence`, `fired`): 'scf_grad_floor' with the cycle, |g| and
    |dE| it accepted, the |g| on `history`'s last run ('grad_floor'). Out of cycles
    (`mf.converged` False): 'scf_not_converged' (`SCFNotConverged`),
    `history.not_converged` set. A converged SCF says nothing. Returns the
    names flagged."""
    floor = getattr(mf, 'check_convergence', None)
    fired = getattr(floor, 'fired', None) if isinstance(floor, GradientFloorStop) \
        else None
    out = []
    if fired is not None:
        cycle, g, d_e = fired
        # the run's |g| at the floor, which the stage record counts
        # (`Run` 'scf_grad_floor', as `state_models.HFState` records it)
        if history is not None and getattr(history, 'runs', None):
            history.runs[-1]['grad_floor'] = float(g)
        flag('scf_grad_floor',
             f'{where}: the orbital gradient stalled at a floor (|g| {g:.2e}, '
             f'|dE| {d_e:.1e}) within {floor.factor:g} x the tolerances for '
             f'{floor.cycles} cycles without dropping by '
             f'{100 * (1 - floor.drop):.0f}%; accepted at cycle {cycle}',
             RuntimeWarning, stacklevel=3)
        out.append('scf_grad_floor')
    if not getattr(mf, 'converged', True):
        if history is not None:
            history.not_converged = True
        flag('scf_not_converged',
             f'{where}: SCF did not converge in {mf.max_cycle} cycles; the run '
             'carries on and the stage record is flagged', SCFNotConverged,
             stacklevel=3)
        out.append('scf_not_converged')
    return out


class GradientFloorStop:
    """pyscf's `check_convergence` hook: pyscf's own test, plus a stop at the
    floor of the orbital gradient.

    pyscf's kernel calls the hook with its locals every cycle in place of
    its test |dE| < conv_tol AND |g| < conv_tol_grad, and once more in the
    extra cycle after convergence (`conv_check`) with the tolerances x10
    and x3, where its own test is |dE| OR |g|. The hook answers pyscf's
    test unchanged, and in addition True once the loop sits at a floor: its
    last `cycles` cycles all have |g| < factor x conv_tol_grad and
    |dE| < factor x conv_tol, and the smallest |g| among them is not below
    `drop` x the smallest |g| before them. Every decision is rank 0's
    (`lockstep`): over ranks every rank runs this loop and must leave it in
    the same cycle.

    `fired` is None, or (cycle, |g|, |dE|) of the cycle the floor stop
    accepted; `seen` the (cycle, dE, |g|) of every cycle of the current
    kernel call. Each cycle is logged at pyscf's debug level on the mean
    field's logger, so a stalled loop shows which of the two tests binds.
    """

    def __init__(self, factor=SCF_GRAD_FLOOR_FACTOR,
                 cycles=SCF_GRAD_FLOOR_CYCLES, drop=SCF_GRAD_FLOOR_DROP):
        self.factor, self.cycles, self.drop = float(factor), int(cycles), float(drop)
        self.reset()

    def reset(self):
        """Forget the cycles seen: the next call starts a new loop."""
        self.seen, self.fired = [], None
        self._start = self._last = None

    def __call__(self, envs):
        start = envs['cput0'][1]
        if start != self._start:
            # a new kernel call: its start is pyscf's own clock at entry
            self.reset()
            self._start = start
        cycle = int(envs['cycle'])
        d_e = float(envs['e_tot']) - float(envs['last_hf_e'])
        g = float(envs['norm_gorb'])
        conv_tol, grad_tol = float(envs['conv_tol']), float(envs['conv_tol_grad'])
        if cycle == self._last:
            # pyscf's extra cycle after convergence: its own test there
            return bool(lockstep(bool(abs(d_e) < conv_tol or g < grad_tol
                                      or self.fired is not None)))
        self._last = cycle
        logger.debug(envs['mf'], 'scf cycle %d  dE %.3e  |g| %.3e',
                     cycle + 1, d_e, g)
        self.seen.append((cycle + 1, d_e, g))
        own = abs(d_e) < conv_tol and g < grad_tol
        own, floor = lockstep((bool(own),
                               bool(not own and self._stalled(
                                   self.factor * conv_tol, self.factor * grad_tol))))
        if floor:
            self.fired = (cycle + 1, g, d_e)
        return bool(own or floor)

    def _stalled(self, e_bound, g_bound):
        """Whether the window sits at a floor below |dE| < e_bound and
        |g| < g_bound (class docstring)."""
        if len(self.seen) <= self.cycles:
            return False
        window, before = self.seen[-self.cycles:], self.seen[:-self.cycles]
        if any(g >= g_bound or abs(d_e) >= e_bound for _, d_e, g in window):
            return False
        return min(g for _, _, g in window) >= self.drop * min(g for _, _, g in before)


class WarmStart:
    """The last converged density of a walk, and the geometry it belongs to.

    One holder is shared by every mean field of the walk: each converged SCF
    leaves its density here (`keep`) and the next one starts from it (`guess`)
    when the atoms and the basis are the same and no atom moved further than
    `max_shift` Bohr -- a rotated copy of the molecule (a symmetry-oriented
    frame), or another molecule, starts from pyscf's own guess instead.
    `used` and `declined` count the two outcomes.
    """

    def __init__(self, max_shift=SCF_WARM_START_MAX_SHIFT):
        self.max_shift = float(max_shift)
        self.dm = self.mo_coeff = self.mo_occ = None
        self.charges = self.coords = None
        self.used = self.declined = 0

    def keep(self, mf):
        """Hold `mf`'s converged density as the walk's next guess."""
        if not mf.converged:
            return
        self.mo_coeff = np.array(mf.mo_coeff)
        self.mo_occ = np.array(mf.mo_occ)
        self.dm = np.asarray(mf.make_rdm1(self.mo_coeff, self.mo_occ))
        self.charges = mf.mol.atom_charges().copy()
        self.coords = mf.mol.atom_coords().copy()

    def guess(self, mol):
        """The held density if it belongs to `mol`'s atoms and basis near its
        geometry, else None."""
        nao = mol.nao_nr()
        fits = (self.dm is not None and self.dm.shape[-2:] == (nao, nao)
                and np.array_equal(self.charges, mol.atom_charges())
                and float(np.abs(mol.atom_coords() - self.coords).max())
                <= self.max_shift)
        if not fits:
            self.declined += 1
            return None
        self.used += 1
        # tagged with the orbitals it is C n C^T of, which J/K builds read
        return lib.tag_array(self.dm.copy(), mo_coeff=self.mo_coeff,
                             mo_occ=self.mo_occ)


def warm_start_record(holder):
    """What a walk checkpoint keeps of the run's `WarmStart`: the density
    and orbitals the next SCF starts from and the atoms they belong to;
    None for no holder or one that holds nothing."""
    if holder is None or holder.dm is None:
        return None
    return {'dm': np.array(holder.dm), 'mo_coeff': np.array(holder.mo_coeff),
            'mo_occ': np.array(holder.mo_occ),
            'charges': np.array(holder.charges), 'coords': np.array(holder.coords)}


def restore_warm_start(holder, record):
    """Put a `warm_start_record` back into `holder`, so a resumed walk's
    next SCF starts where the walk's own next one would have."""
    if holder is None or record is None:
        return
    holder.dm, holder.mo_coeff, holder.mo_occ = (
        np.array(record['dm']), np.array(record['mo_coeff']),
        np.array(record['mo_occ']))
    holder.charges, holder.coords = (np.array(record['charges']),
                                     np.array(record['coords']))


class StoredWarmStart(WarmStart):
    """A `WarmStart` kept on disk, so a relaunched run starts its SCF from the
    density its last run converged instead of from pyscf's guess: the SCF of a
    large cluster (26 h for 676 atoms) is then a few cycles that confirm it.

    path: the .npz the converged density and orbitals are written to (rank 0,
    through a temporary file and a rename, so a killed job leaves the last
    whole one); key: the run's declaration (the caller's hash of what decides
    the mean field), stored with it. A file whose key is another one is
    refused (`StoredWarmStartMismatch`): the caller names the file by the
    key, so a mismatch is a file put there by hand. `restored` says whether a
    stored density was read. The geometry check of `WarmStart.guess` still
    applies.
    """

    def __init__(self, path, key, max_shift=SCF_WARM_START_MAX_SHIFT):
        super().__init__(max_shift)
        self.path, self.key = os.fspath(path), str(key)
        self.restored = False
        if os.path.exists(self.path):
            with np.load(self.path) as held:
                if str(held['key']) != self.key:
                    raise StoredWarmStartMismatch(
                        f'{self.path} holds the mean field of key '
                        f'{str(held["key"])!r}, not {self.key!r}')
                self.dm, self.mo_coeff, self.mo_occ = (
                    held['dm'], held['mo_coeff'], held['mo_occ'])
                self.charges, self.coords = held['charges'], held['coords']
            self.restored = True

    def keep(self, mf):
        """Hold `mf`'s converged density, and write it (rank 0)."""
        super().keep(mf)
        if not mf.converged or not is_root():
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + '.tmp.npz'
        np.savez(tmp, key=self.key, dm=self.dm, mo_coeff=self.mo_coeff,
                 mo_occ=self.mo_occ, charges=self.charges, coords=self.coords)
        os.replace(tmp, self.path)


class StoredWarmStartMismatch(ValueError):
    """A stored mean field written for another declaration."""


class WarmStarted:
    """pyscf's SCF with its initial guess taken from a `WarmStart` where the
    holder has one for this molecule, and its converged density left there."""

    def get_init_guess(self, mol=None, key='minao', **kwargs):
        dm = self._warm_start.guess(self.mol if mol is None else mol)
        if dm is None:
            return super().get_init_guess(mol, key, **kwargs)
        return dm

    def scf(self, dm0=None, **kwargs):
        super().scf(dm0, **kwargs)
        self._warm_start.keep(self)
        return self.e_tot


class NewtonFinished:
    """pyscf's SCF whose DIIS loop stops at an orbital gradient of
    `_finish_from` (with `_finish_conv_tol` for the energy) and is finished by
    `newton_finish` to the mean field's own conv_tol_grad."""

    def scf(self, dm0=None, **kwargs):
        grad_tol, conv_tol = self.conv_tol_grad, self.conv_tol
        self.conv_tol_grad = max(self._finish_from, grad_tol)
        self.conv_tol = max(self._finish_conv_tol, conv_tol)
        try:
            super().scf(dm0, **kwargs)
        finally:
            self.conv_tol_grad, self.conv_tol = grad_tol, conv_tol
        if self.converged:
            newton_finish(self, grad_tol)
        return self.e_tot


def warm_started(mf, holder):
    """`mf`, in place, starting its SCF from `holder` (a `WarmStart`) and
    leaving its converged density there."""
    mf._warm_start = holder
    return lib.set_class(mf, (WarmStarted, mf.__class__))


def newton_finished(mf, finish_from=SCF_NEWTON_FINISH_FROM,
                    diis_conv_tol=SCF_ENERGY_CONV_TOL):
    """`mf`, in place, converged by DIIS to `finish_from` and then by exact
    Newton steps (`newton_finish`) to its own conv_tol_grad."""
    mf._finish_from, mf._finish_conv_tol = float(finish_from), float(diis_conv_tol)
    return lib.set_class(mf, (NewtonFinished, mf.__class__))


def newton_finish(mf, grad_tol, max_steps=SCF_NEWTON_MAX_STEPS,
                  max_hops=SCF_NEWTON_MAX_HOPS,
                  fraction=SCF_NEWTON_RESIDUAL_FRACTION):
    """Newton steps on the closed-shell orbital Hessian from `mf`'s orbitals
    until |g| = ||2 F_vo||_F < grad_tol; `mf` is updated in place.

    Each step solves H x = -g (`newton_ah.gen_g_hop_rhf`: the exact Hessian,
    its products one response Fock build each, the xc kernel and every
    exchange range included) by preconditioned conjugate gradients to a
    residual of `fraction` x grad_tol, and rotates C -> C exp(x - x^T). The
    final orbitals are made canonical within the occupied and the virtual
    blocks of the last Fock matrix, which leaves the density -- and so the
    energy and the gradient just measured -- unchanged.

    Every decision is taken on lockstepped numbers (the gradient norm, the
    residual norms, the step), so every rank makes the same Fock builds in
    the same order: under ranks the builds are the mean field's distributed
    handles, entered collectively. Records its steps on `mf._newton_finish`
    and, where `mf.callback` is an `SCFHistory`, as a run of phase 'newton'.
    """
    mol = mf.mol
    mo_coeff, mo_occ = mf.mo_coeff, mf.mo_occ
    if not np.all(np.isin(np.asarray(mo_occ), (0, 2))):
        raise NotImplementedError(
            'newton_finish takes a closed-shell mean field (occupations 0 '
            'and 2); converge an open-shell one with its own DIIS loop')
    h1e, s1e = mf.get_hcore(mol), mf.get_ovlp(mol)
    e_last, dm_last, hops = float(mf.e_tot), None, 0
    cycles = []
    clock = time.perf_counter()
    for step in range(max_steps + 1):
        dm = mf.make_rdm1(mo_coeff, mo_occ)
        vhf = mf.get_veff(mol, dm)
        fock = mf.get_fock(h1e, s1e, vhf, dm)
        e_tot = float(mf.energy_tot(dm, h1e, vhf))
        g = mf.get_grad(mo_coeff, mo_occ, fock)
        gnorm = float(lockstep(float(np.linalg.norm(g))))
        ddm = 0.0 if dm_last is None else float(np.linalg.norm(dm - dm_last))
        now = time.perf_counter()
        cycles.append((step, e_tot, e_tot - e_last, gnorm, ddm, now - clock))
        clock, e_last, dm_last = now, e_tot, dm
        if gnorm < grad_tol or step == max_steps:
            break
        _, h_op, h_diag = newton_ah.gen_g_hop_rhf(mf, mo_coeff, mo_occ,
                                                  fock_ao=fock, h1e=h1e)
        x, used = conjugate_gradient(h_op, h_diag, -g, fraction * grad_tol,
                                     max_hops)
        hops += used
        rotation = scipy.linalg.expm(hf.unpack_uniq_var(x, mo_occ))
        mo_coeff = lockstep(np.dot(mo_coeff, rotation), check=True)
    mo_energy, mo_coeff = canonical_blocks(fock, mo_coeff, mo_occ)
    mf.mo_coeff, mf.mo_energy, mf.e_tot = mo_coeff, mo_energy, e_tot
    mf.converged = gnorm < grad_tol
    mf._newton_finish = {'steps': len(cycles) - 1, 'hessian_products': hops,
                         'converged': bool(mf.converged),
                         'seconds': float(sum(c[5] for c in cycles))}
    if isinstance(mf.callback, SCFHistory):
        mf.callback.add_run('newton', cycles, mf.converged)
    return mf._newton_finish


def conjugate_gradient(h_op, h_diag, rhs, target, max_hops):
    """(x, products) with |H x - rhs| < target, by conjugate gradients
    preconditioned with the diagonal `h_diag`, from x = 0; the residual norm
    each iteration tests is rank 0's, and so is the x returned."""
    precond = 1.0 / np.maximum(np.abs(h_diag), SCF_NEWTON_PRECOND_FLOOR)
    x = np.zeros_like(rhs)
    r = rhs.copy()
    z = precond * r
    p = z.copy()
    rz = float(r @ z)
    hops = 0
    while hops < max_hops:
        hp = h_op(p)
        hops += 1
        alpha = rz / float(p @ hp)
        x += alpha * p
        r -= alpha * hp
        if float(lockstep(float(np.linalg.norm(r)))) < target:
            break
        z = precond * r
        rz, rz_last = float(r @ z), rz
        p = z + (rz / rz_last) * p
    return lockstep(x, check=True), hops


def canonical_blocks(fock, mo_coeff, mo_occ):
    """(orbital energies, orbitals) diagonalizing `fock` within the occupied
    and within the virtual orbitals of `mo_coeff`, never mixing the two."""
    mo_coeff = np.array(mo_coeff)
    mo_energy = np.empty(mo_coeff.shape[1])
    occupied = np.asarray(mo_occ) > 0
    for block in (occupied, ~occupied):
        c = mo_coeff[:, block]
        e, u = scipy.linalg.eigh(c.T @ fock @ c)
        mo_coeff[:, block] = c @ u
        mo_energy[block] = e
    return lockstep((mo_energy, mo_coeff), check=True)


def scf_record(mf):
    """What one converged mean field says about its SCF: the thresholds it
    ran to, its flag, pyscf's cycle count, every run of its `SCFHistory`
    where it carries one, and the distributed SCF's stage clock where it ran
    over ranks (`mf._distributed_timings`)."""
    if mf is None:
        return None
    history = mf.callback if isinstance(mf.callback, SCFHistory) else None
    timings = distributed_timings(mf)
    return {'conv_tol': float(mf.conv_tol),
            'conv_tol_grad': (None if mf.conv_tol_grad is None
                              else float(mf.conv_tol_grad)),
            'max_cycle': int(mf.max_cycle),
            'converged': bool(mf.converged),
            'pyscf_cycles': int(getattr(mf, 'cycles', 0) or 0),
            'runs': None if history is None else history.summary(),
            'distributed_timings': None if timings is None else dict(timings)}
