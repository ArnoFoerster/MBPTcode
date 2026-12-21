"""Density-fitted closed-shell EE-CC3 for large molecules: the driver of CC2, EOM-CCSD and CC3 singlet and triplet
excitation energies, and the triples corrections CCSDR(3) and on CC2 states, the approximations to CC3
(excitation_energies).

Everything is evaluated from the DF factors B[Q,p,q] (dfbase.space.DFSpace, dfbase/hamiltonian.py): no four-index
integral block larger than one virtual block, no stored triples (cc3/triples.py). Singlets and triplets by spin-flip
parity s = +1/-1 (r1_bb = s r1_aa, r2_bbbb = s r2_aaaa, r2_abab(a,b,i,j) = s r2_abab(b,a,j,i)).

The models, each on an EESpace (cc3.space) of one spin, with the same entries (ground state, Jacobian product at a
frequency, diagonal, roots); the driver adds the triples corrections of CC2 and CCSD states (cc3.corrections):
  - CC2 (cc2.model.CC2): RI-CC2 with the doubles folded onto the singles, A_eff(w) = A_11 + A_12 (w - D2)^-1 A_21;
  - CCSD (ccsd.model.CCSD): the ground state, the CCSD-form Jacobian A0 and the EOM-CCSD roots;
  - CC3 (cc3.model.CC3): the CC3 ground state and roots, the triples folded exactly,
    A_eff(w) = CCSD-form rows + <mu_2|[[H^, R1], T3]|0> + A_SD,T (w - D3)^-1 A_T,SD, solved with A0 as inner model;
  - multilevel CC3 (mlcc.multilevel.MLCC3) on a MultilevelSpace;
  - the triples correction of a CC2 or EOM-CCSD state (cc3/corrections.py: t_cc2, t_ccsd, CCSDR(3)).
The driver runs them as named steps (_Run: spaces, CC2, frozen natural virtuals, corrections, CCSD, CC3,
multilevel CC3, record), each finished stage kept in a checkpoint (checkpoint.Checkpoint).
"""
import time
from dataclasses import asdict

import numpy as np

from src.Base.numerical_flags import collecting, gathered
from src.Base.numerics.numerics import IDENTITY_EXCLUDED, CC3Numerics, numerics_or_default
from src.Base.utils.record_compat import NUMERICS_ADDED_AT_DEFAULT
from src.SingleReference.CC.mlcc import multilevel as cc3_multilevel
from src.SingleReference.CC.cc3 import corrections as triples_correction
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3.model import CC3
from src.SingleReference.CC.ccsd.model import CCSD
from src.SingleReference.CC.dfbase.checkpoint import Checkpoint, fingerprint
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.dfbase.space import core_hamiltonian
from src.SingleReference.CC.fno import (kept_count, mp2_virtual_density, natural_virtuals, state_virtual_density,
                                        truncated_factors)
from src.SingleReference.CC.dfbase.packing import SPIN_PARITY


def fno_space(b, eps, no, states, cut):
    """Frozen natural virtuals of the MP2 density plus the CC2 state densities of `states` (CC/fno.py; one space
    for every spin, so S1 and T1 share their truncation), kept by the cc3 section `cut` (its fno_threshold or
    fno_fraction): (truncated DF factors, orbital energies, U, FNO size). `states` may be any iterable of {'r1', 'r2'},
    e.g. a generator that makes each state's doubles in turn: one state's doubles are held at a time."""
    density, extra = mp2_virtual_density(b, eps, no), 0
    for r in states:
        extra = extra + state_virtual_density(r['r1'], r['r2'])
        # released before the next state's doubles are made
        r = None
    density = density + extra
    u, ev, occ, kept = natural_virtuals(density, eps[no:], lambda occ: kept_count(occ, cut))
    u, ev = np.ascontiguousarray(u[:, :kept['n_keep']]), ev[:kept['n_keep']]
    info = dict(nv_fno=u.shape[1], fno_occupation_cut=float(occ[u.shape[1] - 1]))
    return truncated_factors(b, no, u), np.concatenate([eps[:no], ev]), u, info


# The methods excitation_energies can run on top of CC2
METHODS = ('cc2', 't_cc2', 't_ccsd', 'eom_ccsd', 'ccsdr3', 'cc3', 'mlcc3')


def excitation_energies(b, eps, no, spins, nstates, methods, relax=0, verbose=False, numerics=None, checkpoint=None,
                        triples_densities=False, triples_density=None):
    """CC2 roots of each spin and, on top of each, the `methods` the caller names (required, no default; any of
    METHODS, CC2 always runs as the base):
    'cc2':      CC2 alone;
    't_cc2', 't_ccsd': approximations to CC3: the triples correction on the CC2 state at CC2 + T3[CC2] or at
                CCSD + T3[CCSD] ground-state amplitudes (at most one of the two); on small molecules the S1 - T1 gap
                is 0.05-0.1 eV off CC3, several times worse than CCSDR(3); `relax` > 0 (off by default) first
                takes that many Jacobi steps of the CC2 doubles in the CCSD-form doubles rows, a further
                approximation;
    'eom_ccsd': EOM-CCSD from the CC2 state at the CCSD ground state;
    'ccsdr3':   EOM-CCSD and the triples correction on its right and left vectors at CCSD + T3[CCSD], with the
                first-order feedback of T3 into the CCSD ground state (ground_feedback, one triples pass shared by
                every state): CCSDR(3) with w self-consistent, an approximation to CC3 (H2O/6-31G, CH2O/cc-pVDZ:
                0.01 eV below CC3);
    'cc3':      the full CC3 root, started from the best value at hand (corrected, else CC2); the CC3 ground
                state and roots come from the multimodel solvers (cc3/model.py: the CCSD-form Jacobian as
                inner model; CC3 in cc3.model.CC3);
    'mlcc3':    multilevel CC3 (mlcc/multilevel.py: CC3 triples in a triples space, CCSD doubles in a CCSD space, CC2
                doubles outside, one coupled solve), an approximation to CC3 set by the cuts mlcc3_cut_ccsd (the
                CCSD space, from the CC2 natural orbitals of the ground state and every state) and mlcc3_cut_t3 (the
                triples virtuals, from the T(CC2) triples densities of the singlet states: triples_density, those
                of another run ({'density', 'basis', 'gauge'}, mlcc.multilevel.usable_density, which says when they
                are taken), or a T(CC2) pass of its own) of the cc3 section; both None give CC3. Its rows hold
                mlcc3_omega, the space sizes (mlcc3_ccsd_occ, mlcc3_ccsd_vir, mlcc3_t3_occ, mlcc3_t3_vir of
                mlcc3_n_occ, mlcc3_n_vir), the cuts, the triples passes and the density's source (mlcc3_t3_density,
                the first row). Its roots start from the best value at hand, as 'cc3'.
    The ground states (CC2, CCSD, CC3) are solved once and shared by the spins. With fno_threshold or fno_fraction
    set in the cc3 section of `numerics` (an approximation, off by default), everything beyond CC2 comes as an
    increment from frozen natural virtuals of the ground state and all spins' states (fno_space),
    w = w_CC2(full) + [w(FNO) - w_CC2(FNO)]. `nstates` roots per spin. checkpoint: a directory where every finished
    stage (ground states, roots, each corrected root) is kept, so a run stopped by the wall clock resumes after its
    last finished stage (Checkpoint). Returns {spin: rows}; a row holds omega (CC2) and, as asked,
    corrected_omega, ccsd_omega, ccsdr3_omega (with ccsdr3_triples, the frequency-dependent part, and
    ccsdr3_feedback, the ground-state T3 feedback), cc3_omega, the FNO size and the seconds of each step in this run
    (time_*; a shared ground state is charged to the first spin, the triples corrections of a singlet and a
    triplet state made in one pass (cc3.corrections.paired) to both, a stage read from the checkpoint costs its
    reading). The dict also holds 'settings', every field of the cc3 section the run read, and 'numerical_flags',
    every named flag the run raised on any rank (an unconverged ground state, root or pairing keeps its last iterate
    and goes on; a shortfall in a stage that later ones start from, a CC2 root under CC3 say, is in that list too).
    'ground' holds the correlation energy (Hartree) of every ground state the run solved, {'cc2': ..., 'ccsd': ...,
    'cc3': ...} (mlcc3's coupled ground state is its own and is not among them), the levels beyond CC2 incremented
    like the frequencies under frozen natural virtuals, E = E_CC2(full) + [E(FNO) - E_CC2(FNO)]: the value each solve
    returned, or kept with its amplitudes in the checkpoint (a checkpoint without it gives the energy of the stored
    amplitudes).
    triples_densities: every singlet state's triples
    correction also returns the virtual triples densities of its pass (SingletTriples.correction: the ground-state T3
    and the state's right and left triples, (nv', nv') each in the virtual basis of the correction, the frozen natural
    virtuals with FNO), in its row under '<method>_triples_densities', and the dict holds
    'triples_density_basis', the (nv, nv') virtuals of that basis in the canonical ones (None: the canonical basis);
    the frequencies are the same to the last bit. A stage read back from a checkpoint written without densities has
    none."""
    flags = []
    with collecting(flags):
        run = _Run(b, eps, no, spins, nstates, methods, relax, verbose, numerics, checkpoint, triples_densities,
                   triples_density)
        run.spaces()
        run.cc2()
        if run.fno:
            run.natural_virtuals()
        run.cc2_corrections()
        run.ccsd()
        run.cc3()
        run.mlcc3()
        rows = run.record()
    rows['numerical_flags'] = gathered(flags)
    return rows


def refuse_methods(methods):
    """The set of method names, refused when none is named, a name is not in METHODS, or both triples corrections on
    CC2 states are asked for."""
    names = {methods} if isinstance(methods, str) else set(methods or ())
    if not names - {''}:
        raise ValueError(f'name the methods to run: any of {METHODS}')
    unknown = sorted(names - set(METHODS))
    if unknown:
        raise ValueError(f'unknown methods {unknown}: choose from {METHODS}')
    if {'t_cc2', 't_ccsd'} <= names:
        raise ValueError("'t_cc2' and 't_ccsd' are two triples corrections of the same CC2 state: ask for one")
    return names


def shared_ground(spaces, level, ckpt=None, key=None):
    """Solve the ground state at `level` ('cc2', 'ccsd' with the noniterative T3 marked, or 'cc3') on the first spin's
    space (or read it from the checkpoint stage `key`) and hand it (amplitudes, T3 batches) to the others: the
    closed-shell ground state does not depend on the spin of the excited states. Returns the correlation energy: the
    solve's, kept in the checkpoint stage `key`_energy."""
    first, *rest = spaces.values()
    triples = level != 'cc2'
    ckpt = ckpt or Checkpoint(None, None, None)
    solved = {}

    def solve():
        if level == 'cc3':
            # quasi-Newton on the CCSD-form Jacobian (cc3.model): the same ground state in fewer triples passes
            solved['energy'] = CC3(first).ground()
        elif level == 'ccsd':
            solved['energy'] = CCSD(first).ground(triples=triples)
        else:
            solved['energy'] = CC2(first).ground(triples=triples)
        return first.t1, first.t2ab
    t1, t2ab = ckpt.stage(key, solve)
    first.set_amplitudes(t1, t2ab, triples, level)
    for d in rest:
        # one T1-dressed Hamiltonian for the spaces of one set of orbitals (the same bits)
        d.share_ground_state(first)

    def energy():
        if 'energy' in solved:
            return solved['energy']
        # the amplitudes came from a checkpoint without the energy: that of the stored amplitudes
        if level == 'cc2':
            return first.cc2_kernel().ground()[1] - first.e_ref
        return first.energy()
    return float(ckpt.stage(f'{key}_energy', energy))


class _Run:
    """One excitation_energies run: its settings, the spaces of each spin, the CC2 states the methods start from and
    the rows they write, advanced by the steps excitation_energies calls in order."""

    def __init__(self, b, eps, no, spins, nstates, methods, relax, verbose, numerics, checkpoint, triples_densities,
                 triples_density):
        methods = refuse_methods(methods)
        spins = list(spins)
        if not spins or any(s not in SPIN_PARITY for s in spins) or len(set(spins)) != len(spins):
            raise ValueError(f'spins must be distinct names from {tuple(SPIN_PARITY)}, not {spins!r}')
        if isinstance(nstates, bool) or int(nstates) != nstates or nstates < 1:
            raise ValueError(f'nstates must be a positive count, not {nstates!r}')
        if isinstance(relax, bool) or int(relax) != relax or relax < 0:
            raise ValueError(f'relax must be a count of Jacobi steps, 0 or more, not {relax!r}')
        self.b, self.eps, self.no, self.spins, self.nstates = b, eps, no, spins, nstates
        self.relax, self.verbose, self.ckpt_path = relax, verbose, checkpoint
        self.triples_densities, self.triples_density = triples_densities, triples_density
        self.correction = 'cc2' if 't_cc2' in methods else 'ccsd' if 't_ccsd' in methods else None
        self.eom_ccsd, self.ccsdr3 = bool({'eom_ccsd', 'ccsdr3'} & methods), 'ccsdr3' in methods
        self.want_cc3, self.want_mlcc3 = 'cc3' in methods, 'mlcc3' in methods
        self.numerics = numerics_or_default(numerics)
        self.cut = self.numerics.cc3
        self.fno = self.cut.fno_threshold is not None or self.cut.fno_fraction is not None
        # a CC2 + T(CC2) run alone keeps no r2 in the roots it corrects: the correction makes each again at the CC2
        # amplitudes (the same bits) and drops it once the kernels hold their layouts; their stages are named apart
        self.lean = self.correction == 'cc2' and not (self.eom_ccsd or self.want_cc3 or self.want_mlcc3)
        self.tag = '_lean' if self.lean else ''
        self.density_basis = None
        # ground-state correlation energies per level, and E_CC2(full) - E_CC2(FNO) (0 in the full space)
        self.energies, self.shift = {}, 0.0

    # ---- steps ----------------------------------------------------------------------------------------------------
    def spaces(self):
        """The checkpoint (the run's identity, the SCF orbitals' gauge) and the full space of each spin."""
        b, eps, no, spins = self.b, self.eps, self.no, self.spins
        # every cc3 setting that moves a number (the layout fields do not) is part of the run's identity; a solver
        # setting added with the one Numerics is named only away from its default, so a checkpoint written before
        # it existed resumes
        default = CC3Numerics()
        settings = {k: v for k, v in asdict(self.cut).items() if ('cc3', k) not in IDENTITY_EXCLUDED
                    and not (k in NUMERICS_ADDED_AT_DEFAULT['cc3'] and v == getattr(default, k))}
        self.ckpt = Checkpoint(self.ckpt_path, dict(no=int(no), nv=int(len(eps) - no), naux=int(b.shape[0]),
                                                    spins=spins, nstates=int(self.nstates), relax=int(self.relax),
                                                    cc3=settings), fingerprint(eps, b))
        self.ckpt.gauge('scf', b)
        h1 = core_hamiltonian(eps, b, no)
        self.full = {spin: EESpace(h1, b, eps, no, spin, self.verbose, numerics=self.numerics) for spin in spins}
        # the space of the increments (core Hamiltonian, factors, orbital energies): the multilevel step rotates it
        self.space = (h1, b, eps)

    def cc2(self):
        """The CC2 ground state and roots in the full space; the rows' omega."""
        ckpt, spins, full = self.ckpt, self.spins, self.full
        t = time.time()
        self.energies['cc2'] = shared_ground(full, 'cc2', ckpt, 'cc2_ground')
        # with frozen natural virtuals the full space needs its right roots only (omega and r1: no left solve)
        self.roots = {spin: ckpt.stage(f'cc2_roots{"" if self.fno else self.tag}_{spin}', lambda: CC2(full[spin]).roots(
            self.nstates, left=not self.fno, doubles=not self.lean)) for spin in spins}
        self.rows = {spin: [dict(omega=r['omega'], time_cc2=time.time() - t) for r in self.roots[spin]]
                     for spin in spins}
        # the spaces and CC2 states of the methods beyond CC2 (the full ones unless natural_virtuals replaces them)
        self.d, self.sub = full, self.roots
        self._starts()

    def natural_virtuals(self):
        """Frozen natural virtuals of the ground state and every state (fno_space), the CC2 ground state and roots
        in them (each full-space root's singles, projected on the natural virtuals, picks its own model root); the
        methods beyond CC2 then run there as increments."""
        ckpt, spins, full, roots, no = self.ckpt, self.spins, self.full, self.roots, self.no
        # each state's doubles are made again from (r1, w) as its density is added, one state at a time (the bits
        # CC2.roots makes)
        states = (dict(r1=r['r1'], r2=CC2(full[spin]).doubles(r['r1'], r['omega'])) for spin in spins
                  for r in roots[spin])
        bt, et, u, info = fno_space(self.b, self.eps, no, states, self.cut)
        self.density_basis = u
        # the natural virtuals are an eigenbasis made again on a resume: their signs and rotations are checked too
        ckpt.gauge('fno', bt)
        # the truncation can reorder close states: each full root's singles, projected on the natural virtuals, pick
        # their own model root, and only those are finished
        targets = {spin: [(u.T @ r['r1']).ravel() for r in roots[spin]] for spin in spins}
        # the full-space spaces and root vectors are not needed past here (the frequencies are in rows): freed before
        # the steps in frozen natural virtuals
        self.full = self.roots = states = self.d = self.sub = full = roots = None
        ht = core_hamiltonian(et, bt, no)
        self.space = (ht, bt, et)
        d = self.d = {spin: EESpace(ht, bt, et, no, spin, self.verbose, numerics=self.numerics) for spin in spins}
        self.shift = self.energies['cc2'] - shared_ground(d, 'cc2', ckpt, 'fno_cc2_ground')
        # the left CC2 roots feed only the triples corrections (t_cc2, t_ccsd, CCSDR(3), and the T(CC2) triples density
        # of the singlet states that mlcc3 picks its triples space from): a spin without one of those keeps the
        # right roots (the same bits, r2 made again by CC2.doubles) and its stage is named apart
        given = (cc3_multilevel.usable_density(self.triples_density, self.density_basis)[0] is not None
                 if self.want_mlcc3 else False)
        left = {spin: self.correction is not None or self.ccsdr3 or
                (self.want_mlcc3 and not given and spin == 'singlet') for spin in spins}
        lean = self.lean

        def fno_roots(spin):
            model = CC2(d[spin])
            found = model.roots(self.nstates, targets=targets[spin], left=left[spin], doubles=not lean)
            if left[spin] or lean:
                return found
            return [dict(r, r2=model.doubles(r['r1'], r['omega'])) for r in found]
        self.sub = {spin: ckpt.stage(f'fno_cc2_targets{self.tag}{"" if left[spin] or lean else "_right"}_{spin}',
                                     lambda spin=spin: fno_roots(spin)) for spin in spins}
        for spin in spins:
            for row in self.rows[spin]:
                row.update(info)
        self._starts()

    def _starts(self):
        """The start frequencies of the methods beyond CC2 (the CC2 roots of their space; each corrected one replaces
        its own) and the CC2 amplitudes of that space (the later ground states replace them on the spaces)."""
        self.starts = {spin: [r['omega'] for r in self.sub[spin]] for spin in self.spins}
        first = self.d[self.spins[0]]
        self.cc2_amplitudes = (first.t1, first.t2ab)

    def cc2_corrections(self):
        """t_cc2: the triples correction of the CC2 states at the CC2 amplitudes with their noniterative T3."""
        if self.correction == 'cc2':
            for x in self.d.values():
                x.triples = True
            self._corrected('corrected', self.sub, 'corrected_cc2')

    def ccsd(self):
        """The CCSD ground state (for t_ccsd, EOM-CCSD, CCSDR(3) or CC3); t_ccsd; the EOM-CCSD roots and CCSDR(3)."""
        if self.correction == 'ccsd' or self.eom_ccsd or self.want_cc3:
            self._ground('ccsd', 'ccsd_ground')
        if self.correction == 'ccsd':
            self._corrected('corrected', self.sub, 'corrected_ccsd')
        if not self.eom_ccsd:
            return
        ckpt, d, sub, rows, starts = self.ckpt, self.d, self.sub, self.rows, self.starts
        eom = {}
        for spin in self.spins:
            t = time.time()
            eom[spin] = ckpt.stage(f'eom_ccsd_{spin}', lambda: CCSD(d[spin]).roots(
                [(w, r['r1'], r['r2']) for w, r in zip(starts[spin], sub[spin])]))
            # the roots are found: the space's RI-CCSD kernel (its kept intermediates) leaves the device to the other
            # spin's roots and the triples passes
            d[spin].release_ccsd_kernel()
            for row, r, x in zip(rows[spin], sub[spin], eom[spin]):
                row.update(ccsd_omega=row['omega'] + x['omega'] - r['omega'], time_eom_ccsd=time.time() - t)
        if self.ccsdr3:
            # the ground-state T3 feedback, one pass for every state of every spin; the stages are named apart from
            # those of the code without it (a checkpoint of that code is not read back as CCSDR(3))
            t = time.time()
            feedback = ckpt.stage('ccsd_t3_feedback', lambda: triples_correction.ground_feedback(d[self.spins[0]]))
            rows[self.spins[0]][0]['time_ccsd_t3_feedback'] = time.time() - t
            self._corrected('ccsdr3', eom, 'ccsdr3_fb', feedback)

    def cc3(self):
        """The CC3 ground state and roots (cc3.model.CC3), started from the best value at hand."""
        if not self.want_cc3:
            return
        self._ground('cc3', 'cc3_ground')
        ckpt, d, sub, rows, starts = self.ckpt, self.d, self.sub, self.rows, self.starts
        for spin in self.spins:
            t = time.time()
            # the multimodel solver (cc3.model): the same roots in about half the triples passes
            x3 = ckpt.stage(f'cc3_{spin}', lambda: CC3(d[spin]).roots(
                [(w, r['r1'], r['r2']) for w, r in zip(starts[spin], sub[spin])]))
            # the roots are found: the space's device arrays and its kind of T3 batches in the shared cache leave the
            # device to the other spin's roots (their RI-CCSD kernel is placed against what is free then)
            d[spin].release_roots_state()
            for row, r, x in zip(rows[spin], sub[spin], x3):
                row.update(cc3_omega=row['omega'] + x['omega'] - r['omega'], time_cc3=time.time() - t)

    def mlcc3(self):
        """Multilevel CC3 (mlcc.multilevel.excited_states) from the CC2 states and amplitudes of the space."""
        if self.want_mlcc3:
            cc3_multilevel.excited_states(self.d, self.sub, self.starts, self.rows, self.ckpt, self.cc2_amplitudes,
                                          self.space, self.spins, self.numerics, self.verbose, self.triples_density,
                                          self.density_basis)

    def record(self):
        """The rows of every spin, the ground-state correlation energies, the cc3 settings the run read (and the triples densities' basis when they were
        asked for)."""
        self.rows['ground'] = self.energies
        self.rows['settings'] = asdict(self.cut)
        if self.triples_densities:
            self.rows['triples_density_basis'] = self.density_basis
        return self.rows

    # ---- pieces of the steps --------------------------------------------------------------------------------------
    def _ground(self, level, key):
        t = time.time()
        self.energies[level] = shared_ground(self.d, level, self.ckpt, key) + self.shift
        self.rows[self.spins[0]][0][f'time_{key}'] = time.time() - t

    def _corrected(self, key, states, stage, feedback=None):
        """The triples corrections `key` of `states` (CC2 or EOM-CCSD states per spin) at the spaces' current
        amplitudes, each its own checkpoint stage; a singlet and a triplet state of the same index in one pass."""
        d, sub, rows, starts, spins, ckpt = self.d, self.sub, self.rows, self.starts, self.spins, self.ckpt
        triples_densities = self.triples_densities
        steps = self.relax if key == 'corrected' else 0

        def update(row, c, c2):
            row.update({f'{key}_omega': row['omega'] + c['omega'] - c2['omega'], f'{key}_triples': c['triples']})
            if 'feedback' in c:
                row[f'{key}_feedback'] = c['feedback']
            if triples_densities and 'triples_densities' in c:
                row[f'{key}_triples_densities'] = c['triples_densities']
        if {'singlet', 'triplet'} <= set(spins):
            # the n-th singlet and the n-th triplet state in one pass over the triples (cc3.corrections.paired: the
            # ground-state T3 built once for both); each state's result is its own checkpoint stage, so a resume
            # with one of the two kept corrects the other alone; both rows record the pass's time
            t = time.time()
            npair = min(len(states['singlet']), len(states['triplet']))
            for n in range(npair):
                passed = {}

                def result(spin, n=n, passed=passed):
                    # the pass runs in the singlet's stage when that one was not kept; each state's Newton finish
                    # (and any flag it raises) stays in its own stage; a triplet without the pass is corrected alone
                    if spin == 'singlet':
                        passed.update(triples_correction.paired_pass(
                            d['singlet'], states['singlet'][n], d['triplet'], states['triplet'][n], steps,
                            densities=triples_densities, feedback=feedback))
                    if spin not in passed:
                        return triples_correction.correct(d[spin], states[spin][n], steps,
                                                          densities=triples_densities and spin == 'singlet',
                                                          feedback=feedback)
                    return triples_correction.result(d[spin], *passed[spin])
                for spin in ('singlet', 'triplet'):
                    c = ckpt.stage(f'{stage}_{spin}_{n}', lambda spin=spin: result(spin))
                    update(rows[spin][n], c, sub[spin][n])
                    starts[spin][n] = c['omega']
            elapsed = time.time() - t
            single = {spin: list(range(npair, len(states[spin]))) for spin in spins}
        else:
            elapsed, single = 0.0, {spin: list(range(len(states[spin]))) for spin in spins}
        for spin in spins:
            t = time.time()
            for n in single[spin]:
                r = states[spin][n]
                c = ckpt.stage(f'{stage}_{spin}_{n}', lambda: triples_correction.correct(
                    d[spin], r, steps, densities=triples_densities and spin == 'singlet', feedback=feedback))
                update(rows[spin][n], c, sub[spin][n])
                starts[spin][n] = c['omega']
            for row in rows[spin]:
                row[f'time_{key}'] = elapsed + time.time() - t


