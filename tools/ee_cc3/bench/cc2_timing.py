"""Wall time of the full-space CC2 stages of excitation_energies (the CC2 ground state, and per spin the right folded
Davidson, the right root finishes, the left folded Davidson and the left finishes), with the time of every term list
evaluated inside them (by term-list key) and the number of folded images; optionally the CC2 roots are checked
against a saved run (--save / --check: frequencies, and r1, l1 up to sign). With --correction the first root of each
spin then gets its triples correction at CC2 + T3[CC2] (t_cc2; both spins: one paired pass), and the saved run also
holds <L|A_SD,SD|R> of each root (the scalar the ranks share) and the corrected frequency.

Images are in the MO basis, whose phases differ between SCF runs on different machines or libraries: runs to be
compared read the same integrals with --ints (written by the first run that names the file). With --mpi (under
srun/mpirun) rank 0 prints and writes.
Example (from any directory):
    python tools/ee_cc3/bench/cc2_timing.py --xyz ch2o.xyz --basis aug-cc-pvdz --save cc2_ref.npz
"""
import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'ee_cc3', 'bench'))
from src.Base.utils.parallel.mpi_grid import abort_on_exception, distributed, grid_comm, lockstep  # noqa: E402
from src.SingleReference.CC.cc2 import model as cc2_model
from src.SingleReference.CC.dfbase import space as df_space
from src.SingleReference.CC.cc3 import corrections as triples_correction  # noqa: E402
from src.SingleReference.CC.cc2.model import CC2  # noqa: E402
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.ccsd.model import TERMS
from src.SingleReference.CC.dfbase.space import core_hamiltonian  # noqa: E402
from src.SingleReference.CC.drivers.ee import shared_ground  # noqa: E402
from pass_timing import setup  # noqa: E402


class Clock:
    """Seconds charged to named keys; nested stages charge their own key only (the inner time is also in the outer
    stage's total)."""

    def __init__(self):
        self.t, self.n = defaultdict(float), defaultdict(int)

    def wrap(self, owner, name, key):
        fn = getattr(owner, name)

        def timed(*a, **k):
            t = time.perf_counter()
            out = fn(*a, **k)
            self.t[key] += time.perf_counter() - t
            self.n[key] += 1
            return out
        setattr(owner, name, timed)


def term_names():
    names = {}
    for kind, spec in TERMS.items():
        if 'terms' in spec:
            names[id(spec)] = kind
        else:
            for k, v in spec.items():
                names[id(v)] = f'{kind}{k}'
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--xyz', required=True)
    ap.add_argument('--basis', default='aug-cc-pvdz')
    ap.add_argument('--spins', default='singlet,triplet')
    ap.add_argument('--nroots', type=int, default=1)
    ap.add_argument('--mpi', action='store_true')
    ap.add_argument('--ints', default=None)
    ap.add_argument('--save', default=None)
    ap.add_argument('--check', default=None)
    ap.add_argument('--correction', action='store_true', help='t_cc2 triples correction of the first roots')
    args = ap.parse_args()
    comm, rank, size = grid_comm() if args.mpi else (None, 0, 1)
    say = print if rank == 0 else (lambda *a, **k: None)
    if args.ints and os.path.exists(args.ints):
        z = np.load(args.ints)
        b, eps, no = z['b'], z['eps'], int(z['no'])
    else:
        b, eps, no = setup(args.xyz, args.basis)
        if args.ints and rank == 0:
            np.savez(args.ints, b=b, eps=eps, no=no)
    b, eps = lockstep((b, eps), comm)
    say(f'{args.xyz} {args.basis}: no {no} nv {len(eps) - no} naux {b.shape[0]} ranks {size}', flush=True)
    clock, names = Clock(), term_names()
    evaluate = df_space.TermEvaluator.evaluate

    def timed_eval(self, spec, *a, **k):
        t = time.perf_counter()
        out = evaluate(self, spec, *a, **k)
        key = 'terms ' + names.get(id(spec), '?')
        clock.t[key] += time.perf_counter() - t
        clock.n[key] += 1
        return out
    df_space.TermEvaluator.evaluate = timed_eval
    clock.wrap(cc2_model, 'folded_davidson', 'stage folded_davidson')
    clock.wrap(df_space, 'model_root', 'stage finish model Davidson')
    clock.wrap(CC2, 'right', 'stage exact cc2_right')
    clock.wrap(CC2, 'left', 'stage exact cc2_left')
    clock.wrap(df_space, 'dressed', 'dressed factors')
    spins = args.spins.split(',')
    rows, total = {}, time.perf_counter()
    with distributed(comm), abort_on_exception(comm):
        h1 = core_hamiltonian(eps, b, no)
        d = {spin: EESpace(h1, b, eps, no, spin) for spin in spins}
        t = time.perf_counter()
        shared_ground(d, 'cc2')
        say(f'ground state {time.perf_counter() - t:.2f} s', flush=True)
        for spin in spins:
            t = time.perf_counter()
            rows[spin] = CC2(d[spin]).roots(args.nroots)
            say(f'{spin} roots {time.perf_counter() - t:.2f} s: '
                + ' '.join(f'{r["omega"]:.10f}' for r in rows[spin]), flush=True)
        if args.correction:
            for x in d.values():
                x.triples = True
            extra = {}
            for spin in spins:
                r = rows[spin][0]
                extra[f'{spin}_0_sd'] = np.array(triples_correction.expectation_sd(d[spin], r['l1'], r['l2'], r['r1'], r['r2']))
            t = time.perf_counter()
            if {'singlet', 'triplet'} <= set(spins):
                done = dict(zip(('singlet', 'triplet'), triples_correction.paired(
                    d['singlet'], rows['singlet'][0], d['triplet'], rows['triplet'][0])))
            else:
                done = {spin: triples_correction.correct(d[spin], rows[spin][0]) for spin in spins}
            say(f'correction {time.perf_counter() - t:.2f} s: '
                + ' '.join(f'{spin} {c["omega"]:.12f} (sd {c["omega_sd"]:.12f})' for spin, c in done.items()),
                flush=True)
            for spin, c in done.items():
                extra[f'{spin}_0_corrected'] = np.array(c['omega'])
    say(f'total {time.perf_counter() - total:.2f} s')
    for key in sorted(clock.t, key=lambda k: -clock.t[k]):
        say(f'  {key:40s} {clock.t[key]:9.2f} s  {clock.n[key]:6d} calls')
    if rank == 0 and (args.save or args.check):
        out = {f'{spin}_{n}_{k}': np.asarray(r[k]) for spin in spins for n, r in enumerate(rows[spin])
               for k in ('omega', 'r1', 'l1')}
        if args.correction:
            out.update(extra)
        if args.save:
            np.savez(args.save, **out)
        if args.check:
            ref = np.load(args.check)
            for k, v in out.items():
                diff = np.max(np.abs(v - ref[k])) if v.ndim == 0 else min(np.max(np.abs(v - ref[k])),
                                                                         np.max(np.abs(v + ref[k])))
                print(f'  check {k}: {diff:.2e}')


if __name__ == '__main__':
    main()
