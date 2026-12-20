"""Every approximate scheme on top of CC2 against full CC3 on one molecule, the same DF integrals throughout, with the
time each scheme adds.

Schemes per state (each spin):
    cc2                 CC2
    t_cc2, t_cc2_r1     CC2 state + triples correction at CC2 + T3[CC2] amplitudes, without / with one Jacobi
                        relaxation of the CC2 doubles in the CCSD-form doubles rows
    t_ccsd, t_ccsd_r1   the same at CCSD + T3[CCSD] amplitudes
    eom_ccsd            EOM-CCSD (from the CC2 state)
    ccsdr3              EOM-CCSD state + the triples correction at CCSD + T3[CCSD] with the ground-state T3
                        feedback (CCSDR(3), w self-consistent)
    cc3                 full CC3, started from the CCSDR(3) value
Times (s): cc2 (ground + roots, both spins), per spin t_*, eom_ccsd, ccsdr3, cc3 (roots), and the shared
ccsd_ground, ccsdr3_feedback and cc3_ground.
Records eV, the errors against CC3 and, with both spins, the gap S1 - T1 (first CC2 root of each spin) of every
scheme. With --fno every scheme beyond CC2 runs in frozen natural virtuals and is added to the full-space CC2 as an
increment, w = w_CC2(full) + [w(FNO) - w_CC2(FNO)], one FNO space for both spins (drivers.ee.fno_space). Frozen core
and RI basis as in run_cc2_triples.py.

Example (from any directory):
    python tools/ee_cc3/compare_cc3.py --xyz h2o.xyz --basis aug-cc-pvdz --nroots 3 --out h2o.json
"""
import argparse
import json
import os
import subprocess
import sys
import time

from pyscf import df, gto, scf

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.Base.numerics.constants import HARTREE_TO_EV  # noqa: E402
from src.Base.numerics.numerics import CC3Numerics  # noqa: E402
from src.SingleReference.CC.cc3 import corrections as triples_correction  # noqa: E402
from src.SingleReference.CC.cc2.model import CC2  # noqa: E402
from src.SingleReference.CC.cc3.model import CC3  # noqa: E402
from src.SingleReference.CC.ccsd.model import CCSD  # noqa: E402
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.dfbase.space import core_hamiltonian  # noqa: E402
from src.SingleReference.CC.drivers.ee import fno_space, shared_ground  # noqa: E402
from run_cc2_triples import frozen_core, ri_factors  # noqa: E402

SCHEMES = ('cc2', 't_cc2', 't_cc2_r1', 't_ccsd', 't_ccsd_r1', 'eom_ccsd', 'ccsdr3', 'cc3')


def all_schemes(d, cc2):
    """{spin: {scheme: [omega per root]}} and {step: seconds} for the drivers d[spin] at their CC2 ground state
    with CC2 roots cc2[spin]; the CCSD and CC3 ground states are solved once and shared by the spins."""
    w = {spin: {'cc2': [r['omega'] for r in cc2[spin]]} for spin in d}
    times = {}

    def clock(key, fn):
        t = time.time()
        out = fn()
        times[key] = times.get(key, 0.0) + time.time() - t
        return out
    for spin, x in d.items():
        x.triples = True
        w[spin]['t_cc2'] = clock(f't_cc2_{spin}', lambda: [triples_correction.correct(x, r)['omega'] for r in cc2[spin]])
        w[spin]['t_cc2_r1'] = clock(f't_cc2_r1_{spin}',
                                    lambda: [triples_correction.correct(x, r, 1)['omega'] for r in cc2[spin]])
    clock('ccsd_ground', lambda: shared_ground(d, 'ccsd'))
    eom = {}
    # the ground-state T3 feedback of CCSDR(3): one pass for both spins, charged to ccsdr3
    feedback = clock('ccsdr3_feedback', lambda: triples_correction.ground_feedback(next(iter(d.values()))))
    for spin, x in d.items():
        w[spin]['t_ccsd'] = clock(f't_ccsd_{spin}', lambda: [triples_correction.correct(x, r)['omega'] for r in cc2[spin]])
        w[spin]['t_ccsd_r1'] = clock(f't_ccsd_r1_{spin}',
                                     lambda: [triples_correction.correct(x, r, 1)['omega'] for r in cc2[spin]])
        eom[spin] = clock(f'eom_ccsd_{spin}',
                          lambda: CCSD(x).roots([(r['omega'], r['r1'], r['r2']) for r in cc2[spin]]))
        w[spin]['eom_ccsd'] = [r['omega'] for r in eom[spin]]
        w[spin]['ccsdr3'] = clock(f'ccsdr3_{spin}', lambda: [triples_correction.correct(x, r, feedback=feedback)['omega']
                                                              for r in eom[spin]])
    clock('cc3_ground', lambda: shared_ground(d, 'cc3'))
    for spin, x in d.items():
        starts = [(v, r['r1'], r['r2']) for v, r in zip(w[spin]['ccsdr3'], eom[spin])]
        w[spin]['cc3'] = [r['omega'] for r in clock(f'cc3_{spin}', lambda: CC3(x).roots(starts))]
    return w, times


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--xyz', required=True)
    ap.add_argument('--basis', default='aug-cc-pvdz')
    ap.add_argument('--nroots', type=int, default=3)
    ap.add_argument('--spins', default='singlet,triplet')
    ap.add_argument('--frozen-core', default='standard', choices=('standard', 'none'))
    ap.add_argument('--fno', type=float, default=None, help='FNO occupation cut of every scheme beyond CC2')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    mol = gto.M(atom=args.xyz, basis=args.basis, verbose=0)
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-10)
    ncore = frozen_core(mol) if args.frozen_core == 'standard' else 0
    no = mol.nelectron // 2 - ncore
    eps = mf.mo_energy[ncore:]
    b = ri_factors(mol, mf, ncore, df.make_auxbasis(mol, mp2fit=True))
    rec = dict(xyz=os.path.abspath(args.xyz), basis=args.basis, ncore=ncore, no=no, nv=len(eps) - no,
               fno=args.fno, commit=subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'],
                                                   capture_output=True, text=True).stdout.strip(), states={})
    print(f'{args.xyz} {args.basis}: {no} occ, {len(eps) - no} vir', flush=True)
    spins = args.spins.split(',')
    t = time.time()
    full = {spin: EESpace(core_hamiltonian(eps, b, no), b, eps, no, spin) for spin in spins}
    shared_ground(full, 'cc2')
    cc2 = {spin: CC2(x).roots(args.nroots) for spin, x in full.items()}
    t_cc2 = time.time() - t
    d, sub = full, cc2
    if args.fno is not None:
        bt, et, u, rec['fno_info'] = fno_space(b, eps, no, [r for spin in spins for r in cc2[spin]],
                                               CC3Numerics(fno_threshold=args.fno))
        d = {spin: EESpace(core_hamiltonian(et, bt, no), bt, et, no, spin) for spin in spins}
        shared_ground(d, 'cc2')
        sub = {spin: CC2(d[spin]).roots(args.nroots, targets=[(u.T @ r['r1']).ravel() for r in cc2[spin]])
               for spin in spins}
    w, rec['times'] = all_schemes(d, sub)
    rec['times']['cc2'] = t_cc2
    for spin in spins:
        # beyond CC2 the schemes are increments on the full-space CC2 (zero shift without FNO)
        shift = [f['omega'] - x['omega'] for f, x in zip(cc2[spin], sub[spin])]
        rows = [{k: (w[spin][k][n] + (0.0 if k == 'cc2' else shift[n])) * HARTREE_TO_EV for k in SCHEMES}
                for n in range(args.nroots)]
        for row, f in zip(rows, cc2[spin]):
            row['cc2'] = f['omega'] * HARTREE_TO_EV
        rec['states'][spin] = rows
        for row in rows:
            print(f'{spin}: ' + '  '.join(f'{k} {v:.4f}' + ('' if k == 'cc3' else f' ({v - row["cc3"]:+.4f})')
                                         for k, v in row.items()), flush=True)
    print('times (s): ' + '  '.join(f'{k} {v:.0f}' for k, v in rec['times'].items()), flush=True)
    if {'singlet', 'triplet'} <= set(rec['states']):
        s1, t1 = rec['states']['singlet'][0], rec['states']['triplet'][0]
        rec['gap_s1_t1'] = {k: s1[k] - t1[k] for k in SCHEMES}
        ref = rec['gap_s1_t1']['cc3']
        print('S1 - T1: ' + '  '.join(f'{k} {v:.4f}' + ('' if k == 'cc3' else f' ({v - ref:+.4f})')
                                      for k, v in rec['gap_s1_t1'].items()), flush=True)
    with open(args.out, 'w') as fh:
        json.dump(rec, fh, indent=1)


if __name__ == '__main__':
    main()
