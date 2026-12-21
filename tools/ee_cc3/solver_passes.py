"""Triples passes of the full-CC3 solvers: the single-model reference solvers of tests/cc3_single_model.py
(solve_ground_cc3, solve_cc3) against the multimodel ones of cc3.model.CC3 (quasi-Newton ground state, two-level
Davidson for the roots), same starts and tolerances; prints and saves (--json) the passes, the CCSD-form products,
the seconds and the differences of the ground-state energy and the roots.

Both ground-state solvers start from the same CCSD amplitudes; both root solvers run at the single-model CC3 ground
state from the same starts: the CC2 roots with the t_cc2 triples-corrected frequency (--start t_cc2, the start
excitation_energies uses with 't_cc2') or the CC2 frequency (--start cc2).
Example (from any directory):
    python tools/ee_cc3/solver_passes.py --xyz ch2o.xyz --basis aug-cc-pvdz --nstates 2 --json out.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'ee_cc3'))
from pyscf import df, gto, scf  # noqa: E402
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.SingleReference.CC.cc3 import model as mm  # noqa: E402
from src.SingleReference.CC.cc3 import corrections as triples_correction  # noqa: E402
from src.SingleReference.CC.cc2.model import CC2  # noqa: E402
from src.SingleReference.CC.ccsd.model import CCSD  # noqa: E402
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.dfbase.space import core_hamiltonian  # noqa: E402
from src.SingleReference.CC.drivers.ee import fno_space  # noqa: E402
from tests import cc3_single_model as single_model  # noqa: E402
from run_cc2_triples import code_commit, frozen_core, ri_factors  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--xyz', required=True)
    ap.add_argument('--basis', default='aug-cc-pvdz')
    ap.add_argument('--spins', default='singlet,triplet')
    ap.add_argument('--nstates', type=int, default=2)
    ap.add_argument('--start', default='t_cc2', choices=('t_cc2', 'cc2'))
    ap.add_argument('--fno', type=float, default=None, help='frozen natural virtuals (MP2 + CC2 state densities)')
    ap.add_argument('--json', default=None)
    args = ap.parse_args()
    t0 = time.time()
    mol = gto.M(atom=args.xyz, basis=args.basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    ncore = frozen_core(mol)
    # the RI basis of run_cc2_triples.py (MP2-fit), so records of the two tools compare
    b = ri_factors(mol, mf, ncore, df.make_auxbasis(mol, mp2fit=True))
    eps, no = mf.mo_energy[ncore:], mol.nelectron // 2 - ncore
    spins = args.spins.split(',')
    num = Numerics()
    h1 = core_hamiltonian(eps, b, no)
    drivers = {s: EESpace(h1, b, eps, no, s, verbose=True, numerics=num) for s in spins}
    out = dict(commit=code_commit(), xyz=args.xyz, basis=args.basis, no=int(no), nv=int(len(eps) - no),
               naux=int(b.shape[0]), start=args.start, fno=args.fno, spins={})
    cc2 = {}
    for s, d in drivers.items():
        CC2(d).ground()
        cc2[s] = CC2(d).roots(args.nstates)
    if args.fno is not None:
        cut = num.derive('fno', cc3={'fno_threshold': args.fno})
        bt, et, u, info = fno_space(b, eps, no, [r for s in spins for r in cc2[s]], cut.cc3)
        out.update(info)
        ht = core_hamiltonian(et, bt, no)
        drivers = {s: EESpace(ht, bt, et, no, s, verbose=True, numerics=num) for s in spins}
        for s, d in drivers.items():
            CC2(d).ground()
            cc2[s] = CC2(d).roots(args.nstates, targets=[(u.T @ r['r1']).ravel() for r in cc2[s]])
    starts = {}
    for s, d in drivers.items():
        d.triples = True
        starts[s] = [((triples_correction.correct(d, r)['omega'] if args.start == 't_cc2' else r['omega']), r['r1'], r['r2'])
                     for r in cc2[s]]
    first = drivers[spins[0]]
    CCSD(first).ground(start=True)
    t1c, t2c = first.t1.copy(), first.t2ab.copy()
    # ground state: single model, then multimodel from the same CCSD amplitudes
    ref = mm.SolverStats()
    first.count_passes(ref)
    t = time.time()
    e_ref = single_model.solve_ground_cc3(first)
    ref.wall = time.time() - t
    t1r, t2r = first.t1.copy(), first.t2ab.copy()
    new = mm.SolverStats()
    other = EESpace(first.h1, first.b, first.eps, no, 'singlet', verbose=True, numerics=num)
    other.count_passes(new)
    other.set_amplitudes(t1c, t2c, False, 'ccsd')
    t = time.time()
    e_mm = mm.CC3(other, new).ground()
    new.wall = time.time() - t
    out['ground'] = dict(e_single=e_ref, e_multimodel=e_mm, de=e_mm - e_ref,
                         max_dt1=float(np.max(np.abs(other.t1 - t1r))), max_dt2=float(np.max(np.abs(other.t2ab - t2r))),
                         single=dict(ref.as_dict(), wall=ref.wall), multimodel=dict(new.as_dict(), wall=new.wall))
    print(f"ground: E single {e_ref:.12f} multimodel {e_mm:.12f} (diff {e_mm - e_ref:.1e}); passes {ref.passes} -> "
          f"{new.passes} (+{new.sd_products} CCSD-form products); {ref.wall:.1f} s -> {new.wall:.1f} s", flush=True)
    for s, d in drivers.items():
        d.count_passes(None)
        d.set_amplitudes(t1r, t2r, True, 'cc3')
        row = {}
        for name, solve in (('single', lambda d=d, s=s: single_model.solve_cc3(d, starts[s])),
                            ('multimodel', lambda d=d, s=s: mm.CC3(d, stats).roots(starts[s]))):
            stats = mm.SolverStats()
            d.count_passes(stats)
            t = time.time()
            roots = solve()
            row[name] = dict(stats.as_dict(), wall=time.time() - t, omega=[float(r['omega']) for r in roots])
        row['diff'] = [a - c for a, c in zip(row['multimodel']['omega'], row['single']['omega'])]
        out['spins'][s] = row
        print(f"{s}: roots single {row['single']['omega']} multimodel {row['multimodel']['omega']} (max diff "
              f"{max(abs(x) for x in row['diff']):.1e}); passes {row['single']['passes']} -> "
              f"{row['multimodel']['passes']} (+{row['multimodel']['sd_products']} CCSD-form products); "
              f"{row['single']['wall']:.1f} s -> {row['multimodel']['wall']:.1f} s", flush=True)
    out['wall'] = time.time() - t0
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
