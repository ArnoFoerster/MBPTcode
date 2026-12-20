"""Wall time of one CC3 Jacobian image pass (cc3.model.CC3.images: the CCSD-form rows, the T3 term and the Taylor
coefficients of the folded triples) and of one triples-correction pass (TriplesCorrection.run: u, v, their moments and
the T3 doubles image, the CCSDR(3) triples work per state) for singlets and triplets, with bitwise-reproducible trial
vectors; optionally in frozen natural virtuals of the MP2 density (--fno, the production truncation).

The ground state is CCSD, or CC2 with --ground cc2 (the pass costs the same at any amplitudes; CC2 saves the CCSD
solve on large molecules); the trial vector is the packed CCSD diagonal
guess plus a fixed pseudo-random part. The first pass fills the T3 cache, the next ones are timed. --save writes the
images to an npz, --check compares the images to such a file (max |difference|), so a faster kernel can be checked
against the one it replaces (or the same kernel on another rank count). Images are in the MO basis, whose phases (and
rotations within degenerate shells) differ between SCF runs on different machines or libraries: runs to be compared
read the same integrals with --ints (written by the first run that names the file). With --mpi (under srun/mpirun)
the triples are spread over the ranks; rank 0 prints and writes. With --device gpu the triples passes run on a CUDA
device through CuPy (one device per rank: launch with one GPU per task).
Example (from any directory):
    python tools/ee_cc3/bench/pass_timing.py --xyz ch2o.xyz --basis aug-cc-pvdz --save ref.npz
"""
import argparse
import os
import sys
import time

import numpy as np
from pyscf import gto, scf

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'ee_cc3'))
from src.Base.numerics.constants import EE_CC3_FOLD_ORDERS  # noqa: E402
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.Base.utils.parallel.mpi_grid import abort_on_exception, distributed, grid_comm, lockstep  # noqa: E402
from src.SingleReference.CC.cc3 import triples as cc3_triples_batched  # noqa: E402
from src.SingleReference.CC.dfbase.device import SliceCache, to_host  # noqa: E402
from src.SingleReference.CC.cc3.triples import TriplesCorrection  # noqa: E402
from src.SingleReference.CC.dfbase.hamiltonian import differentiated  # noqa: E402
from src.SingleReference.CC.cc2.model import CC2  # noqa: E402
from src.SingleReference.CC.cc3.model import CC3  # noqa: E402
from src.SingleReference.CC.ccsd.model import CCSD  # noqa: E402
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.dfbase.space import core_hamiltonian  # noqa: E402
from src.SingleReference.CC.drivers.ee import fno_space  # noqa: E402
from run_cc2_triples import frozen_core, ri_factors  # noqa: E402


def setup(xyz, basis):
    mol = gto.M(atom=xyz, basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    ncore = frozen_core(mol)
    b = ri_factors(mol, mf, ncore, None)
    eps = mf.mo_energy[ncore:]
    no = mol.nelectron // 2 - ncore
    return b, eps, no


def trial(d, seed=7):
    """Packed trial vector: 1/(1 + diagonal) plus a fixed pseudo-random part, unit norm."""
    diag = d.packed_diagonal()
    x = 1.0 / (1.0 + diag) + 0.1 * np.random.default_rng(seed).standard_normal(diag.size)
    return x / np.linalg.norm(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--xyz', required=True)
    ap.add_argument('--basis', default='aug-cc-pvdz')
    ap.add_argument('--spins', default='singlet,triplet')
    ap.add_argument('--repeat', type=int, default=2, help='timed passes after the cache-filling one')
    ap.add_argument('--occ-block', type=int, default=None)
    ap.add_argument('--device', default='cpu', help="where the passes run: 'cpu' or 'gpu' (CuPy; triples and rows)")
    ap.add_argument('--mpi', action='store_true', help='spread the triples over MPI ranks')
    ap.add_argument('--fno', type=float, default=None,
                    help='frozen natural virtuals of the MP2 density: occupation cut')
    ap.add_argument('--device-doubles', default='auto',
                    help='with --device gpu: where the correction pass keeps the doubles (cc3.device_doubles: auto, '
                         'device or host); a comma list times each on the same driver and compares the bits')
    ap.add_argument('--what', default='images,correction', help='passes to time: images, correction')
    ap.add_argument('--ground', default='ccsd', choices=('ccsd', 'cc2'),
                    help='ground-state amplitudes of the timed passes (the cost does not depend on them)')
    ap.add_argument('--ints', default=None, help='npz of the MO DF factors and orbital energies: read if it exists, '
                                                 'else written (one set of orbitals for every compared run)')
    ap.add_argument('--save', default=None)
    ap.add_argument('--check', default=None)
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
    # every rank works on rank 0's integrals
    b, eps = lockstep((b, eps), comm)
    if args.fno is not None:
        b, eps, _, info = fno_space(b, eps, no, [], Numerics(cc3={'fno_threshold': args.fno}).cc3)
        say(f'FNO {args.fno}: {info}', flush=True)
    h1 = core_hamiltonian(eps, b, no)
    what = args.what.split(',')
    say(f'no {no} nv {len(eps) - no} naux {b.shape[0]} ranks {size} device {args.device}', flush=True)
    t2 = None
    saved, ref = {}, (dict(np.load(args.check)) if args.check else None)
    with distributed(comm), abort_on_exception(comm):
        for spin in args.spins.split(','):
            layout = {'device': args.device} | ({} if args.occ_block is None else {'occ_block': args.occ_block})
            numerics = Numerics().derive('triples layout', cc3=layout) if layout != {'device': 'cpu'} else Numerics()
            d = EESpace(h1, b, eps, no, spin, numerics=numerics)
            if t2 is None:
                t0 = time.perf_counter()
                (CC2(d) if args.ground == 'cc2' else CCSD(d)).ground(triples=True)
                t2 = (d.t1, d.t2ab)
                say(f'{args.ground} ground {time.perf_counter() - t0:.1f} s', flush=True)
            else:
                d.set_amplitudes(*t2, triples=True, label=args.ground)
            x = trial(d)
            wc = 0.3
            if 'images' in what:
                t0 = time.perf_counter()
                sx, fx = CC3(d).images(x, wc)[:2]
                say(f'{spin}: first pass {time.perf_counter() - t0:.2f} s', flush=True)
                times = []
                for _ in range(args.repeat):
                    t0 = time.perf_counter()
                    sx, fx = CC3(d).images(x, wc)[:2]
                    times.append(time.perf_counter() - t0)
                if times:
                    say(f'{spin}: pass ' + ' '.join(f'{t:.2f}' for t in times) + f' s (min {min(times):.2f})',
                        flush=True)
                # the pass's two parts alone: the CCSD-form rows (on the device with --device gpu) and the triples
                # (on a device the pass runs them side by side)
                r1, r2 = d.unpack(x)
                t0 = time.perf_counter()
                d.right_sd(r1, r2)
                say(f'{spin}: CCSD-form rows {time.perf_counter() - t0:.2f} s', flush=True)
                hr = differentiated(d.h1, d.b, d.t1, r1, d.s)
                t2o = d.t2_operand()
                t0 = time.perf_counter()
                d.triples_pass(t3=(d.hd, t2o, [('B2', hr, 't3')]),
                               fold=([(d.hd, d.right_vectors(None, r2)), (hr, t2o)], wc, d.s,
                                     [('B1', d.hd, 'fold'), ('B2', d.hd, 'fold')], EE_CC3_FOLD_ORDERS),
                               cache=d.t3_cache)
                say(f'{spin}: triples part alone {time.perf_counter() - t0:.2f} s', flush=True)
                saved[f'{spin}_s'] = sx
                for n, f in enumerate(fx):
                    saved[f'{spin}_f{n}'] = f
            if 'correction' in what:
                r1, r2 = d.unpack(x)
                l1, l2 = d.unpack(trial(d, seed=11))
                hr = differentiated(d.h1, d.b, d.t1, r1, d.s)
                t2v = d.t2_operand()
                first = None
                # a comma list (e.g. device,host) times each setting on the same driver and compares the bits
                for doubles in args.device_doubles.split(','):
                    t0 = time.perf_counter()
                    corr = TriplesCorrection(d.no, d.nv, d.eps, block=d.occ_block, device=d.device, doubles=doubles)
                    moments, d2 = corr.run(
                        [(d.hd, d.right_vectors(None, r2)), (hr, t2v)], (d.hd, d.left_vectors(l1, l2)), wc, (d.hd, t2v, hr),
                        singlet=d.s > 0)
                    say(f'{spin}: correction pass {time.perf_counter() - t0:.2f} s (device_doubles {doubles}, '
                        f'doubles in host memory: {corr.host_doubles})', flush=True)
                    if corr.host_doubles:
                        say(f'{spin}: slices copied to the device {SliceCache.last_copied / 1e9:.1f} GB', flush=True)
                    got = [np.asarray(to_host(m)) for m in moments] + [np.asarray(to_host(d2[k]))
                                                                      for k in ('aaaa', 'abab')]
                    if first is None:
                        first = (doubles, got)
                    else:
                        same = all(np.array_equal(a, b) for a, b in zip(got, first[1]))
                        dev = max(float(np.max(np.abs(a - b))) for a, b in zip(got, first[1]))
                        say(f'{spin}: {doubles} vs {first[0]}: bitwise {same}, max |diff| {dev:.2e}', flush=True)
                saved[f'{spin}_moments'] = moments
                saved[f'{spin}_d2aaaa'], saved[f'{spin}_d2abab'] = d2['aaaa'], d2['abab']
            if ref is not None:
                keys = [k for k in saved if k.startswith(spin) and k in ref]
                dev = max(np.max(np.abs(saved[k] - ref[k])) for k in keys)
                scale = max(np.max(np.abs(ref[k])) for k in keys)
                say(f'{spin}: max |images - reference| {dev:.2e} (max |image| {scale:.2e}, {len(keys)} arrays)',
                    flush=True)
    if args.save and rank == 0:
        np.savez(args.save, **saved)
    say('kernel module', cc3_triples_batched.__file__)


if __name__ == '__main__':
    main()
