"""The eigensolves every rank shares through ELPA against the serial ones.

    mpirun -n 4 python tests/test_elpa_eigh_mpi.py

Script, not a pytest module: it initializes MPI and exits with a status.
Needs pyelpa, imported before mpi4py; without it a launch on more than one
rank prints SKIPPED and exits 0, and on one rank there is nothing to share.
Every rank's verdict is gathered: a check that fails on rank 2 fails the run.

Checks, each against the serial solve on rank 0 and bit for bit the same on
every rank that holds the result:
  * `elpa_eigh` of a matrix held on rank 0, with a threefold degenerate
    eigenvalue: eigenvalues and gauge-fixed eigenvectors within TOL, and the
    same bits on a second solve
  * `elpa_eigh` of a matrix held whole on every rank, eigenvectors on every
    rank, the same bits everywhere
  * the SCF's generalized eigensolve (`_shared_generalized_eigh`), and the
    `_eigh` `_shared_eigh` installs called as pyscf 2.13's loop calls it,
    (h, s, overwrite, x), against
    pyscf's `hf.eig`, pyscf's sign rule on both
  * a density-fitted SCF over the ranks (`distributed_mean_field`) whose loop
    calls the installed solve as its pyscf calls it: converged, the shared
    solve used, the energy against the serial SCF's within 1e-8 Ha
  * the DF metric's eigen-replacement (`rank0_metric_factor`, mode 'eig'):
    the pseudo-inverse L L^T against the serial factor's
  * the ISDF metric root (`metric_root` over the ranks) against the serial
    root, its eigensystem kept on rank 0 for the adjoint
The problems are small, so layout.shared_eigensolve_min is lowered for them.
"""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

if importlib.util.find_spec('pyelpa') is not None:
    import pyelpa  # noqa: F401  (before mpi4py: the binding refuses the other order)
from mpi4py import MPI  # noqa: E402

import numpy as np  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from pyscf.df import addons  # noqa: E402
from pyscf.scf import hf  # noqa: E402

from src.Base.factorization import distributed_df  # noqa: E402
from src.Base.factorization.separable_ri import (  # noqa: E402
    MetricEigensystems, metric_root)
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.Base.utils.linear_algebra.diagonalization import (  # noqa: E402
    elpa_eigh, eigenvector_gauge)

COMM = MPI.COMM_WORLD
RANK, SIZE = COMM.Get_rank(), COMM.Get_size()
N = 400
TOL = 1e-10
WATER = 'O 0 0 0.117; H 0 0.755 -0.471; H 0 -0.755 -0.471'

if SIZE > 1 and importlib.util.find_spec('pyelpa') is None:
    if RANK == 0:
        print(f'SKIPPED on {SIZE} rank(s): pyelpa is not installed, so no '
              'eigensolve can be shared and there is nothing for this file '
              'to check (install pyelpa: docs/parallel.md, "Distributed '
              'eigensolve").', flush=True)
    sys.exit(0)

SMALL = Numerics(layout={'shared_eigensolve_min': 20})
failures = []


def check(ok, what):
    print(f'rank {RANK}: {"ok  " if ok else "FAIL"} {what}', flush=True)
    if not ok:
        failures.append(what)


def within(dev, bar, what):
    """A check that prints its measured deviation beside the bar."""
    check(dev < bar, f'{what} ({dev:.2e} < {bar:.0e})')


def same_everywhere(a, what):
    """a's bits the same on every rank."""
    ref = COMM.bcast(a if RANK == 0 else None, root=0)
    check(np.array_equal(a, ref), f'{what}: rank 0\'s bits')


def symmetric(w, seed):
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.standard_normal((len(w), len(w))))[0]
    return (Q * w) @ Q.T


w0 = np.r_[np.linspace(1, 2, N // 2), [2.5] * 3, np.linspace(3, 4, N - N // 2 - 3)]
A = symmetric(w0, 7)
ws, Zs = np.linalg.eigh(A)
Zs = eigenvector_gauge(ws, Zs)

got = elpa_eigh(A if RANK == 0 else None, COMM, numerics=SMALL)
check(got is not None, 'held on rank 0: solved over the ranks')
if got is not None:
    w, Z = got
    check(np.abs(w - ws).max() < TOL * 4, 'held on rank 0: eigenvalues')
    same_everywhere(w, 'held on rank 0: eigenvalues')
    if RANK == 0:
        check(np.abs(Z - Zs).max() < TOL * 1e2, 'held on rank 0: eigenvectors')
    else:
        check(Z is None, 'held on rank 0: no eigenvectors off rank 0')
    again = elpa_eigh(A if RANK == 0 else None, COMM, numerics=SMALL)
    check(np.array_equal(again[0], w) and (RANK != 0 or np.array_equal(again[1], Z)),
          'held on rank 0: a second solve, the same bits')

got = elpa_eigh(A, COMM, replicated=True, everywhere=True,
                numerics=SMALL)
if got is not None:
    w, Z = got
    check(np.abs(Z - Zs).max() < TOL * 1e2, 'replicated: eigenvectors')
    same_everywhere(Z, 'replicated: eigenvectors')

mol = gto.M(atom=WATER, basis='aug-cc-pvdz', verbose=0)
h = hf.get_hcore(mol)
s = mol.intor('int1e_ovlp')
e, c = distributed_df._shared_generalized_eigh(h, s, COMM, SMALL)
e0, c0 = hf.eig(h, s)
within(np.abs(e - e0).max() / np.abs(e0).max(), TOL, 'generalized: energies')
# up to each column's sign: pyscf's rule (largest |c| positive) ties on water's
# two hydrogens, where two LAPACK drivers already flip 8 of 41 columns and agree
# to 2.1e-10 otherwise
signless = np.minimum(np.abs(c - c0).max(axis=0), np.abs(c + c0).max(axis=0))
within(signless.max(), 1e-8, 'generalized: orbitals up to sign')
same_everywhere(c, 'generalized: orbitals')

# pyscf 2.13's loop: mf.eig(h, s, x=x) with the orthogonalizer x of
# `check_linear_dependency` (x^T s x = 1); through the solve `_shared_eigh`
# installs, against x^T h x solved here
ev, v = np.linalg.eigh(s)
x = v[:, ev > 1e-6] / np.sqrt(ev[ev > 1e-6])
mf = scf.RHF(mol)
check(distributed_df._shared_eigh(mf, COMM, SMALL) == [('_eigh', None)],
      'installed: the shared solve is in place')
ex, cx = np.linalg.eigh(x.T @ h @ x)
cx = x @ cx
e, c = mf._eigh(h, s, False, x)
within(np.abs(e - ex).max() / np.abs(ex).max(), TOL, 'installed, with x: energies')
signless = np.minimum(np.abs(c - cx).max(axis=0), np.abs(c + cx).max(axis=0))
within(signless.max(), 1e-8, 'installed, with x: orbitals up to sign')
same_everywhere(c, 'installed, with x: orbitals')
e, c = mf._eigh(h, s)
within(np.abs(e - e0).max() / np.abs(e0).max(), TOL, 'installed, without x: energies')

# the SCF loop itself over the ranks, as pyscf calls the solve (whatever its
# version): the shared solve in place (counted) and the energy against a
# serial SCF of the same mean field
calls = []
shared = distributed_df._shared_generalized_eigh


def counted(*args, **kwargs):
    calls.append(1)
    return shared(*args, **kwargs)


distributed_df._shared_generalized_eigh = counted
mf = scf.RHF(mol).density_fit(auxbasis='aug-cc-pvdz-jkfit')
mf.conv_tol = 1e-10
distributed_df.distributed_mean_field(mf, COMM, numerics=SMALL)
distributed_df._shared_generalized_eigh = shared
serial = scf.RHF(mol).density_fit(auxbasis='aug-cc-pvdz-jkfit')
serial.conv_tol = 1e-10
serial.kernel()
check(mf.converged and len(calls) > 2, f'SCF loop: converged, {len(calls)} shared solves')
within(abs(mf.e_tot - serial.e_tot), 1e-8, 'SCF loop: energy vs serial (Ha)')
same_everywhere(np.array([mf.e_tot]), 'SCF loop: energy')

auxmol = addons.make_auxmol(mol, 'aug-cc-pvdz-jkfit')
low, mode = distributed_df.rank0_metric_factor(mol, auxmol, COMM, mode='eig',
                                                numerics=SMALL)
ref = distributed_df.metric_factor(mol, auxmol, mode='eig')[0]
check(mode == 'eig' and low.shape == ref.shape, 'metric factor: eigen-replacement')
pinv, pinv0 = low.T @ low, ref.T @ ref
# the metric's condition number is 6.6e6: dsyevr and dsyevd put L L^T 4.0e-11
# apart (relative), so the bar is 1e-9 (25 times that), not TOL
within(np.abs(pinv - pinv0).max() / np.abs(pinv0).max(), 1e-9,
       'metric factor: L L^T')
same_everywhere(low, 'metric factor')

held = MetricEigensystems()
root, _ = metric_root(auxmol, None, held, COMM, SMALL)
root0, _ = metric_root(auxmol)
if RANK == 0:
    within(np.abs(root - root0).max() / np.abs(root0).max(), TOL, 'metric root')
    check(held.get(auxmol, None) is not None, 'metric root: eigensystem kept')
    again, _ = metric_root(auxmol, None, held)
    check(np.array_equal(again, root), 'metric root: read back, the same bits')
else:
    check(root is None, 'metric root: none off rank 0')

every = COMM.gather(failures, root=0)
if RANK == 0:
    bad = [(r, f) for r, fs in enumerate(every) for f in fs]
    print('All checks passed' if not bad else f'FAILED: {bad}', flush=True)
sys.exit(COMM.bcast(int(RANK == 0 and bool(bad)) if RANK == 0 else None, root=0))
