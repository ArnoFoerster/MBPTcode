"""GMRES for the linear systems of the solvers here: right-preconditioned by a diagonal, the Krylov vectors in host
memory or, past the host budget, in Rows mapped to a file. `gmres` runs one cycle (the CC3 ground state's quasi-Newton
step), `restarted_gmres` restarts it on the residual to an absolute tolerance (the CC2 multipliers). A Krylov solve whose
operator is a collective over the ranks is `Base.utils.linear_algebra.krylov` (rank 0 iterates, the others serve)."""
import numpy as np

from src.Base.numerics.constants import EE_CC3_SOLVER_HOST_GB
from src.Solvers.rows import Rows, host_budget_gb, host_vectors, solver_store, store_directory


def gmres_cycles(cycles, size, numerics=None, held_gb=0.0):
    """The cycles of a GMRES on vectors of `size` elements: at most `cycles`, fewer while its 2 x cycles + 1 Krylov
    vectors pass the cc3 section's solver_host_gb (default EE_CC3_SOLVER_HOST_GB) less held_gb (host memory the
    caller's solver keeps beside them, a DIIS history), at least one. Sized like the CC3 root solver's subspaces
    (cc3.model.solver_spaces): on the run's setting, so the cycles do not depend on the node."""
    budget = getattr(getattr(numerics, 'cc3', None), 'solver_host_gb', EE_CC3_SOLVER_HOST_GB) - held_gb
    return max(1, min(cycles, int((host_vectors(size, budget) - 1) // 2)))


def gmres(apply, rhs, diag, rel, cycles, numerics=None, held_gb=0.0, log=None):
    """x with |apply(x) - rhs| <= rel |rhs| (or the best after the cycles' products): GMRES, right-preconditioned by
    1 / diag, no restart (the systems here need a few tens of products), at most `cycles` cycles as sized by
    gmres_cycles; the Krylov vectors q and z in Rows, in host memory while they fit what the job has free
    (host_budget_gb), else in a file of the temporary directory (solver_store), as the root solver's subspaces. The
    figures compared are logged when log is given."""
    beta = np.linalg.norm(rhs)
    if beta == 0.0:
        return np.zeros_like(rhs), 0
    asked, cycles = cycles, gmres_cycles(cycles, rhs.size, numerics, held_gb)
    need, budget = (2 * cycles + 1) * 8.0 * rhs.size / 1e9, host_budget_gb()
    store = solver_store(2 * cycles + 1, rhs.size, budget, store_directory(numerics))
    if log is not None:
        sized = getattr(getattr(numerics, 'cc3', None), 'solver_host_gb', EE_CC3_SOLVER_HOST_GB)
        log(f'GMRES: {cycles} of {asked} cycles, {2 * cycles + 1} vectors x {8.0 * rhs.size / 1e9:.3f} GB = '
            f'{need:.1f} GB within solver_host_gb {sized:.1f} GB less {held_gb:.1f} GB held; against '
            f'{budget:.1f} GB of host memory: ' + ('in memory' if store is None else f'in a file of {store}'))
    # lists of separate vectors in host memory (as before), Rows in a mapped file past the budget
    q, z = ([], []) if store is None else (Rows(cycles + 1, store), Rows(cycles, store))
    h = np.zeros((cycles + 1, cycles))
    q.append(rhs / beta)
    y = np.zeros(0)
    for k in range(cycles):
        z.append(q[k] / diag)
        w = apply(z[k])
        for _ in range(2):
            for i in range(k + 1):
                c = np.dot(q[i], w)
                h[i, k] += c
                w = w - c * q[i]
        h[k + 1, k] = np.linalg.norm(w)
        e1 = np.zeros(k + 2)
        e1[0] = beta
        y, *_ = np.linalg.lstsq(h[:k + 2, :k + 1], e1, rcond=None)
        res = np.linalg.norm(h[:k + 2, :k + 1] @ y - e1)
        if res <= rel * beta or h[k + 1, k] == 0.0:
            break
        q.append(w / h[k + 1, k])
    return sum(c * v for c, v in zip(y, z)), len(z)


def restarted_gmres(apply, rhs, diag, res_tol, restart, max_restarts, numerics=None):
    """(x, |apply(x) - rhs|) with the residual norm below res_tol (the caller's, from its Numerics), or the last iterate after max_restarts cycles of
    `gmres` of at most `restart` products each, every cycle solving for the correction on the current residual."""
    x = np.zeros_like(rhs)
    r = rhs
    res = float(np.linalg.norm(r))
    for _ in range(max_restarts):
        if res < res_tol:
            break
        dx, _ = gmres(apply, r, diag, res_tol / res, restart, numerics)
        x = x + dx
        r = rhs - apply(x)
        res = float(np.linalg.norm(r))
    return x, res
