"""The orbital-response (CPHF / Z-vector) linear solve, the one of every
relaxed density and every force.

Every relaxed density and every gradient Lagrangian in this code ends in one
equation over orbital rotations,

    diag * x + coupling(x) = rhs,

diag the orbital-energy differences and coupling the response of the Fock
matrix to the rotation (pyscf's fvind). A relaxed density and the force of
the same state therefore solve the same equation the same way: `solve` takes
that form, `solve_operator` the whole operator of a caller that applies it
in one piece (`src.gradients.multipliers`, over the antisymmetric pairs),
`solve_many` many right-hand sides of one operator in one search space (the
orbital rotations along every nuclear coordinate).

The solver is scipy's lgmres on the operator, preconditioned by the energy
denominators (diag, or `precond` where given), to an absolute residual of
`multiplier_tol` times max(1, |rhs|) with at most `multiplier_max_iter`
applications of the operator, counted at every restart. Under ranks it is
root-driven (`krylov.lgmres_root_driven`): rank 0 iterates, every rank applies
the operator with it (a collective coupling stays one) and ends on rank 0's x.
A solve whose true residual is already below the acceptance bar ends at the
first outer cycle that shows the operator's round-off floor above
`multiplier_tol`, on which lgmres would restart to its ceiling. Where the
floor lies above the bar itself, the solve ends at the first restart on that
floor that does not lower the residual by the factor
ORBITAL_MULTIPLIER_FLOOR_GAIN, on the iterate of the lowest one
(`krylov.Stall`). A solve of minutes reports every restart (`progress`, the
stage 'orbital response').

The true residual |rhs - A x| is recomputed from the solution, since lgmres
reports success on stagnation too, and checked against
`multiplier_residual_tol` times max(1, |rhs|). A solve that ends above it is
a numerical event (refuse inputs, warn numerics): its best x is returned,
CphfNotConverged is warned and the flag 'orbital_response_not_converged' is
raised (`numerical_flags.flag`: inside `numerical_flags.collecting(flags)`
it reaches that list, and `flags` where the caller hands one), which a state
model copies into its record (src.gradients.state_models).

numerics: the run's `src.Base.numerics.numerics.Numerics`, required; its
scf section's multiplier_tol, multiplier_max_iter and
multiplier_residual_tol set every solve. None is refused.

precond: the denominators of the preconditioner, default diag. A floor on
small gaps (sign(d) max(|d|, shift)) speeds a hard case up without changing
the answer: the operator itself always carries the exact diag.
"""

import contextlib

import numpy as np
from pyscf import lib, scf

from src.Base import progress
from src.Base.numerics.constants import (BLOCK_SOLVE_DEPENDENCE_TOL,
                                         ORBITAL_MULTIPLIER_FLOOR_GAIN,
                                         ORBITAL_MULTIPLIER_FLOOR_SHARE,
                                         ORBITAL_MULTIPLIER_STALL_RATIO,
                                         SCF_KERNEL_AUX_BLOCK,
                                         SCF_KERNEL_DEVICE_GB)
from src.Base.numerics.numerics import required_numerics
from src.Base.utils.device import device_of
from src.Base.numerical_flags import flag
from src.Base.utils.linear_algebra.krylov import (Stall,
                                                  lgmres_root_driven)
from src.Base.utils.parallel.mpi_grid import lockstep, ordered_sum

class CphfNotConverged(RuntimeWarning):
    """An orbital-response solve that ended above its true-residual tolerance
    (its best iterate returned)."""


def without_repeats(apply):
    """The linear `apply` on flat vectors, not called where its answer is
    known: a zero vector, which lgmres starts from, and the vector of the
    call before, since it ends on the residual of its solution, which is
    formed here again. The answers are `apply`'s to the bit. Under ranks every
    rank holds the same vectors, so all of them skip the same calls."""
    last = []

    def applied(v):
        v = np.array(v, dtype=float)
        if not v.any():
            return np.zeros_like(v)
        if not (last and np.array_equal(v, last[0])):
            last[:] = v, np.array(apply(v), dtype=float)
        return last[1].copy()
    return applied


def solve_operator(apply, rhs, denominators, numerics, flags=None):
    """(x, true residual norm, lgmres info) of apply(x) = rhs, flat vectors,
    preconditioned by division by `denominators` (module docstring). Under
    ranks a collective: every rank calls it with the same rhs, and `apply`
    is called on every rank with rank 0's vector."""
    s = required_numerics(numerics, 'cphf.solve_operator').scf
    m = np.asarray(denominators, float)
    scale = max(1.0, np.linalg.norm(rhs))
    bar = s.multiplier_residual_tol * scale
    apply = without_repeats(apply)
    with progress.stage('orbital response') as stage:
        x, info = lgmres_root_driven(
            apply, rhs, lambda v: v / m, atol=s.multiplier_tol * scale,
            maxiter=s.multiplier_max_iter,
            stall=Stall(bar, ORBITAL_MULTIPLIER_STALL_RATIO,
                        ORBITAL_MULTIPLIER_FLOOR_SHARE, denominators=m,
                        gain=ORBITAL_MULTIPLIER_FLOOR_GAIN),
            report=lambda restart, applied, residual: stage.report(
                restart, f'{applied} applications, residual {residual:.1e}, '
                         f'accepted below {bar:.1e}'))
        res = lockstep(np.linalg.norm(apply(x) - rhs))
    if info != 0 or res > bar:
        ended = (f'info={info}' if info else
                 "info=0, on the operator's round-off, where a restart no "
                 'longer lowers the residual')
        not_converged(f'orbital-response solve not converged: {ended}, '
                      f'true residual {res:.3e} (tol '
                      f'{s.multiplier_residual_tol:.0e} relative); its best '
                      f'iterate is returned', flags)
    return x, res, info


def solve(coupling, diag, rhs, numerics, precond=None, flags=None):
    """x of diag * x + coupling(x) = rhs, shaped like rhs (module docstring).
    coupling maps an array shaped like rhs to its response, either shape."""
    required_numerics(numerics, 'cphf.solve')
    rhs = np.asarray(rhs, float)
    shape = rhs.shape
    d = np.asarray(diag, float).ravel()
    m = d if precond is None else np.asarray(precond, float).ravel()

    def apply(x):
        x = np.asarray(x, float).ravel()
        return d * x + np.asarray(coupling(x.reshape(shape)), float).ravel()
    x, _, _ = solve_operator(apply, rhs.ravel(), m, numerics, flags)
    return np.asarray(x).reshape(shape)


def solve_many(coupling, diag, rhs, numerics, flags=None):
    """x of diag * x_j + coupling(x)_j = rhs_j for every j, shaped like rhs
    (k, *diag.shape): the solutions of k right-hand sides in one search space.

    coupling maps (m, *diag.shape) to its responses, m <= k, so that a
    response build is shared by the whole batch. Each step adds the
    preconditioned residuals of the open right-hand sides to the space and
    minimizes every residual over all of it (block GCR), so a direction is
    also solved by its neighbours' vectors. The tolerances and the failure
    policy are `solve_operator`'s, each right-hand side against its own
    max(1, |rhs_j|), on true residuals recomputed from x. It stops on the
    round-off floor by ORBITAL_MULTIPLIER_STALL_RATIO alone. A recomputed
    residual has a part inside the space again, which no new direction
    removes: it is minimized over the whole space first.
    A direction is new by what is left of its image outside the space, against
    the whole of it: once the space holds all the right-hand sides reach (a
    small molecule, block by block of its symmetry), what is left is round-off.
    Without a new direction the true residual is taken again, and where it no
    longer falls the solve ends."""
    s = required_numerics(numerics, 'cphf.solve_many').scf
    rhs = np.asarray(rhs, float)
    shape, k = rhs.shape, len(rhs)
    b = rhs.reshape(k, -1)
    d = np.asarray(diag, float).ravel()

    def apply(x):
        return d * x + np.asarray(
            coupling(x.reshape((-1,) + shape[1:])), float).reshape(x.shape)

    scale = np.maximum(1.0, np.linalg.norm(b, axis=1))
    x, r = np.zeros_like(b), b.copy()
    Z, W = np.zeros((0, b.shape[1])), np.zeros((0, b.shape[1]))
    true, spanned, previous = True, False, np.full(k, np.inf)
    for _ in range(s.multiplier_max_iter):
        res = np.asarray(lockstep(np.linalg.norm(r, axis=1))) / scale
        open_ = res > s.multiplier_tol
        if true:
            open_ &= ~((res <= s.multiplier_residual_tol)
                       & (res > ORBITAL_MULTIPLIER_STALL_RATIO * previous))
            if not open_.any() or spanned and not np.any(
                    open_ & (res <= ORBITAL_MULTIPLIER_STALL_RATIO * previous)):
                break
            previous, spanned = res, False
            if len(W):
                c = r @ W.T
                x, r, true = x + c @ Z, r - c @ W, False
                res = np.asarray(lockstep(np.linalg.norm(r, axis=1))) / scale
                open_ &= res > s.multiplier_tol
                if not open_.any():
                    continue
        elif not open_.any():
            r, true = b - apply(x), True
            continue
        z = r[open_] / np.linalg.norm(r[open_], axis=1)[:, None] / d
        w = apply(z)
        size = lockstep(float(np.linalg.norm(w, axis=1).max()))
        for _ in range(2):
            c = w @ W.T
            w, z = w - c @ W, z - c @ Z
        # one choice of directions on every rank
        u, sv, vt = lockstep(tuple(np.linalg.svd(w, full_matrices=False)))
        kept = sv > BLOCK_SOLVE_DEPENDENCE_TOL * max(size, sv[0])
        if not kept.any():
            r, true, spanned = b - apply(x), True, True
            continue
        w = vt[kept]
        z = (u[:, kept] / sv[kept]).T @ z
        Z, W = np.vstack([Z, z]), np.vstack([W, w])
        c = r @ w.T
        x, r, true = x + c @ z, r - c @ w, False
    else:
        r = b - apply(x)
        res = np.asarray(lockstep(np.linalg.norm(r, axis=1))) / scale
    if res.max() > s.multiplier_residual_tol:
        not_converged(f'orbital-response block solve not converged: '
                      f'{int((res > s.multiplier_residual_tol).sum())} of {k} '
                      f'right-hand sides, largest true residual '
                      f'{res.max():.3e} (tol {s.multiplier_residual_tol:.0e} '
                      f'relative); their last iterates are returned', flags)
    return x.reshape(shape)


def not_converged(text, flags=None):
    """Warn `CphfNotConverged` with `text` and raise the named flag
    'orbital_response_not_converged' (`numerical_flags.flag`), also into
    `flags` where it is a list: the one failure policy of every
    orbital-response solve."""
    flag('orbital_response_not_converged', text, CphfNotConverged,
         stacklevel=3, into=flags)


class ResponseKernel:
    """G(x) = J[x] - K[x]/2 of mf's own interaction (its JK fit, or the exact
    integrals when it has none), no environment, for symmetric AO x.

    With a JK fit the auxiliary blocks of `block` functions (default
    SCF_KERNEL_AUX_BLOCK) are dealt over comm's ranks (default none: serial)
    and each block's J and K summed in block order (ordered_sum): the same
    bits on every rank and at every rank count, a collective that every rank
    calls with the same x.
    `factored(P)` is G of x = Co P^T + P Co^T (Co the occupied orbitals, P
    (nao, nocc)), the shape of every orbital-rotation density without a
    virtual-virtual block: its exchange from the occupied half-transforms
    (L_Q Co)(L_Q P)^T, nocc / nao of the cost of a general x. Without a fit,
    pyscf's exact get_jk, serial on every rank.

    `on_device(dev)` runs the calls inside it on the device (a GPU `Device`
    of `src.Base.utils.device`): each of this rank's auxiliary blocks goes to
    the device once, kept there up to SCF_KERNEL_DEVICE_GB (the rest is sent
    again on every call), the half-transforms are built there, every J and K
    is a device GEMM, and each block's result returns to the host to be summed
    in block order as before. On the host device, and outside the context,
    nothing changes."""

    def __init__(self, mf, comm=None, block=SCF_KERNEL_AUX_BLOCK):
        self.mf, self.comm, self.block = mf, comm, int(block)
        self._device = None
        self.with_df = getattr(mf, 'with_df', None)
        nocc = mf.mol.nelectron // 2
        self.Co = np.ascontiguousarray(np.asarray(mf.mo_coeff)[:, :nocc])
        self._half = {}
        if self.with_df is None:
            self.m = scf.RHF(mf.mol)
            return
        if self.with_df._cderi is None:
            self.with_df.build()
        rank = 0 if comm is None else comm.Get_rank()
        size = 1 if comm is None else comm.Get_size()
        self.mine = [b for b in range(self._nblocks()) if b % size == rank]

    def _nblocks(self):
        return -(-self.with_df.get_naoaux() // self.block)

    def _blocks(self, skip=()):
        """(b, L_b (nb, nao, nao)) of this rank's auxiliary blocks, those in
        `skip` left out."""
        nao = self.mf.mol.nao
        for b, blk in enumerate(self.with_df.loop(self.block)):
            if b in self.mine and b not in skip:
                yield b, lib.unpack_tril(blk).reshape(-1, nao, nao)

    @contextlib.contextmanager
    def on_device(self, dev):
        """The calls inside run on `dev` (class docstring); its blocks are
        dropped and its memory released when the context ends, by error or
        not. A context inside one on the same device joins it. Refused for a
        kernel with no JK fit (it has no blocks to send) and for a second
        device."""
        if not dev.on_gpu:
            yield self
            return
        if self.with_df is None:
            raise ValueError("numerics.layout.device='gpu': this kernel is "
                             "pyscf's exact get_jk, which has no density fit "
                             'to send to the device')
        if self._device is not None:
            if self._device.dev.index != dev.index:
                raise ValueError('a response kernel runs on one device at a time')
            yield self
            return
        self._device = _DeviceBlocks(self, dev)
        try:
            yield self
        finally:
            self._device = None
            dev.release()

    def _total(self, parts):
        nao = self.mf.mol.nao
        tot = ordered_sum(parts, self.comm, shape=(2, nao, nao))
        return tot[0] - 0.5 * tot[1]

    def __call__(self, x):
        x = np.asarray(x, float)
        if self.with_df is None:
            vj, vk = self.m.get_jk(self.mf.mol, x, hermi=1)
            return vj - 0.5 * vk
        nao = x.shape[0]
        parts = []
        if self._device is not None:
            return self._total(self._device.general(x))
        for b, L in self._blocks():
            Lf = L.reshape(len(L), -1)
            J = (Lf @ x.ravel()) @ Lf
            T = L @ x                                  # (L_Q x)_{m l}
            K = T.transpose(1, 0, 2).reshape(nao, -1) @ L.reshape(-1, nao)
            parts.append((b, np.stack([J.reshape(nao, nao), K])))
        return self._total(parts)

    def factored(self, P):
        """G of x = Co P^T + P Co^T (class docstring)."""
        P = np.ascontiguousarray(P, dtype=float)
        if self.with_df is None:
            return self(self.Co @ P.T + P @ self.Co.T)
        nao = P.shape[0]
        parts = []
        if self._device is not None:
            return self._total(self._device.factored(P))
        for b, L in self._blocks():
            X = self._half.get(b)
            if X is None:
                X = self._half[b] = L @ self.Co        # (L_Q Co) (nb, nao, nocc)
            Y = L @ P
            rho = 2.0 * np.einsum('qmi,mi->q', X, P)
            J = (rho @ L.reshape(len(L), -1)).reshape(nao, nao)
            K = (X.transpose(1, 0, 2).reshape(nao, -1)
                 @ Y.transpose(1, 0, 2).reshape(nao, -1).T)
            parts.append((b, np.stack([J, K + K.T])))
        return self._total(parts)


class _DeviceBlocks:
    """The device side of a `ResponseKernel.on_device` context: this rank's
    auxiliary blocks L_b on the device, in block order, as many as fit within
    SCF_KERNEL_DEVICE_GB (the half-transform L_b Co kept beside each), the
    others sent again on every call. Every product is the host's formula on
    device arrays; what returns to the host is each block's (J, K) pair."""

    def __init__(self, kernel, dev):
        self.kernel, self.dev = kernel, dev
        self.budget = SCF_KERNEL_DEVICE_GB * 1e9
        self.used = 0
        self.held = {}                    # b -> [L_b, L_b Co or None]
        self.Co = dev.to_device(np.ascontiguousarray(kernel.Co))

    def _entries(self):
        """(b, entry) of this rank's blocks in block order, an entry the list
        [L_b on the device, its half-transform or None] that is kept where
        the budget allows."""
        k = self.kernel
        fresh = k._blocks(skip=set(self.held))      # one block on the host at a time
        for b in k.mine:
            ent = self.held.get(b)
            if ent is None:
                _, L = next(fresh)
                L = self.dev.to_device(np.ascontiguousarray(L))
                ent = [L, None]
                size = L.nbytes + L.nbytes * k.Co.shape[1] // L.shape[1]
                if self.used + size <= self.budget:
                    self.held[b] = ent
                    self.used += size
            yield b, ent

    def general(self, x):
        dev, nao = self.dev, x.shape[0]
        xd = dev.to_device(np.ascontiguousarray(x))
        parts = []
        for b, (L, _) in self._entries():
            Lf = L.reshape(len(L), -1)
            J = (Lf @ xd.reshape(-1)) @ Lf
            T = L @ xd
            K = T.transpose(1, 0, 2).reshape(nao, -1) @ L.reshape(-1, nao)
            parts.append((b, np.stack([np.asarray(dev.to_host(J)).reshape(nao, nao),
                                       np.asarray(dev.to_host(K))])))
        return parts

    def factored(self, P):
        dev, nao = self.dev, P.shape[0]
        Pd = dev.to_device(P)
        parts = []
        for b, ent in self._entries():
            L = ent[0]
            X = ent[1]
            if X is None:
                X = L @ self.Co
                if b in self.held:
                    ent[1] = X
            Y = L @ Pd
            rho = 2.0 * (X.reshape(len(X), -1) @ Pd.reshape(-1))
            J = (rho @ L.reshape(len(L), -1)).reshape(nao, nao)
            K = (X.transpose(1, 0, 2).reshape(nao, -1)
                 @ Y.transpose(1, 0, 2).reshape(nao, -1).T)
            parts.append((b, np.stack([np.asarray(dev.to_host(J)),
                                       np.asarray(dev.to_host(K + K.T))])))
        return parts


def kernel_on_device(kernel, numerics):
    """A context in which `kernel` runs on the device of `numerics`
    (layout.device; `ResponseKernel.on_device`): nothing on 'cpu'. A device
    run whose kernel cannot go there (not a `ResponseKernel`: a continuum or
    exchange-correlation response, a distributed one) is refused, never run
    on the host."""
    dev = device_of(numerics)
    if not dev.on_gpu:
        return contextlib.nullcontext(kernel)
    if not isinstance(kernel, ResponseKernel):
        raise ValueError("numerics.layout.device='gpu': this orbital-response "
                         f'kernel ({type(kernel).__name__}) is not the density-'
                         'fitted J - K/2 kernel, the only one with a device '
                         'build')
    return kernel.on_device(dev)
