"""Multimodel solvers for full CC3 (ground state and excited states, singlets and triplets): the expensive CC3
products (one triples pass each) are taken only where they are needed, and the rest of the work is done with the
CCSD-form Jacobian A0 (the CC3 Jacobian's singles + doubles rows without T3, at the current amplitudes; o^2 v^4).
Both solvers are exact: they stop on the residual of the CC3 equations themselves, to the same tolerances as the
single-model solvers (tests/cc3_single_model.py), so they converge to the same ground state and the same roots.

Ground state (quasi-Newton, eT 2.0's scheme): at the current amplitudes t the CC3 residual Omega(t) (CCSD residual +
T3 images, one triples pass) is preconditioned by A0 instead of the orbital-energy diagonal D,
    dt = -A0^-1 Omega(t)     (a right-preconditioned GMRES on A0 products, to the relative residual of the
                             cc3 section's ground_inner),
and DIIS extrapolates the iterates t + dt with dt as error vector. A0 differs from the CC3 Jacobian only by the
triples' response, so each step removes most of the error that a Jacobi step leaves.

Excited states (two-level Davidson, a multimodel Olsen/Newton step): the outer Davidson keeps, per trial vector v,
the exact Taylor images of the folded CC3 product about the start frequency wc (S v, F_n v; one triples pass, as
CC3.images) and its A0 image. The next trial vector is not the diagonally preconditioned residual
but the eigenvector of the model operator
    M(w) = A0 + [A(w) - A0] V V^T,     A(w) = S + sum_n (wc - w)^n F_n,
which equals the CC3 model on the outer subspace span(V) and A0 outside it; its fixed point w = lambda(w) is found by
an inner Davidson on A0 products only (M acts on any vector through the stored outer images). With x the outer Ritz
vector and x_M the model eigenvector, the new direction is x_M - x: the Newton correction of the CC3 root with the
triples' response outside span(V) left out. The inner space and its A0 images persist over the outer iterations and
over the roots (A0 does not change with the root). The outer root is accepted at the exact-model residual below
root_residual_tol and checked with an exact product at its own w (as drivers.ee), so the result does not depend on how
good M is; only the number of triples passes does.

References: eT 2.0, Folkestad et al., J. Chem. Phys. 164, 132501 (2026), Sec. III.E (multimodel Newton / Olsen
solvers on the lower-level CCSD Jacobian).
"""
import itertools
import time

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (FOLDED_LINDEP_TOL, INNER_DEPENDENT, MM_INNER_DEVICE_FRACTION,
                                         MM_INNER_DEVICE_FREE_FRACTION, MM_INNER_DEVICE_GROW, MM_INNER_PER_OUTER,
                                         MM_OUTER_MIN_SPACE, MM_SOLVER_WORK_VECTORS, PRECONDITIONER_SHIFT)
from src.Base.numerics.numerics import numerics_or_default
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.CC.dfbase.device import device_bytes, free_bytes
from src.SingleReference.CC.dfbase.hamiltonian import threaded
from src.SingleReference.CC.ccsd.model import CCSD
from src.SingleReference.CC.dfbase.space import EECC3NotConverged
from src.Solvers.diis import diis_host_gb, make_diis
from src.Solvers.folded_davidson import closest_root, overlap
from src.Solvers.gmres import gmres
from src.Solvers.rows import DeviceRows, Rows, host_budget_gb, host_vectors, solver_store, store_directory

# names of outer spaces (a new one per outer solve and per thick restart) for the inner space's kept projections
_OUTER_KEYS = itertools.count()


class SolverStats:
    """Counts and seconds of the expensive and the cheap products of one solve."""

    def __init__(self):
        self.passes, self.sd_products, self.t_pass, self.t_sd, self.outer, self.inner = 0, 0, 0.0, 0.0, [], []
        self.spaces = None

    def as_dict(self):
        return dict(passes=self.passes, sd_products=self.sd_products, time_pass=self.t_pass, time_sd=self.t_sd,
                    outer=list(self.outer), inner=list(self.inner),
                    spaces=None if self.spaces is None else list(self.spaces))


def outer_rows(numerics=None):
    """Packed vectors the CC3 root solver keeps per outer vector: the vector, S + F_0 (the Taylor model's
    frequency-independent part as one row), F_1 .. F_{n-1} (the cc3 section's fold_orders) and its A0 image."""
    return 2 + numerics_or_default(numerics).cc3.fold_orders


def solver_spaces(size, numerics=None):
    """(outer, inner, store) of the CC3 root solver for packed vectors of `size` elements: the most outer vectors
    before a thick restart, the most inner vectors, and the directory of a mapped file for the subspaces (None: host
    memory). The cc3 section's max_space and inner_max_space while outer_rows() per outer vector, 2 per inner vector and
    MM_SOLVER_WORK_VECTORS fit the cc3 section's solver_host_gb; else both smaller, MM_INNER_PER_OUTER inner vectors per outer
    one, at least MM_OUTER_MIN_SPACE outer and 3 more inner vectors than outer ones (an inner space keeps the outer
    basis and the model vector when it is compressed); where even that does not fit, those smallest spaces in a mapped
    file (Solvers.rows). The sizes depend on solver_host_gb only; the memory the job has free (host_budget_gb)
    decides whether the chosen subspaces are in host memory or in a mapped file. Exact at any size: the roots are
    accepted on the CC3 residual; only the passes and products taken change."""
    num = numerics_or_default(numerics).cc3
    rows = outer_rows(numerics)
    room = host_vectors(size, num.solver_host_gb) - MM_SOLVER_WORK_VECTORS
    if room >= rows * (num.max_space + 1) + 2 * (num.inner_max_space + 2):
        outer, inner = num.max_space, num.inner_max_space
    else:
        outer = min(num.max_space, int((room - rows - 4) / (rows + 2 * MM_INNER_PER_OUTER)))
        inner = min(num.inner_max_space, int((room - rows * (outer + 1)) / 2) - 2)
        if outer < MM_OUTER_MIN_SPACE or inner < outer + 3:
            outer = MM_OUTER_MIN_SPACE
            inner = outer + 3
    # the sizes follow the run's solver_host_gb, so that they do not depend on the node; the memory the job has
    # free decides only where the subspaces live (host memory, or a mapped file: a budget at or below zero is a file)
    store = solver_store(rows * (outer + 1) + 2 * (inner + 2) + MM_SOLVER_WORK_VECTORS, size, host_budget_gb(),
                         store_directory(numerics))
    return outer, inner, store


class InnerSpace:
    """Orthonormal vectors U with their A0 images, kept over the outer iterations and the roots of one driver, and the
    small matrices the inner model needs, kept as U changes instead of made again from the vectors in every inner
    cycle: h0 = U (A0 U)^T and, once sync names the outer rows, U V^T, U (S + F_0)^T, U F_n^T, U (A0 V)^T. An added
    vector costs one row and column of each (its products with U and with the outer rows), a compression rotates
    them with U, new outer vectors add their columns; a vector is orthogonalized by two block Gram-Schmidt passes
    (U v and U^T c as matrix products). With xp CuPy, U and A0 U are in device memory while both stacks stay within
    MM_INNER_DEVICE_FRACTION of it and each growth within what free(xp) says (DeviceRows; the run's space leaves the
    RI-CCSD kernel's model out of it), else in host Rows (moved there for good once they would pass it).
    The same mathematics as the full products; the rounding differs, the roots do not (they are accepted on the CC3
    residual)."""

    def __init__(self, apply, max_space, outer, store=None, xp=np, free=free_bytes):
        self.cap = max_space + outer + 2
        self.apply, self.max_space, self.store, self.xp = apply, max_space, store, xp
        if xp is np:
            self.u, self.au = Rows(self.cap, store), Rows(self.cap, store)
        else:
            budget = MM_INNER_DEVICE_FRACTION * device_bytes(xp) / 2
            self.u, self.au = (DeviceRows(xp, budget, MM_INNER_DEVICE_GROW, MM_INNER_DEVICE_FREE_FRACTION / 2,
                                          free) for _ in range(2))
        self.h0 = np.zeros((0, 0))
        self.key, self.outer = None, None
        self._clear_projections()

    def _clear_projections(self):
        k = len(self.u)
        self.pv, self.ps, self.pa, self.pf, self.vn2 = (np.zeros((k, 0)), np.zeros((k, 0)), np.zeros((k, 0)),
                                                        np.zeros((k, 0, 0)), np.zeros(0))

    def _host(self, x):
        return x if self.xp is np else self.xp.asnumpy(x)

    def _dev(self, x):
        return x if self.xp is np else self.xp.asarray(x)

    def _room(self, shape):
        """Room for one more vector and image: on the device while both fit, else both stacks moved to the host."""
        if self.xp is not np and not (self.u.reserve(shape) and self.au.reserve(shape)):
            self.u, self.au = self.u.to_host(self.cap, self.store), self.au.to_host(self.cap, self.store)
            self.xp = np

    def coords(self, x):
        """U x (host array)."""
        return self._host(self.u.view() @ self._dev(x)) if len(self.u) else np.zeros(0)

    def combine(self, y, images=False):
        """y U (images: y A0U) on the host."""
        rows = self.au.view() if images else self.u.view()
        return self._host(self._dev(y) @ rows)

    def sync(self, key, vm, sm, fm, am):
        """The projections on the outer rows vm (vectors), sm (S + F_0), fm (F_1 .., (m, n, size)), am (A0 images):
        all of them for a new key (another outer space, or the same one after a restart), else the columns of the outer
        vectors added since the last call."""
        m0 = self.pv.shape[1] if key == self.key and self.pv.shape[1] <= len(vm) else 0
        self.outer, self.key = (vm, sm, fm, am), key
        if m0 == len(vm) and m0:
            return
        new = self._project(m0, len(vm))
        if m0 == 0:
            self.pv, self.ps, self.pa, self.pf, self.vn2 = new
        else:
            self.pv, self.ps, self.pa = (np.hstack([a, b]) for a, b in zip((self.pv, self.ps, self.pa), new[:3]))
            self.pf = np.concatenate([self.pf, new[3]], axis=1)
            self.vn2 = np.concatenate([self.vn2, new[4]])

    def _project(self, m0, m1):
        """U against the outer rows of vectors m0 .. m1: (U V^T, U S^T, U A^T, U F^T (k, m1 - m0, n), |v|^2)."""
        vm, sm, fm, am = (x[m0:m1] for x in self.outer)
        n, k = fm.shape[1], len(self.u)
        vn2 = np.array([float(np.dot(v, v)) for v in vm])
        if k == 0 or m1 == m0:
            return (np.zeros((k, m1 - m0)), np.zeros((k, m1 - m0)), np.zeros((k, m1 - m0)),
                    np.zeros((k, m1 - m0, n)), vn2)
        um = self.u.view()
        if self.xp is np:
            f = (um @ fm.reshape(-1, fm.shape[-1]).T).reshape(k, m1 - m0, n)
            return um @ vm.T, um @ sm.T, um @ am.T, f, vn2
        # device: each host row sent once and multiplied by U there
        cols = [[self._host(um @ self.xp.asarray(x)) for x in rows] for rows in (vm, sm, am)]
        f = np.array([[self._host(um @ self.xp.asarray(x)) for x in row] for row in fm])   # (m, n, k)
        return (*(np.array(c).T.reshape(k, m1 - m0) for c in cols), f.transpose(2, 0, 1), vn2)

    def _row(self, v):
        """A new vector v (host) against the outer rows: its row of each projection."""
        if self.outer is None:
            return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((0, 0))
        vm, sm, fm, am = self.outer
        f = (fm.reshape(-1, fm.shape[-1]) @ v).reshape(fm.shape[0], fm.shape[1])
        return vm @ v, sm @ v, am @ v, f

    def add(self, v, av=None):
        """Add the part of v outside span(U) (its A0 image from av = A0 v if given, else one product)."""
        v = np.asarray(v, dtype=float)
        n0 = np.linalg.norm(v)
        v, av = _scaled(v, n0), (None if av is None else _scaled(np.asarray(av, dtype=float), n0))
        self._room(v.shape)
        k = len(self.u)
        vd, avd = self._dev(v), (None if av is None else self._dev(av))
        if k:
            um = self.u.view()
            c = um @ vd
            if self.xp is np:
                # host: vd and avd are this call's own copies, updated in place by threaded element-wise steps
                _less(vd, c @ um)
                c2 = um @ vd
                _less(vd, c2 @ um)
                if avd is not None:
                    _less(avd, (c + c2) @ self.au.view())
            else:
                vd = vd - c @ um
                c2 = um @ vd
                vd -= c2 @ um
                if avd is not None:
                    avd = avd - (c + c2) @ self.au.view()
        norm = float(np.sqrt(float(vd @ vd)))
        if norm <= FOLDED_LINDEP_TOL:
            return False
        if self.xp is np:
            vd = _scaled(vd, norm, out=vd)
            avd = None if avd is None else _scaled(avd, norm, out=avd)
        else:
            vd = vd / norm
            avd = None if avd is None else avd / norm
        vh = self._host(vd)
        avd = self._dev(self.apply(vh)) if avd is None else avd
        if k:
            row = self._host(vd @ self.au.view().T)
            col = self._host(self.u.view() @ avd)
        else:
            row = col = np.zeros(0)
        corner = float(vd @ avd)
        self.h0 = np.block([[self.h0, col[:, None]], [row[None, :], np.array([[corner]])]])
        if self.outer is not None:
            r = self._row(vh)
            self.pv, self.ps, self.pa = (np.vstack([a, b[None, :]]) for a, b in zip((self.pv, self.ps, self.pa), r[:3]))
            self.pf = np.concatenate([self.pf, r[3][None]], axis=0)
        else:
            self._clear_projections_rows()
        self.u.append(vd)
        self.au.append(avd)
        return True

    def _clear_projections_rows(self):
        k = len(self.u) + 1
        self.pv, self.ps, self.pa, self.pf = np.zeros((k, 0)), np.zeros((k, 0)), np.zeros((k, 0)), np.zeros((k, 0, 0))

    def add_all(self, vectors, images, coords=None, norms2=None):
        """add(v, a) for each pair, the vectors already in span(U) (the usual case: the outer basis was added by the
        previous call) skipped after one product with U for all of them (coords: U v^T as columns, and norms2 their
        |v|^2, when known): v is dependent when 1 - |U v|^2 / |v|^2 is below INNER_DEPENDENT; the others (and any that
        follows a vector added) are added by add, which decides on its own norm after orthogonalization."""
        if len(self.u) == 0:
            for v, a in zip(vectors, images):
                self.add(v, a)
            return
        if coords is None:
            vs = np.asarray(vectors)
            coords = self._host(self.u.view() @ self._dev(vs).T)
            norms2 = np.einsum('ij,ij->i', vs, vs)
        outside = 1.0 - np.einsum('ij,ij->j', coords, coords) / norms2
        grown = False
        for k, (v, a) in enumerate(zip(vectors, images)):
            if not grown and outside[k] < INNER_DEPENDENT:
                continue
            # once one is added, U has changed: the vectors after it are decided by add itself
            grown = self.add(v, a) or grown

    def add_outer(self):
        """add_all of the outer basis and its A0 images that sync named, from the kept projections."""
        vm, _, _, am = self.outer
        self.add_all(vm, am, self.pv, self.vn2)

    def compress(self, x):
        """Reduce U to the orthonormalized span of the outer basis (as named by sync) and x (vectors in span(U));
        images and the kept matrices follow with the same rotation, without products."""
        coords = np.column_stack([self.pv, self.coords(x)])
        q = np.linalg.qr(coords)[0]
        qd = self._dev(q.T)
        u, au = qd @ self.u.view(), qd @ self.au.view()
        self.u.replace(u)
        self.au.replace(au)
        del u, au
        self.h0 = q.T @ self.h0 @ q
        self.pv, self.ps, self.pa = q.T @ self.pv, q.T @ self.ps, q.T @ self.pa
        self.pf = np.tensordot(q, self.pf, axes=(0, 0))


def _threaded(work, out):
    """work(ix) on blocks of the 1-D host array out (dfbase.hamiltonian.threaded). numpy's element-wise loops take one
    thread and the packed vectors of a large molecule are 0.1-1 GB, so the solver's vector algebra is threaded; every
    block does numpy's operations per element in numpy's order, so the bits are those of the one-thread loops."""
    return threaded(work, out, 0)


def _scaled(x, s, out=None):
    """x / s (a new array, or into out), threaded."""
    out = np.empty_like(x) if out is None else out
    return _threaded(lambda ix: np.divide(x[ix], s, out=out[ix]), out)


def _less(x, y):
    """x -= y in place, threaded."""
    return _threaded(lambda ix: np.subtract(x[ix], y[ix], out=x[ix]), x)


def _preconditioned(r, w, diag, out=None):
    """r / (w - diag + PRECONDITIONER_SHIFT) (a new array, or into out), threaded."""
    out = np.empty_like(r) if out is None else out
    return _threaded(lambda ix: np.divide(r[ix], w - diag[ix] + PRECONDITIONER_SHIFT, out=out[ix]), out)


def _residual(mx, x, w, norm, out=None):
    """(mx - w x) / norm (a new array, or into out, which may be mx), threaded."""
    out = np.empty_like(x) if out is None else out
    return _threaded(lambda ix: np.divide(np.subtract(mx[ix], w * x[ix]), norm, out=out[ix]), out)


def _model_eig(h, pc, ac):
    """Eigenpair of the projected matrix h whose Ritz vector is closest to the vector of coordinates pc, apart from the
    vectors of coordinates ac (all in the orthonormal basis of h, whose Ritz vectors have the coordinates of the
    eigenvectors: overlaps |c . x| / (|c| |x|) without the vectors themselves)."""
    lam, vec = np.linalg.eig(h)
    vr = vec.real
    norms = np.linalg.norm(vr, axis=0)

    def overlap_with(k, c):
        return abs(float(vr[:, k] @ c)) / (norms[k] * np.linalg.norm(c))
    k = closest_root(len(lam), overlap_with, pc, ac)
    return float(lam[k].real), vr[:, k]


def _powers(wc, w, n):
    """(wc - w)^k for k = 1 .. n: the coefficients of the stored F_1 .. F_n (F_0 is kept with S)."""
    return (wc - w) ** np.arange(1, n + 1)


def _inner_model_root(inner, key, vm, sv, fv, av, wc, w, prev, diag, avoid, target, stats, num):
    """Fixed point w = lambda(w) of M(w) = A0 + [A(w) - A0] V V^T and its eigenvector (closest to prev), by a
    Davidson on A0 products in the inner space, to residual norm `target` within num.inner_max_cycle cycles (num the
    cc3 section; the projected fixed point to its subspace_omega_tol within omega_max_iter steps); sv the rows
    S + F_0, fv F_1 ...; key names the outer rows (InnerSpace.sync)."""
    inner.sync(key, vm, sv, fv, av)
    inner.add_outer()
    x = prev
    for cycle in range(num.inner_max_cycle):
        h0, vtu, ut_s, ut_a = inner.h0, inner.pv.T, inner.ps, inner.pa
        ut_f = inner.pf.transpose(2, 0, 1)
        pc, ac = inner.coords(x), [inner.coords(a) for a in avoid]
        for _ in range(num.omega_max_iter):
            c = _powers(wc, w, fv.shape[1])
            utd = ut_s + np.tensordot(c, ut_f, axes=1) - ut_a
            lam, y = _model_eig(h0 + utd @ vtu, pc, ac)
            done = abs(lam - w) < num.subspace_omega_tol
            w = lam
            if done:
                break
        c = _powers(wc, w, fv.shape[1])
        x = inner.combine(y)
        z = vtu @ y
        # z @ ((sv + sum_n c_n fv_n) - av), without the array of the sum (z @ fv_n for each order n); the element-wise
        # steps threaded into the arrays combine made (_threaded: the same bits)
        mx = inner.combine(y, images=True)
        fz, sz, az = c @ np.tensordot(z, fv, axes=(0, 0)), z @ sv, z @ av
        _threaded(lambda ix: np.add(mx[ix], np.subtract(np.add(fz[ix], sz[ix]), az[ix]), out=mx[ix]), mx)
        del fz, sz, az
        norm = np.linalg.norm(x)
        r = _residual(mx, x, w, norm, out=mx)
        x = _scaled(x, norm, out=x)
        if np.linalg.norm(r) < target:
            break
        if len(inner.u) >= inner.max_space:
            inner.compress(x)
        if not inner.add(_preconditioned(r, w, diag, out=r)):
            break
    stats.inner.append(cycle + 1)
    return w, x


def _restart_coords(cols):
    """Orthonormal columns spanning the coordinate vectors cols (in order), the ones dependent on those before them
    left out."""
    q, r = np.linalg.qr(np.array(cols).T)
    keep = np.abs(np.diag(r)) > FOLDED_LINDEP_TOL * np.abs(r[0, 0])
    return q[:, keep]




class CC3:
    """Full CC3 on a DF space with the multimodel solvers (module docstring): ground(), product(r1, r2, w) (the exact
    folded A_eff(w)), images(x, wc) (its Taylor images and A0 x, the solver's form), sd_product(x) (A0 x),
    diagonal() and roots(starts). stats (SolverStats) counts the products and passes of every solve on it."""
    name = 'cc3'

    def __init__(self, space, stats=None):
        self.space = space
        self.stats = stats or SolverStats()
        # host memory the ground state's DIIS history keeps beside the GMRES vectors of its steps (ground_step)
        self.held_gb = 0.0

    # ---- ground state ---------------------------------------------------------------------------------------------
    def ground(self):
        """CC3 ground state on the space by quasi-Newton steps on the CCSD-form Jacobian with DIIS, from CCSD
        (CCSD(space).ground(start=True) unless the space holds CCSD or CC3 amplitudes); converged to max |residual|
        below the cc3 section's ground_conv_tol. Leaves the CC3 amplitudes set on the space; returns the correlation
        energy."""
        d, stats = self.space, self.stats
        num = d.numerics.cc3
        if d.label not in ('ccsd', 'cc3'):
            CCSD(d).ground(start=True)
        t1, t2ab = d.t1, d.t2ab
        # in host memory while it fits what the job has free, else in a file of the cc3 diis_dir / $TMPDIR (make_diis)
        diis = make_diis(num, t1.size + t2ab.size, d.log)
        self.held_gb = diis_host_gb(diis, t1.size + t2ab.size)
        for it in range(num.ground_max_cycle):
            d.set_amplitudes(t1, t2ab, True, 'cc3')
            r1, r2 = d.ground_rows()
            img = d.ground_images()
            r1, r2 = r1 + img['res']['aa'], r2 + img['res']['abab']
            r2 = 0.5 * (r2 + r2.transpose(1, 0, 3, 2))
            res = max(np.max(np.abs(r1)), np.max(np.abs(r2)))
            energy = d.energy()
            d.log(f'cc3 (multimodel) it {it}: E {energy:.12f} max|r| {res:.2e}')
            stats.outer.append(float(res))
            if res < num.ground_conv_tol:
                return energy
            dt1, dt2 = self.ground_step(r1, r2)
            x = diis.update(np.concatenate([(t1 + dt1).ravel(), (t2ab + dt2[1]).ravel()]),
                            np.concatenate([dt1.ravel(), dt2[1].ravel()]))
            t1, t2ab = x[:t1.size].reshape(d.d1.shape), x[t1.size:].reshape(d.d2.shape)
        flag('ee_cc3_ground_not_converged', f'cc3 (multimodel) ground state not converged in {num.ground_max_cycle} '
             f'cycles (max|r| {res:.2e}); the last iterate is kept', EECC3NotConverged)
        return d.energy()

    def ground_step(self, r1, r2):
        """dt = -A0^-1 Omega of the ground-state residual (r1, r2_abab), A0 at singlet parity (the closed-shell ground
        state is singlet-coupled whatever the space's spin): a right-preconditioned GMRES to the cc3 section's ground_inner
        within its inner_max_cycle cycles (fewer past its solver_host_gb beside the DIIS history: gmres_cycles).
        Returns (dt1, (dt2 aaaa, dt2 abab))."""
        d = self.space
        rhs = -d.pack(r1, [r2 - r2.transpose(1, 0, 2, 3), r2], 1)
        num = d.numerics.cc3
        step, n = gmres(lambda x: self.sd_product(x, 1), rhs, d.packed_diagonal(1), num.ground_inner,
                        num.inner_max_cycle, d.numerics, held_gb=self.held_gb, log=d.log)
        self.stats.inner.append(n)
        return d.unpack(lockstep(step), 1)

    # ---- products -------------------------------------------------------------------------------------------------
    def sd_product(self, x, s=None):
        """Packed A0 x (the space's singles and doubles rows without triples, sd_rows, at parity s)."""
        d = self.space
        t = time.time()
        y = lockstep(d.pack(*d.sd_rows(*d.unpack(x, s), s), s))
        self.stats.sd_products += 1
        self.stats.t_sd += time.time() - t
        return y

    def _triples_job(self, r1, r2, omega, orders=None):
        """The arguments of the triples pass of a Jacobian product (the T3 term and the fold, orders Taylor orders of
        it when given)."""
        d = self.space
        # [H^, R1] on the dressed factors of H^ (the same bits as its own; one device copy for both)
        hr = d.differentiated(r1)
        t2 = d.t2_operand()
        fold = ([(d.hd, d.right_vectors(None, r2)), (hr, t2)], omega, d.s,
                [('B1', d.hd, 'fold'), ('B2', d.hd, 'fold')])
        return dict(t3=(d.hd, t2, [('B2', hr, 't3')]), fold=fold if orders is None else fold + (orders,),
                    cache=d.t3_cache)

    def product(self, r1, r2, omega):
        """A_eff(w) (r1, r2) of CC3 at the current (CC3) amplitudes: the CCSD-form rows, the T3 term
        <mu_2|[[H^, R1], T3]|0>, and the folded triples A_SD,T (w - D3)^-1 A_T,SD, one batched pass."""
        d = self.space
        (y1, y2), img = d.rows_and_pass(lambda: d.right_sd(r1, r2), **self._triples_job(r1, r2, omega))
        y1 = y1 + img['fold']['aa']
        y2 = [y2[0] + img['t3']['aaaa'] + img['fold']['aaaa'], y2[1] + img['t3']['abab'] + img['fold']['abab']]
        return y1, y2

    def images(self, x, wc):
        """Packed (S x, [F_n x], A0 x): S the CCSD-form rows and the T3 term, F_n the Taylor coefficients of the folded
        triples about wc (the cc3 section's fold_orders of them; A_eff(w) x = S x + sum_n (wc - w)^n F_n x), one batched pass,
        and the CCSD-form part of S x from the same rows; the space's triples_row_mask confines the triples images of
        the doubles rows."""
        d = self.space
        r1, r2 = d.unpack(x)
        t = time.time()
        y1, y2 = d.sd_rows(r1, r2)
        self.stats.t_sd += time.time() - t
        img = d.triples_pass(**self._triples_job(r1, r2, wc, d.numerics.cc3.fold_orders))
        mask = d.triples_row_mask
        a0 = d.pack(y1, y2)
        t3 = mask([img['t3']['aaaa'], img['t3']['abab']])
        sx = d.pack(y1, [None if y2[0] is None else y2[0] + t3[0], y2[1] + t3[1]])
        fx = [d.pack(f['aa'], mask([f['aaaa'], f['abab']])) for f in img['fold']]
        return lockstep((sx, fx, a0))

    def diagonal(self, s=None):
        """The orbital-energy differences of the packed singles + doubles."""
        return self.space.packed_diagonal(s)

    # ---- roots ----------------------------------------------------------------------------------------------------
    def roots(self, starts):
        """CC3 roots from start states [(w, r1, r2)] (the CC2 vectors; w best the triples-corrected CC2 value): one
        multimodel Davidson per root on the packed singles + doubles; a root that lands on one found before is solved
        again with the found ones in the subspace, taking the Ritz vector closest to its own start among those apart
        from them; each root checked by an exact product at its own w, to the cc3 section's root_residual_tol. The
        triples passes of the solve are counted into stats."""
        d, stats = self.space, self.stats
        res_tol = d.numerics.cc3.root_residual_tol
        diag = self.diagonal()
        # the subspaces in host memory within solver_host_gb (solver_spaces: smaller outer and inner spaces where
        # the full ones would not fit), or the smallest ones in a mapped file
        outer, inner_max, store = solver_spaces(diag.size, d.numerics)
        stats.spaces = (outer, inner_max, store is not None)
        d.log(f'CC3 {d.spin} multimodel subspaces: {outer} outer, {inner_max} inner vectors'
              + (f' (mapped file in {store}; host budget {host_budget_gb():.1f} GB)' if store else ''))
        # the inner vectors on the device of a device run while they fit (InnerSpace), else in host memory
        inner = InnerSpace(self.sd_product, inner_max, outer, store, xp=d.xp, free=d.solver_free_bytes)
        counting = d.pass_stats
        d.count_passes(stats)
        try:
            found = []
            for w, r1, r2 in starts:
                x0 = d.pack(r1, r2)
                lam, x = self._root(w, x0, diag, [], res_tol, inner, outer)
                if any(overlap(x, y) > 0.5 for _, y in found):
                    d.log(f'CC3 {d.spin}: root from w {w:.6f} fell onto an earlier root; solved with deflation')
                    lam, x = self._root(w, x0, diag, [y for _, y in found], res_tol, inner, outer)
                found.append((lam, x))
        finally:
            d.count_passes(counting)
        return [dict(omega=lam, r1=d.unpack(x)[0], r2=d.unpack(x)[1]) for lam, x in found]

    def _root(self, wc, x0, diag, avoid, res_tol, inner, outer):
        """One CC3 root: the multimodel Davidson about wc, checked by an exact product at the converged w and solved
        again about it (at most the cc3 section's omega_max_iter times) if the exact residual is above res_tol; outer:
        its most outer vectors."""
        d = self.space
        for _ in range(d.numerics.cc3.omega_max_iter):
            w, x = self._outer_root(wc, x0, diag, avoid, res_tol, inner, inner.store, outer)
            r1, r2 = d.unpack(x)
            y1, y2 = self.product(r1, r2, w)
            res = float(lockstep(np.array([np.linalg.norm(d.pack(y1, y2) - w * x) / np.linalg.norm(x)]))[0])
            d.log(f'CC3 {d.spin} (multimodel): root {w:.10f} (expanded about {wc:.10f}), exact residual {res:.2e}')
            if res < res_tol:
                return w, x
            wc, x0 = w, x
        flag('ee_cc3_root_not_converged', f'CC3 {d.spin} (multimodel) root at {w:.10f} not converged (exact residual '
             f'{res:.2e}); the last iterate is kept', EECC3NotConverged)
        return w, x

    def _outer_root(self, wc, x0, diag, avoid, res_tol, inner, store, max_space):
        """One CC3 root on the Taylor model about wc (the acceptance of Solvers.folded_davidson.model_root), the trial
        vectors from the inner model M; returns (w, x) at model residual below res_tol. Per outer vector the rows of
        outer_rows(); at max_space outer vectors (at least the avoided vectors and 4) a thick restart keeps the Ritz
        vector, the previous cycle's Ritz vector and the avoided vectors; at most the cc3 section's max_cycle cycles,
        each inner model solved to max(excited_inner x the model residual, inner_floor x res_tol)."""
        d, stats = self.space, self.stats
        num = d.numerics.cc3
        cap = max(max_space, len(avoid) + 4) + len(avoid) + 2
        basis, s_img, f_img, a_img = Rows(cap, store), Rows(cap, store), Rows(cap, store), Rows(cap, store)
        max_space = max(max_space, len(avoid) + 4)

        def add(vectors):
            for v in vectors:
                v = np.asarray(v, dtype=float)
                v = _scaled(v, np.linalg.norm(v))
                for _ in range(2):
                    for q in basis:
                        s = np.dot(q, v)
                        _threaded(lambda ix: np.subtract(v[ix], s * q[ix], out=v[ix]), v)
                norm = np.linalg.norm(v)
                if norm > FOLDED_LINDEP_TOL:
                    v = _scaled(v, norm, out=v)
                    sx, fx, ax = self.images(v, wc)
                    basis.append(v)
                    # S + F_0 in one row (the model's frequency-independent part); F_1 .. as they are
                    s_img.append(sx + fx[0])
                    del sx
                    f_img.append(np.asarray(fx[1:], dtype=float).reshape(-1, v.size))
                    a_img.append(ax)

        add([x0] + list(avoid))
        prev, w, y_last, key = x0, wc, None, next(_OUTER_KEYS)
        for cycle in range(num.max_cycle):
            vm, sm, fm, am = basis.view(), s_img.view(), f_img.view(), a_img.view()
            m, n = fm.shape[:2]
            h0 = vm @ sm.T
            # hn[k, i, j] = v_i . F_k v_j, as one matrix product
            hn = (vm @ fm.reshape(m * n, -1).T).reshape(m, m, n).transpose(2, 0, 1)
            # Ritz vectors closest to prev, apart from the avoided ones, by coordinates in the orthonormal basis
            pc, ac = vm @ prev, [vm @ a for a in avoid]
            for _ in range(num.omega_max_iter):
                c = _powers(wc, w, len(hn))
                lam, y = _model_eig(h0 + np.tensordot(c, hn, axes=1), pc, ac)
                done = abs(lam - w) < num.subspace_omega_tol
                w = lam
                if done:
                    break
            c = _powers(wc, w, len(hn))
            x = y @ vm
            sigma = y @ sm
            fy = np.outer(y, c).ravel() @ fm.reshape(m * n, -1)
            _threaded(lambda ix: np.add(sigma[ix], fy[ix], out=sigma[ix]), sigma)
            del fy
            norm = np.linalg.norm(x)
            res = _residual(sigma, x, w, norm, out=sigma)
            x = _scaled(x, norm, out=x)
            rn = float(np.linalg.norm(res))
            stats.outer.append(rn)
            d.log(f'CC3 {d.spin} multimodel outer {cycle}: w {w:.10f} model residual {rn:.2e} (space {len(basis)})')
            prev = x
            if rn < res_tol:
                return w, x
            target = max(num.excited_inner * rn, num.inner_floor * res_tol)
            _, xm = _inner_model_root(inner, key, vm, sm, fm, am, wc, w, x, diag, avoid, target, stats, num)
            sign = np.sign(np.dot(xm, x))
            step = np.empty_like(x)
            _threaded(lambda ix: np.subtract(xm[ix] * sign, x[ix], out=step[ix]), step)
            if np.linalg.norm(step) < FOLDED_LINDEP_TOL:
                step = _preconditioned(res, w, diag)
            y_prev = None if y_last is None else np.concatenate([y_last, np.zeros(len(y) - len(y_last))])
            y_last = y
            if len(basis) >= max_space:
                # thick restart: the Ritz vector, the previous one (the direction the iteration came from) and the
                # avoided vectors; the images follow without products
                q = _restart_coords([y] + ([] if y_prev is None else [y_prev]) + [vm @ a for a in avoid])
                new = (q.T @ vm, q.T @ sm, (q.T @ fm.reshape(m, -1)).reshape(-1, n, fm.shape[2]), q.T @ am)
                for rows, arr in zip((basis, s_img, f_img, a_img), new):
                    rows.replace(arr)
                del new
                y_last = q.T @ y
                key = next(_OUTER_KEYS)
            n_before = len(basis)
            add([step])
            if len(basis) == n_before:
                add([_preconditioned(res, w, diag)])
        flag('ee_cc3_root_not_converged', f'{d.spin} multimodel Davidson for the root at {w:.10f} not converged in '
             f'{num.max_cycle} cycles (residual {rn:.2e}); the last Ritz vector is kept', EECC3NotConverged)
        return w, prev
