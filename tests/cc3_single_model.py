"""Single-model CC3 solvers on a DF space, the reference the multimodel solvers (cc3.model.CC3) are checked
against: the CC3 ground state by Jacobi steps on D1, D2 + DIIS with one triples pass per iteration, and the CC3 roots
by one Davidson per root on the Taylor model of the folded product (DFSpace.model_root, the images of
CC3.images), each checked by an exact product at its own w. Also triples_corrected_cc2: CC2 roots of one spin and
their triples correction in one call."""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import EE_CC3_OMEGA_MAX_ITER
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.CC.cc3 import corrections as triples_correction
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3.model import CC3
from src.SingleReference.CC.ccsd.model import CCSD
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.dfbase.space import EECC3NotConverged
from src.Solvers.diis import make_diis
from src.Solvers.folded_davidson import overlap


def solve_ground_cc3(d):
    """The CC3 ground state on space d (the CCSD residuals plus the images of T3 = -<mu_3|[H^, T2]|0> / D3, built per
    batch), from CCSD, to the cc3 section's ground_conv_tol; returns the correlation energy."""
    num = d.numerics.cc3
    if d.label not in ('ccsd', 'cc3'):
        CCSD(d).ground(start=True)
    t1, t2ab = d.t1, d.t2ab
    diis = make_diis(num, t1.size + t2ab.size, d.log)
    for it in range(num.ground_max_cycle):
        d.set_amplitudes(t1, t2ab, True, 'cc3')
        r1, r2 = d.ground_rows()
        img = d.ground_images()
        r1, r2 = r1 + img['res']['aa'], r2 + img['res']['abab']
        r2 = 0.5 * (r2 + r2.transpose(1, 0, 3, 2))
        res = max(np.max(np.abs(r1)), np.max(np.abs(r2)))
        energy = d.energy()
        d.log(f'cc3 it {it}: E {energy:.12f} max|r| {res:.2e}')
        if res < num.ground_conv_tol:
            return energy
        x = diis.update(np.concatenate([(t1 - r1 / d.d1).ravel(), (t2ab - r2 / d.d2).ravel()]),
                        -np.concatenate([(r1 / d.d1).ravel(), (r2 / d.d2).ravel()]))
        t1, t2ab = x[:t1.size].reshape(d.d1.shape), x[t1.size:].reshape(d.d2.shape)
    flag('ee_cc3_ground_not_converged', f'cc3 ground state not converged in {num.ground_max_cycle} cycles '
         f'(max|r| {res:.2e}); the last iterate is kept', EECC3NotConverged)
    return d.energy()


def solve_cc3(d, starts):
    """CC3 roots on space d from start states [(w, r1, r2)], one Davidson per root on the packed singles + doubles; a
    root that lands on one found before is solved again with the found ones in the subspace. Converged to the cc3
    section's root_residual_tol."""
    res_tol = d.numerics.cc3.root_residual_tol
    diag = d.packed_diagonal()
    found = []
    for w, r1, r2 in starts:
        x0 = d.pack(r1, r2)
        lam, x = _cc3_root(d, w, x0, diag, [], res_tol)
        if any(overlap(x, y) > 0.5 for _, y in found):
            lam, x = _cc3_root(d, w, x0, diag, [y for _, y in found], res_tol)
        found.append((lam, x))
    return [dict(omega=lam, r1=d.unpack(x)[0], r2=d.unpack(x)[1]) for lam, x in found]


def _cc3_root(d, wc, x0, diag, avoid, res_tol):
    """One CC3 root: a Davidson on the Taylor model about wc, checked with an exact product at its own w and solved
    again about it if the residual is above res_tol."""
    model = CC3(d)
    for _ in range(EE_CC3_OMEGA_MAX_ITER):
        w, x = d.model_root(lambda v, wc=wc: model.images(v, wc)[:2], wc, x0, diag, avoid, res_tol)
        r1, r2 = d.unpack(x)
        y1, y2 = model.product(r1, r2, w)
        res = float(lockstep(np.array([np.linalg.norm(d.pack(y1, y2) - w * x) / np.linalg.norm(x)]))[0])
        if res < res_tol:
            return w, x
        wc, x0 = w, x
    flag('ee_cc3_root_not_converged', f'CC3 {d.spin} root at {w:.10f} not converged (exact residual '
         f'{res:.2e}); the last iterate is kept', EECC3NotConverged)
    return w, x


def triples_corrected_cc2(h1, b, eps, no, spin, nstates, ground, t3=True, relax=0, verbose=False, numerics=None):
    """CC2 roots of one spin and their CC3 triples correction at ground-state amplitudes T* = `ground` ('cc2' or
    'ccsd' T1, T2), with (t3=True) the noniterative CC3 T3 of those T1, T2, after `relax` Jacobi steps of the CC2
    doubles in the CCSD-form doubles rows."""
    if ground not in ('cc2', 'ccsd'):
        raise ValueError(f"ground must be 'cc2' or 'ccsd', not {ground!r}")
    d = EESpace(h1, b, eps, no, spin, verbose, numerics=numerics)
    e_cc2 = CC2(d).ground()
    roots = CC2(d).roots(nstates)
    if ground == 'ccsd':
        CCSD(d).ground(triples=t3)
    else:
        d.triples = t3
    for r in roots:
        r.update({f'corrected_{k}': v for k, v in triples_correction.correct(d, r, relax).items()}, e_cc2=e_cc2)
    return roots
