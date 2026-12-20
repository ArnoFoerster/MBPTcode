"""CCSD on a DF space (dfbase.space.DFSpace): the ground state, the CCSD-form Jacobian (the CC3 Jacobian's singles +
doubles rows without T3, A0), its diagonal and the EOM-CCSD roots (the triples correction of its states, CCSDR(3) and
T(CCSD) on CC2 states, is cc3.corrections, called by the driver). The residual and the rows come from the space's RI-CCSD kernel (ccsd.kernel.CCSDKernel:
ground, right and left, each with an optional output range for the multilevel model), equal to the pdaggerq term lists
to round-off (tests/test_ccsd_kernel.py). TERMS: those term lists of the DF singles and doubles (the energy, and the
oracle of the kernel), merged."""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.CC.ccsd.generated.ee_cc_sd_terms import TERMS as GENERATED
from src.SingleReference.CC.dfbase.hamiltonian import merged_terms
from src.SingleReference.CC.dfbase.space import EECC3NotConverged
from src.Solvers.diis import make_diis
from src.Solvers.folded_davidson import overlap

TERMS = merged_terms(GENERATED)


class CCSD:
    """The CCSD model on a DF space: ground(), product(x) (packed A0 x), diagonal() and roots() (EOM-CCSD)."""
    name = 'ccsd'

    def __init__(self, space):
        self.space = space

    def ground(self, triples=False, start=False):
        """The CCSD ground state (Jacobi steps on D1, D2 + DIIS) from zero amplitudes, converged to the cc3 section's
        ground_conv_tol, or for start=True (the CCSD start of CC3) to at most its ground_start_tol; triples=True
        marks the noniterative CC3 T3 of the converged T1, T2 for the triples correction. Returns the correlation
        energy."""
        d = self.space
        num = d.numerics.cc3
        conv_tol = max(num.ground_conv_tol, num.ground_start_tol) if start else num.ground_conv_tol
        t1, t2ab = np.zeros_like(d.d1), np.zeros((d.nv, d.nv, d.no, d.no))
        # the 2 x diis_space amplitude-sized vectors in host memory, or in a file past what the host has free
        diis = make_diis(num, t1.size + t2ab.size, d.log)
        for it in range(num.ground_max_cycle):
            d.set_amplitudes(t1, t2ab, triples, 'ccsd')
            r1, r2 = d.ground_rows()
            r2 = 0.5 * (r2 + r2.transpose(1, 0, 3, 2))
            res = max(np.max(np.abs(r1)), np.max(np.abs(r2)))
            energy = d.energy()
            d.log(f'ccsd it {it}: E {energy:.12f} max|r| {res:.2e}')
            if res < conv_tol:
                return energy
            x = diis.update(np.concatenate([(t1 - r1 / d.d1).ravel(), (t2ab - r2 / d.d2).ravel()]),
                            -np.concatenate([(r1 / d.d1).ravel(), (r2 / d.d2).ravel()]))
            t1, t2ab = x[:t1.size].reshape(d.d1.shape), x[t1.size:].reshape(d.d2.shape)
        flag('ee_cc3_ground_not_converged', f'ccsd ground state not converged in {num.ground_max_cycle} cycles '
             f'(max|r| {res:.2e}); the last iterate is kept', EECC3NotConverged)
        return d.energy()

    def product(self, x, omega=None, side='right'):
        """Packed A0 x (right) or x A0 (left) at the space's current amplitudes; A0 does not depend on omega."""
        d = self.space
        rows = d.right_sd if side == 'right' else d.left_sd
        return d.pack(*rows(*d.unpack(x)))

    def diagonal(self):
        """The orbital-energy differences of the packed singles + doubles."""
        return self.space.packed_diagonal()

    def roots(self, starts):
        """EOM-CCSD roots at the current (CCSD) amplitudes from start states [(w, r1, r2)]: right and left vectors,
        <L|R> = 1, the left one started from the right one; a root that lands on one found before is solved again
        with the found ones in the subspace, to the cc3 section's root_residual_tol; left and right pair within its
        degeneracy."""
        d = self.space
        num = d.numerics.cc3
        res_tol = num.root_residual_tol
        diag = self.diagonal()

        def right(v):
            return lockstep((self.product(v), []))

        def left(v):
            return lockstep((self.product(v, side='left'), []))
        found, roots = [], []
        for w, r1, r2 in starts:
            x0 = d.pack(r1, r2)
            lam, x = d.model_root(right, w, x0, diag, [], res_tol)
            if any(overlap(x, y) > 0.5 for _, y in found):
                d.log(f'EOM-CCSD {d.spin}: root from w {w:.6f} fell onto an earlier root; solved with deflation')
                lam, x = d.model_root(right, w, x0, diag, [y for _, y in found], res_tol)
            found.append((lam, x))
            lam_l, y = d.model_root(left, lam, x, diag, [], res_tol)
            if abs(lam_l - lam) > num.degeneracy:
                flag('ee_cc3_left_right_unpaired', f'EOM-CCSD {d.spin}: left root {lam_l:.10f} does not pair with '
                     f'right {lam:.10f}; the right frequency is kept', EECC3NotConverged)
            r1, r2 = d.unpack(x)
            l1, l2 = d.unpack(y)
            norm = d.dot((l1, l2), (r1, r2))
            roots.append(dict(omega=lam, r1=r1, r2=r2, l1=l1 / norm, l2=[z / norm for z in l2]))
            d.log(f'EOM-CCSD {d.spin}: root {lam:.10f}')
        return roots
