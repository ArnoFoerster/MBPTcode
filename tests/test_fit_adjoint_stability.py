"""The whole fit's adjoint carries the last bits of its seeds no further than
the row fit's.

`isdf_derivatives.fit_adjoint` forms the Gram matrix's adjoint in the
low-rank form G_bar = -B^T A_bar from its two single solves, as the row fit's
adjoint does (G_bar = -W Z^T, `isdf_fit_adjoint.fit_rows_adjoints`). On
water/cc-pVDZ RHF, the BSE@GW excitation force of a sliced Davidson chain:
the four Casida-level seeds at its reverse call, every element moved one ulp
up or down by `ULP_DRAWS` fixed draws, are folded through the chain's own
fold on its own forward (which, unmoved, give the force to a few
ulp), and
the force moves at most `FIT_ADJOINT_ULP_RESPONSE_MAX`, on the whole fit and
on the row fit alike (6.5e-13 to 1.0e-12 and 2.7e-13 to 5.2e-13 Ha/Bohr).
pyscf's OpenMP is held to one thread, so every number here repeats bit for
bit. The form G_bar = -G^-1 (A^T B_bar) G^-1 by two more solves
(`two_solve_fit_adjoint`) moves the force about 1e4 times further and fails
the gate.
"""
import sys

import numpy as np
import pytest
import scipy.linalg
from pyscf import gto

from src.Base.factorization.separable_ri import fit_settings
from src.Base.numerics.constants import (FIT_ADJOINT_ULP_RESPONSE_MAX,
                                         FIT_CHOLESKY_BLOCK)
from src.Base.numerics.numerics import numerics_of
from src.gradients import isdf_derivatives
from src.gradients.gwbse.excited_state import ExcitedStateChain
from tests.test_chain_sliced_factors import BASIS, H2O, chain_scf
from tests.isdf_test_grid import g1_numerics, duchemin_blase
from tests.pins import RECORDING_BLAS, assert_same, blas_identity
from tests.threads_helper import pyscf_one_thread  # noqa: F401  (fixture)

#: Fixed draws of the one-ulp seed changes.
ULP_DRAWS = (3, 5, 7)
#: The row fit's tile edge: water's 444 points in 7 tiles.
ROW_FIT_BLOCK = 64


def two_solve_fit_adjoint(D, F, M_bar, numerics=None):
    """`fit_adjoint` with G_bar = -G^-1 (A^T B_bar) G^-1 by two more Cholesky
    solves on (nk, nk) arrays: the same quantity in the two-solve form."""
    regularization, = fit_settings(numerics, 'regularization')
    s = np.sqrt(np.einsum('kr,kr->k', D, D))
    s = np.where(s == 0.0, 1.0, s)
    d = 1.0 / s
    Dt = D * d[:, None]
    G = Dt @ Dt.T
    G[np.diag_indices_from(G)] += regularization
    cho = scipy.linalg.cho_factor(G, lower=True)
    A = F @ Dt.T
    B = scipy.linalg.cho_solve(cho, A.T).T
    B_bar = M_bar * d[None, :]
    d_bar = np.einsum('bk,bk->k', M_bar, B)
    A_bar = scipy.linalg.cho_solve(cho, B_bar.T).T
    Y = scipy.linalg.cho_solve(cho, A.T @ B_bar)
    G_bar = -scipy.linalg.cho_solve(cho, Y.T).T
    F_bar = A_bar @ Dt
    Dt_bar = (G_bar + G_bar.T) @ Dt + A_bar.T @ F
    d_bar = d_bar + np.einsum('kr,kr->k', Dt_bar, D)
    s_bar = -d_bar * d ** 2
    D_bar = Dt_bar * d[:, None]
    c = s_bar / s
    for r0 in range(0, len(c), FIT_CHOLESKY_BLOCK):
        r1 = r0 + FIT_CHOLESKY_BLOCK
        D_bar[r0:r1] += c[r0:r1, None] * D[r0:r1]
    return D_bar, F_bar


def ulp_responses(refold=True, **fit):
    """(the force, [max |force moved| per draw]) of the water chain on the
    fit `fit` names, its seeds moved one ulp per element. refold: whether the
    unmoved seeds, folded again, are gated against the force first."""
    mol = gto.M(atom=H2O, basis=BASIS, verbose=0)
    chain = ExcitedStateChain(
        mol, chain_scf, mf=chain_scf(mol),
        numerics=duchemin_blase(g1_numerics(mol, numerics_of({'solver': 'davidson', 'sliced': True, **fit}))))
    rec = {}
    seeds_of = chain.follower.casida_seeds

    def probed(shared, solution, n, m=None):
        out = seeds_of(shared, solution, n, m)
        rec.update(shared=shared,
                   seeds=tuple(np.array(a, copy=True) for a in out))
        return out

    chain.follower.casida_seeds = probed
    g = np.asarray(chain.excitation_gradient()[0])

    def fold(seeds):
        return np.asarray(chain.reverse.fold_to_nuclei(
            rec['shared'], *[np.array(a, copy=True) for a in seeds])[0])

    if refold:
        assert_same(fold(rec['seeds']), g, quantity='gradient',
                    label='the unmoved seeds refolded')
    eps = np.finfo(float).eps
    moved = []
    for draw in ULP_DRAWS:
        rng = np.random.default_rng(draw)
        seeds = [a * (1 + eps * rng.choice((-1.0, 1.0), a.shape))
                 for a in rec['seeds']]
        moved.append(float(np.abs(fold(seeds) - g).max()))
    return g, moved


def test_one_ulp_seeds_move_the_force_by_a_last_bit(pyscf_one_thread):
    """The whole fit and the row fit: one-ulp seed changes move the force at
    most FIT_ADJOINT_ULP_RESPONSE_MAX."""
    g_whole, whole = ulp_responses()
    g_rows, rows = ulp_responses(fit='rows', fit_block=ROW_FIT_BLOCK)
    print(f'[info] |F| {np.abs(g_whole).max():.4f} Ha/Bohr; one-ulp seeds '
          f'move it {max(whole):.2e} on the whole fit, {max(rows):.2e} on '
          f'the row fit: {max(whole) / FIT_ADJOINT_ULP_RESPONSE_MAX:.4f} and '
          f'{max(rows) / FIT_ADJOINT_ULP_RESPONSE_MAX:.4f} of '
          f'{FIT_ADJOINT_ULP_RESPONSE_MAX:.0e}; the two realizations of the '
          f'one estimator {np.abs(g_whole - g_rows).max():.2e} apart')
    assert max(whole) <= FIT_ADJOINT_ULP_RESPONSE_MAX, whole
    assert max(rows) <= FIT_ADJOINT_ULP_RESPONSE_MAX, rows


def test_the_two_solve_form_fails_the_gate(pyscf_one_thread, monkeypatch):
    """The same gate with the whole fit's G_bar by two more solves fails.

    The refold check runs on the recording BLAS only: under another BLAS the
    refold and the forward differ in their last bits, which this form carries
    to the force by its own one-ulp response (about 1e-8 Ha/Bohr, measured
    2.4e-8 on OpenBLAS), at the gradient class bar; the refold of the fold
    itself is gated by the stable form above."""
    monkeypatch.setattr(isdf_derivatives, 'fit_adjoint',
                        two_solve_fit_adjoint)
    _, moved = ulp_responses(refold=blas_identity() == RECORDING_BLAS)
    print(f'[info] the two-solve form: one-ulp seeds move the force '
          f'{min(moved):.2e} to {max(moved):.2e} Ha/Bohr, '
          f'{max(moved) / FIT_ADJOINT_ULP_RESPONSE_MAX:.0f} x '
          f'{FIT_ADJOINT_ULP_RESPONSE_MAX:.0e}')
    assert max(moved) > FIT_ADJOINT_ULP_RESPONSE_MAX


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
