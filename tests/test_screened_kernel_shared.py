"""The singlet and the triplet BSE solve of one geometry read one screened grid
kernel Zt = D W D^T, formed once (`block_actions.ScreenedKernel`).

The kernel of the two spins differs in the Hartree term alone, so an action
handed the rows another action formed is the action that forms its own:

  * two actions, singlet and triplet, on one `ScreenedKernel`: one build, and
    the outputs of two separate actions, serially and at 3 simulated ranks, on
    replicated and on sliced factors, full BSE and Tamm-Dancoff (made-up
    factors, no molecule);
  * another W, or another factor, on the same object is formed again;
  * a manifold of singlet and triplet states (water/cc-pVDZ Hartree-Fock, G1
    grid, the Davidson route) builds one per geometry where it built one per
    spin, its roots and vectors the same numbers; and holds none afterwards.

Run: python -m pytest tests/test_screened_kernel_shared.py
"""
import gc
import warnings
import weakref

import numpy as np
import pytest
from pyscf import gto

from src.Base.factorization.sliced_factors import SlicedFactors
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.LinearResponse import block_actions
from src.SingleReference.LinearResponse.block_actions import (
    ScreenedKernel, isdf_block_action)
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.state_manifold import StateManifold
from tests.blas_bar import assert_same, same_solution
from tests.isdf_test_grid import g1_numerics
from tests.molecules import WATER_ROUNDED
from tests.reference_scf import rhf_tight_default_cycles

NPTS, NMO, NAUX, NOCC = 60, 12, 25, 4
SPINS = ('singlet', 'triplet')


@pytest.fixture
def builds(monkeypatch):
    """One entry per build of the kernel's rows, on any rank."""
    made, build = [], block_actions._screened_rows

    def counted(*args, **kwargs):
        made.append(1)
        return build(*args, **kwargs)

    monkeypatch.setattr(block_actions, '_screened_rows', counted)
    return made


def made_up():
    """(eps, X_mo, D, W_aux, trial vectors) of no molecule."""
    rng = np.random.default_rng(3)
    W = rng.normal(size=(NAUX, NAUX))
    eps = np.concatenate([-1.0 - rng.random(NOCC),
                          0.2 + rng.random(NMO - NOCC)])
    return (np.sort(eps), rng.normal(size=(NPTS, NMO)),
            rng.normal(size=(NPTS, NAUX)), 0.5 * (W + W.T),
            rng.normal(size=(3, NOCC, NMO - NOCC)))


def outputs(comm, sliced, tda, kernel):
    """[(A z, B z)] per spin on this rank."""
    eps, X, D, W, z = made_up()
    factors = (SlicedFactors.from_whole((X, D, X, np.zeros((NPTS, 3))), comm)
               if sliced else (X, D))
    lr = LinearResponseSolver(eps, spin_mode='restricted')
    out = []
    for spin in SPINS:
        apply_ab, _ = isdf_block_action(lr, NOCC, True, W, factors, spin=spin,
                                        comm=comm, tda=tda, kernel=kernel)
        out.append(apply_ab(z.copy()))
    return out


@pytest.mark.parametrize('tda', (False, True))
@pytest.mark.parametrize('size, sliced', ((1, False), (3, False), (3, True)))
def test_two_actions_on_one_kernel_are_two_separate_ones(builds, size, sliced,
                                                         tda):
    shared = run_simulated(
        lambda comm: outputs(comm, sliced, tda, ScreenedKernel()), size)
    assert len(builds) == size
    apart = run_simulated(lambda comm: outputs(comm, sliced, tda, None), size)
    assert len(builds) == size + 2 * size
    for mine, own in zip(shared, apart):
        for spin, (A, B), (A0, B0) in zip(SPINS, mine, own):
            assert np.abs(A0).max() > 0.0
            assert_same(A, A0, label=f'A z, {spin}')
            assert (B is None) == tda
            if not tda:
                assert_same(B, B0, label=f'B z, {spin}')
    assert np.abs(shared[0][0][0] - shared[0][1][0]).max() > 1e-3


def test_another_interaction_or_factor_is_formed_again(builds):
    _, _, D, W, _ = made_up()
    kernel = ScreenedKernel()
    first = kernel.rows(D, D, W, None)
    assert kernel.rows(D, D, W, None) is first and len(builds) == 1
    other = kernel.rows(D, D, 2.0 * W, None)
    assert len(builds) == 2
    np.testing.assert_allclose(other, 2.0 * first, rtol=1e-12)
    D2 = D[::-1].copy()
    np.testing.assert_allclose(kernel.rows(D2, D2, 2.0 * W, None),
                               other[::-1, ::-1], rtol=1e-10, atol=1e-10)
    assert len(builds) == 3


@pytest.mark.parametrize('tda', (False, True))
def test_a_manifold_of_both_spins_builds_one(builds, monkeypatch, tda):
    warnings.simplefilter('ignore')
    mol = gto.M(atom=WATER_ROUNDED, basis='cc-pvdz', verbose=0)
    mf = rhf_tight_default_cycles(mol)
    held = []
    rows = ScreenedKernel.rows

    def seen(self, *args):
        out = rows(self, *args)
        held.append(weakref.ref(out))
        return out

    def spectra():
        chain = ExcitedStateChain(
            mol, rhf_tight_default_cycles, mf=mf, bse_tda=tda,
            numerics=g1_numerics(mol, Numerics(bse={'solver': 'davidson',
                                                    'nroots': 4})))
        ev = StateManifold(chain, states=(('singlet', 0), ('singlet', 1),
                                          ('triplet', 0))).evaluate(mol)
        return chain, ev, {spin: tuple(ev.spectrum[spin]) for spin in SPINS}

    monkeypatch.setattr(ScreenedKernel, 'rows', seen)
    chain, ev, one = spectra()
    assert len(builds) == 1 and len(held) == 2
    # the chain and the evaluation are kept, the kernel is not
    gc.collect()
    assert ev.spectrum and all(ref() is None for ref in held)
    # each action on a kernel of its own
    monkeypatch.setattr(ScreenedKernel, 'rows',
                        lambda self, *args: rows(ScreenedKernel(), *args))
    two = spectra()[2]
    assert len(builds) == 3
    for spin in SPINS:
        assert same_solution(one[spin], two[spin]), spin
