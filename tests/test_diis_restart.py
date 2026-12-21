"""DIIS restart on a failed extrapolation (Solvers.diis.update_or_restart) in the two CC2 ground states.

1. The bordered DIIS matrix recorded at the failure of an hps CC2 ground state (def2-TZVPP;
   error overlaps 1e-16 to 1e-9 against the border of 1) makes scipy eigh raise LinAlgError; update_or_restart then
   returns the plain step and a fresh DIIS and flags 'diis_restarted'.
2. With eigh made to fail once mid-iteration, the CC2 ground state of water by cc2.model.CC2.ground (EESpace) and by
   gradients.cc2.reference.CC2Reference converges to the energy of the run without the failure, and flags the restart.
"""
import pathlib
import warnings

import numpy as np
import pytest
import scipy.linalg
from pyscf import gto, lib, scf

from src.Base.numerical_flags import collecting
from src.Base.numerics.numerics import Numerics
from src.Solvers.diis import update_or_restart

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
RECORDED = pathlib.Path(__file__).parent / 'data' / 'cc2_hps_diis_bordered.npy'
# both runs converge to ground_conv_tol on max|r1|; their energies agree well inside it
TOL = 1e-9


class Recorded:
    """A DIIS whose extrapolation diagonalizes the recorded bordered matrix, as pyscf lib.diis.DIIS.extrapolate does."""

    def update(self, x, error):
        scipy.linalg.eigh(np.load(RECORDED))
        return x + error


def test_the_recorded_matrix_restarts_the_history():
    try:
        scipy.linalg.eigh(np.load(RECORDED))
    except np.linalg.LinAlgError:
        pass
    else:
        pytest.skip('this LAPACK diagonalizes the recorded matrix')
    x, e, fresh = np.arange(3.0), np.ones(3), object()
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        step, diis = update_or_restart(Recorded(), x, e, lambda: fresh, 'test')
    assert step is x and diis is fresh
    assert [f['flag'] for f in flags] == ['diis_restarted']


def failing_once(monkeypatch, at):
    """scipy.linalg.eigh raising LinAlgError on its `at`-th call (pyscf lib.diis and Solvers.diis both call it)."""
    real, calls = scipy.linalg.eigh, [0]

    def eigh(*a, **k):
        calls[0] += 1
        if calls[0] == at:
            raise np.linalg.LinAlgError('Internal Error.')
        return real(*a, **k)
    monkeypatch.setattr(scipy.linalg, 'eigh', eigh)
    return calls


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    return mol, mf


def _model(water):
    from src.SingleReference.CC.cc2.model import CC2
    from src.SingleReference.CC.cc3.space import EESpace
    mol, mf = water
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    d = EESpace(c.T @ mf.get_hcore() @ c, b, mf.mo_energy, no, 'singlet')
    return CC2(d).ground()


def _reference(water):
    from src.gradients.cc2.reference import CC2Reference
    mol, mf = water
    return CC2Reference(mol, mf, 0, 'weigend', Numerics()).ground()


@pytest.mark.parametrize('ground', [_model, _reference], ids=['model', 'reference'])
def test_a_failed_extrapolation_restarts_and_converges(water, ground, monkeypatch):
    plain = ground(water)
    calls = failing_once(monkeypatch, 4)
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        restarted = ground(water)
    assert calls[0] > 4
    assert [f['flag'] for f in flags] == ['diis_restarted']
    assert abs(restarted - plain) < TOL
