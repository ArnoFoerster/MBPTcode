"""The metric factor of a density fit is chosen from the metric's spectrum.

pyscf takes the Cholesky factor unless the factorization fails, and whether
it fails on eigenvalues near round-off depends on the BLAS: one machine
whitens directions another drops. Here the choice is the eigen-replacement
wherever an eigenvalue lies below LINEAR_DEP_THR, on every machine.

  the planted set   water 6-31G with an even-tempered fitting set that carries
                    one s exponent twice, 0.1% apart: three metric eigenvalues
                    near 1e-8, far above round-off, so Cholesky succeeds on
                    every BLAS, and the factor is still the eigen-replacement.
  the serial SCF    `distributed_mean_field` without ranks fits on that factor
                    (pyscf's own build would take Cholesky), HF and a
                    range-separated hybrid, whose attenuated twin does too.
  under ranks       `rank0_metric_factor` over simulated ranks makes the same
                    choice and the same factor as one process.

Run as a script, this file hands itself to pytest and exits with its verdict.
"""
import sys

import numpy as np
import pytest
import scipy.linalg
from pyscf import df, dft, gto, scf
from pyscf.df.incore import LINEAR_DEP_THR

from src.Base.factorization.distributed_df import (distributed_mean_field, metric_factor,
                                                   metric_mode, rank0_metric_factor)
from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.molecules import WATER_ROUNDED_LOW

_SET = [[0, [28.0, 1.0]], [0, [7.0, 1.0]], [0, [1.75, 1.0]], [0, [1.75 * 1.001, 1.0]],
        [0, [0.44, 1.0]], [1, [4.0, 1.0]], [1, [1.0, 1.0]], [2, [1.2, 1.0]]]
PLANTED = {'O': _SET, 'H': _SET}


def water():
    return gto.M(atom=WATER_ROUNDED_LOW, basis='6-31g', verbose=0)


def planted_metric(mol):
    auxmol = df.addons.make_auxmol(mol, PLANTED)
    return auxmol, auxmol.intor('int2c2e', hermi=1)


def below_cut(j2c):
    return int(np.sum(scipy.linalg.eigvalsh(j2c) < LINEAR_DEP_THR))


def test_the_planted_metric_takes_the_eigen_replacement_though_cholesky_succeeds():
    mol = water()
    auxmol, j2c = planted_metric(mol)
    scipy.linalg.cholesky(j2c, lower=True)       # pyscf's choice would be 'cd'
    assert below_cut(j2c) == 3
    assert metric_mode(j2c) == 'eig'
    low, mode = metric_factor(mol, auxmol)
    assert mode == 'eig' and low.shape[0] == j2c.shape[0] - 3
    regular = df.addons.make_auxmol(mol, 'cc-pvdz-jkfit')
    assert metric_mode(regular.intor('int2c2e', hermi=1)) == 'cd'


@pytest.mark.parametrize('xc', ['hf', 'camb3lyp'])
def test_the_serial_scf_fits_on_the_spectrums_factor(xc):
    mol = water()
    _, j2c = planted_metric(mol)
    mf = (scf.RHF(mol) if xc == 'hf' else dft.RKS(mol, xc=xc)).density_fit(auxbasis=PLANTED)
    mf.conv_tol, mf.conv_tol_grad = 1e-10, 1e-7
    distributed_mean_field(mf)
    assert mf.converged
    assert mf.with_df._cderi.shape[0] == j2c.shape[0] - 3
    if xc != 'hf':
        (rsh_df,) = mf.with_df._rsh_df.values()
        auxmol = rsh_df.auxmol
        omega = mf._numint.rsh_and_hybrid_coeff(xc)[0]
        with auxmol.with_range_coulomb(omega):
            lr = auxmol.intor('int2c2e', hermi=1)
        assert rsh_df._cderi.shape[0] == lr.shape[0] - below_cut(lr)


def test_ranks_take_rank0s_spectrum_choice():
    mol = water()
    auxmol, j2c = planted_metric(mol)
    serial, mode = metric_factor(mol, auxmol)

    def one_rank(comm):
        return rank0_metric_factor(mol, auxmol, comm)

    for low, got in run_simulated(one_rank, 3):
        assert got == mode == 'eig'
        assert np.array_equal(low, serial)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
