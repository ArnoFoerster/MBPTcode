"""The semicanonical reference is built with the mean field's own J and K.

`semicanonicalize_restricted` diagonalizes F[gamma] = h + J - K/2 in the
occupied and the virtual block. Built with the mean field's own integrals
(`hartree_fock_operator`), the occupied-virtual block f_ov of a converged
density-fitted Hartree-Fock water vanishes to its SCF tolerance (with
four-centre integrals on the fitted density it was 1e-4 Ha, the fitting
error), and on a density-fitted PBE water f_ov is the rotated ov block of the
mean field's own Sigma_x - v_xc, the operator every GW route's static term
reads.

Run: python tests/test_semicanonical_mean_field_jk.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.SingleReference.DensityMatrix.density_matrix import semicanonicalize_restricted
from src.SingleReference.common.mean_field_operators import (hartree_fock_operator,
                                                              mean_field_static_operator)
from tests.molecules import WATER_AT_ORIGIN

#: the SCF tolerance of the references below sets the floor of both checks
BAR = 1e-6


def _mol():
    return gto.M(atom=WATER_AT_ORIGIN, basis='cc-pvdz', verbose=0)


def test_hartree_fock_reference_has_no_ov_block():
    hf = scf.RHF(_mol()).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)
    _, eps, f_ov, _, _ = semicanonicalize_restricted(hf)
    assert np.abs(f_ov).max() < BAR
    assert np.abs(eps - hf.mo_energy).max() < BAR


def test_kohn_sham_ov_block_is_the_static_operator():
    ks = dft.RKS(_mol(), xc='pbe').density_fit(auxbasis='cc-pvdz-ri')
    ks.grids.level = 4
    ks.run(conv_tol=1e-10)
    nocc = ks.mol.nelectron // 2
    C, _, f_ov, _, _ = semicanonicalize_restricted(ks)
    static = C.T @ mean_field_static_operator(ks) @ C
    assert np.abs(f_ov).max() > 1e-2
    assert np.abs(f_ov - static[:nocc, nocc:]).max() < BAR
    F = C.T @ hartree_fock_operator(ks) @ C
    assert np.abs(F[:nocc, nocc:] - f_ov).max() < 1e-12


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
