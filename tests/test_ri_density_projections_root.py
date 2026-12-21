"""The RI projections of the orbital-density check reach rank 0 alone
(`separable_ri._ri_density_projections`): each rank makes its auxiliary
blocks' rows and sends them to rank 0, which holds the whole (naux, n) and
returns it, every other rank None; rank 0's array is the one-process array
bit for bit (each row made on one rank, verbatim), on 2 and
3 simulated ranks. The residuals themselves stay rank-identical
(`tests/test_density_residual_solve_mpi.py`).

Water/cc-pVDZ, the -ri auxiliary set, the overlap eigenfunctions, small
three-centre blocks so every rank owns several.

Run: python -m pytest tests/test_ri_density_projections_root.py
"""
import numpy as np
import pytest
from pyscf import df, gto

from src.Base.factorization import separable_ri
from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.molecules import WATER

#: bytes of a three-centre block: water's 84 -ri functions in a dozen blocks
SMALL_BLOCK_BYTES = 8 * 24 * 24 * 7


@pytest.mark.parametrize('size', [2, 3])
def test_projections_reach_rank_zero_alone(size, monkeypatch):
    monkeypatch.setattr(separable_ri, 'THREE_CENTER_BLOCK_BYTES',
                        SMALL_BLOCK_BYTES)
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    auxmol = df.make_auxmol(mol, 'cc-pvdz-ri')
    w, U = np.linalg.eigh(mol.intor('int1e_ovlp'))
    orbitals = U / np.sqrt(w)
    serial = separable_ri._ri_density_projections(mol, auxmol, orbitals)
    assert serial.shape == (auxmol.nao_nr(), orbitals.shape[1])

    def one(comm):
        return separable_ri._ri_density_projections(mol, auxmol, orbitals,
                                                    comm)
    results = run_simulated(one, size)
    np.testing.assert_array_equal(results[0], serial)
    assert all(r is None for r in results[1:])
