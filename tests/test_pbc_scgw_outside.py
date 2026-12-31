"""Converged k-point scGW (`pbc_scgw`) against the molecular scGW of `GW.scgw`, another implementation with its own grids, mu
search and mixing, and against a supercell. All without the q -> 0 head, which neither side has.

* On the integrals of one crystal at Gamma, handed to the molecular cycle as its mean field and its three-index tensor, the two
  codes solve one equation: the converged energy and Fock matrix agree to the tolerance of the cycles.
* H2 alone in a growing box approaches the molecule in the molecular code's own integrals, as one over the volume.
* A 3x1x1 mesh is the Gamma point of the tripled cell, at the fixed point too.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto as mol_gto
from pyscf import scf as mol_scf
from pyscf.pbc import gto, scf
from pyscf.pbc.tools import super_cell

from src.Base.numerics.constants import IR_EPS
from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.scgw import _solve_qp_energy_scgw
from src.SingleReference.Periodic.pbc_gdf_build import FileGDF
from src.SingleReference.Periodic.pbc_scgw import ir_pair, scgw_k

BETA = 300.0
TIGHT = Numerics(pbc_scgw={'beta': BETA, 'energy_tol': 1e-9, 'density_tol': 1e-8})
AUX = 'weigend'


def converged(mf):
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    return mf


def omega_max(mf, nocc):
    eps = np.concatenate([np.ravel(e) for e in np.atleast_2d(mf.mo_energy)])
    return 3.0 * np.abs(eps - 0.5 * (np.sort(eps)[nocc - 1] + np.sort(eps)[nocc])).max()


def test_at_gamma_it_is_the_molecular_code_on_the_same_integrals():
    cell = gto.M(a=np.diag([3.5, 3.5, 3.2]), atom='H 0 0 0; Li 0 0 1.6', basis={'H': 'gth-dzvp', 'Li': 'gth-szv'},
                 pseudo='gth-pade', verbose=0)
    nocc, gamma = cell.nelectron // 2, np.zeros((1, 1), dtype=int)
    mf = converged(scf.RHF(cell, exxdiv=None).density_fit())
    limit = omega_max(mf, nocc)
    B = FileGDF(mf.with_df)(np.zeros((1, 3)), gamma, np.arange(1))[0][0]
    assert np.abs(B.imag).max() < 1e-12
    C = np.asarray(mf.mo_coeff)
    B = np.einsum('mp,Pmn,nq->Ppq', C, B.real, C, optimize=True)
    _, F, _, _, energy = _solve_qp_energy_scgw(mf, cell, nocc, method='RI', auxbasis=AUX, B=B, beta=BETA, omega_max=limit)
    kmf = scf.KRHF(cell, np.zeros((1, 3)), exxdiv=None).density_fit()
    kmf.with_df = mf.with_df
    res = scgw_k(converged(kmf), grid=ir_pair(BETA, limit, IR_EPS), numerics=TIGHT)
    assert res.converged
    fock = C.T @ res.fock[0] @ C
    print(f'E {res.energy:.9f} and {energy:.9f} Ha, E_c {res.e_corr:.6f} Ha, F differs by {np.abs(fock - F).max():.1e} Ha')
    assert res.e_corr < -1e-2
    assert abs(res.energy - energy) < 1e-6 and np.abs(fock - F).max() < 1e-5


def test_a_molecule_in_a_growing_box_is_the_molecule():
    """The interaction between charges in a cube of volume V, with the Madelung constant, is 1/r + 2 pi r^2/(3 V) at small r.
    For a neutral molecule without a dipole the square cancels in the Hartree energy. In the exchange of its one orbital it
    leaves -2 pi <r^2>/(3 V), <r^2> that of both electrons, and in the correlation, between dipoles, a smaller part of the other
    sign. So twice the edge leaves an eighth of the error, and the two boxes together the molecule."""
    atom, basis = 'H 0 0 -0.37; H 0 0 0.37', dict(basis='gth-dzvp', pseudo='gth-pade', verbose=0)
    mol = mol_gto.M(atom=atom, **basis)
    ref = converged(mol_scf.RHF(mol).density_fit(auxbasis=AUX))
    *_, want = _solve_qp_energy_scgw(ref, mol, 1, method='RI', auxbasis=AUX, beta=BETA, omega_max=omega_max(ref, 1))
    spread = np.einsum('mn,nm->', mol.intor('int1e_r2'), ref.make_rdm1())
    errors = []
    for edge in (6.0, 12.0):
        cell = gto.M(a=np.eye(3) * edge, atom=atom, **basis)
        mf = converged(scf.KRHF(cell, cell.make_kpts([1, 1, 1])).density_fit(auxbasis=AUX))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')                 # exxdiv='ewald' without a head, which one k-point cannot have
            res = scgw_k(mf, numerics=TIGHT)
        assert res.converged
        errors.append(res.energy - want)
        exchange, square = mf.e_tot - ref.e_tot, -2.0 * np.pi * spread / (3.0 * cell.vol)
        print(f'box {edge:.0f} Angstrom: E {res.energy:.7f}, molecule {want:.7f}, difference {errors[-1]:.2e} Ha; '
              f'Hartree-Fock {exchange:.2e}, from <r^2> {square:.2e} Ha')
    limit = (8.0 * errors[1] - errors[0]) / 7.0
    print(f'ratio of the errors {errors[0] / errors[1]:.2f}, left at infinite volume {limit:.1e} Ha')
    assert abs(want - ref.e_tot) > 1e-2
    assert abs(exchange - square) < 0.1 * abs(square)                   # in the larger box
    assert abs(limit) < 1e-4 and abs(errors[0] / errors[1] - 8.0) < 0.8


def test_the_fixed_point_folds_onto_the_supercell():
    prim = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575', basis='gth-szv',
                 pseudo='gth-pade', verbose=0)
    energies, levels = [], []
    for cell, mesh in ((prim, [3, 1, 1]), (super_cell(prim, [3, 1, 1]), [1, 1, 1])):
        mf = converged(scf.KRHF(cell, cell.make_kpts(mesh), exxdiv=None).density_fit())
        res = scgw_k(mf, grid=ir_pair(BETA, 6.0, IR_EPS), numerics=TIGHT)
        assert res.converged
        energies.append(res.energy * len(mf.kpts) / 3)
        levels.append(np.sort(np.concatenate([np.linalg.eigvals(np.linalg.solve(s, f)).real
                                              for s, f in zip(res.ovlp, res.fock)])))
    print(f'E per cell {energies[0]:.9f} and {energies[1]:.9f} Ha, F {np.abs(levels[0] - levels[1]).max():.1e} Ha')
    assert abs(energies[0] - energies[1]) < 1e-6 and np.abs(levels[0] - levels[1]).max() < 1e-5


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
