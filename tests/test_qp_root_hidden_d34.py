"""Formaldehyde in toluene: explicit orbital 13 keeps its quasiparticle
across the cell where a pole of Sigma hid it.

Formaldehyde/cc-pVDZ (C 0.1 Bohr out of plane), PBE0 with a DF mean field,
in toluene (`SolventScreening`), the lowest singlet, BSE TDA (dense),
residues 'sop', explicit set 4-17, ISDF G1 factors. Orbital 13 is a virtual
on the explicit-residue route, Z 0.559 at the reference. With O moved along
+z, between +4e-5 and +5e-5 Bohr its quasiparticle (0.5933 Ha) and a
satellite (0.5956 Ha, Z 0.13) fall into one 6.7 mHa scan cell. The scan
bracketed only the satellite, the followed root landed on it, and the
singlet stepped by 8.4e-8 Ha with no flag raised. Found again
(`SampledEquation._hidden_beside`), the quasiparticle is kept at every
geometry, and the energy along the scan has no step.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.numerics.constants import (QP_WINDOW_Z_MIN,
                                         SCF_DIFFERENTIABLE_CONV_TOL,
                                         SCF_DIFFERENTIABLE_GRAD_TOL)
from src.Base.numerics.numerics import Numerics
from src.environments.solvent_screening import SolventScreening
from src.gradients.gwbse.excited_state import ExcitedStateChain
from tests.isdf_test_grid import g1_numerics

FORMALDEHYDE = 'O 0 0 1.205; C 0.053 0 0; H 0 0.943 -0.587; H 0 -0.943 -0.587'
ORBITAL = 13
#: Bohr along O +z: the step lay between the last two
STEPS = (3e-5, 4e-5, 5e-5)
#: Ha: the second difference of the scan, against the 8.4e-8 step it had
SMOOTH = 1e-9


def factory(mol):
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol = SCF_DIFFERENTIABLE_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    return mf


def displaced(mol, h):
    out = mol.copy()
    coords = out.atom_coords().copy()
    coords[0, 2] += h
    out.set_geom_(coords, unit='Bohr')
    out.build(False, False)
    return out


@pytest.fixture(scope='module')
def scanned():
    warnings.simplefilter('ignore')
    mol = gto.M(atom=FORMALDEHYDE, basis='cc-pvdz', verbose=0)
    numerics = Numerics(qp=dict(window=list(range(4, 18)), residue_route='sop',
                                hamiltonian=False, switch=None),
                        bse={'solver': 'dense'})
    chain = ExcitedStateChain(mol, factory, mf=factory(mol),
                              environment=SolventScreening(mol, solvent='toluene'),
                              numerics=g1_numerics(mol, numerics))
    chain.excitation(mol)
    out = []
    for h in STEPS:
        e = chain.excitation(displaced(mol, h))
        d = chain.qp_diagnostics
        out.append((e, d['routes'][ORBITAL], d['z'][ORBITAL]))
    return out


def test_orbital_13_stays_on_its_quasiparticle(scanned):
    for e, route, z in scanned:
        assert route == 'explicit'
        assert z > QP_WINDOW_Z_MIN, z


def test_the_scan_has_no_step(scanned):
    (e3, _, _), (e4, _, _), (e5, _, _) = scanned
    assert abs(e5 - 2 * e4 + e3) < SMOOTH, e5 - 2 * e4 + e3
