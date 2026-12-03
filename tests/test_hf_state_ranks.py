"""The mean-field state model of the solvation loop over ranks
(src.gradients.state_models.HFState under simulated ranks).

  1. Each call's SCF in the external field is divided over the ranks
     (`distributed_mean_field`): on two ranks every rank holds rank 0's
     energy and density, and they are the serial call's within the
     distributed SCF's own re-association (energy 1e-9 Ha, density 1e-6),
     on a density-fitted mean field (DF-RHF) and on ISDF-K (PBE0, the
     AO-product fit on 250 pivoted points from the G1 parent); serially the
     call is the mean field's own kernel on the scaled DIIS the model
     installs (`install_scaled_diis`), to SERIAL_TOL.
  2. The slices are built once per geometry: a second HFState of the same
     factory at the same nuclei converges on the first one's, and an HFState
     at other nuclei releases them before it builds its own.
  3. Along one surface (`SurfaceFrames`) an ISDF-K fit is placed on the
     frames and pivoted points of the surface's first SCF: a later geometry
     takes them over instead of pivoting again, serially and over ranks
     (the same energies within 1e-9 Ha).

Water C1 cc-pVDZ, a fixed external operator (a field along z).

Run: python -m pytest tests/test_hf_state_ranks.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.factorization.distributed_isdf_jk import DistributedISDFJK
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.scaled_diis import install_scaled_diis
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients import state_models
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.gradients.state_models import HFState, SurfaceFrames

ATOMS = 'O 0.02 -0.01 0.1173; H 0 0.7572 -0.4692; H 0.03 -0.7472 -0.4792'
#: the second geometry: H(1) moved by 0.02 Bohr along x
MOVED = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.0, 0.0]])
NUMERICS = Numerics(isdf={'test_set': 'ao_products', 'pivot_points': 250},
                    scf={'grid_level': 'G1'})
ENERGY_TOL = 1e-9   # Ha: distributed against serial
#: Ha: the serial call against the mean field's own kernel. Not bit for bit
#: on Linux: pyscf sizes its density-fitted J/K blocks from max_memory less
#: the memory the process holds at that moment (`lib.current_memory`, read
#: from /proc on Linux, 0 elsewhere), so two solves in one process sum in
#: other blocks; measured 3e-14 and 6e-14 Ha apart (Linux, AMD Genoa).
SERIAL_TOL = 1e-11
DENSITY_TOL = 1e-6


def molecule(shift=None):
    mol = gto.M(atom=ATOMS, basis='cc-pvdz', verbose=0)
    if shift is not None:
        mol = mol.set_geom_(mol.atom_coords() + shift, unit='Bohr',
                            inplace=False)
    return mol


def make_df(mol):
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
    return mf


def make_isdf(mol):
    mf = isdf_jk_with_force(dft.RKS(mol, xc='pbe0'), auxbasis='cc-pvdz-ri',
                            numerics=NUMERICS)
    mf.grids.level = 3
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
    return mf


FACTORIES = {'df': make_df, 'isdf': make_isdf}


def field(mol):
    return 0.01 * mol.intor('int1e_r')[2]


def released(handles):
    """Whether a J/K handle gave its slice back."""
    jk = handles[0]
    if isinstance(jk, DistributedISDFJK):
        return jk.MT is None
    return jk._cderi is None


@pytest.mark.parametrize('route', ['df', 'isdf'])
def test_the_scf_over_ranks_is_the_serial_one(route):
    warnings.simplefilter('ignore')
    make = FACTORIES[route]
    mol = molecule()
    serial = HFState(mol, make)(field(mol), 0.0)
    plain = make(mol)
    h1 = plain.get_hcore() + field(mol)
    plain.get_hcore = lambda *a, **k: h1
    install_scaled_diis(plain)
    plain.kernel()
    assert abs(serial.energy - plain.e_tot) < SERIAL_TOL

    def one(comm):
        m = molecule()
        state = HFState(m, make)
        r = state(field(m), 0.0)
        out = (r.energy, np.array(r.dm_eff))
        twin = HFState(m, make)
        twin(field(m), 0.0)
        shared = twin.mf._distributed is state.mf._distributed
        handles = state.mf._distributed
        m2 = molecule(MOVED)
        moved = HFState(m2, make)
        moved(field(m2), 0.0)
        gone = released(handles)
        held = state_models._SLICES.held[1] is moved.mf
        state_models._SLICES.held = None
        return out, shared, gone, held

    results = run_simulated(one, 2)
    (e0, d0), _, _, _ = results[0]
    for (e, d), shared, gone, held in results:
        assert e == e0 and np.array_equal(d, d0)
        assert shared and gone and held
    assert abs(e0 - serial.energy) < ENERGY_TOL
    assert np.abs(d0 - serial.dm_eff).max() < DENSITY_TOL


def test_one_surface_keeps_its_first_frames():
    warnings.simplefilter('ignore')
    mol, mol2 = molecule(), molecule(MOVED)
    frames = SurfaceFrames()
    first = HFState(mol, make_isdf, frames)
    e1 = first(field(mol), 0.0).energy
    assert frames.captured and frames.frames is not None
    assert frames.frames.selection is not None
    assert first.mf.with_df.frozen_frames is frames.frames
    second = HFState(mol2, make_isdf, frames)
    e2 = second(field(mol2), 0.0).energy
    assert second.mf.with_df.frozen_frames is frames.frames
    assert second.mf.with_df.selection is frames.frames.selection

    def one(comm):
        held = SurfaceFrames()
        m, m2 = molecule(), molecule(MOVED)
        a = HFState(m, make_isdf, held)(field(m), 0.0).energy
        b = HFState(m2, make_isdf, held)(field(m2), 0.0).energy
        state_models._SLICES.held = None
        return a, b
    for a, b in run_simulated(one, 2):
        assert abs(a - e1) < ENERGY_TOL and abs(b - e2) < ENERGY_TOL


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
