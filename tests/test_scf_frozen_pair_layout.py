"""The ISDF-K mean field of a walk keeps its reference geometry's pair layout.

The SCF's fit screens its test co-density pairs against `pair_tol`, a
discrete choice. Screened again at every geometry, the ground-state energy
steps wherever a pair crosses the threshold, while the force differentiates
the fit on one column set and cannot see the step: a central difference
across the crossing then grows as the step shrinks instead of falling as
h^2. The screen keeps or drops whole shell pairs on their components' norms
(`separable_ri.shell_pair_mask`); at the default tolerance it keeps every
pair of formaldehyde/cc-pVDZ within 0.3 Bohr of this geometry, so the test
runs at pair_tol 1e-4 (PAIR_TOL), where Hartree-Fock on the G1 grid changes
its screen (1276 -> 1271 columns) when hydrogen 2 moves 0.007638883423279
Bohr along y; the reference sits 3.7e-5 Bohr short of that, so every stencil
below straddles it. Found by scanning that displacement over +-0.1 Bohr in
steps of 5e-3 and bisecting each change to 1e-13 Bohr; the neighbouring
changes are at -0.0093215 and +0.0477277 Bohr, outside every stencil.

Measured (diff = analytic - central difference, Ha/Bohr): re-screened, the
difference grows as h shrinks; on the frozen layout it falls as h^2,
5.82e-7, 1.47e-7, 3.54e-8 at h = 4e-3, 2e-3, 1e-3 (G1), and a Richardson
extrapolation of the two largest steps leaves 1.7e-9. Below h = 1e-3 the
difference reaches the SCF's energy noise (conv_tol 1e-12) over 2h, a few
1e-9, so the stencil stays above it.
"""
import os
import sys

import numpy as np
import pytest
from pyscf import gto, scf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.factorization.distributed_df import distributed_mean_field, release_distributed
from src.Base.factorization import separable_ri
from src.Base.factorization.distributed_isdf_jk import distributed_isdf_jk, scf_pair_layout
from src.Base.factorization.isdf_jk import frozen_pair_layout, isdf_grid
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.mean_field_surface import MeanFieldSurface
from tests.isdf_test_grid import g1, DUCHEMIN_BLASE_FIT, duchemin_blase

ATOM = 'C 0 0 0; O 0 0 1.205; H 0 0.94 -0.58; H 0 -0.94 -0.58'
AUXBASIS = 'cc-pvdz-ri'
#: The screen's tolerance here: at the default the shell-pair screen keeps every pair of this molecule within
#: 0.3 Bohr, so no stencil could straddle a crossing.
PAIR_TOL = 1e-4
#: Bohr, hydrogen 2 along y: 3.7e-5 short of the shell-pair crossing at 0.007638883423279.
SHIFT = 0.007601883
MOVED = (2, 1)
STEPS = (4e-3, 2e-3, 1e-3)
NUMERICS = duchemin_blase(Numerics(isdf={'pair_tol': PAIR_TOL}))


def _at(mol, d):
    coords = mol.atom_coords().copy()
    coords[MOVED] += d
    out = mol.copy()
    out.set_geom_(coords, unit='Bohr')
    out.build(False, False)
    return out


def _reference():
    return _at(gto.M(atom=ATOM, basis='cc-pvdz', verbose=0), SHIFT)


def _unrun(mol):
    mf = isdf_jk_with_force(scf.RHF(mol), auxbasis=AUXBASIS, counts=g1(scf.RHF(mol)), numerics=NUMERICS)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-11, 200
    return mf


def _factory(mol):
    mf = _unrun(mol)
    mf.kernel()
    assert mf.converged
    return mf


def _factory_default(mol):
    """`_factory` at the default screen tolerance."""
    mf = isdf_jk_with_force(scf.RHF(mol), auxbasis=AUXBASIS, counts=g1(scf.RHF(mol)),
                            numerics=duchemin_blase())
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-11, 200
    mf.kernel()
    assert mf.converged
    return mf


def _pairs(layout):
    return set(zip(np.asarray(layout[0]).tolist(),
                   np.asarray(layout[1]).tolist()))


def _screen(mol):
    return _pairs(_layout(mol))


def _layout(mol):
    return separable_ri.fit_test_set_layout(mol, isdf_grid(mol, auxbasis=AUXBASIS, counts=g1(mol)),
                                            numerics=NUMERICS)


def test_every_stencil_straddles_a_pair_crossing():
    mol0 = _reference()
    s0 = _screen(mol0)
    for h in STEPS:
        assert _screen(_at(mol0, h)) != s0
        assert _screen(_at(mol0, -h)) == s0


def test_the_ground_state_force_follows_its_energy_across_the_crossing():
    mol0 = _reference()
    surface = MeanFieldSurface(mol0, _factory, numerics=Numerics())
    g = surface.total_gradient(mol0)[0][MOVED]
    diffs = []
    for h in STEPS:
        fd = (surface.total_energy(_at(mol0, h))
              - surface.total_energy(_at(mol0, -h))) / (2 * h)
        diffs.append(abs(g - fd))
    # h^2: a factor of 4 per halving, where a step the force cannot see
    # would grow as 1/h
    assert diffs[1] < diffs[0] / 3 and diffs[2] < diffs[1] / 3, diffs
    assert diffs[2] < 1e-7, diffs


def test_a_displaced_mean_field_fits_on_the_reference_layout():
    mol0 = _reference()
    surface = MeanFieldSurface(mol0, _factory, numerics=Numerics())
    e0 = surface.total_energy(mol0)
    frozen = surface.pair_layout()
    assert _pairs(frozen) == _screen(mol0)
    moved = _at(mol0, STEPS[0])
    mf = surface.mean_field(moved)[1]
    assert mf.with_df.pair_layout is frozen
    assert _pairs(frozen) != _screen(moved)
    # the reference's own layout, frozen, is its own screen's fit bit for bit
    assert surface.total_energy(_at(mol0, 0.0)) == e0


def test_refreeze_takes_the_layout_at_the_new_reference():
    mol0 = _reference()
    surface = MeanFieldSurface(mol0, _factory, numerics=Numerics())
    surface.total_energy(mol0)
    moved = _at(mol0, STEPS[0])
    again = surface.refreeze(moved)
    again.total_energy(moved)
    assert _pairs(again.pair_layout()) == _screen(moved)
    assert _pairs(again.pair_layout()) != _pairs(surface.pair_layout())


def test_the_chain_mean_field_keeps_the_reference_layout():
    mol0 = _reference()
    # a chain differentiates the default fit only, so it runs at the default
    # tolerance: what is tested is that it keeps its reference layout
    chain = RPAGroundStateChain(mol0, _factory_default,
                                numerics=Numerics(isdf={'test_set': DUCHEMIN_BLASE_FIT, 'counts': g1(mol0)}))
    default = separable_ri.fit_test_set_layout(mol0, isdf_grid(mol0, auxbasis=AUXBASIS, counts=g1(mol0)))
    assert _pairs(chain.scf_layout()) == _pairs(default)
    mf = chain.mean_field(_at(mol0, STEPS[0]))[1]
    assert mf.with_df.pair_layout is chain.scf_layout()


def test_the_distributed_scf_fits_on_the_frozen_layout():
    mol0 = _reference()
    moved = _at(mol0, STEPS[0])
    frozen, own = _layout(mol0), _layout(moved)
    serial = _unrun(moved)
    with frozen_pair_layout(frozen):
        serial.kernel()
    mfs = [_unrun(moved) for _ in range(2)]

    def one(comm):
        mf = mfs[comm.Get_rank()]
        with frozen_pair_layout(frozen):
            handle = distributed_isdf_jk(mf, comm)
            distributed_mean_field(mf)
        out = (handle.fit_kept.copy(), scf_pair_layout(mf), mf.e_tot)
        release_distributed(mf)
        return out

    def live(comm):
        mf = _unrun(moved)
        distributed_isdf_jk(mf, comm)
        distributed_mean_field(mf)
        out = scf_pair_layout(mf)
        release_distributed(mf)
        return out

    for kept, layout, e in run_simulated(one, 2):
        assert _pairs(layout) == _pairs(frozen)
        assert kept.sum() == len(frozen[0]) != len(own[0])
        assert abs(e - serial.e_tot) < 1e-10
    for layout in run_simulated(live, 2):
        assert _pairs(layout) == _pairs(own)


def test_a_scanner_keeps_the_layout_it_was_given():
    """pyscf's geometry optimizers reset one mean field at every geometry;
    a layout set on its ISDFJK travels through the reset (`relax_ground_state`
    sets the start's)."""
    mol0 = _reference()
    mf = _factory(mol0)
    frozen = scf_pair_layout(mf)
    mf.with_df.pair_layout = frozen
    scanner = mf.as_scanner()
    moved = _at(mol0, STEPS[0])
    e = scanner(moved)
    assert scanner.with_df.pair_layout is frozen
    ref = _unrun(moved)
    with frozen_pair_layout(frozen):
        ref.kernel()
    assert abs(e - ref.e_tot) < 1e-9


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
