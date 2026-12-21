"""A finite-difference Hessian takes every displaced force on one surface.

`surface_hessian` (src/properties/hessian.py):

  1. takes a solvated surface's forces on its untied twin: with a loop tied
     to the gradient every loop still runs to its full tolerances (no loop
     is logged 'calibration' or 'tied');
  2. evaluates a solvated surface at R0 before any displacement, although its
     record is None until then, keeps that record beside the forces, names
     the forces by the surface's identity, and a relaunch rebuilt from the
     record reuses the kept forces; a surface in another medium is refused;
  3. keeps with each force the root the surface followed and its pole counts,
     and flags 'hessian_mixed_forces' where the forces disagree on either,
     whether the forces were computed or read back.

`mode_hessian` (src/properties/mode_hessian.py) takes its forces the same
way: on a solvated surface's untied twin, its reference evaluated at R0
first (4).

Water 6-31G (bent, non-symmetric), Hartree-Fock in toluene IEF-PCM (1, 2, 4);
water STO-3G Hartree-Fock in the gas phase under a stand-in that follows a
root (3).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import GEOM_OPT_CONV, LOOP_FORCE_FRACTION
from src.Base.numerics.numerics import Numerics
from src.environments.reaction_field import ContinuumField
from src.environments.solvent_screening import SolventScreening
from src.gradients.mean_field_surface import MeanFieldSurface
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.state_models import HFState
from src.properties import hessian
from src.properties.hessian import (REFERENCE_SURFACE, ForceCache,
                                    ForeignForceCache, HessianMixedForces,
                                    surface_hessian)
from src.properties.mode_hessian import mode_hessian
from tests.adc_common import ATOMS, SOLVATION_TIGHT_LOOP, make_scf_tight, molecule

TIED = Numerics(solvent=dict(SOLVATION_TIGHT_LOOP,
                             loop_force_fraction=LOOP_FORCE_FRACTION))

#: Two Hessians whose displaced loops start from other charges, each converged
#: to 1e-10 e: force differences of ~1e-9 Ha/Bohr over 2h = 2e-3 Bohr.
RELAUNCH_BAR = 1e-5


def ground(solvent='toluene'):
    """Hartree-Fock S0 in `solvent`, its loop tied to the gradient."""
    def make_field(mol):
        return ContinuumField.from_environment(
            SolventScreening(mol, solvent=solvent))
    return SolvatedSurface(molecule(ATOMS), make_field,
                           lambda m, f: HFState(m, make_scf_tight),
                           label=f'S0 {solvent}', numerics=TIED,
                           final_grad_max=GEOM_OPT_CONV['opt_grad_max'])


def spied(monkeypatch):
    """[(untied, loop stopped early, geometry)] of every solvated force."""
    calls, force = [], SolvatedSurface.total_gradient

    def spy(self, mol=None, mf=None):
        out = force(self, mol, mf)
        calls.append((self._untied, bool(self.last['result'].stopped_early),
                      self.last['mol'].atom_coords().tolist()))
        return out
    monkeypatch.setattr(SolvatedSurface, 'total_gradient', spy)
    return calls


def test_a_solvated_hessian_converges_every_loop_and_keeps_its_reference(
        tmp_path, monkeypatch):
    calls = spied(monkeypatch)
    mol = molecule(ATOMS)
    first = ground()
    assert first.to_record() is None and first.identity() is None
    info = {}
    h = surface_hessian(first, mol, cache_dir=tmp_path, info=info)
    n = 6 * mol.natm
    # (1) the reference and every displaced force on the untied twin, each
    # loop to its tolerances
    assert len(calls) == n + 1
    assert {(untied, early) for untied, early, _ in calls} == {(True, False)}
    # (2) the reference at R0, before any displacement, is kept
    assert calls[0][2] == mol.atom_coords().tolist()
    assert (tmp_path / REFERENCE_SURFACE).exists()
    with np.load(tmp_path / '0_x_+.npz') as held:
        assert str(held['conventions']) not in ('', None)
    # a relaunch on half the forces: a fresh surface takes the kept record
    # in at R0 and computes the missing half only
    for path in sorted(tmp_path.glob('[0-9]*_*.npz'))[::2]:
        path.unlink()
    del calls[:]
    again, seen = ground(), {}
    h_again = surface_hessian(again, mol, cache_dir=tmp_path, info=seen)
    assert seen['forces_reused'] == n // 2
    assert len(calls) == n // 2 + 1
    assert calls[0][2] == mol.atom_coords().tolist()
    assert {(untied, early) for untied, early, _ in calls} == {(True, False)}
    miss = float(np.abs(h_again - h).max())
    print(f'relaunched against uninterrupted: {miss:.1e} Ha/Bohr^2')
    assert miss < RELAUNCH_BAR
    # a surface in another medium is another surface: refused, not mixed
    with pytest.raises(ForeignForceCache, match='another Hessian.*conventions'):
        surface_hessian(ground('water'), mol, cache_dir=tmp_path)


def test_a_solvated_mode_hessian_converges_every_loop_at_its_reference(
        monkeypatch):
    calls = spied(monkeypatch)
    mol = molecule(ATOMS)
    n = 3 * mol.natm
    # any orthonormal mass-weighted basis serves: one mode, two displacements
    modes, omega = np.eye(n), np.full(n, 0.01)
    out = mode_hessian(ground(), mol, omega, modes, mol.atom_mass_list(), [4])
    assert out['gradients'] == 2
    # the reference at R0 first, then both displaced forces, every one on the
    # untied twin with its loop run to its tolerances
    assert len(calls) == 3
    assert calls[0][2] == mol.atom_coords().tolist()
    assert all(c[2] != calls[0][2] for c in calls[1:])
    assert {(untied, early) for untied, early, _ in calls} == {(True, False)}


def water():
    mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467',
                basis='sto-3g', verbose=0)

    def factory(m):
        mf = scf.RHF(m)
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
        return mf.run()
    return mol, MeanFieldSurface(mol, factory, numerics=Numerics())


class Following:
    """A surface that follows a root: root 0 everywhere but where atom 1
    moves along +y, where it took root 1."""

    def __init__(self, surface):
        self.surface, self.mol0 = surface, surface.mol0
        self.follow_log, self.follow_coords = [], []

    def total_gradient(self, mol=None, mf=None):
        moved = mol.atom_coords() - self.mol0.atom_coords()
        self.follow_log.append({'index': int(moved[1, 1] > 0)})
        self.follow_coords.append(np.array(mol.atom_coords(), float))
        return self.surface.total_gradient(mol)

    def identity(self):
        return None


def test_a_force_on_another_root_is_flagged_computed_or_read_back(tmp_path):
    mol, surface = water()
    info = {}
    with pytest.warns(HessianMixedForces, match='1 of the 18'):
        surface_hessian(Following(surface), mol, cache_dir=tmp_path, info=info)
    assert info['hessian_mixed_forces']
    assert info['force_patterns'] == {'roots': [0, 1], 'pole_patterns': 1,
                                      'off': ['1y+']}
    assert 'hessian_mixed_forces' in [f['flag'] for f in info['flags']]
    cache = ForceCache(tmp_path, mol, info['step'], None)
    assert cache.pattern(1, 1, +1) == (1, {})
    assert cache.pattern(1, 1, -1) == (0, {})
    # every force read back: the roots kept with them are what is compared
    again = {}
    with pytest.warns(HessianMixedForces):
        surface_hessian(Following(surface), mol, cache_dir=tmp_path, info=again)
    assert again['forces_reused'] == 18
    assert again['force_patterns'] == info['force_patterns']


def test_a_force_on_another_pole_pattern_is_flagged(monkeypatch):
    mol, surface = water()
    reference = mol.atom_coords()

    def counts(_, at):
        moved = at.atom_coords() - reference
        return {4: 30 + int(moved[2, 0] < 0)}
    monkeypatch.setattr(hessian, 'sop_pole_counts', counts)
    info = {}
    with pytest.warns(HessianMixedForces, match='pole pattern'):
        surface_hessian(surface, mol, info=info)
    assert info['force_patterns'] == {'roots': [], 'pole_patterns': 2,
                                      'off': ['2x-']}


def test_one_root_and_one_pole_pattern_raise_nothing():
    mol, surface = water()
    info = {}
    surface_hessian(surface, mol, info=info)
    assert not info['hessian_mixed_forces']
    assert info['force_patterns'] == {'roots': [], 'pole_patterns': 1,
                                      'off': []}
    assert 'flags' not in info or not any(
        f['flag'] == 'hessian_mixed_forces' for f in info['flags'])


def test_a_dense_surface_names_its_forces_by_what_it_froze():
    """The dense quasi-boson BSE surface freezes its quasiparticle set,
    the pole labels its roots follow, its frozen shifts and its coupling
    window at construction: two built at one geometry name their forces
    alike, another state or quasiparticle mode does not."""
    from src.Base.utils.record_io import record_hash
    from src.gradients.gwbse.dense_surfaces import DenseBSESurface
    mol, _ = water()

    def rhf(m):
        mf = scf.RHF(m)
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
        return mf.run()

    def dense(**kw):
        return record_hash(DenseBSESurface(mol, 'BSEtda@GW', scf=rhf,
                                           numerics=Numerics(), **kw).identity())
    one = dense()
    assert one == dense()
    assert one != dense(state=1)
    assert one != dense(qp_mode='A_sw')
