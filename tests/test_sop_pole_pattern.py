"""A surface keeps the pattern of its pole sets wherever it is rebuilt.

The vector fit places each orbital's auxiliary poles from W_c on the
imaginary axis, merges those that coalesce and clips those below the
particle-hole gap onto it (`fit_poles`). The relocation's least squares has
cond 1e11 to 6e12, so a change of W_c in the last bits can move a pole onto
another and the merge then returns another number of poles: water's S1 force
(cc-pVDZ, HF, ISDF, in a continuum) moves by 1.4e-6 Ha/Bohr between two mean
fields 1e-13 Ha apart. Within one surface the count cannot change: each set
is fitted once, at the reference, and frozen. These tests hold the freeze
wherever the surface is rebuilt:

  (a) each frozen pole set's pattern (count, merged, poles on a bound) and
      its active sets (the poles each column keeps a residue >= 0 on) are in
      the conventions' record and read back with it, and a surface rebuilt
      from its record keeps them at a displaced geometry, on a mean field
      that would have fitted another set; a record without active sets keeps
      every pole active, the fit it was frozen with;
  (b) a Hessian takes the surface's reference at R0, keeps it beside its
      forces, and a relaunch halfway takes that reference and not a new
      one: the same pole sets bitwise, and the Hessian within its force
      noise; each cached force carries the pole counts it was taken on, and
      a fresh reference is refused by the forces kept for the first.
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import SOP_N_POLES
from src.Base.numerics.numerics import numerics_of
from src.environments.solvent_screening import SolventScreening
from src.gradients.gwbse.conventions import FrozenConventions
from src.gradients.gwbse.diagnostics import qp_bookkeeping
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.properties.hessian import (REFERENCE_SURFACE, ForceCache,
                                    ForeignForceCache, surface_hessian)
from tests.isdf_test_grid import g1
from tests.molecules import WATER_CS
from tests.reference_scf import rhf_tight

#: Dielectric constant of the continuum; static and optical alike, so the
#: nonequilibrium surface needs no second response.
EPS_CONTINUUM = 1.7764
#: (b): Hessian elements of a relaunch against the first run, Ha/Bohr^2: the
#: recomputed forces come from fresh SCF solves (~1e-12 Ha/Bohr apart), over
#: the central difference's 2 h.
HESSIAN_BAR = 1e-7


def water():
    return gto.M(atom=WATER_CS, basis='cc-pvdz', verbose=0)


def chain(mol, factory, continuum):
    env = ({'environment': SolventScreening(
        mol, equilibrium=False, eps=EPS_CONTINUUM, eps_static=EPS_CONTINUUM)}
        if continuum else {})
    return ExcitedStateChain(mol, factory, spin='singlet', numerics=numerics_of(
        {'solver': 'dense', 'counts': g1(mol)}), **env)


def nearby(reference, seed):
    """A factory whose SCF starts from `reference`'s density plus 1e-9 noise
    and converges to the same tolerance: the same mean field, other bits."""
    def factory(mol):
        mf = scf.RHF(mol)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-11, 200
        if np.array_equal(mol.atom_coords(), reference.mol.atom_coords()):
            dm = reference.make_rdm1()
            noise = np.random.default_rng(seed).standard_normal(dm.shape) * 1e-9
            mf.kernel(dm0=dm + noise + noise.T)
        else:
            mf.kernel()
        return mf
    return factory


def at(mol, atom, axis, step):
    crd = mol.atom_coords().copy()
    crd[atom, axis] += step
    return mol.set_geom_(crd, unit='Bohr', inplace=False)


# -------------------------------- (a) the pattern is kept and read back
def test_the_pattern_is_frozen_recorded_and_kept_by_a_rebuilt_surface():
    mol = water()
    ref = rhf_tight(mol)
    surface = chain(mol, rhf_tight, False)
    surface.excitation(mol)
    frozen = surface.conventions
    assert frozen.sop_poles and sorted(frozen.sop_pattern) == sorted(frozen.sop_poles)
    for p, poles in frozen.sop_poles.items():
        pattern = frozen.sop_pattern[p]
        assert pattern['count'] == len(poles)
        assert pattern['merged'] == SOP_N_POLES - len(poles)
        assert 0 <= pattern['at_low'] <= len(poles)
    book = qp_bookkeeping(surface, mol)['sop']
    assert book['pattern'] == {int(p): v for p, v in frozen.sop_pattern.items()}
    back = FrozenConventions.from_record(frozen.to_record(), mol)
    assert back.sop_pattern == frozen.sop_pattern
    # rebuilt on a mean field of other last bits, the surface keeps the
    # recorded pole sets at a displaced geometry and fits none
    rebuilt = ExcitedStateChain.from_record(surface.to_record(), mol,
                                            nearby(ref, 5))
    moved = at(mol, 0, 2, 1e-3)
    assert np.isclose(rebuilt.excitation(moved), surface.excitation(moved),
                      rtol=0, atol=1e-10)
    assert rebuilt.conventions.sop_pattern == frozen.sop_pattern
    for p, poles in frozen.sop_poles.items():
        assert np.array_equal(rebuilt.conventions.sop_poles[p], poles), p


def test_a_record_without_a_pattern_is_read_back_without_one():
    """Conventions frozen before the pattern was kept: the record holds no
    such key, it reads back as None and the record hashes as before."""
    mol = water()
    surface = chain(mol, rhf_tight, False)
    surface.excitation(mol)
    record = surface.conventions.to_record()
    record.pop('sop_pattern')
    back = FrozenConventions.from_record(record, mol)
    assert back.sop_pattern is None
    assert 'sop_pattern' not in back.to_record()


def test_the_active_sets_are_recorded_and_kept_by_a_rebuilt_surface():
    """Each frozen pole set's active set -- the poles each column keeps a
    residue >= 0 on at the reference -- is in the record, read back with it,
    and kept by a surface rebuilt from it at a displaced geometry, so a
    resumed walk fits the same linear map."""
    mol = water()
    ref = rhf_tight(mol)
    surface = chain(mol, rhf_tight, False)
    surface.excitation(mol)
    frozen = surface.conventions
    assert frozen.sop_active and sorted(frozen.sop_active) == sorted(frozen.sop_poles)
    for p, active in frozen.sop_active.items():
        assert active.shape == (len(frozen.sop_poles[p]), mol.nao)
    back = FrozenConventions.from_record(frozen.to_record(), mol)
    for p, active in frozen.sop_active.items():
        assert np.array_equal(back.sop_active[p], active), p
    rebuilt = ExcitedStateChain.from_record(surface.to_record(), mol,
                                            nearby(ref, 5))
    moved = at(mol, 0, 2, 1e-3)
    assert np.isclose(rebuilt.excitation(moved), surface.excitation(moved),
                      rtol=0, atol=1e-10)
    for p, active in frozen.sop_active.items():
        assert np.array_equal(rebuilt.conventions.sop_active[p], active), p


def test_a_record_without_active_sets_keeps_every_pole():
    """Conventions frozen before the residues were fitted >= 0: the record
    holds no active sets, it reads back as None, and every frozen pole set
    is then used with every pole active -- the unconstrained fit the record
    was frozen with, so a resumed walk stays on its surface."""
    mol = water()
    surface = chain(mol, rhf_tight, False)
    surface.excitation(mol)
    record = surface.conventions.to_record()
    record.pop('sop_active')
    back = FrozenConventions.from_record(record, mol)
    assert back.sop_active is None
    assert 'sop_active' not in back.to_record()
    for p, support in back.live().sop_poles.items():
        assert support.active is None, p
        assert np.array_equal(np.asarray(support), back.sop_poles[p]), p


# ----------------------- (b) a Hessian keeps its reference across a relaunch
def test_a_hessian_relaunched_halfway_keeps_its_reference(tmp_path):
    mol = water()
    ref = rhf_tight(mol)
    first = chain(mol, rhf_tight, False)
    info = {}
    h = surface_hessian(first, mol, cache_dir=tmp_path, info=info)
    counts = info['pole_counts']
    assert counts and counts == {p: len(v) for p, v in
                                 first.conventions.sop_poles.items()}
    assert (tmp_path / REFERENCE_SURFACE).exists()
    cache = ForceCache(tmp_path, mol, info['step'], first)
    files = sorted(tmp_path.glob('[0-9]*_*.npz'))
    assert len(files) == 6 * mol.natm
    for path in files:
        ia, x, sign = path.stem.split('_')
        assert cache.pole_counts(int(ia), 'xyz'.index(x),
                                 1 if sign == '+' else -1) == counts
    for path in files[::2]:
        path.unlink()
    # a relaunch: a fresh surface on a mean field of other last bits, which
    # would fit its own reference; it takes the recorded one
    fresh = chain(mol, nearby(ref, 6), False)
    again = {}
    h_again = surface_hessian(fresh, mol, cache_dir=tmp_path, info=again)
    assert again['forces_reused'] == 3 * mol.natm
    assert again['pole_counts'] == counts
    assert np.abs(h_again - h).max() < HESSIAN_BAR
    # a fresh reference is another surface: its forces are not mixed with
    # those of the recorded one
    (tmp_path / REFERENCE_SURFACE).unlink()
    for path in tmp_path.glob(f'{REFERENCE_SURFACE.split(".")[0]}.*.npz'):
        path.unlink()
    other = chain(mol, nearby(ref, 7), False)
    with pytest.raises(ForeignForceCache, match='another Hessian.*conventions'):
        surface_hessian(other, mol, cache_dir=tmp_path)
