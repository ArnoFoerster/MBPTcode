"""From a refreeze loop's pass 2 a rebuild holds the ISDF fits of the surface it
is rebuilt from: the post-SCF factorization's pivoted points, frames and body
frame, and the ISDF-K mean field's frames, pivoted points and pair layout
(`Base.curve_layout.fit_is_held`).

WHAT BROKE. Every pass of the refreeze loop rebuilt the conventions at the
last minimum, the ISDF fits among them: both fits pivoted again at a geometry
a few thousandths of a Bohr from the last. The pivots are a discrete choice,
so the energy at one geometry moved by the fit's selection, not by the
geometry, and the loop had no fixed point. The ISDF arms alternated
(thioformaldehyde 1A2, BHLYP BSE-TDA@G0W0 A_sw aug-cc-pVTZ, pivot threshold
3e-5: +145, +7, -103, +137 meV; the same size at 1e-4 and 1e-6), while every
density-fitted arm converged in one pass (thioformaldehyde -0.04 meV).

Water/cc-pVDZ Hartree-Fock on an ISDF-K mean field with pivoted AO products,
and the dRPA ground state on a pivoted AO-product factorization (the
numerics of `test_scf_pivots_in_record`), refrozen 1e-2 Bohr off its
reference:
  * pass 1 pivots both fits again at the new reference, as before;
  * pass 2 pivots nothing: the factorization is the old one's record read
    back, the mean field stands on the old frames, points and pair layout;
  * on that held fit the rebuilt surface's energy at the new reference is the
    old surface's there;
  * the held surface's record reads back onto the held fit (`recorded_scf_fit`),
    for the dRPA ground state and for the GW-BSE excited chain (BSE-TDA S1):
    no pivot call, the frames of the old reference, the same energy. Before,
    the dRPA chain refused its own pass-2 record (frames frozen at another
    geometry) and the excited chain, which kept no frames, pivoted again.

Run: python -m pytest -q tests/test_refreeze_holds_isdf_fit.py
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.curve_layout import curve_layout_carried
from src.Base.factorization import ao_product_fit, isdf_jk
from src.Base.geometry.geometry import molecule_at
from src.Base.numerics.numerics import Numerics
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.gradients.rpa import factor_chain
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.rpa_bse_surface import RPABSESurface
from src.gradients.rpa.ground_state import RPAGroundStateChain
from tests.molecules import WATER_ROUNDED

NUMERICS = Numerics(isdf={'level': 'G1', 'test_set': 'ao_products',
                          'pivot_points': 120},
                    scf={'grid_level': 'G1'})
#: Bohr the hydrogen moves off the reference before the refreeze.
STEP = 1e-2


def factory(mol):
    mf = isdf_jk_with_force(scf.RHF(mol), auxbasis='cc-pvdz-ri',
                            numerics=NUMERICS)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
    mf.kernel()
    return mf


@pytest.fixture
def pivots(monkeypatch):
    """The pivoting calls, counted where the ISDF-K handle and the
    factorization make them."""
    calls = []
    real = ao_product_fit.pivoted_points

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(isdf_jk, 'pivoted_points', counted)
    monkeypatch.setattr(factor_chain, 'pivoted_points', counted)
    return calls


@pytest.fixture(scope='module')
def surfaces():
    mol = gto.M(atom=WATER_ROUNDED, basis='cc-pvdz', verbose=0)
    old = RPAGroundStateChain(mol, factory, numerics=NUMERICS)
    away = mol.atom_coords().copy()
    away[1, 1] += STEP
    return old, molecule_at(mol, away)


def rebuilt(old, at, npass):
    with curve_layout_carried(npass):
        return old.refreeze(at)


def test_pass_one_pivots_both_fits_again(surfaces, pivots):
    old, at = surfaces
    new = rebuilt(old, at, 1)
    assert len(pivots) >= 2
    assert new.scf_frames is not old.scf_frames
    assert np.array_equal(new.scf_frames.reference, at.atom_coords())
    assert np.array_equal(new.factorization.body.reference, at.atom_coords())


def test_pass_two_holds_both_fits(surfaces, pivots):
    old, at = surfaces
    new = rebuilt(old, at, 2)
    assert pivots == []
    assert new.scf_frames is old.scf_frames
    assert new.mf0.with_df.frozen_frames is old.scf_frames
    assert new.scf_layout() is old.scf_layout()
    f0, f1 = old.factorization, new.factorization
    assert f1 is not f0
    assert np.array_equal(f1.body.reference, f0.body.reference)
    assert all(np.array_equal(a, b) for a, b in zip(f0.pts_local, f1.pts_local))
    assert np.array_equal(f1.coords(at), f0.coords(at))


def test_pass_two_stands_on_the_old_surface_at_the_new_reference(surfaces):
    old, at = surfaces
    e_old = old.total_energy(at)
    e_held = rebuilt(old, at, 2).total_energy(at)
    e_fresh = rebuilt(old, at, 1).total_energy(at)
    print(f'drift held {e_held - e_old:+.3e} Ha, re-pivoted {e_fresh - e_old:+.3e} Ha')
    assert abs(e_held - e_old) < 1e-9


@pytest.fixture(scope='module')
def excited_surfaces():
    mol = gto.M(atom=WATER_ROUNDED, basis='cc-pvdz', verbose=0)
    old = ExcitedStateChain(mol, factory, spin='singlet', state=0,
                            bse_tda=True, numerics=NUMERICS)
    away = mol.atom_coords().copy()
    away[1, 1] += STEP
    return old, molecule_at(mol, away)


@pytest.fixture(scope='module')
def composed_surfaces():
    mol = gto.M(atom=WATER_ROUNDED, basis='cc-pvdz', verbose=0)
    old = RPABSESurface(mol, factory, state=0, spin='singlet', bse_tda=True,
                        numerics=NUMERICS)
    away = mol.atom_coords().copy()
    away[1, 1] += STEP
    return old, molecule_at(mol, away)


@pytest.mark.parametrize('which', ['ground', 'excited', 'composed'])
def test_a_held_surface_reads_back_onto_its_fit(which, request, pivots):
    old, at = request.getfixturevalue(
        {'ground': 'surfaces', 'excited': 'excited_surfaces',
         'composed': 'composed_surfaces'}[which])
    held = rebuilt(old, at, 2)
    e_held = held.total_energy(at)
    record = held.to_record()
    del pivots[:]
    back = type(held).from_record(record, old.mol0, factory)
    assert pivots == []
    assert np.array_equal(back.mol0.atom_coords(), at.atom_coords())
    chains = (back.ground, back.excited) if which == 'composed' else (back,)
    for chain, was in zip(chains, (held.ground, held.excited)
                          if which == 'composed' else (held,)):
        assert np.array_equal(chain.scf_frames.reference,
                              old.mol0.atom_coords())
        assert chain.scf_layout() == was.scf_layout()
    assert abs(back.total_energy(at) - e_held) < 1e-10
