"""ISDF grids past argon: every element up to krypton gets a grid, and
on a heavy atom the ISDF-K mean field holds the energy and the force.

Every radii row was searched in a box whose floor is 0.05 Bohr, outside a
4th-row core (constants.py, ISDF_HEAVY_Z). An atom past argon reads its own
row, else its lighter analog's scaled by the Bragg radii, so an element
without a row of its own is accepted. The pivot parent of every atom
past neon fills in its core (`heavy_core`, ISDF_CORE_Z: the 2nd-row rows press
on the same floor), the tabulated grid does not.

Gates:
  * elements up to argon read the table unchanged: `grid_row` is
    `shipped_radii_lookup`, array for array, on every row of the table;
  * every element K..Kr at every level of ISDF_GRID_ACCURACY whose basis
    pyscf holds for it has a grid (Kr at cc-pVQZ G3 aside: no analog row at
    (64, 40, 24, 8)); in the pivot parent (`heavy_core`) its innermost
    radius is ISDF_CORE_R_INNER_Z / Z and its core radii are at most
    ISDF_CORE_RATIO apart, and the row's own radii are kept;
  * an element the table holds no row for (As, Kr at aug-cc-pVDZ G3)
    resolves instead of raising 'grid does not exist'; Se and Br at the
    aug-cc-pVDZ / aug-cc-pVTZ G3 levels read rows of their own (searched);
  * HBr/def2-TZVPP, PBE0, ISDF-K on the pivoted AO-product fit (the mean
    field of the benchmark runs, J on -jkfit): the force is the derivative of its
    energy (five-point difference along a generic direction, frames frozen
    at the reference);
  * against the density-fitted mean field on the same sets: energy and
    force within the bars below;
  * an ISDF-K mean field's default per-atom count follows the basis
    (800 with an atom past neon on every basis, else 400);
  * a per-atom pivot count counts an atom past neon ISDF_HEAVY_PIVOT_WEIGHT
    times (`pivot_atoms`, the default count, a level's floor), and a
    molecule of elements up to neon counts its atoms;
  * a tabulated fit on an atom past argon is warned about and flagged
    ('isdf_heavy_tabulated_fit'), its message naming --scf-pivot-points
    600 x the atom count; argon and lighter are not.
"""
import os
import sys
import warnings

import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.data import elements as pyscf_elements

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.factorization.ao_product_fit import (heavy_core, level_pivot_floor,
                                                   pivot_atoms, scf_pivots_per_atom)
from src.Base.factorization.isdf_jk import frozen_frames, reference_frames
from src.Base.factorization.separable_ri import (SHELL_ORDER, GridKey, grid_row,
                                                 resolve_isdf_grid,
                                                 shipped_radii,
                                                 shipped_radii_lookup)
from src.Base.numerics.constants import (ISDF_CORE_R_INNER_Z, ISDF_CORE_RATIO,
                                         ISDF_CORE_R_OUTER, ISDF_CORE_SHELLS,
                                         ISDF_GRID_ACCURACY, ISDF_HEAVY_PIVOT_WEIGHT,
                                         ISDF_HEAVY_Z)
from src.Base.numerics.numerics import Numerics
from src.gradients.isdf_mean_field import (isdf_jk_with_force,
                                           isdf_mean_field_gradient,
                                           mean_field_skeleton_force)
from tests.test_body_fixed_frames import at

HEAVY = 'K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr'.split()
#: the one (element, basis, level) no analog row covers
UNCOVERED = {('Kr', 'cc-pvqz', 'G3')}
HBR = 'H 0.02 0.01 -1.42; Br 0 0 0'
BASIS = 'def2-tzvpp'
JK, RI = 'def2-universal-jkfit', 'def2-tzvpp-ri'
#: 400 a light-atom equivalent: H 1, Br ISDF_HEAVY_PIVOT_WEIGHT
PIVOTS = 1200
FD_STEP = 1e-3
#: the force against its own five-point difference, Ha/Bohr (measured
#: 1.3e-8; 2.7e-8 on the grid without core shells)
FD_TOL = 1e-7
#: ISDF-K - DF on HBr at the default pivot count (800 a weighted atom:
#: 2400), Ha and Ha/Bohr. The force bar is the class of an ISDF-K mean
#: field on light atoms at its default count: formaldehyde, acetaldehyde,
#: acrolein on def2-TZVPP / aug-cc-pVDZ / aug-cc-pVTZ, S0 force 2.5e-5 to
#: 8.8e-5 (PBE0). HBr measured, workstation and one cluster node at 2 threads:
#: 1.8e-5 Ha and 4.9e-5 Ha/Bohr on the principal-axis frames of a nearly
#: linear molecule; 3.1e-5 to 6.6e-5 Ha/Bohr over 1200-3600 points. On the
#: grid without core shells -2.56e-3 Ha, which the energy bar refuses.
ENERGY_BAR = 1e-4
FORCE_BAR = 1e-4


def counts_of(t):
    return dict(zip(SHELL_ORDER, t))


def test_light_rows_are_the_table():
    for key in shipped_radii():
        el, basis, aux, counts = key.split('|')
        if pyscf_elements.charge(el) > ISDF_HEAVY_Z:
            continue
        c = counts_of(int(x) for x in counts.split(','))
        want, got = shipped_radii_lookup(el, basis, aux, c), grid_row(el, GridKey(basis, aux, c))
        assert got[1:] == want[1:]
        assert sorted(got[0]) == sorted(want[0])
        for shell in want[0]:
            assert np.array_equal(got[0][shell], want[0][shell])


def _has_basis(basis, el):
    try:
        gto.basis.load(basis, el)
        return True
    except Exception:
        return False


@pytest.mark.parametrize('el', HEAVY)
def test_every_element_to_krypton_has_a_grid(el):
    z = pyscf_elements.charge(el)
    for basis, levels in ISDF_GRID_ACCURACY.items():
        if not _has_basis(basis, el):
            continue
        for level, c in levels.items():
            row = grid_row(el, GridKey(basis, basis + '-ri', counts_of(c)))
            if (el, basis, level) in UNCOVERED:
                assert row is None
                continue
            assert row is not None, (el, basis, level)
            parent = heavy_core(_atom(el), el, row[0])
            for s in ISDF_CORE_SHELLS:
                own = np.atleast_1d(np.asarray(row[0][s], dtype=float))
                r = np.sort(parent[s])
                assert abs(r[0] - ISDF_CORE_R_INNER_Z / z) < 1e-12
                # kept to round-off (a split gap ends on exp(log(b)))
                assert np.all(np.abs(own[own > r[0]][:, None] - r).min(axis=1)
                              < 1e-12 * own[own > r[0]])
                core = r[r < ISDF_CORE_R_OUTER]
                assert np.all(core[1:] / core[:-1]
                              <= ISDF_CORE_RATIO * (1 + 1e-12))


def _atom(el):
    """A one-atom Mole of `el` (the charge `heavy_core` reads)."""
    z = pyscf_elements.charge(el)
    return gto.M(atom=f'{el} 0 0 0', basis='def2-svp', spin=z % 2, verbose=0)


def test_first_row_parents_are_the_row():
    row = grid_row('O', GridKey(BASIS, 'def2-tzvpp-ri', counts_of((40, 25, 15, 5))))[0]
    assert heavy_core(_atom('O'), 'O', row) is row


@pytest.mark.parametrize('el', ['Si', 'P', 'S', 'Cl'])
def test_second_row_parents_carry_the_core(el):
    z = pyscf_elements.charge(el)
    row = grid_row(el, GridKey(BASIS, 'def2-tzvpp-ri', counts_of((40, 25, 15, 5))))[0]
    parent = heavy_core(_atom(el), el, row)
    for s in ISDF_CORE_SHELLS:
        assert abs(np.min(parent[s]) - ISDF_CORE_R_INNER_Z / z) < 1e-12
    assert np.array_equal(parent['B1'], row['B1'])


def test_an_element_without_a_row_resolves():
    for el in ('As', 'Kr'):
        assert shipped_radii_lookup(el, 'aug-cc-pvdz', 'aug-cc-pvdz-ri',
                                    counts_of((24, 15, 9, 3))) is None
    counts, _ = resolve_isdf_grid('G3', 'aug-cc-pvdz', ['C', 'H', 'As', 'Kr'])
    assert counts == counts_of(ISDF_GRID_ACCURACY['aug-cc-pvdz']['G3'])


@pytest.mark.parametrize('basis', ['aug-cc-pvdz', 'aug-cc-pvtz'])
def test_se_and_br_have_searched_aug_rows(basis):
    """The aug levels (G3) hold Se and Br rows of their own, from the
    standard search (radii floor 0.05 Bohr, the core left to the pivot
    parent), not the analog's."""
    c = counts_of(ISDF_GRID_ACCURACY[basis]['G3'])
    for el in ('Se', 'Br'):
        row = shipped_radii_lookup(el, basis, f'{basis}-ri', c)
        assert row is not None
        assert grid_row(el, GridKey(basis, f'{basis}-ri', c))[1:] == row[1:]


def isdf_k(mol, pivots=PIVOTS):
    """The ISDF-K mean field of the tests: `pivots` points, None the
    default count (`ao_product_fit.scf_pivots_per_atom`)."""
    numerics = Numerics(isdf={'test_set': 'ao_products', 'pivot_points': pivots},
                        scf={'grid_level': 'G3'})
    mf = isdf_jk_with_force(dft.RKS(mol, xc='pbe0'), auxbasis=JK,
                            grid_auxbasis=RI, fit_auxbasis=JK,
                            numerics=numerics)
    mf.grids.level = 4
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 200
    return mf


def test_heavy_mean_field_force_is_its_derivative():
    warnings.simplefilter('ignore')
    mol = gto.M(atom=HBR, basis=BASIS, verbose=0)
    mf = isdf_k(mol)
    mf.kernel()
    assert mf.converged
    frames = reference_frames(mf)
    g = isdf_mean_field_gradient(mf)
    assert np.abs(g.sum(axis=0)).max() < 1e-9

    def energy(x):
        with frozen_frames(frames):
            m = isdf_k(at(mol, x))
            m.kernel()
            return m.e_tot
    d = np.random.default_rng(0).normal(size=g.shape)
    d /= np.linalg.norm(d)
    x0 = mol.atom_coords()
    v = [energy(x0 + k * FD_STEP * d) for k in (-2, -1, 1, 2)]
    fd = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * FD_STEP)
    assert abs(fd - float((g * d).sum())) < FD_TOL


def test_heavy_mean_field_against_density_fitting():
    warnings.simplefilter('ignore')
    mol = gto.M(atom=HBR, basis=BASIS, verbose=0)
    ref = dft.RKS(mol, xc='pbe0').density_fit(auxbasis=JK)
    ref.grids.level = 4
    ref.conv_tol, ref.conv_tol_grad = 1e-12, 1e-9
    ref.kernel()
    g_ref = mean_field_skeleton_force(ref)
    mf = isdf_k(mol, pivots=None)
    mf.kernel()
    assert mf.converged
    # the rule, rounded up to whole orbits on a nearly linear molecule
    want = 800 * pivot_atoms(mol)
    assert want <= mf.with_df.nk < want + 8
    reference_frames(mf)
    g = isdf_mean_field_gradient(mf)
    assert abs(mf.e_tot - ref.e_tot) < ENERGY_BAR
    assert np.abs(g - g_ref).max() < FORCE_BAR


def test_a_tabulated_fit_past_argon_names_its_fix():
    from src.Base.factorization.isdf_jk import (ISDFHeavyTabulatedFit,
                                                heavy_on_tabulated_fit)
    ch2se = gto.M(atom='C 0 0 -1.386; Se 0 0 0.360; H 0 0.920 -1.952; '
                       'H 0 -0.920 -1.952', basis=BASIS, verbose=0)
    with pytest.warns(ISDFHeavyTabulatedFit, match='--scf-pivot-points 2400 '):
        heavy_on_tabulated_fit(ch2se)
    ar_h2o = gto.M(atom='Ar 0 0 5; O 0 0 0; H 0 0 0.96; H 0.93 0 -0.24',
                   basis=BASIS, verbose=0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ISDFHeavyTabulatedFit)
        heavy_on_tabulated_fit(ar_h2o)


def test_heavy_atoms_weigh_in_the_pivot_count():
    hbr = gto.M(atom=HBR, basis=BASIS, verbose=0)
    water = gto.M(atom='O 0 0 0; H 0 0 0.96; H 0.93 0 -0.24', basis=BASIS,
                  verbose=0)
    assert pivot_atoms(hbr) == 1 + ISDF_HEAVY_PIVOT_WEIGHT
    assert pivot_atoms(water) == water.natm
    h2s = gto.M(atom='S 0 0 0; H 0 0 1.34; H 1.34 0 0', basis=BASIS, verbose=0)
    assert pivot_atoms(h2s) == 2 + ISDF_HEAVY_PIVOT_WEIGHT
    assert level_pivot_floor(hbr, 'G3') == 400 * (1 + ISDF_HEAVY_PIVOT_WEIGHT)
    assert level_pivot_floor(water, 'G3') == 400 * water.natm


@pytest.mark.parametrize('basis', ['def2-tzvpp', 'aug-cc-pvdz', 'aug-cc-pvtz'])
def test_the_mean_field_default_count_follows_the_elements(basis):
    h2s = gto.M(atom='S 0 0 0; H 0 0 1.34; H 1.34 0 0', basis=basis, verbose=0)
    water = gto.M(atom='O 0 0 0; H 0 0 0.96; H 0.96 0 0', basis=basis,
                  verbose=0)
    assert scf_pivots_per_atom(h2s) == 800
    assert scf_pivots_per_atom(water) == 400
