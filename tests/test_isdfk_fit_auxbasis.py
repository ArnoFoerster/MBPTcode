"""The ISDF-K mean field takes J on the -jkfit set and fits its exchange by
basis family over the factors' -ri grid rows (`chain.mean_field_factory`,
`chain.exchange_fit_auxbasis`, `ISDFJK(fit_auxbasis=)`): a Dunning basis on
the factors' -ri set, a def2 basis on J's -jkfit set; on a Dunning basis an
atom beyond argon is fitted on its own -jkfit set and the rest on -ri;
any other basis and a mixed per-element basis are refused.

Gated, water/cc-pVDZ PBE0 on the production factory at its converged density:
  - the exchange is the one a handle on the -ri set alone builds on the same
    grid, to SAME_BAR (fitted in the -jkfit metric on the -ri rows it differs
    by up to 6.3e-3 Ha, 1.8 mHa of exchange energy);
  - the Coulomb matrix is the density-fitted -jkfit one, to SAME_BAR;
  - a handle on one set (`isdf_jk(mf, auxbasis=...)`, with or without another
    grid row) fits on that set: its fit's auxiliary Mole is the very one J
    reads, so it computes as it did before the two sets were told apart.
"""
import numpy as np
import pytest
from pyscf import df, dft, gto

from src.Base.factorization.isdf_jk import isdf_jk
from src.Base.numerics.numerics import Numerics
from src.photophysics import chain

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
#: max |difference| of two builds of one matrix on one fit set, Ha: round-off
#: apart (3.5e-12 measured on Linux, AMD Genoa, 16 BLAS threads), far below
#: the 6.3e-3 a fit on the other set differs by
SAME_BAR = 1e-10


def factory_mean_field():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    numerics = Numerics(scf={'route': 'isdf', 'grid_level': 'G3',
                             'conv_tol': 1e-10, 'conv_tol_grad': 1e-6})
    return chain.mean_field_factory('pbe0', numerics, 4000, [],
                                    finish='diis', warm_start=None,
                                    span=(None, None))(mol)


def test_the_exchange_is_fitted_on_the_ri_set_and_j_on_jkfit():
    mf = factory_mean_field()
    mol, w = mf.mol, mf.with_df
    assert str(w.auxbasis) == str(chain.scf_auxbasis(mol))
    assert w.fit_auxbasis == w.grid_auxbasis == chain.factor_auxbasis(mol)
    dm = mf.make_rdm1()

    one = isdf_jk(dft.RKS(mol, xc='pbe0'), auxbasis=chain.factor_auxbasis(mol),
                  counts=w.counts, n_start=w.n_start).with_df
    one.max_memory = w.max_memory
    k_split = w.get_jk(dm, hermi=1, with_j=False)[1]
    k_one = one.get_jk(dm, hermi=1, with_j=False)[1]
    assert np.allclose(w.coords, one.coords, rtol=0.0, atol=0.0)
    assert np.abs(k_split - k_one).max() < SAME_BAR, (
        'the ISDF-K exchange is not the -ri fit on its own grid: '
        f'{np.abs(k_split - k_one).max():.2e} Ha')

    j_split = w.get_jk(dm, hermi=1, with_k=False)[0]
    j_df = df.DF(mol, auxbasis=chain.scf_auxbasis(mol)).get_jk(
        dm, 1, True, False)[0]
    assert np.abs(j_split - j_df).max() < SAME_BAR


def test_a_handle_on_one_set_fits_on_it():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    w = isdf_jk(dft.RKS(mol, xc='pbe0'), auxbasis='cc-pvdz-ri',
                numerics=Numerics(scf={'grid_level': 'G3'})).with_df
    assert w.fit_auxbasis == w.grid_auxbasis == w.auxbasis
    w.build()
    assert w.fit_mole() is w.auxmol
    assert w.M.shape[0] == w.auxmol.nao_nr()


def test_a_handle_with_another_grid_row_still_fits_on_its_set():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    w = isdf_jk(dft.RKS(mol, xc='pbe0'), auxbasis='cc-pvdz-jkfit',
                grid_auxbasis='cc-pvdz-ri',
                numerics=Numerics(scf={'grid_level': 'G3'})).with_df
    assert w.fit_auxbasis == w.auxbasis == 'cc-pvdz-jkfit'
    assert w.fit_mole() is w.auxmol


@pytest.mark.parametrize('basis, fit', [
    ('cc-pvdz', 'cc-pvdz-ri'), ('cc-pVTZ', 'cc-pVTZ-ri'),
    ('aug-cc-pvdz', 'aug-cc-pvdz-ri'), ('aug-cc-pVTZ', 'aug-cc-pVTZ-ri'),
    ('def2-tzvpp', 'def2-tzvpp-jkfit'), ('def2-svp', 'def2-svp-jkfit')])
def test_the_exchange_fit_set_follows_the_basis_family(basis, fit):
    mol = gto.M(atom=WATER, basis=basis, verbose=0)
    assert chain.exchange_fit_auxbasis(mol) == fit


def test_a_def2_factory_fits_its_exchange_on_js_set():
    """A def2 mean field is the split fit as before the rule: its fit set is
    J's, and the fit's auxiliary Mole is J's own."""
    mol = gto.M(atom=WATER, basis='def2-tzvpp', verbose=0)
    numerics = Numerics(scf={'route': 'isdf', 'grid_level': 'G3'})
    mf = chain.mean_field_factory('pbe0', numerics, 4000, [], finish='diis',
                                  warm_start=None, span=(None, None),
                                  converge=False)(mol)
    w = mf.with_df
    assert w.fit_auxbasis == w.auxbasis == 'def2-tzvpp-jkfit'
    assert w.grid_auxbasis == 'def2-tzvpp-ri'
    assert w.fit_mole() is w.auxmol


@pytest.mark.parametrize('basis', ['cc-pvdz', 'aug-cc-pvtz'])
def test_a_heavy_atom_on_a_dunning_basis_fits_on_its_jkfit_set(basis):
    mol = gto.M(atom='C 0 0 0; Se 0 0 1.71; H 0 0.92 -0.55; H 0 -0.92 -0.55',
                basis=basis, verbose=0)
    assert chain.exchange_fit_auxbasis(mol) == {
        'C': f'{basis}-ri', 'H': f'{basis}-ri', 'Se': f'{basis}-jkfit'}


@pytest.mark.parametrize('atom, basis, match', [
    (WATER, '6-31g*', 'no family'),
    (WATER, {'O': 'aug-cc-pvdz', 'H': 'def2-svp'}, 'mixed families')])
def test_a_basis_without_a_ruled_fit_is_refused(atom, basis, match):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    with pytest.raises(chain.ExchangeFitRefused, match=match):
        chain.exchange_fit_auxbasis(mol)
