"""The dense quasi-boson 'df' rows fit their integrals alike for E_0 and for
the state above it, and a driver refuses an unforceable mean field before it
walks.

An adiabatic energy is E_n(R*_n) - E_0(R*_0) on two surfaces. On the dense
route's 'df' rows the excited (BSE) and the charged (quasiparticle) surface fit
(pq|rs) in `isdf.auxbasis`; the ground surface of the same row has to fit in
the same basis, or the two minima stand on different integrals and, on a
density-fitted mean field, the ground surface refuses its first force only
after the excited relaxation is done. Pinned here, on water/cc-pVDZ:
  - every dense row with a state reads the auxiliary basis exactly when the
    ground row of the same realization does;
  - the ground surface a driver builds fits in the excited surface's basis;
  - `calc_adiabatic_excitation` refuses a mean field the ground force would
    refuse before any walk, and starts the walk on one it accepts.
"""
import warnings

import pytest
from pyscf import gto, scf

from src.Base.declaration import (ChargedExcitation, Excitation, GroundState)
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.surface_factory import NO_EXCITATION, dispatch_table
from src.properties import excitations
from src.properties.excitations import (SurfaceSpec, calc_adiabatic_excitation,
                                        ground_surface_of, surface_of)
from tests.molecules import WATER_ROUNDED_LOW

BASIS = 'cc-pvdz'
AUXBASIS = BASIS + '-jkfit'
#: another auxiliary basis than the post-SCF one
OTHER_AUXBASIS = 'def2-universal-jkfit'


def df_rhf(auxbasis):
    def factory(mol):
        mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
        mf.kernel()
        return mf
    return factory


def water():
    return gto.M(atom=WATER_ROUNDED_LOW, basis=BASIS, verbose=0)


def spec(auxbasis=AUXBASIS):
    return SurfaceSpec(GroundState('rpa', 'hf'), chi0='dense-qb',
                       factorization='df',
                       numerics=Numerics(isdf={'auxbasis': auxbasis}))


def test_every_dense_row_with_a_state_reads_the_auxbasis_as_its_ground_row():
    for row in dispatch_table():
        # E_KS has one row for every route, which fits nothing of its own
        if (row.excitation == NO_EXCITATION or row.chi0 != 'dense-qb'
                or row.ground_state == 'dft'):
            continue
        ground, = [g for g in dispatch_table()
                   if g.excitation == NO_EXCITATION
                   and (g.ground_state, g.chi0, g.factorization)
                   == (row.ground_state, row.chi0, row.factorization)]
        assert (('isdf.auxbasis' in row.reads)
                == ('isdf.auxbasis' in ground.reads)), (row.key(),
                                                         ground.key())
        assert ('isdf.auxbasis' in row.reads) == (row.factorization == 'df')


@pytest.mark.parametrize('excitation', [Excitation('singlet'),
                                        ChargedExcitation(4, -1)],
                         ids=['excited', 'charged'])
def test_the_ground_surface_fits_in_the_excited_surface_basis(excitation):
    warnings.simplefilter('ignore')
    mol = water()
    factory = df_rhf(AUXBASIS)
    excited = surface_of(spec(), excitation, mol, factory)
    ground = ground_surface_of(spec(), excited, mol, factory)
    assert excited.auxbasis == ground.auxbasis == AUXBASIS
    # both forces accept the mean field fitted in that basis
    excited.force_integrals()
    ground.force_integrals()


def test_a_mismatched_mean_field_is_refused_before_the_walk(monkeypatch):
    warnings.simplefilter('ignore')

    def walked(*args, **kwargs):
        raise AssertionError('the walk started')

    monkeypatch.setattr(excitations, 'adiabatic_energy', walked)
    with pytest.raises(ValueError, match='post-SCF integrals'):
        calc_adiabatic_excitation(spec(), Excitation('singlet'), water(),
                                  df_rhf(OTHER_AUXBASIS))


def test_a_matching_mean_field_starts_the_walk(monkeypatch):
    warnings.simplefilter('ignore')
    started = {}

    def walked(excited, ground, mol, **kwargs):
        started['surfaces'] = (excited, ground)
        return {}

    monkeypatch.setattr(excitations, 'adiabatic_energy', walked)
    calc_adiabatic_excitation(spec(), Excitation('singlet'), water(),
                              df_rhf(AUXBASIS))
    excited, ground = started['surfaces']
    assert excited.auxbasis == ground.auxbasis == AUXBASIS
