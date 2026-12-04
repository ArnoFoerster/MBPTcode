"""A default pivot count that runs short grows in a solvent loop and at a
walk's refreeze as it does in a gas walk, and the grown count is carried to
every later chain; an explicit count is refused as it is.

A scheme-B state model (`GWBSEState`) answers a `PivotsShort` raised in a
loop cycle (`refreeze_here`): it asks for the grown count
(`FrozenFactorization.ask_more_points`, warned and flagged
'isdf_pivots_grown') and builds its next chain on it; a model refrozen by a
walk (`refrozen`) carries the count its chain grew to or was asked for.
Every rebuild of a factorization keeps its declared runtime radii.

Water/cc-pVDZ Hartree-Fock on the G1 grid with the default count made too
small (`test_isdf_pivot_growth.small_default`); the chain the model holds is
a stand-in around a real factorization.
"""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.declaration import Excitation, GroundState
from src.Base.factorization.separable_ri import UnrepresentedOrbitals
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import STATE_MODEL_SCF_GRAD_TOL
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.state_model import GWBSEState
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.gradients.rpa.chain_settings import with_setting
from src.gradients.rpa.factor_chain import FrozenFactorization, PivotsShort
from src.photophysics import chain as photophysics_chain
from tests.photophysics_cases import declaration
from tests.test_isdf_pivot_growth import (DEFAULT, GROWN, numerics, rhf,
                                          small_default, water)

__all__ = ['small_default', 'water']   # the fixtures, used by name


def missed():
    return UnrepresentedOrbitals('missed', [10], np.full(24, 0.5))


class Conventions:
    def absorbed_at_keys(self):
        return ()


class Follower:
    def following(self):
        return None


class HeldChain:
    """What a state model reads of its chain when it rebuilds it."""

    def __init__(self, factorization):
        self.factorization = factorization
        self.conventions = Conventions()
        self.follower = Follower()

    def absorb_groups(self, groups):
        return self


def make_scf(mol):
    mf = scf.RHF(mol)
    mf.conv_tol_grad = STATE_MODEL_SCF_GRAD_TOL
    return mf


class Builder:
    """A chain builder (`DeclaredChain`'s place) that records its calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, mol, mf, spin, state, bse_tda, environment, **kw):
        self.calls.append(kw)
        return HeldChain(None)


def model_on(mol, factorization, builder=None):
    state = GWBSEState(mol, make_scf, 'singlet', numerics=Numerics(),
                       build_chain=builder)
    state.chain = HeldChain(factorization)
    return state


def test_a_loop_cycle_short_of_pivots_grows_and_carries(water,
                                                        small_default):
    mol, mf = water
    fac = FrozenFactorization(mol, numerics(mol))
    assert fac.M == DEFAULT
    builder = Builder()
    state = model_on(mol, fac, builder)
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        event = state.refreeze_here(PivotsShort(missed(), fac))
    assert event['refrozen'] and state.chain is None
    assert event['pivot_points'] == {'refused': DEFAULT, 'asked': GROWN}
    assert [f['flag'] for f in flags] == ['isdf_pivots_grown']
    state._chain(mf)
    assert builder.calls == [{'pivot_floor': GROWN}]


def test_an_explicit_count_is_not_grown_in_the_loop(water, small_default):
    mol, _ = water
    fac = FrozenFactorization(mol, numerics(mol, DEFAULT))
    state = model_on(mol, fac)
    flags = []
    with collecting(flags):
        event = state.refreeze_here(PivotsShort(missed(), fac))
    assert event['refrozen'] is False and 'cannot grow' in event['reason']
    assert state.chain is not None and flags == []


def test_a_walk_refreeze_carries_the_grown_count(water, small_default):
    mol, _ = water
    fac = FrozenFactorization(mol, numerics(mol))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert fac.ask_more_points(missed())
    state = model_on(mol, fac)
    assert state.refrozen(mol)._pivot_floor == GROWN
    grown = model_on(mol, FrozenFactorization(mol, numerics(mol),
                                              pivot_floor=GROWN))
    assert grown.refrozen(mol)._pivot_floor == GROWN
    plain = model_on(mol, FrozenFactorization(mol, numerics(mol, DEFAULT)))
    assert plain.refrozen(mol)._pivot_floor is None


def test_a_chain_is_built_on_the_carried_count(water, small_default):
    """The entry point builds the chain's factorization on the count
    carried to it ('pivot_floor'), which it then does not grow again."""
    mol, mf = water
    surface = potential_energy_surface(
        mol, rhf, ground_state=GroundState('dft', 'hf'),
        excitation=Excitation('singlet'), numerics=numerics(mol), mf=mf,
        pivot_floor=GROWN)
    assert (surface.factorization.M,
            surface.factorization.pivots_grown) == (GROWN, GROWN)


def test_the_declared_chain_takes_the_carried_count(monkeypatch):
    d = declaration('--environment', 'toluene', '--relaxed-solvation',
                    'equilibrium', '--solvent-scheme', 'scheme-b-eq',
                    '--scf', 'df', '--qp-states', 'admitted')
    seen = []

    def surface_of(spec, *args, **kwargs):
        seen.append(dict(spec.options))
        return object()

    monkeypatch.setattr(photophysics_chain, 'surface_of', surface_of)
    monkeypatch.setattr(photophysics_chain, 'driven_chain', lambda s: s)
    built = photophysics_chain.DeclaredChain(d)
    # the run's quasiparticle set stays empty: each call is a first chain
    built.carried = SimpleNamespace(empty=True, hold=lambda held: None)
    mol = gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    tda = d.kernel == 'bse-tda'
    built(mol, None, 'singlet', 0, tda, None)
    built(mol, None, 'singlet', 0, tda, None, pivot_floor=GROWN)
    assert seen[0].get('pivot_floor') is None
    assert seen[1]['pivot_floor'] == GROWN


def test_a_rebuild_keeps_the_runtime_radii(water):
    """`rebuilt_at` declares the runtime radii again, and the record keeps
    them; a record without the field reads them as not declared."""
    mol, _ = water
    n = with_setting(numerics(mol), 'isdf.runtime_radii', True)
    fac = FrozenFactorization(mol, n)
    assert fac.runtime_radii and fac.rebuilt_at(mol).runtime_radii
    record = fac.to_record()
    assert record['runtime_radii'] is True
    assert FrozenFactorization.from_record(record).runtime_radii
    plain = FrozenFactorization(mol, numerics(mol)).to_record()
    assert 'runtime_radii' not in plain
    assert FrozenFactorization.from_record(plain).runtime_radii is False

