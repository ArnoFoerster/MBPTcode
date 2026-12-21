"""Factors that miss an orbital density on a pivot count that can grow no
further are refused at the reference geometry and warned about after that.

WHAT BREAKS IF THIS FAILS. A solvated scheme-B run died with no record in the
rebuild of a refreeze: the default pivot count had grown to the whole parent
grid, one virtual orbital's relative Coulomb residual stood a hair above the
bar, and the refusal (`UnrepresentedOrbitals`, not a `StepFailed`) reached
nobody who could record it. Where nothing can grow any more and factors were
served before (a walk step, a refreeze, a solvation cycle), the miss is a
numerical event: it is warned about once with the orbitals and their
residuals, flagged 'isdf_orbitals_unrepresented', and the run goes on with
those factors. At the reference geometry, before anything was served, it stays
a refusal; so does a miss on a count that can still grow (it grows).

Water/cc-pVDZ on the G1 grid with an explicit count of GROWN points, whose
residuals pass the bar of the code; the bar is tightened below the largest of
them by a test-only wrapper of the refusal (`tight_bar`).
"""
import functools
import warnings

import numpy as np
import pytest
from pyscf import gto

import src.gradients.rpa.factor_chain as factor_chain
from src.Base.factorization.separable_ri import (UnrepresentedOrbitals,
                                                 unrepresented_remedy)
from src.Base.declaration import Excitation, GroundState
from src.Base.numerical_flags import collecting
from src.Base.stability_record import measured_min_eig_amb
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.gradients.rpa.factor_chain import FrozenFactorization
from src.gradients.rpa.ground_state import RPAGroundStateChain
from tests.test_isdf_pivot_growth import (DEFAULT, GROWN, numerics, rhf,
                                          small_default, water)
from tests.test_isdf_pivot_growth_loop import Builder, HeldChain, model_on

__all__ = ['small_default', 'water']   # the fixtures, used by name

FLAG = 'isdf_orbitals_unrepresented'


@pytest.fixture
def set_bar(monkeypatch, water):
    """(set_bar, bar): set_bar(tol) sets the bar of the chain's residual
    check; bar is half the largest residual of water's GROWN-point factors,
    which those factors then miss."""
    mol, mf = water
    chain = RPAGroundStateChain(mol, rhf, mf=mf,
                                numerics=numerics(mol, GROWN))
    chain.factors_at(mol, mf)
    bar = 0.5 * chain.measured_orbital_residual(mf)
    original = factor_chain.refuse_unrepresented_factors

    def use(tol):
        monkeypatch.setattr(factor_chain, 'refuse_unrepresented_factors',
                            functools.partial(original, tol=tol))
    return use, bar


def test_the_reference_geometry_refuses_before_anything_is_served(
        water, set_bar):
    mol, mf = water
    use, bar = set_bar
    use(bar)
    chain = RPAGroundStateChain(mol, rhf, mf=mf,
                                numerics=numerics(mol, GROWN))
    flags = []
    with collecting(flags), pytest.raises(UnrepresentedOrbitals) as refused:
        chain.factors_at(mol, mf)
    assert not flags and not chain.factorization.served
    assert 'gas phase' in str(refused.value)


def test_a_miss_after_factors_were_served_warns_and_carries_on(water,
                                                               set_bar):
    """A second mean field on the chain's served factorization: its miss is
    flagged with the orbitals and residuals, the factors are handed out."""
    mol, mf = water
    use, bar = set_bar
    chain = RPAGroundStateChain(mol, rhf, mf=mf,
                                numerics=numerics(mol, GROWN))
    use(1.0)
    chain.factors_at(mol, mf)
    assert chain.factorization.served
    use(bar)
    again = rhf(mol)
    flags = []
    with collecting(flags), pytest.warns(RuntimeWarning, match='cannot grow'):
        out = chain.factors_at(mol, again)
    assert [f['flag'] for f in flags] == [FLAG]
    assert 'orbital (residual)' in flags[0]['message']
    assert out[0] is not None
    # measured once on these factors: the second ask is a cache hit, no flag
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('error')
        chain.factors_at(mol, again)
    assert len(flags) == 1
    assert chain.measured_orbital_residual(again) > bar


def test_a_rebuild_after_served_factors_carries_on_at_its_reference(water):
    """A factorization built after served ones (`rebuilt_at`, a loop's next
    chain) has served nothing itself and still carries on."""
    mol, _ = water
    exc = UnrepresentedOrbitals('missed', [10], np.full(24, 0.5))
    fac = FrozenFactorization(mol, numerics(mol, DEFAULT))
    with pytest.raises(UnrepresentedOrbitals):
        fac.refused(mol, exc)
    fac.served = True
    rebuilt = fac.rebuilt_at(mol)
    assert rebuilt.served_before and not rebuilt.served
    flags = []
    with collecting(flags), pytest.warns(RuntimeWarning, match='cannot grow'):
        assert rebuilt.refused(mol, exc) is False
    assert [f['flag'] for f in flags] == [FLAG]
    assert 'worst' not in flags[0]['message'] and '10 (0.5)' in flags[0][
        'message']
    # a default count short of the parent still grows, never carries on
    default = FrozenFactorization(mol, numerics(mol))
    default.served_before = True
    assert default.can_grow()
    # the whole parent: nothing grows any more
    default.parent_size = default.M
    with collecting(flags), pytest.warns(RuntimeWarning, match='cannot grow'):
        assert default.refused(mol, exc) is False
    fresh = FrozenFactorization(mol, numerics(mol))
    fresh.parent_size = fresh.M
    with pytest.raises(UnrepresentedOrbitals, match='whole|as far as'):
        fresh.refused(mol, exc)


def test_the_state_model_marks_the_chains_after_a_refreeze(water):
    mol, mf = water
    fac = FrozenFactorization(mol, numerics(mol, DEFAULT))
    for rebuilds, expect in ((0, False), (1, True)):
        built = Builder()
        state = model_on(mol, fac, built)
        state.chain = None
        state.rebuilds = rebuilds
        built.__class__.__call__ = (
            lambda self, *a, _fac=fac, **kw: HeldChain(_fac))
        fac.served_before = False
        state._chain(mf)
        assert fac.served_before is expect
    fresh = model_on(mol, fac, Builder())
    assert fresh.refrozen(mol)._served_before is True


def test_the_remedy_names_what_applies():
    gas, solvent = unrepresented_remedy(False), unrepresented_remedy(True)
    assert 'density-fitted route' in gas and 'gas phase' in gas
    assert 'finer parent grid' in solvent and 'gas-phase only' in solvent
    assert 'solve_bse_df' not in solvent


def test_a_gas_phase_refusal_with_a_metric_root_names_the_gas_remedy(
        monkeypatch):
    """The remedy follows the environment, never the metric root: a gas
    phase run handing its bare root gets the density-fitted route, one whose
    environment screens (or that says it is solvated) the finer grid."""
    import src.Base.factorization.separable_ri as sri
    rel = np.array([0.5, 1e-6])
    monkeypatch.setattr(sri, 'orbital_density_residual',
                        lambda *a, **kw: (rel, rel))
    C = np.eye(2)

    def refusal(**kw):
        with pytest.raises(UnrepresentedOrbitals) as refused:
            sri.refuse_unrepresented_orbitals(None, None, C, None, None,
                                              tol=1e-3, **kw)
        return str(refused.value)

    for gas in (refusal(root=np.eye(3)), refusal(),
                refusal(environment=type('Gas', (), {'screens': False})())):
        assert 'density-fitted route' in gas and 'finer parent grid' not in gas
    for solvated in (refusal(root=np.eye(3), solvent=True),
                     refusal(environment=type('Pcm', (), {'screens': True})())):
        assert 'finer parent grid' in solvated


@pytest.mark.parametrize('solver', ['dense', 'davidson'])
def test_a_measuring_block_records_min_eig_amb_and_moves_nothing(water,
                                                                 solver):
    """Inside `measured_min_eig_amb` the chain's BSE solve records the lowest
    eigenvalue of (A - B) in Ha, the same on either solver; the energy and
    the roots are the ones of a solve outside it, bit for bit."""
    mol, mf = water
    def surface():
        return potential_energy_surface(
            mol, rhf, ground_state=GroundState('dft', 'hf'),
            excitation=Excitation('singlet'), solver=solver,
            numerics=numerics(mol), mf=mf)

    sink = []
    with measured_min_eig_amb(sink):
        inside = surface().total_energy(mol, mf)
    outside = surface().total_energy(mol, mf)
    assert len(sink) == 1 and 0.0 < sink[0] < 2.0
    assert np.array_equal(np.asarray(inside), np.asarray(outside))
