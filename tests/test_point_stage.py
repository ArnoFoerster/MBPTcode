"""The point stage: energy-only scheme-B equilibrium loops at R0, G_eq of
each state asked for (--stages point, --point-states;
src.photophysics.stages.point_energies).

WHAT BREAKS IF THIS FAILS. A state's G_eq at a given geometry (E_S0 at R_S0,
E_S1 at R_S1, E_T1 at R_T1, the adiabatic energies of a relaunch) had no
stage of its own: the vertical gave them as legs of its spectrum, with the
singlet's AND the triplet's four loops each (the two non-equilibrium ones
included) and a property evaluation, ~8 loops where 1-2 are wanted.
Now:

1. 'point' runs S0's settled equilibrium loop and each excited state's from
   S0's charges, no other loop: two loops for S0 and S1, and nothing beyond;
2. its G_eq are the vertical's equilibrium legs at the same geometry
   (eq_ground, and the singlet's and the triplet's eq_state), within the
   loop's energy tolerance;
3. a relaunch asking for another state adds it to the one record, a relaunch
   with every state stored evaluates nothing;
4. it is opt-in (not a default stage), takes no walk recipe, and is refused
   outside scheme B.

Formaldehyde cc-pVDZ in toluene, scheme B on the DF mean field (the tests'
scheme-B run), R0 the input geometry, properties 'energies'.

Run: python -m pytest -q tests/test_point_stage.py
"""
import pytest

from src.environments import solvation_loop as sl
from src.photophysics import stages
from src.photophysics.declaration import DeclarationRefused
from src.photophysics.recipes import recipe_for
from src.photophysics.stages import StageRefused, run_tadf, stages_of
from src.photophysics.store import Store
from tests.photophysics_cases import FORMALDEHYDE_B, declaration, refusing

POINT = (*FORMALDEHYDE_B, '--r0', 'input', '--properties', 'energies')


def counted(monkeypatch):
    """Every `solvation_loop.equilibrate` call from here on, by its model."""
    calls, real = [], sl.equilibrate

    def equilibrate(state, field, *a, **kw):
        calls.append(kw.get('slow') is not None)
        return real(state, field, *a, **kw)
    monkeypatch.setattr(sl, 'equilibrate', equilibrate)
    return calls


def test_the_point_stage_is_the_vertical_equilibrium_legs(tmp_path,
                                                          monkeypatch):
    # 1. S0 and S1 alone: two loops, both in equilibrium
    d = declaration(*POINT, '--point-states', 'S0,S1')
    calls = counted(monkeypatch)
    out = run_tadf(d, Store(tmp_path, d), max_memory=4000,
                   stages=('s0', 'point'))
    monkeypatch.undo()
    assert calls == [False, False]
    point = out['point']
    assert set(point['states']) == {'S0', 'S1'}
    assert point['r0'] == 'input' and point['solvent_scheme'] == 'scheme-b-eq'
    for entry in point['states'].values():
        assert entry['converged'] and entry['cycles'] > 0
    assert point['states']['S1']['G_eq'] > point['states']['S0']['G_eq']
    first = {k: dict(v) for k, v in point['states'].items()}
    # 2-3. every state and the vertical: T1 added, S0 and S1 kept as stored
    full = declaration(*POINT)
    calls = counted(monkeypatch)
    out = run_tadf(full, Store(tmp_path, full), max_memory=4000,
                   stages=('s0', 'vert', 'point'))
    monkeypatch.undo()
    point, vert = out['point'], out['vert']
    assert set(point['states']) == {'S0', 'S1', 'T1'}
    for s in ('S0', 'S1'):
        assert point['states'][s] == first[s]
    tol = full.numerics.solvent.loop_tol_energy
    legs = vert['absorption_G']
    assert point['states']['S0']['G_eq'] == pytest.approx(
        legs['S1']['eq_ground'], abs=tol)
    assert point['states']['S1']['G_eq'] == pytest.approx(
        legs['S1']['eq_state'], abs=tol)
    assert point['states']['T1']['G_eq'] == pytest.approx(
        legs['T1']['eq_state'], abs=tol)
    # 3. all stored: nothing evaluated
    monkeypatch.setattr(sl, 'equilibrate', refusing(
        'a stored point was evaluated again'))
    monkeypatch.setattr(stages.state_specific, 'vertical', refusing(
        'a stored vertical was evaluated again'))
    again = run_tadf(full, Store(tmp_path, full), max_memory=4000,
                     stages=('s0', 'vert', 'point'))
    assert again['point']['states'] == point['states']


def test_it_is_opt_in_takes_no_recipe_and_needs_scheme_b(tmp_path):
    d = declaration(*POINT)
    assert 'point' not in stages_of(d.rate_model)
    assert recipe_for(None, ('s0', 'point')) is None
    with pytest.raises(DeclarationRefused, match='point_states'):
        declaration('--point-states', 'S1')            # gas: no loop
    with pytest.raises(DeclarationRefused, match='each once'):
        declaration(*POINT, '--point-states', 'S1,S1')
    with pytest.raises(DeclarationRefused, match='each once'):
        declaration(*POINT, '--point-states', 'S2')
    gas = declaration('--r0', 'input')
    with pytest.raises(StageRefused, match='scheme B'):
        run_tadf(gas, Store(tmp_path, gas), max_memory=4000,
                 stages=('s0', 'point'))
