"""The stage pipeline under solvent scheme B, evaluated, shared by
test_photophysics_scheme_b_stages (the DF mean field) and
test_photophysics_scheme_b_stages_isdf (ISDF-K), one route per file so each
fits CI's per-file limit; `stages_under_scheme_b` states what it checks.
"""
import pytest

from src.Base.numerics.constants import (HARTREE_TO_EV, HARTREE_TO_MEV,
                                         REFREEZE_TOL_MEV)
from src.photophysics import chain, stages
from src.photophysics.stages import run_tadf
from src.photophysics.store import Store
from tests.photophysics_cases import (FORMALDEHYDE_B, declaration, refusing,
                                      scf_route)


def stages_under_scheme_b(tmp_path, monkeypatch, route):
    """Formaldehyde cc-pVDZ in toluene on the mean field `route` ('df', or
    'isdf' on 900 pivoted points from the G3 parent): s0, vert, s1, t1 and
    rate run; every record names the scheme; vert's omega of S1 and T1 are
    their absorption and the S1 (T1) minimum's its emission, its energy G_eq
    there, the walk-versus-vertical gap flagged above the refreeze bar; T2
    and T3 at the T1 minimum each in a loop of its own in T1's slow charges;
    the rate table's adiabatic energies are differences of G_eq; a second
    launch reads every stage back and evaluates nothing. Every chain the run
    builds stands on the run's one admitted quasiparticle set
    (`chain.CarriedQPSet`)."""
    d = declaration(*FORMALDEHYDE_B, *scf_route(route, 900))
    # every chain the run builds, and the explicit set it stands on
    built = []
    real = chain.surface_of

    def recording(*args, **kwargs):
        out = real(*args, **kwargs)
        built.append(tuple(out.realization.qp_explicit))
        return out
    monkeypatch.setattr(chain, 'surface_of', recording)
    out = run_tadf(d, Store(tmp_path, d), max_memory=4000)
    monkeypatch.undo()
    # ONE set over the run's surfaces (vertical, walks, refreezes, minima,
    # T2 and T3), unless an orbital was absorbed into it
    store = Store(tmp_path, d)
    carried = stages.Run(d, store, 4000).qp_carried
    assert len(built) > 3 and not carried.empty
    if not carried.absorbed:
        assert set(built) == {built[0]}
    for name in ('s0', 'hess', 'vert', 's1', 't1', 'rate'):
        assert out[name]['solvent_scheme'] == 'scheme-b-eq'
    vert, s1, t1 = out['vert'], out['s1'], out['t1']
    for key in ('S1', 'T1'):
        assert vert['props']['omega'][key] * HARTREE_TO_EV == pytest.approx(
            vert['absorption_eV'][key], abs=1e-12)
    assert s1['props']['energy']['S1'] == s1['G_eq']
    assert s1['props']['omega']['S1'] * HARTREE_TO_EV == pytest.approx(
        s1['emission_eV'], abs=1e-12)
    assert t1['props']['energy']['T1'] == t1['G_eq']
    # the walk's G_eq against the vertical's at the minimum, flagged above the
    # refreeze bar (both walks are refrozen)
    for rec in (s1, t1):
        assert rec['walk_vs_vertical_flag'] == (
            abs(rec['walk_vs_vertical_G_Ha']) > REFREEZE_TOL_MEV / HARTREE_TO_MEV)
        assert ('walk_vs_vertical' in rec['numerical_flags']) == \
            rec['walk_vs_vertical_flag']
    # adiabatic dE_ST of the table is the difference of G_eq at each minimum
    adiabatic = (s1['G_eq'] - t1['G_eq']) * HARTREE_TO_EV
    rate = out['rate']
    assert rate['dE_ST_adiabatic_eV'] == pytest.approx(adiabatic, abs=1e-9)
    assert rate['S1_adiabatic_eV'] == pytest.approx(
        (s1['G_eq'] - vert['props']['e0']) * HARTREE_TO_EV, abs=1e-9)

    # T2 and T3 at the T1 minimum, each its own loop in T1's slow charges
    above = t1['triplets_above']
    assert set(above) == {'T2', 'T3'}
    assert all(v['converged'] for v in above.values())
    assert 0.0 < above['T2']['vertical_eV'] <= above['T3']['vertical_eV']

    # a second launch evaluates nothing
    monkeypatch.setattr(stages.state_specific, 'vertical', refusing(
        'a stored vertical was evaluated again'))
    monkeypatch.setattr(stages.SolvatedSurface, 'total_energy', refusing(
        'a stored walk was evaluated again'))
    again = run_tadf(d, Store(tmp_path, d), max_memory=4000)
    for name in ('vert', 's1', 't1'):
        assert again[name]['props']['e0'] == out[name]['props']['e0']
