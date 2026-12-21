"""The stage pipeline under solvent scheme B, evaluated (formaldehyde cc-pVDZ
in toluene, the AO-product fit on 900 points, the frontier set, the outside
scissor by tiers, TDA, geomeTRIC; here on ISDF-K on 900 pivoted points from
the G3 parent, the DF mean field is in test_photophysics_scheme_b_stages):
s0, vert, s1, t1 and rate run; every record names the scheme; vert's omega
of S1 and T1 are their absorption and the S1 (T1) minimum's its emission,
its energy G_eq there, the walk-versus-vertical gap flagged above the
refreeze bar; T2 and T3 at the T1 minimum each in a loop of its own in T1's
slow charges; the rate table's adiabatic energies are differences of G_eq; a
second launch reads every stage back and evaluates nothing. Every chain the
run builds stands on the run's one admitted quasiparticle set
(`chain.CarriedQPSet`).

Run: python -m pytest tests/test_photophysics_scheme_b_stages_isdf.py
"""
from tests.scheme_b_stages import stages_under_scheme_b


def test_the_stages_under_scheme_b(tmp_path, monkeypatch):
    stages_under_scheme_b(tmp_path, monkeypatch, 'isdf')
