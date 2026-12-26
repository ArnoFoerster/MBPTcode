"""Scheme-B forces, evaluated, on the ISDF-K mean field of water (the
AO-product fit on 600 points from the G3 parent, frozen on the surface's
first geometry): the arms of `ISDF_ARMS`, G_eq of S0, S1 and T1 and
G_neq(S1 | S0), whose force holds the response of S0's loop on that mean
field; and G_eq of S1 on a global hybrid, whose exchange skeletons are all on
the bare operator (the arms' range-separated reference has two).

The gate itself (`scheme_b_force_gate.force_gate`), in toluene with the
AO-product fit, SCF to 1e-12 / 1e-12, loops to 1e-9 e / 1e-12 Ha, a loop at its
cycle cap failing the gate, against five-point differences of the surface's
energy along a random direction on the same surface (h = 2e-3 Bohr), within
1e-8 Ha/Bohr, every arm on the admitted quasiparticle set. Scheme B has no
density-fitted route: its forces are gated against their own energy. The
other mean fields and molecules are in the other
test_photophysics_scheme_b_forces* files (one per file, so each fits CI's
per-file limit), the stages in test_photophysics_scheme_b_stages, the restart
in test_photophysics_scheme_b_restart, the saddle check and the full-BSE
fallback in test_photophysics_scheme_b_saddle.

Run: python -m pytest tests/test_photophysics_scheme_b_forces_isdf.py
"""
import pytest

from tests.scheme_b_force_gate import ISDF_ARMS, force_gate


@pytest.mark.filterwarnings(
    'error::src.environments.solvation_loop.SolvationNotConverged')
@pytest.mark.parametrize('scheme, kernel, kind', ISDF_ARMS)
def test_the_force_is_the_derivative_of_the_surface(tmp_path, scheme, kernel, kind):
    force_gate(tmp_path, 'water', 'isdf', scheme, kernel, kind)


@pytest.mark.filterwarnings(
    'error::src.environments.solvation_loop.SolvationNotConverged')
def test_the_force_on_a_global_hybrid(tmp_path):
    force_gate(tmp_path, 'water', 'isdf', 'scheme-b-eq', 'tda', 'singlet',
               extra=('--reference', 'bhandhlyp'))
