"""Scheme-B forces, evaluated, on formaldehyde aug-cc-pVDZ (the AO-product fit
on 900 points) on the DF mean field: the arms of `FORMALDEHYDE_ARMS`, G_eq
of S0, S1 and T1 and G_neq(S1 | S0).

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

Run: python -m pytest tests/test_photophysics_scheme_b_forces_formaldehyde.py
"""
import pytest

from tests.scheme_b_force_gate import FORMALDEHYDE_ARMS, force_gate


@pytest.mark.filterwarnings(
    'error::src.environments.solvation_loop.SolvationNotConverged')
@pytest.mark.parametrize('scheme, kernel, kind', FORMALDEHYDE_ARMS)
def test_the_force_is_the_derivative_of_the_surface(tmp_path, scheme, kernel, kind):
    force_gate(tmp_path, 'formaldehyde', 'df', scheme, kernel, kind)
