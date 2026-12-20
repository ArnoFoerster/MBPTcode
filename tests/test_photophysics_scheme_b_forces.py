"""Scheme-B forces, evaluated, on the DF mean field of water: S0, S1 and T1 on
the stage pipeline's own scheme-B surfaces for every arm of `ARMS`: G_eq on
the Tamm-Dancoff and the full BSE, G_eq without the singlet's linear response
(scheme-b-eq-bare), and G_neq(X | S0) of scheme-b-noneq.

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

Run: python -m pytest tests/test_photophysics_scheme_b_forces.py
"""
import pytest

from tests.scheme_b_force_gate import ARMS, force_gate


@pytest.mark.filterwarnings(
    'error::src.environments.solvation_loop.SolvationNotConverged')
@pytest.mark.parametrize('scheme, kernel, kind', ARMS)
def test_the_force_is_the_derivative_of_the_surface(tmp_path, scheme, kernel, kind):
    force_gate(tmp_path, 'water', 'df', scheme, kernel, kind)
