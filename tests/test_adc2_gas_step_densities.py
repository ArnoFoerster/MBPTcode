"""A gas-phase step of an ADC(2) walk builds no relaxed density
(`ADC2State.defer_densities`, set by `SolvatedSurface` on a gradient's call
where the medium has no sites). Water 6-31G (bent, non-symmetric), frozen 1,
cc-pvdz-ri / cc-pvdz-jkfit, the singlet, 3 roots, root 0, dense force route.

  1. a call with the switch set builds neither the MP2 relaxed density nor the
     excited relaxed density, says info['densities'] = 'not evaluated' and has
     a NaN state dipole; its energy is the full call's within 1e-10 Ha (E_MP2
     from the fold's MP1 pass), and the force after it is the force after a
     full call (the same solve).
  2. on a gas `SolvatedSurface` a gradient's call leaves the densities out and
     logs 'not evaluated'; an energy evaluation (the walk's converged point)
     builds both and the gradient after it does not change.
  3. in a continuum (charges to equilibrate) a gradient's call builds both
     densities and logs 'evaluated'; the switch is never set there.
  4. an unscaled model only: with spin scaling the call builds them as before.
  5. a walk stopped at its step cap, and one resumed from its checkpoint, log
     'not evaluated' on every gas step and build the densities at the geometry
     they return (`total_energy`, as the walk drivers call it).

Run: python -m pytest -s tests/test_adc2_gas_step_densities.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.Base.numerics.numerics import Numerics
from src.environments.reaction_field import ContinuumField, NoMedium
from src.environments.solvent_screening import SolventScreening
from src.gradients import df_correlation_force as dcf
from src.gradients import solvated_surface
from src.gradients.adc import ee_state_model
from src.gradients.adc.ee_state_model import ADC2State
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.state_models import HFState, MP2State
from tests.adc_common import ATOMS, AUX, NF, ROOT_CONV_TOL, make_scf_loop, molecule

MOL = molecule(ATOMS)
NUMERICS = Numerics(adc={'conv_tol': ROOT_CONV_TOL})


class Counters:
    """Counts the excited and the MP2 relaxed-density builds while installed."""

    def __enter__(self):
        self.excited = self.mp2 = 0
        self.saved = (ee_state_model.relaxed_densities, dcf.mp2_density)

        def excited(*a, **k):
            self.excited += 1
            return self.saved[0](*a, **k)

        def mp2(*a, **k):
            self.mp2 += 1
            return self.saved[1](*a, **k)
        ee_state_model.relaxed_densities, dcf.mp2_density = excited, mp2
        return self

    def __exit__(self, *exc):
        ee_state_model.relaxed_densities, dcf.mp2_density = self.saved


def model(spin_scaling=None, env=None):
    mp2 = MP2State(HFState(MOL, make_scf_loop), NF, AUX, force_route='dense',
                   numerics=NUMERICS, spin_scaling=spin_scaling)
    return ADC2State(mp2, 'singlet', 0, 3, env)


def gas_operator():
    return np.zeros((MOL.nao, MOL.nao)), 0.0


def test_a_call_with_the_switch_builds_no_density_and_the_same_energy_and_force():
    h, e = gas_operator()
    full = model()
    with Counters() as c:
        r_full = full(h, e)
    assert (c.excited, c.mp2) == (1, 1)
    F_full, _ = full.force(h, e)
    skip = model()
    skip.defer_densities = True
    with Counters() as c:
        r = skip(h, e)
    assert (c.excited, c.mp2) == (0, 0)
    assert r.info['densities'] == 'not evaluated'
    assert 'densities' not in r_full.info
    assert np.all(np.isnan(r.info['delta_dipole']))
    assert abs(r.energy - r_full.energy) < 1e-10
    assert abs(r.info['e_mp2'] - r_full.info['e_mp2']) < 1e-10
    F, _ = skip.force(h, e)
    assert np.max(np.abs(F - F_full)) < 1e-9


def test_spin_scaled_model_builds_its_densities():
    h, e = gas_operator()
    scaled = model('scs')
    scaled.defer_densities = True
    with Counters() as c:
        r = scaled(h, e)
    assert (c.excited, c.mp2) == (1, 1) and 'densities' not in r.info


def gas_surface():
    return SolvatedSurface(MOL, NoMedium, lambda mol, field: model(), label='S1 gas',
                           numerics=NUMERICS)


def test_gas_surface_steps_skip_the_densities_and_the_converged_point_builds_them():
    surf = gas_surface()
    with Counters() as c:
        F, energy, _ = surf.total_gradient(MOL)
    assert (c.excited, c.mp2) == (0, 0)
    assert surf.loop_log[-1]['densities'] == 'not evaluated'
    with Counters() as c:
        e_point = surf.total_energy(MOL)
    assert (c.excited, c.mp2) == (1, 1)
    assert abs(e_point - energy) < 1e-10
    F2, _, _ = surf.total_gradient(MOL)
    assert np.max(np.abs(F2 - F)) < 1e-9


def test_a_continuum_keeps_both_densities():
    field = lambda mol: ContinuumField.from_environment(
        SolventScreening(mol, solvent='toluene'))
    surf = SolvatedSurface(MOL, field,
                           lambda mol, f: model(env=f.transition_environment()),
                           label='S1 toluene', numerics=NUMERICS)
    with Counters() as c:
        surf.total_gradient(MOL)
    assert c.excited >= 1 and c.mp2 >= 1
    assert surf.loop_log[-1]['densities'] == 'evaluated'
    assert not surf.last['state'].defer_densities


# ---- the walk's ends: a step cap, and a resume ------------------------------

def formaldehyde():
    from pyscf import gto
    return gto.M(atom='C 0 0 0; O 0 0 1.21; H 0 0.94 -0.59; H 0 -0.94 -0.59',
                 basis='6-31g', verbose=0)


def walk_surface(mol):
    return SolvatedSurface(mol, NoMedium,
                           lambda m, field: ADC2State(
                               MP2State(HFState(m, make_scf_loop), 1, AUX,
                                        force_route='dense', numerics=NUMERICS),
                               'singlet', 0, 3, None),
                           label='S1 gas', numerics=NUMERICS)


def capped(cycles, **kw):
    from src.properties.optimize import optimize
    mol = formaldehyde()
    numerics = Numerics(adc={'conv_tol': ROOT_CONV_TOL}, walk={'max_cycle': cycles})
    surf = walk_surface(mol)
    m, info = optimize(surf, mol, numerics=numerics, nudge=0, verbose=False, **kw)
    return surf, m, info


def test_a_walk_stopped_at_its_step_cap_has_the_densities_at_its_returned_point():
    """Every step of the capped walk logs 'not evaluated'; the walk drivers
    then evaluate the geometry it returns with `total_energy` (converged or
    not), which builds both densities: the record is explicit and the point
    has them."""
    surf, m, info = capped(2)
    assert not info['converged']
    final = info.get('final_surface', surf)
    assert final.loop_log and all(e['densities'] == 'not evaluated'
                                  for e in final.loop_log)
    with Counters() as c:
        final.total_energy(m)
    assert (c.excited, c.mp2) == (1, 1)


def test_a_resumed_walk_keeps_deferring_and_its_returned_point_builds_them():
    states = []
    capped(2, checkpoint=lambda s: states.append(s))
    assert len(states) >= 2
    surf, m, info = capped(4, resume=states[-1])
    final = info.get('final_surface', surf)
    assert info['resume']['evaluations_reused'] >= 1
    assert final.loop_log and all(e['densities'] == 'not evaluated'
                                  for e in final.loop_log)
    with Counters() as c:
        final.total_energy(m)
    assert (c.excited, c.mp2) == (1, 1)
