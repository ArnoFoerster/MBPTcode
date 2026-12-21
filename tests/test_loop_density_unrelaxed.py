"""An excited state's solvation loop can build its charges on the unrelaxed
(amplitude) density, for energy-only loops alone
(Numerics solvent.loop_density; src.environments.solvation_loop.equilibrate,
src.gradients.gwbse.state_model.GWBSEState).

WHAT BREAKS IF THIS FAILS. A scheme-B loop builds its charges on the state's
relaxed density dOmega/dh, which folds through the quasiparticle equation:
on benzene-TCNE's bright CT state in water (cc-pVDZ, G0W0-BSE) the
relaxation through contested quasiparticles raises |delta mu| from 6.75 to
7.80 au and the first-order state-specific shift from -0.49 to -0.67 eV.
'unrelaxed' takes the Casida amplitude density instead. The loop's G is then
not stationary in the charges, so:

- 'relaxed' is the default and leaves every identity as it was;
- an energy-only loop (settle=True: a vertical's) runs on it, the state model
  asking its chain for the unrelaxed density;
- a loop whose force or charges may be taken (settle=False: a walk's, a
  force's, a vertical whose charges seed a walk) refuses it by name, and so
  does GWBSEState.force;
- the reference (spin None) always hands its own SCF density;
- the photophysics command line carries --loop-density into the Numerics.

Run: python -m pytest -q tests/test_loop_density_unrelaxed.py
"""
import os
import sys
import warnings
from dataclasses import replace
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.numerics import Numerics, SolventNumerics
from src.environments import solvation_loop as sl
from src.gradients.gwbse.state_model import GWBSEState

from test_solvation_loop_starts import Field, Result

UNRELAXED = Numerics(solvent=SolventNumerics(loop_density='unrelaxed'))


class State:
    """One state of density d in the charges of h; loop_density as asked."""

    def __init__(self, loop_density='relaxed', numerics=None):
        self.loop_density = loop_density
        self.numerics = numerics or Numerics()

    def __call__(self, h, e):
        return Result(float(h[0, 0]) * 0.5 + e, np.array([[0.5]]))


def test_the_default_is_relaxed_and_keeps_the_identity():
    assert SolventNumerics().loop_density == 'relaxed'
    default = Numerics()
    assert replace(default, solvent=replace(default.solvent,
                                            loop_density='relaxed')).identity() \
        == default.identity()
    assert UNRELAXED.identity() != default.identity()
    with pytest.raises(ValueError, match='loop_density'):
        SolventNumerics(loop_density='half')


def test_an_energy_only_loop_runs_on_the_unrelaxed_density():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = sl.equilibrate(State('unrelaxed', UNRELAXED), Field(), settle=True,
                           numerics=UNRELAXED)
    assert r.converged


def test_a_loop_whose_force_or_charges_may_be_taken_refuses_it():
    """Before the option existed there was nothing to refuse; the refusal is
    the guard that keeps a walk off a non-stationary G."""
    with pytest.raises(ValueError, match='loop_density'):
        sl.equilibrate(State('unrelaxed', UNRELAXED), Field(), settle=False,
                       numerics=UNRELAXED)


def test_a_vertical_runs_on_it():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        v = sl.vertical_energies(lambda: State(numerics=UNRELAXED),
                                 lambda: State('unrelaxed', UNRELAXED),
                                 Field(), numerics=UNRELAXED)
    assert v['converged'] and np.isfinite(v['absorption'])


def model(spin, numerics):
    m = GWBSEState.__new__(GWBSEState)
    m.mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    m.spin, m.numerics, m.mf = spin, numerics, None
    return m


def test_the_gwbse_model_asks_its_chain_for_the_density_named():
    asked = []
    chain = SimpleNamespace(
        excitation=lambda mol, mf: 0.1,
        excitation_density=lambda mol, mf, relaxed, frozen_field:
            asked.append(relaxed) or np.zeros((2, 2)),
        qp_branch_log=[])
    for numerics, want in ((Numerics(), True), (UNRELAXED, False)):
        m = model('singlet', numerics)
        m._scf = lambda h, e: SimpleNamespace(info={'flags': []})
        m._chain = lambda mf: chain
        m._ground_state = lambda r, e: (0.0, np.zeros((2, 2)), {})
        m._evaluate(np.zeros((2, 2)), 0.0)
        assert asked[-1] is want
    assert model(None, UNRELAXED).loop_density == 'relaxed'


def test_the_gwbse_force_refuses_the_unrelaxed_density():
    with pytest.raises(ValueError, match='loop_density'):
        model('singlet', UNRELAXED).force(np.zeros((2, 2)), 0.0)


def test_the_command_line_carries_it():
    from src.photophysics.cli import loop_numerics_of
    args = SimpleNamespace(solvent_scheme='scheme-b-noneq', loop_tol_q=None,
                           loop_tol_energy=None, loop_tolerance=None,
                           loop_starts=None, loop_density='unrelaxed',
                           scf_conv_tol=None)
    assert loop_numerics_of(args)['solvent']['loop_density'] == 'unrelaxed'
    args.loop_density = None
    assert loop_numerics_of(args)['solvent']['loop_density'] == 'relaxed'
