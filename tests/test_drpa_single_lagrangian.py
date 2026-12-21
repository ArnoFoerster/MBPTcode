"""The dRPA E_0 + Omega force as ONE Lagrangian.

`rpa_bse_surface.single_lagrangian_force` lets E_c^dRPA's adjoints ride the
excitation's nuclear assembly (one multiplier solve, one fit adjoint) and
takes E_HF's coefficient-fixed derivative as one Hartree-Fock skeleton on the
Kohn-Sham orbitals (`exchange_double_counting.reference_skeleton_force`).
Both are exact, so the force is the composed one of the two halves

    F_composed = dE_c/dR (its own assembly) + mean_field_force
                 + exx_double_counting_skeleton + dOmega/dR (its own assembly)

to the multiplier solve's tolerance. Water (bent, rounded), cc-pVDZ, density
fitted references, G0W0-BSE on the G1 grid.

  1. the reference skeleton: one Hartree-Fock skeleton on the reference's
     orbitals equals mean_field_force + exx_double_counting_skeleton on HF,
     BHLYP, B3LYP, PBE and CAM-B3LYP references, within REFERENCE_BAR.
  2. the collapse is refused, by name, on a mean field carrying a continuum
     or a VV10 kernel, and the surface then adds the two halves' forces.
  3. gas phase: the single-Lagrangian S1 force equals the composed force on
     HF and BHLYP references, on the replicated fit and on the row fit,
     within FORCE_BAR; the S0 force (`RPAGroundStateChain.total_gradient`)
     equals its composed form too.
  4. scheme B: the force of the dRPA S1 model in fixed toluene charges
     with its transition environment (`GWBSEState.force`) equals the
     composed force within FORCE_BAR (the loop converged to LOOP_TOL_Q,
     above its noise floor): the excited half dresses the
     interaction, so the ground's D adjoint joins its bare gauge. Both
     relaxed densities of the converged cycle solved their multipliers, and
     the force sums them (`SummedMultiplier`): it solves none, and it
     equals the force that solves the summed right-hand side once.
  5. charged states: E_0 -/+ eps^QP (`RPAQPSurface`) as one Lagrangian
     equals its composed force on an ionization and an attachment.

FORCE_BAR: the measured gap is 2e-13 (BHLYP) and 6e-13 (HF) Ha/Bohr on the
replicated fit (workstation, 2 threads); the multiplier solve stops at a
relative lgmres tolerance of 1e-11, and the two routes solve different
right-hand sides, so the bar is 1e-10 Ha/Bohr, two orders above the gap.
REFERENCE_BAR: the gap measured 0 on the density-fitted references (the two
Kohn-Sham members of the composed term are the same bits); the bar allows
the summation order of a threaded build.
"""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.numerics import QP_SCHEME_D, Numerics, numerics_of
from src.environments import solvation_loop as sl
from src.environments.reaction_field import ContinuumField
from src.environments.solvent_screening import SolventScreening
from src.gradients import mean_field_response
from src.gradients.rpa import factor_chain
from src.gradients.gwbse.rpa_bse_surface import (RPABSESurface, RPAQPSurface,
                                                 drpa_state_force,
                                                 single_lagrangian_refusal)
from src.gradients.gwbse.state_model import GWBSEState
from src.gradients.mean_field_surface import mean_field_force
from src.gradients.rpa.exchange_double_counting import (
    exx_double_counting_skeleton, reference_skeleton_force,
    reference_skeleton_refusal)
from tests.isdf_test_grid import duchemin_blase, g1, g1_numerics
from tests.molecules import WATER_ROUNDED

BASIS = 'cc-pvdz'
FORCE_BAR = 1e-10
REFERENCE_BAR = 1e-12
#: The scheme-B loop's tolerances (e, h of the force check): above its noise
#: floor, where max|dq| stalls at ~2e-9 (AMD Genoa, 2 threads), and under the
#: production loop's (SOLVATION_LOOP_TOL_Q 1e-7).
#: The force check does not rest on them: both routes are built on one
#: evaluation of the model at the charges handed to `GWBSEState.force`.
LOOP_TOL_Q, LOOP_TOL_ENERGY = 1e-8, 1e-10
#: The row fit's tile, in grid points (water's 444 points in 7 tiles).
TILE = 64


def factory(xc):
    def build(mol):
        mf = (scf.RHF(mol) if xc == 'hf' else dft.RKS(mol, xc=xc))
        mf = mf.density_fit(auxbasis=BASIS + '-ri')
        if xc != 'hf':
            mf.grids.prune = None
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
        mf.kernel()
        assert mf.converged
        return mf
    return build


@pytest.fixture(scope='module')
def water():
    return gto.M(atom=WATER_ROUNDED, basis=BASIS, verbose=0)


def composed(surface, mol, mf):
    """Today's composed force: each half's own assembly, the mean field's
    force and the double-counting skeleton added."""
    g_c = surface.ground.correlation_gradient(mol, mf)[0]
    g_0 = surface.ground.mean_field_gradient(mf)
    g_om = surface.excited.excitation_gradient(mol, mf)[0]
    return np.asarray(g_c) + np.asarray(g_0) + np.asarray(g_om)


@pytest.mark.parametrize('xc', ['hf', 'bhandhlyp', 'b3lyp', 'pbe',
                                'camb3lyp'])
def test_the_reference_skeleton_is_the_composed_term(water, xc):
    mf = factory(xc)(water)
    assert reference_skeleton_refusal(mf) is None
    old = mean_field_force(mf) + exx_double_counting_skeleton(mf, water)
    new = reference_skeleton_force(mf)
    gap = float(np.abs(new - old).max())
    assert gap < REFERENCE_BAR, (xc, gap)
    if xc != 'hf':
        # the double-counting term is not small: a check that can fail
        assert np.abs(old - mean_field_force(mf)).max() > 1e-2


def test_the_collapse_is_refused_by_name(water):
    mf = factory('bhandhlyp')(water).PCM()
    assert 'continuum' in reference_skeleton_refusal(mf)
    with pytest.raises(ValueError, match='continuum'):
        reference_skeleton_force(mf)
    vv10 = dft.RKS(water, xc='wb97m_v')
    assert 'VV10' in reference_skeleton_refusal(vv10)


def test_a_dressed_interaction_takes_the_composed_force(water):
    env = SolventScreening(water, eps=1.78, eps_static=78.39)
    s = RPABSESurface(water, factory('bhandhlyp'), environment=env,
                      numerics=g1_numerics(water))
    mol, mf = s.ground.mean_field(water)
    assert 'dressed' in single_lagrangian_refusal(s.ground, s.excited, mol,
                                                  mf)


@pytest.mark.parametrize('xc,fit', [('hf', 'replicated'),
                                    ('bhandhlyp', 'replicated'),
                                    ('bhandhlyp', 'rows')])
def test_the_gas_force_is_the_composed_force(water, xc, fit):
    numerics = g1_numerics(water)
    if fit == 'rows':
        numerics = duchemin_blase(g1_numerics(water, numerics_of(
            dict(sliced=True, fit='rows', fit_block=TILE))))
    s = RPABSESurface(water, factory(xc), numerics=numerics)
    mol, mf = s.ground.mean_field(water)
    assert single_lagrangian_refusal(s.ground, s.excited, mol, mf) is None
    g, e, diags = s.total_gradient(mol, mf)
    assert diags['single_lagrangian'] is True
    ref = composed(s, mol, mf)
    gap = float(np.abs(g - ref).max())
    assert gap < FORCE_BAR, (xc, fit, gap)
    assert abs(e - s.total_energy(mol, mf)) < 1e-10
    # the ground state's own force through the same reference skeleton
    g0 = s.ground.total_gradient(mol, mf)[0]
    ref0 = (s.ground.correlation_gradient(mol, mf)[0]
            + s.ground.mean_field_gradient(mf))
    assert float(np.abs(g0 - ref0).max()) < FORCE_BAR


def scheme_b_s1(water):
    """(state, h, e) of the dRPA S1 model at its converged loop in toluene,
    the S0 loop's charges its start."""
    numerics = Numerics(bse={'solver': 'dense'}, isdf={'counts': g1(water)},
                        qp={**QP_SCHEME_D, 'residue_route': 'explicit'},
                        solvent={'loop_tol_q': LOOP_TOL_Q,
                                 'loop_tol_energy': LOOP_TOL_ENERGY})
    field = ContinuumField.from_environment(
        SolventScreening(water, solvent='toluene'))
    s0 = GWBSEState(water, factory('bhandhlyp'), numerics=numerics,
                    ground='rpa')
    q0 = sl.equilibrate(s0, field, numerics=numerics).q
    state = GWBSEState(water, factory('bhandhlyp'), 'singlet', 0,
                       lr_environment=field.transition_environment(),
                       numerics=numerics, ground='rpa')
    r = sl.equilibrate(state, field, numerics=numerics, q0=q0)
    assert r.converged
    h, e = field.operator(r.q)
    return state, h, e


def counted_solves(monkeypatch):
    """A list that grows by one at every multiplier solve inside a force's
    nuclear assembly (`eps_chain_gradient`); a relaxed density's solve is
    not counted."""
    calls, inside = [], []
    real_solve = mean_field_response.solve_lambda
    real_chain = mean_field_response.eps_chain_gradient

    def solve(*args, **kwargs):
        if inside:
            calls.append(1)
        return real_solve(*args, **kwargs)

    def chain(*args, **kwargs):
        inside.append(1)
        try:
            return real_chain(*args, **kwargs)
        finally:
            inside.pop()
    monkeypatch.setattr(mean_field_response, 'solve_lambda', solve)
    monkeypatch.setattr(factor_chain, 'eps_chain_gradient', chain)
    return calls


def test_the_scheme_b_force_is_the_composed_force(water, monkeypatch):
    state, h, e = scheme_b_s1(water)
    calls = counted_solves(monkeypatch)
    F, _ = state.force(h, e)
    held_sum = len(calls)
    mol, mf = state.mol, state.mf
    assert single_lagrangian_refusal(state.ground_chain, state.chain, mol,
                                     mf) is None
    ref = (np.asarray(state.ground_chain.correlation_gradient(mol, mf)[0])
           + np.asarray(state.ground_chain.mean_field_gradient(mf))
           + np.asarray(state.chain.excitation_gradient(mol, mf)[0]))
    gap = float(np.abs(F - ref).max())
    assert gap < FORCE_BAR, gap
    # both relaxed densities of the last cycle solved their parts, and the
    # force sums them (`SummedMultiplier`): no solve of its own
    assert held_sum == 0, held_sum


def test_the_summed_multiplier_is_the_solved_one(water, monkeypatch):
    """The scheme-B force on the two held multipliers equals the force
    that solves the summed right-hand side once (the ground's held solve
    withheld), within FORCE_BAR."""
    state, h, e = scheme_b_s1(water)
    calls = counted_solves(monkeypatch)
    F_held, _ = state.force(h, e)
    assert len(calls) == 0
    state, h, e = scheme_b_s1(water)
    state(h, e)
    state.ground_chain._density_multiplier = None
    del calls[:]
    F_solved = np.asarray(drpa_state_force(state.ground_chain, state.chain,
                                           state.mol, state.mf)[0])
    assert len(calls) == 1
    gap = float(np.abs(np.asarray(F_held) - F_solved).max())
    assert gap < FORCE_BAR, gap


@pytest.mark.parametrize('xc,state', [('hf', 0), ('bhandhlyp', 0),
                                      ('bhandhlyp', 1)])
def test_the_charged_force_is_the_composed_force(water, xc, state):
    """Q: E_0 -/+ eps^QP (`RPAQPSurface`) as one Lagrangian equals its
    composed force on the ionization (state 0, the level entering with -1)
    and the attachment (state 1, +1), within FORCE_BAR."""
    s = RPAQPSurface(water, factory(xc), state=state,
                     numerics=g1_numerics(water))
    mol, mf = s.ground.mean_field(water)
    g, e, diags = s.total_gradient(mol, mf)
    assert diags['single_lagrangian'] is True
    g_qp = s.excited.quasiparticle_gradient(state, mol, mf)[0]
    ref = (np.asarray(s.ground.correlation_gradient(mol, mf)[0])
           + np.asarray(s.ground.mean_field_gradient(mf))
           + s.sign * np.asarray(g_qp))
    gap = float(np.abs(g - ref).max())
    assert gap < FORCE_BAR, (xc, state, gap)
    assert abs(e - s.total_energy(mol, mf)) < 1e-10
