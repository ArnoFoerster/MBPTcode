"""A chain an excited state's solvation loop rebuilds can carry the
quasiparticle roots of the chain before (Numerics solvent.loop_qp_branch;
src.gradients.gwbse.state_model.GWBSEState.refreeze_here,
src.gradients.gwbse.conventions.FrozenConventions.qp_carried,
src.gradients.gwbse.qp_set.QuasiparticleSet._flag_carried).

WHAT BREAKS IF THIS FAILS. A loop rebuilds its chain at the same nuclei when
the frozen conventions or pole model stop matching the cycle's charges. The
rebuilt chain's reference solve picks every quasiparticle root again by the
largest pole strength. Where an orbital has two roots of similar weight,
that pick can change at each rebuild. On benzene-TCNE in water (cc-pVDZ,
G0W0-BSE@PBE0, PTED S2) the LUMO root moved by about 1 eV at each rebuild,
and the S2 non-equilibrium loop jumped between 1.93-2.09 eV and
2.94-3.23 eV without converging. Under 'carried':

- 'refit' is the default and leaves every identity as it was;
- the toy below has two roots of Z below one half whose largest weight
  changes side between two sets of charges: picked by weight the root jumps
  by 60 mHa, followed from the root kept before it stays on its branch;
- the conventions' followed branch holds a carried root until the reference
  freezes one, and the frozen root wins after that;
- the model carries each explicit orbital's last root with its key orbital,
  matches the key orbitals to the rebuilt chain's orbitals by overlap (two
  swapped orbitals keep their roots), leaves out the orbitals the frozen
  model lost, and carries nothing under 'refit';
- the reference solve flags a carried root kept off the largest weight
  ('loop_qp_branch_carried') and a carried branch with no quasiparticle left
  ('loop_qp_branch_lost');
- a loop whose force or charges may be taken refuses 'carried', as does
  GWBSEState.force; the command line carries --loop-qp-branch;
- on a real chain (water, cc-pVDZ, HF, scheme D, toluene), a rebuild in the
  same charges under 'carried' sets the carried roots up, freezes the roots
  the chain before kept and gives the same energy; under 'refit' nothing is
  carried.

Run: python -m pytest -q tests/test_loop_qp_branch_carried.py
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

from src.Base.numerical_flags import collecting
from src.Base.numerics.numerics import QP_SCHEME_D, Numerics, SolventNumerics
from src.Base.step_failed import QuasiparticleModelLost
from src.environments import solvation_loop as sl
from src.environments.reaction_field import ContinuumField
from src.environments.solvent_screening import SolventScreening
from src.gradients.evaluation import geometry_hash
from src.gradients.gwbse.conventions import (ConventionsLost,
                                             FrozenConventions,
                                             ResolvedConventions)
from src.gradients.gwbse.qp_set import QuasiparticleSet
from src.gradients.gwbse.state_model import GWBSEState
from src.Solvers.qp_equation import PoleSum, find_qp_root

from test_solvation_loop_starts import Field, Result
from tests.isdf_test_grid import g1

CARRIED = Numerics(solvent=SolventNumerics(loop_qp_branch='carried'))


def names(flags):
    return [f['flag'] for f in flags]


def test_the_default_is_refit_and_keeps_the_identity():
    assert SolventNumerics().loop_qp_branch == 'refit'
    default = Numerics()
    assert replace(default, solvent=replace(
        default.solvent, loop_qp_branch='refit')).identity() \
        == default.identity()
    assert CARRIED.identity() != default.identity()
    with pytest.raises(ValueError, match='loop_qp_branch'):
        SolventNumerics(loop_qp_branch='nearest')


def test_a_followed_root_stays_on_its_branch_where_the_weight_moves():
    """Two poles about a = 0; the largest weight sits on the lower root in
    the first charges and on the upper one in the second, neither above one
    half (so no quasiparticle passes to the other)."""
    first = PoleSum([4e-4, 4e-4], [-1.0e-2, 1.2e-2], 0.0)
    second = PoleSum([4e-4, 4e-4], [-1.2e-2, 1.0e-2], 0.0)
    kept = find_qp_root(first, 0.0)
    refit = find_qp_root(second, 0.0)
    carried = find_qp_root(second, 0.0, follow=(kept.w, None))
    assert kept.w < 0.0 < refit.w
    assert abs(refit.w - kept.w) > 0.05
    assert carried.w < 0.0 and abs(carried.w - kept.w) < 2e-3
    assert carried.switched is None and carried.z < 0.5


def test_the_followed_branch_holds_a_carried_root_until_one_is_frozen():
    frozen = FrozenConventions(qp_carried={3: -0.25, 4: 0.1})
    view = ResolvedConventions(frozen, None, {})
    assert dict(view.qp_follow) == {3: (-0.25, None), 4: (0.1, None)}
    frozen.qp_seeds[3] = -0.26
    frozen.qp_seed_brackets[3] = (1, 2)
    view = ResolvedConventions(frozen, None, {})
    assert view.qp_follow[3] == (-0.26, (1, 2))
    assert view.qp_follow[4] == (0.1, None)
    assert 'qp_carried' not in FrozenConventions().to_record()
    assert frozen.to_record()['qp_carried'] == {3: -0.25, 4: 0.1}


def bare_model(numerics, spin='singlet'):
    m = GWBSEState.__new__(GWBSEState)
    m.mol = gto.M(atom='O 0 0 0; H 0 0.76 -0.47; H 0 -0.76 -0.47',
                  basis='sto-3g', verbose=0)
    m.spin, m.numerics, m.mf = spin, numerics, None
    return m


def orthonormal(mol):
    S = mol.intor_symmetric('int1e_ovlp')
    w, v = np.linalg.eigh(S)
    return v @ np.diag(w ** -0.5) @ v.T


def test_the_model_carries_roots_by_their_key_orbitals():
    m = bare_model(CARRIED)
    C = orthonormal(m.mol)
    held = {0: (-20.5, None), 2: (-0.9, (1, 2)), 3: (-0.6, None),
            5: (0.2, None)}
    chain = SimpleNamespace(conventions=SimpleNamespace(
        _held_branch={geometry_hash(m.mol): held}, key_mo=C))
    m._carried = m._carry_branch(chain, lost={5})
    assert list(m._carried['roots']) == [-20.5, -0.9, -0.6]
    # the rebuilt chain's orbitals have 2 and 3 swapped
    swapped = C[:, [0, 1, 3, 2, 4, 5, 6]]
    assert m._carried_at(SimpleNamespace(mo_coeff=swapped)) == {
        0: -20.5, 3: -0.9, 2: -0.6}
    # an orbital no new orbital holds more than half of is not carried
    # (spread over three, each at most 4/9)
    mixed = swapped.copy()
    mixed[:, [2, 3, 4]] = swapped[:, [2, 3, 4]] @ (np.array(
        [[-1.0, 2.0, 2.0], [2.0, -1.0, 2.0], [2.0, 2.0, -1.0]]) / 3.0)
    assert m._carried_at(SimpleNamespace(mo_coeff=mixed)) == {0: -20.5}
    assert bare_model(Numerics())._carry_branch(chain) is None
    assert bare_model(CARRIED, spin=None).loop_qp_branch == 'refit'


def test_a_model_lost_refit_carries_no_lost_orbital(monkeypatch):
    m = bare_model(CARRIED)
    C = orthonormal(m.mol)
    held = {2: (-0.9, None), 4: (-0.4, None)}
    conventions = SimpleNamespace(
        _held_branch={geometry_hash(m.mol): held}, key_mo=C,
        absorbed_at_keys=lambda: ())
    m.chain = SimpleNamespace(
        conventions=conventions,
        follower=SimpleNamespace(following=lambda: None))
    m.ground_chain, m.reference, m.rebuilds = None, None, 0
    monkeypatch.setattr('src.gradients.gwbse.state_model.tied_at_keys',
                        lambda c: ())
    monkeypatch.setattr('src.gradients.gwbse.state_model.links_at_keys',
                        lambda c: ())
    exc = QuasiparticleModelLost('lost', entries=[{'orbital': 4, 'index': 4}])
    got = m.refreeze_here(exc)
    assert got['refrozen'] and m.chain is None
    assert list(m._carried['roots']) == [-0.9]


def test_the_reference_solve_flags_what_it_did_with_a_carried_root():
    route_out = {'branches': {
        3: {'followed': True, 'largest': (-0.30, 0.45), 'switched': None},
        4: {'followed': True, 'largest': (0.10, 0.9), 'switched': (0.2, 0.3)},
        5: {'followed': True, 'largest': (0.40, 0.8), 'switched': None}}}
    flags = []
    with warnings.catch_warnings(), collecting(flags):
        warnings.simplefilter('ignore')
        QuasiparticleSet._flag_carried(
            {3: -0.26, 4: 0.2, 5: 0.4}, route_out,
            {3: -0.26, 4: 0.10, 5: 0.40}, {3: 0.41, 4: 0.9, 5: 0.8})
    assert names(flags) == ['loop_qp_branch_carried', 'loop_qp_branch_lost']


class State:
    """One state of density d in the charges of h; loop_qp_branch as asked."""

    def __init__(self, loop_qp_branch='refit', numerics=None):
        self.loop_qp_branch = loop_qp_branch
        self.numerics = numerics or Numerics()

    def __call__(self, h, e):
        return Result(float(h[0, 0]) * 0.5 + e, np.array([[0.5]]))


def test_an_energy_only_loop_runs_and_a_force_loop_refuses():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = sl.equilibrate(State('carried', CARRIED), Field(), settle=True,
                           numerics=CARRIED)
    assert r.converged
    with pytest.raises(ValueError, match='loop_qp_branch'):
        sl.equilibrate(State('carried', CARRIED), Field(), settle=False,
                       numerics=CARRIED)
    with pytest.raises(ValueError, match='loop_qp_branch'):
        bare_model(CARRIED).force(np.zeros((7, 7)), 0.0)


def test_the_command_line_carries_it():
    from src.photophysics.cli import loop_numerics_of
    args = SimpleNamespace(solvent_scheme='scheme-b-noneq', loop_tol_q=None,
                           loop_tol_energy=None, loop_tolerance=None,
                           loop_starts=None, loop_density=None,
                           loop_qp_branch='carried', scf_conv_tol=None)
    assert loop_numerics_of(args)['solvent']['loop_qp_branch'] == 'carried'
    args.loop_qp_branch = None
    assert loop_numerics_of(args)['solvent']['loop_qp_branch'] == 'refit'
    args.solvent_scheme, args.loop_qp_branch = 'scheme-a', 'carried'
    with pytest.raises(SystemExit, match='loop-qp-branch'):
        loop_numerics_of(args)


def water_model(branch):
    from pyscf import dft
    mol = gto.M(atom=[('O', (0.02, -0.01, 0.1173)),
                      ('H', (0.0, 0.7672, -0.4592)),
                      ('H', (0.01, -0.7472, -0.4792))],
                basis='cc-pvdz', verbose=0)

    def make_scf(m):
        mf = dft.RKS(m, xc='hf').density_fit('cc-pvdz-jkfit')
        mf.conv_tol, mf.conv_tol_grad, mf.verbose = 1e-12, 1e-9, 0
        return mf

    numerics = Numerics(bse={'solver': 'dense'}, isdf={'counts': g1(mol)},
                        qp={**QP_SCHEME_D, 'residue_route': 'explicit'},
                        solvent={'loop_qp_branch': branch})
    field = ContinuumField.from_environment(
        SolventScreening(mol, solvent='toluene'))
    state = GWBSEState(mol, make_scf, 'singlet', 0,
                       lr_environment=field.transition_environment(),
                       numerics=numerics)
    return field, state


@pytest.mark.parametrize('branch', ['refit', 'carried'])
def test_a_rebuild_in_the_same_charges_carries_the_roots(branch):
    field, state = water_model(branch)
    h, e = field.operator(np.zeros(field.nsites))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        before = state(h, e)
        kept = dict(state.chain.conventions.qp_seeds)
        lost = ConventionsLost('a test refusal',
                               conventions=state.chain.conventions)
        assert state.refreeze_here(lost)['refrozen']
        state._last = None
        after = state(h, e)
    carried = state.chain.conventions.qp_carried
    if branch == 'refit':
        assert carried is None
    else:
        assert carried and set(carried) <= set(kept)
        for p, w in carried.items():
            assert w == pytest.approx(kept[p], abs=1e-9)
            assert state.chain.conventions.qp_seeds[p] == pytest.approx(
                kept[p], abs=1e-8)
    assert after.energy == pytest.approx(before.energy, abs=1e-8)
