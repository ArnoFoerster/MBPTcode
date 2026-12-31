"""The walk recipe (src.photophysics.recipes) and where a member of the
quasiparticle set the pole condition no longer admits goes
(`qp.beyond_reach`).

  * a bare walk (a run with a stage beyond s0 and vert -- a walk, or hess,
    rate or vib on a walk's store -- naming no recipe) resolves to exactly the recipe: ISDF-K mean field on the production XC
    grid, residues sop, the admitted set, the quasiparticle Hamiltonian with
    QP_SWITCH and no window coupling, the outside curve, beyond_reach
    'outside', refreeze; --refreeze may then be left out; --tda is no part of
    it and is allowed;
  * every option the recipe fixes, given with another value, is refused and
    the refusal names it; given with the recipe's own value, accepted;
  * --recipe none takes every option as given (beyond_reach 'explicit', the
    set and scheme asked for); a run with no walk stage takes no recipe
    unless it names one, and one that names it carries it to its vertical;
    the Numerics identity at beyond_reach's default is the identity without
    the field (the existing suite runs under --recipe none on its pins);
  * a library declaration that names no recipe takes it in `run_tadf`'s
    resolution where a stage walks, its defaults filled and a conflicting
    choice refused by field; 'none' is left as it is;
  * a scheme-B chain handed a carried admitted set with members the pole
    condition does not admit (water's oxygen 1s and the top virtuals) takes
    them out of the set as a window, flags 'qp_carried_beyond_reach' with
    route 'outside', and the run's set is re-keyed without them; under
    'explicit' the set is handed on whole, as before, and on the continued
    self-energy, which solves such a member, unflagged;
  * END TO END (ethylene/cc-pVDZ, the admitted-set SOP S1 of
    `test_qp_root_demotion`): a surface handed a set holding carbon 1s
    (orbital 0, outside the pole condition) solves nothing on the explicit
    residues under 'outside' -- orbital 0 leaves the set before the
    reference's first solve, flagged 'qp_beyond_reach_outside', and the
    outside curve carries it -- and a refreeze at moved nuclei does not take
    it back; under 'explicit' it stays in the set, off the pole model.
  * a quasiparticle-Hamiltonian group the set holds with a member beyond
    the pole condition (carbon 1s absorbed as a group) leaves whole; the
    explicit-residue backend, patched to raise, is never entered.

Run: python -m pytest tests/test_walk_recipe.py
"""
import os
import sys
import warnings
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.declaration import QPStates
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import (OUTSIDE_CURVE_CORE_HA, QP_SWITCH,
                                         XC_GRID_LEVEL)
from src.Base.numerics.numerics import Numerics
from src.photophysics import cli
from src.photophysics.chain import (CarriedQPSet, DeclaredChain,
                                    QPCarriedBeyondReach)
from src.photophysics.recipes import RecipeRefused, resolved_declaration
from src.gradients.gwbse.qp_space_time import FALLBACK_ROUTE, pole_model_route
from tests.photophysics_cases import argv
from tests.test_qp_set_carried import admitted, mean_field


def bare(*extra):
    """The tests' command line without its opt-out, `extra` appended."""
    full = argv(*extra)
    k = full.index('--recipe')
    return full[:k] + full[k + 2:]


def declared(args):
    return cli.declaration_of(cli.parser().parse_args(args))


def walk_declaration(*extra):
    return declared(bare(*extra))


def without(args, flag, n=1):
    k = args.index(flag)
    return args[:k] + args[k + 1 + n:]


# ------------------------------------------------------------ the recipe
def test_a_bare_walk_resolves_to_the_recipe():
    d = walk_declaration()
    qp = d.numerics.qp
    assert d.recipe == 'walk'
    assert d.numerics.scf.route == 'isdf'
    assert d.numerics.scf.xc_grid == XC_GRID_LEVEL
    assert qp.residue_route == 'sop'
    assert d.qp_states.kind == 'admitted'
    assert qp.hamiltonian is True
    assert qp.switch == tuple(QP_SWITCH)
    assert qp.offdiagonal is None
    assert qp.outside_scissor == 'curve'
    assert qp.beyond_reach == 'outside'
    assert qp.curve_core == OUTSIDE_CURVE_CORE_HA
    assert d.policies.refreeze is True
    # named, it is the same run
    named = walk_declaration('--recipe', 'walk')
    assert named.numerics.identity() == d.numerics.identity()
    assert named.qp_states == d.qp_states and named.policies == d.policies


def test_the_kernel_is_no_part_of_the_recipe():
    d = walk_declaration('--tda')
    assert d.kernel == 'bse-tda' and d.numerics.qp.beyond_reach == 'outside'


def test_the_recipe_sets_the_refreeze_and_nothing_else_does():
    args = without(bare(), '--refreeze')
    assert declared(args).policies.refreeze
    with pytest.raises(SystemExit):
        cli.parser().parse_args(without(argv(), '--refreeze'))
    with pytest.raises(SystemExit):
        cli.parser().parse_args(without(bare('--stages', 's0,vert'),
                                        '--refreeze'))


@pytest.mark.parametrize('given, named', [
    (('--xc-grid', '3'), '--xc-grid 3'),
    (('--residues', 'explicit'), '--residues explicit'),
    (('--qp-states', 'valence'), '--qp-states valence'),
    (('--qp-states', 'adaptive'), '--qp-states adaptive'),
    (('--no-qp-hamiltonian',), '--no-qp-hamiltonian'),
    (('--no-qp-switch',), '--no-qp-switch'),
    (('--qp-switch', '0.1', '0.2'), '--qp-switch 0.1 0.2'),
    (('--qp-offdiagonal', '0.5'), '--qp-offdiagonal 0.5'),
    (('--outside-scissor', 'tiers'), '--outside-scissor tiers'),
    (('--qp-beyond-reach', 'explicit'), '--qp-beyond-reach explicit'),
    (('--qp-curve-core', '-3.0'), '--qp-curve-core -3.0'),
    (('--qp-curve-core', 'none'), '--qp-curve-core none'),
    (('--refreeze', '0'), '--refreeze 0'),
])
def test_a_conflicting_option_is_refused_by_name(given, named):
    for run in (walk_declaration, lambda *g: walk_declaration('--recipe',
                                                              'walk', *g)):
        with pytest.raises(SystemExit) as refused:
            run(*given)
        assert named in str(refused.value)
        assert '--recipe none' in str(refused.value)


def test_the_recipes_own_values_are_accepted():
    d = walk_declaration('--scf', 'isdf', '--residues', 'sop', '--qp-states',
                         'admitted', '--qp-hamiltonian', '--qp-switch',
                         *(str(v) for v in QP_SWITCH), '--outside-scissor',
                         'curve', '--qp-beyond-reach', 'outside', '--xc-grid',
                         str(XC_GRID_LEVEL), '--qp-curve-core',
                         str(OUTSIDE_CURVE_CORE_HA))
    assert d.numerics.identity() == walk_declaration().numerics.identity()


def test_the_opt_out_takes_every_option_as_given():
    d = declared(argv())
    assert d.recipe == 'none'
    assert d.numerics.qp.beyond_reach == 'explicit'
    assert d.qp_states.kind == 'adaptive'
    # the outside curve takes the core cut unless told otherwise
    assert d.numerics.qp.outside_scissor == 'curve'
    assert d.numerics.qp.curve_core == OUTSIDE_CURVE_CORE_HA
    assert declared(argv('--qp-curve-core', 'none')).numerics.qp.curve_core is None
    # no scheme asked for: the default one, A_sw
    assert d.numerics.qp.hamiltonian is True
    assert tuple(d.numerics.qp.switch) == tuple(QP_SWITCH)
    # a conflicting option is no conflict there
    assert declared(argv('--scf', 'df')).numerics.scf.route == 'df'
    assert (Numerics(qp={'beyond_reach': 'explicit'}).identity()
            == Numerics().identity())
    assert (Numerics(qp={'beyond_reach': 'outside'}).identity()
            != Numerics().identity())
    with pytest.raises(ValueError, match='beyond_reach'):
        Numerics(qp={'beyond_reach': 'residues'})


def test_a_run_with_no_walk_takes_no_recipe_unless_it_names_one():
    single = walk_declaration('--stages', 's0,vert')
    assert single.recipe is None
    assert single.numerics.identity() == declared(
        argv('--stages', 's0,vert')).numerics.identity()
    assert single.qp_states.kind == 'adaptive'
    named = walk_declaration('--stages', 's0,vert', '--recipe', 'walk')
    assert named.numerics.qp.beyond_reach == 'outside'
    # a vertical of a run that walks carries the recipe with it
    assert walk_declaration().numerics.identity() == named.numerics.identity()


@pytest.mark.parametrize('stages', ['hess,rate', 'rate', 'hess', 's1', 't1'])
def test_a_run_beyond_the_single_points_takes_the_recipe(stages):
    """hess, rate (or vib) on a walk's store take the recipe as the walk
    did, so their stamps are the walk's."""
    walk = walk_declaration('--stages', 's0,vert,s1,t1')
    later = walk_declaration('--stages', stages)
    assert later.recipe == 'walk'
    assert later.numerics.identity() == walk.numerics.identity()
    assert later.qp_states == walk.qp_states
    assert later.policies == walk.policies
    plain = replace(declared(argv('--qp-states', 'admitted', '--qp-switch',
                                  *(str(v) for v in QP_SWITCH),
                                  '--qp-hamiltonian')), recipe=None)
    got = resolved_declaration(plain, tuple(stages.split(',')))
    assert got.recipe == 'walk'
    assert got.numerics.identity() == walk.numerics.identity()


def test_a_library_walk_takes_the_recipe():
    plain = replace(declared(argv('--qp-states', 'admitted', '--qp-switch',
                                  *(str(v) for v in QP_SWITCH),
                                  '--qp-hamiltonian')), recipe=None)
    got = resolved_declaration(plain, ('s0', 'vert', 's1'))
    assert got.recipe == 'walk'
    assert got.numerics.qp.beyond_reach == 'outside'
    assert got.numerics.identity() == walk_declaration().numerics.identity()
    assert resolved_declaration(plain, ('s0', 'vert')) is plain
    out = replace(plain, recipe='none')
    assert resolved_declaration(out, ('s1',)) is out
    for change, field in (({'qp_states': QPStates('valence')}, 'qp_states.kind'),
                          ({'numerics': plain.numerics.derive(
                              'test', qp={'offdiagonal': 0.5,
                                          'switch': None})},
                           'numerics.qp.offdiagonal')):
        with pytest.raises(RecipeRefused, match=field.replace('.', r'\.')):
            resolved_declaration(replace(plain, **change), ('t1',))


# ------------------------------------------- the carried set of scheme B
def _declared(beyond_reach, **qp):
    return Numerics(qp={'residue_route': 'sop', 'outside_scissor': 'curve',
                        'beyond_reach': beyond_reach, **qp})


def _builder(beyond_reach, **qp):
    from types import SimpleNamespace
    builder = object.__new__(DeclaredChain)
    builder.declaration = SimpleNamespace(qp_states=QPStates('admitted'),
                                          numerics=_declared(beyond_reach,
                                                             **qp))
    builder.carried = CarriedQPSet()
    return builder


def _not_admitted(p, eps, nocc):
    return pole_model_route('sop', None, int(p), eps, nocc,
                            None)[0] == FALLBACK_ROUTE


def test_a_carried_member_beyond_reach_leaves_the_set_for_the_curve():
    warnings.simplefilter('ignore')
    mol, mf = mean_field()
    eps = np.asarray(mf.mo_energy, float)
    nocc = int((mf.mo_occ > 0).sum())
    beyond = [p for p in range(len(eps)) if _not_admitted(p, eps, nocc)]
    assert 0 in beyond and any(p >= nocc for p in beyond)
    handed = tuple(range(len(eps)))
    builder = _builder('outside')
    builder.carried.capture(mol, mf, handed)
    flags = []
    with collecting(flags), pytest.warns(QPCarriedBeyondReach,
                                         match='outside scissor'):
        kept = builder._beyond_reach(mol, mf, handed, 'triplet', 1)
    assert [f['flag'] for f in flags] == ['qp_carried_beyond_reach']
    gone = sorted(set(handed) - set(kept))
    # every orbital the pole condition refuses is gone, and the set is a
    # window: nothing outside it lies between two members on either side
    assert set(beyond) <= set(gone)
    for side in ([p for p in kept if p < nocc], [p for p in kept if p >= nocc]):
        assert side == list(range(min(side), max(side) + 1))
    assert min(p for p in kept if p >= nocc) == nocc
    assert max(p for p in kept if p < nocc) == nocc - 1
    event = builder.carried.beyond_reach[0]
    assert event['route'] == 'outside' and event['root'] == 2
    assert [m['orbital'] for m in event['members']] == gone
    # the run's set is re-keyed without them: a later surface never takes
    # them back
    assert builder.carried.at(mol, mf) == kept


def test_under_explicit_the_carried_set_is_handed_on_whole():
    warnings.simplefilter('ignore')
    mol, mf = mean_field()
    handed = (0,) + tuple(admitted(mf))
    builder = _builder('explicit')
    flags = []
    with collecting(flags), pytest.warns(QPCarriedBeyondReach,
                                         match="'explicit' residue route"):
        kept = builder._beyond_reach(mol, mf, handed, 'singlet', 0)
    assert kept == handed and builder.carried.mo is None
    assert builder.carried.beyond_reach[0]['route'] == 'explicit'


def test_the_continued_self_energy_solves_a_carried_member_beyond_reach():
    """It has no residue route to fall back to, so nothing is flagged."""
    warnings.simplefilter('ignore')
    mol, mf = mean_field()
    handed = (0,) + tuple(admitted(mf))
    builder = _builder('explicit', continued_points=16)
    flags = []
    with collecting(flags):
        kept = builder._beyond_reach(mol, mf, handed, 'singlet', 0)
    assert kept == handed and not flags and builder.carried.beyond_reach == []


# ------------------------------------------------------------ end to end
def _ethylene():
    from pyscf import gto
    from tests.test_qp_root_demotion import ETHYLENE, factory
    mol = gto.M(atom=ETHYLENE, unit='Bohr', basis='cc-pvdz', verbose=0,
                max_memory=4000)
    return mol, factory(mol)


def _ethylene_chain(mol, mf, beyond_reach, explicit):
    from src.Base.declaration import Excitation, GroundState
    from src.Base.numerics.numerics import numerics_of
    from src.properties.excitations import (SurfaceSpec, driven_chain,
                                            surface_of)
    from tests.test_qp_root_demotion import N_POLES, NFREQ_CD, factory
    spec = SurfaceSpec(GroundState('rpa', 'hf'), chi0='space-time',
                       residues='sop', factorization='isdf',
                       qp_states=QPStates(),
                       numerics=numerics_of({
                           'grid_accuracy': 'G3', 'n_poles': N_POLES,
                           'nfreq_cd': NFREQ_CD, 'outside_scissor': 'curve',
                           'qp_beyond_reach': beyond_reach}))
    surface = surface_of(spec, Excitation('singlet', root=1), mol, factory,
                         mf=mf, qp_explicit=tuple(explicit))
    return driven_chain(surface)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_a_member_beyond_reach_never_takes_the_explicit_residues(
        monkeypatch):
    mol, mf = _ethylene()
    handed = (0,) + tuple(int(p) for p in admitted(mf))
    flags = []
    chain = _ethylene_chain(mol, mf, 'outside', handed)
    patch = pytest.MonkeyPatch()
    _no_explicit_route(patch)
    with collecting(flags):
        chain.excitation(mol, chain.mf0)
    routes = chain.qp_diagnostics['routes']
    assert 'explicit' not in routes.values()
    assert 0 not in [int(p) for p in chain.resolved.qp_set]
    assert 'qp_beyond_reach_outside' in [f['flag'] for f in flags]
    assert 0 in chain.resolved.outside_curve['occupied'].members
    # a refreeze at moved nuclei carries the set without it
    crd = mol.atom_coords().copy()
    crd[0, 2] += 1e-2
    moved = mol.set_geom_(crd, unit='Bohr', inplace=False)
    fresh = chain.refreeze(moved)
    assert 0 not in [int(p) for p in fresh.resolved.qp_set]
    patch.undo()

    # under 'explicit' the same member stays in the set, off the pole model
    # (the explicit residues, then the shift calibrated on their root)
    chain = _ethylene_chain(mol, mf, 'explicit', handed)
    chain.excitation(mol, chain.mf0)
    assert 0 in [int(p) for p in chain.resolved.qp_set]
    assert chain.qp_diagnostics['routes'][0] in ('explicit', 'scissor')


def _no_explicit_route(monkeypatch):
    """The explicit-residue backend raises if it is ever entered."""
    from src.gradients.gwbse import qp_space_time

    def entered(*args, **kwargs):
        raise AssertionError('the explicit-residue route was entered')
    monkeypatch.setattr(qp_space_time, 'ColumnRealScreening', entered)
    monkeypatch.setattr(qp_space_time, 'require_explicit_fits', entered)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_a_held_group_beyond_reach_leaves_whole_and_never_goes_explicit(
        monkeypatch):
    """A quasiparticle-Hamiltonian group the set holds (absorbed: carbon 1s,
    orbitals 0 and 1, outside the pole condition) leaves the set whole for
    the outside curve before the reference's first solve: the explicit
    residue backend is never entered."""
    _no_explicit_route(monkeypatch)
    mol, mf = _ethylene()
    chain = _ethylene_chain(mol, mf, 'outside',
                            tuple(int(p) for p in admitted(mf)))
    chain.absorb_groups([(0, 1)])
    assert {0, 1} <= set(int(p) for p in chain.resolved.qp_set)
    chain.excitation(mol, chain.mf0)
    kept = set(int(p) for p in chain.resolved.qp_set)
    assert not {0, 1} & kept
    assert 'explicit' not in chain.qp_diagnostics['routes'].values()
    assert {0, 1} <= set(chain.resolved.outside_curve['occupied'].members)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_a_frontier_group_keeps_the_frontier_alone(monkeypatch):
    """A held group with the HOMO in it (absorbed: carbon 1s to the HOMO;
    orbitals 0-2 lie outside the pole condition) keeps the HOMO explicit and
    no other member the pole condition does not admit: those leave for the
    outside curve, the admitted members stay, and no member takes the
    explicit residues."""
    from src.gradients.gwbse.qp_space_time import ExplicitResidueMember
    _no_explicit_route(monkeypatch)
    mol, mf = _ethylene()
    homo = int(mol.nelectron) // 2 - 1
    own = set(int(p) for p in admitted(mf))
    chain = _ethylene_chain(mol, mf, 'outside', tuple(sorted(own)))
    chain.absorb_groups([(0, homo)])
    outside = set(range(homo + 1)) - own
    assert homo in own and {0, 1} <= outside
    flags = []
    with collecting(flags), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        chain.excitation(mol, chain.mf0)
    kept = set(int(p) for p in chain.resolved.qp_set)
    assert homo in kept and not outside & kept
    assert own & set(range(homo + 1)) <= kept
    assert outside <= set(chain.resolved.outside_curve['occupied'].members)
    assert 'frontier_kept_explicit' in [f['flag'] for f in flags]
    assert 'explicit' not in chain.qp_diagnostics['routes'].values()
    assert not [w for w in seen
                if issubclass(w.category, ExplicitResidueMember)]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
