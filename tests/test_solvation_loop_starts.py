"""The state-specific solvation loop from several starts
(src.environments.solvation_loop.equilibrate_starts, vertical_energies), on a
synthetic medium of one site and a two-state model whose order depends on the
charges, so that the loop has two self-consistent solutions.

The model: states a (gas energy 0, density d_a = 0.1) and b (gas energy 0.2 Ha,
density d_b = 1.0); in the charges q its energy is E_k + q d_k and it returns
the lowest state there (index following). The medium answers a density d with
q = -k d (k = 1 static, 0.5 fast). G_k = E_k - k d_k^2 / 2 at state k's own
fixed point q_k = -k d_k: G_a = -0.005 Ha, G_b = -0.3 Ha, and each state is the
lowest in its own charges, so the loop from the gas-phase start (a) converges,
unflagged, to the upper solution a.

  1. with solvent.loop_multi_start the loop from the default start and from
     b's charges keeps b (G -0.3 Ha), records both starts (G, cycles,
     converged, flags), warns (SolvationStartsDisagree) and flags
     'solvation_starts_disagree'; the default start alone gives a (-0.005 Ha).
  2. two starts that reach the same solution: G and charges are the plain
     loop's to the bit, both starts recorded, no warning, no flag.
  3. with the option off, or with no usable named start (None, or a charge
     vector of another size), the plain loop: same G and charges, no `starts`.
  4. vertical_energies: with the option and a partner (state b's model alone),
     the equilibrium loop of the two-state model starts from the partner's
     charges too and lands on b; without the option the partner is not run and
     the loop lands on a.
  5. the Numerics: the two new fields leave the identity unchanged at their
     defaults and change it when set; loop_start_spread must be positive; the
     photophysics stages stamp the starts on the vertical alone
     (without_loop_starts).
  6. a walk's surface (SolvatedSurface) given start_charges, the branch a
     vertical kept, starts its first loop there and lands on b; without, on a.
     So does a walk, whose first geometry is displaced from the one the charges
     were found at (carried by cavity site), a surface built at another
     geometry than the charges' (start_keys), its refreeze, and the surface a
     resumed walk takes from its record.
  7. on_other_solution: a named start kept within loop_start_spread of the
     default start's G is the default's solution; one kept further below, or
     beside a default start that did not converge, is another.

Run: python -m pytest -q tests/test_solvation_loop_starts.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.environments import solvation_loop as sl

MULTI = Numerics(solvent={'loop_multi_start': True})
SINGLE = Numerics()


class Field:
    """One site; a density d (the 1x1 'AO' matrix) answered by q = -k d."""

    nsites = 1
    K = {'static': 1.0, 'fast': 0.5}

    def site_keys(self):
        return np.zeros(1, dtype=np.int64)

    def potential(self, dm):
        return np.array([float(np.asarray(dm)[0, 0])])

    def charges(self, V, kind):
        return -self.K[kind] * np.asarray(V, float)

    def response_solve(self, q, kind):
        return -np.asarray(q, float) / self.K[kind]

    def operator(self, q):
        return np.array([[float(np.asarray(q)[0])]]), 0.0

    def transition_environment(self):
        return None


class Result:
    def __init__(self, energy, dm_eff):
        self.energy, self.dm_eff, self.info = energy, dm_eff, {'flags': []}


class Model:
    """The lowest of the states (E_k, d_k) in the charges of h (module
    docstring); one state is a model with one root."""

    def __init__(self, states=((0.0, 0.1), (0.2, 1.0))):
        self.states = states

    def __call__(self, h, e):
        q = float(h[0, 0])
        E, d = min(((E + q * d + e, d) for E, d in self.states), key=lambda x: x[0])
        return Result(E, np.array([[d]]))


def runs(numerics, starts, q0=None):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = sl.equilibrate_starts(Model, Field(), starts, q0=q0, numerics=numerics)
    return r, [x for x in w if issubclass(x.category, sl.SolvationStartsDisagree)]


def test_multi_start_finds_the_lower_solution():
    plain = sl.equilibrate(Model(), Field(), numerics=SINGLE)
    assert plain.converged and abs(plain.energy - (-0.005)) < 1e-12
    r, warned = runs(MULTI, {'partner': np.array([-1.0])})
    assert r.converged and abs(r.energy - (-0.3)) < 1e-12 and r.start == 'partner'
    assert [s['start'] for s in r.starts] == ['default', 'partner']
    assert abs(r.starts[0]['G'] - (-0.005)) < 1e-12
    assert all(s['converged'] and s['cycles'] >= 1 for s in r.starts)
    assert len(warned) == 1
    assert 'solvation_starts_disagree' in [f['flag'] for f in r.flags]


def test_agreeing_starts_move_nothing():
    plain = sl.equilibrate(Model(), Field(), numerics=SINGLE)
    r, warned = runs(MULTI, {'near_a': np.array([-0.12])})
    assert r.energy == plain.energy and np.array_equal(r.q, plain.q)
    assert r.start == 'default' and len(r.starts) == 2
    assert not warned and not r.flags


@pytest.mark.parametrize('numerics,starts', [
    (SINGLE, {'partner': np.array([-1.0])}),
    (MULTI, None), (MULTI, {'partner': None}), (MULTI, {'partner': np.zeros(2)})])
def test_one_start_is_the_plain_loop(numerics, starts):
    plain = sl.equilibrate(Model(), Field(), numerics=SINGLE)
    r, warned = runs(numerics, starts)
    assert r.energy == plain.energy and np.array_equal(r.q, plain.q)
    assert getattr(r, 'starts', None) is None and not warned


@pytest.mark.parametrize('numerics,lower', [(MULTI, True), (SINGLE, False)])
def test_vertical_energies_start_from_the_partner(numerics, lower):
    partner_calls = []

    def partner():
        partner_calls.append(1)
        return Model(states=((0.2, 1.0),))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', sl.SolvationStartsDisagree)
        r = sl.vertical_energies(lambda: Model(states=((0.0, 0.1),)), Model, Field(),
                                 make_partner=partner, numerics=numerics)
    assert r['converged']
    assert abs(r['G']['eq_state'] - (-0.3 if lower else -0.005)) < 1e-12
    assert len(partner_calls) == (1 if lower else 0)
    assert ('starts' in r) is lower
    if lower:
        assert [s['start'] for s in r['starts']['eq_state']] == ['default', 'partner']
        assert 'solvation_starts_disagree' in r['flags']['eq_state']


def test_a_kept_start_within_the_spread_is_the_default_solution():
    spread = MULTI.solvent.loop_start_spread
    lower, _ = runs(MULTI, {'partner': np.array([-1.0])})
    assert lower.start == 'partner' and sl.on_other_solution(lower, spread)
    # the same loop, the default start's G beside it as jitter leaves it
    default, partner = lower.starts
    for G, converged, other in ((lower.energy + 0.1 * spread, True, False),
                                (lower.energy + 10 * spread, True, True),
                                (float('nan'), False, True)):
        lower.starts = [dict(default, G=G, converged=converged), partner]
        assert sl.on_other_solution(lower, spread) is other
        assert not sl.on_other_solution(lower, spread, than='partner')
    same, _ = runs(MULTI, {'near_a': np.array([-0.12])})
    plain = sl.equilibrate(Model(), Field(), numerics=SINGLE)
    assert not sl.on_other_solution(same, spread)
    assert not sl.on_other_solution(plain, spread)


def test_numerics_identity_and_stamps():
    from src.photophysics.stages import without_loop_starts
    base = Numerics().identity()
    assert Numerics(solvent={'loop_multi_start': False}).identity() == base
    assert MULTI.identity() != base
    assert Numerics(solvent={'loop_start_spread': 2e-5}).identity() != base
    assert without_loop_starts(MULTI).identity() == base
    with pytest.raises(ValueError, match='loop_start_spread'):
        Numerics(solvent={'loop_start_spread': 0.0})


@pytest.mark.parametrize('start,G', [(None, -0.005), ([-1.0], -0.3)])
def test_walk_surface_starts_on_the_chosen_branch(start, G):
    from pyscf import gto
    from src.gradients.solvated_surface import SolvatedSurface
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    surf = SolvatedSurface(mol, lambda m: Field(), lambda m, f: Model(),
                           start_charges=start, numerics=MULTI)
    assert abs(surf.total_energy(mol) - G) < 1e-12


class Frozen(Model):
    """`Model` on a surface of its own (a `surface_key`), as a GW-BSE state
    is: built in the charges its loop starts from, rebuilt by a refreeze."""
    lr_environment = make_scf = None

    def __init__(self, key=None):
        super().__init__()
        self.surface_key = object() if key is None else key

    def at(self, mol, make_scf, lr):
        return Frozen(self.surface_key)

    def refrozen(self, mol, lr):
        return Frozen()


@pytest.mark.parametrize('start,G', [(None, -0.005), ([-1.0], -0.3)])
@pytest.mark.parametrize('keys', [None, [0]])
def test_a_displaced_walk_and_its_refreeze_stay_on_the_chosen_branch(start, G, keys):
    from pyscf import gto
    from src.Base.geometry.geometry import molecule_at
    from src.gradients.solvated_surface import SolvatedSurface
    from src.properties.optimize import nudge_vector
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    moved = molecule_at(mol, mol.atom_coords() + nudge_vector(mol.atom_coords()))
    assert not np.array_equal(moved.atom_coords(), mol.atom_coords())
    ground = lambda m, f: Model(states=((0.0, 0.1),))

    def surface():
        first = []

        def make_state(m, f):
            first.append(first[0].at(m, None, None) if first else Frozen())
            return first[-1]
        return SolvatedSurface(mol, lambda m: Field(), make_state,
                               make_ground=ground, start_charges=start,
                               start_keys=None if start is None else keys,
                               numerics=MULTI)
    walked = surface()
    assert abs(walked.total_energy(moved) - G) < 1e-12
    refrozen = walked.refreeze(moved)
    assert refrozen is not walked
    assert abs(refrozen.total_energy(moved) - G) < 1e-12
    # a resumed walk's surface refreezes on the branch it stood on
    record = walked.to_record()
    assert record['loop'].get('kept_start', False) is (start is not None)
    again = SolvatedSurface(moved, lambda m: Field(), lambda m, f: Frozen(),
                            make_ground=ground, numerics=MULTI).restore(record)
    assert again.kept_start is (start is not None)


def test_start_charges_of_another_cavity_are_left_out():
    from pyscf import gto
    from src.gradients.solvated_surface import SolvatedSurface
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    moved = gto.M(atom='H 0 0 0; H 0 0 0.75', basis='sto-3g', verbose=0)
    for at in (mol, moved):
        surf = SolvatedSurface(mol, lambda m: Field(), lambda m, f: Model(),
                               start_charges=[-1.0, -1.0], numerics=MULTI)
        assert abs(surf.total_energy(at) - (-0.005)) < 1e-12
