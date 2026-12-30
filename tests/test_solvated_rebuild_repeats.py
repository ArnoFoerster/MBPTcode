"""A solvated GW-BSE surface rebuilt at the geometry it was frozen at, for a
refusal that names only an edge of the explicit set and an orbital outside,
holds the groups that refused (water, cc-pVDZ, toluene, T1, a named set, the
self-energy continued from 16 points: the settings of a walk of large
molecules), in the one-shot scheme and in the state's own solvation loop.

This is what `SolvatedSurface.rebuild_repeats` says without building it, and
why a walk shortens its step there (`test_walk_refused_steps`). The refusal is
planted; the rebuild the walk leaves out is made here:

  - at the geometry it was frozen at: the surface answers that a rebuild
    repeats, also after a trial evaluation, and keeps no link; the rebuild
    matches the orbitals in the same units and gives the same energy;
  - after a step the walk accepted: the surface is rebuilt.

Run: python -m pytest -q tests/test_solvated_rebuild_repeats.py
"""
import numpy as np
import pytest

from src.Base.geometry.geometry import molecule_at
from src.gradients.gwbse.conventions import ConventionsLost
from src.properties.optimize import convention_refreeze, rebuild_repeats
from tests.test_gwbse_solvation_loop import molecule
from tests.test_one_shot_force import CONTINUED, settings, surface

#: the named set: every occupied orbital but the core, three above the gap
WINDOW = (1, 2, 3, 4, 5, 6, 7)
#: Ha: one surface built twice at one geometry, its loop from other charges
SAME_ENERGY = 1e-8


def refusal(chain):
    """The lowest explicit orbital mixed with the one below it, outside."""
    edge = int(min(chain.conventions.qp_set))
    assert 0 < edge < chain.nocc - 1
    return ConventionsLost('planted', conventions=chain.conventions,
                           links=[((edge,), (edge - 1,))])


@pytest.mark.parametrize('one_shot', [True, False])
def test_a_rebuild_where_it_was_frozen_holds_the_same_groups(one_shot):
    mol = molecule()
    s = surface(mol, 'triplet', True, one_shot=one_shot, num=settings(
        mol, {**CONTINUED, 'window': WINDOW, 'beyond_reach': 'outside'}))
    _, energy, _ = s.total_gradient(mol)
    s.commit(mol)
    chain = s._surface_key
    held = chain.conventions
    assert rebuild_repeats(s, mol, refusal(chain))
    assert held.absorbed_links is None

    step = 0.02 * np.random.default_rng(3).standard_normal((mol.natm, 3))
    moved = molecule_at(mol, mol.atom_coords() + step)
    s.total_energy(moved)
    assert s.rebuild_repeats(mol) and not s.rebuild_repeats(moved)

    # a trial that was refused leaves no last evaluation
    s.last = None
    assert rebuild_repeats(s, mol, refusal(chain))

    # the rebuild left out: the link recorded, the surface built again
    refused = refusal(chain)
    assert held.absorb(refused.mixing, refused.links)
    units = held.partition_at_keys()
    rebuilt = s.refreeze(mol)
    again = rebuilt.total_energy(mol)
    new = rebuilt._surface_key.conventions
    assert new is not held
    assert new.partition_at_keys() == units
    assert abs(again - energy) < SAME_ENERGY

    # a step accepted: the conventions were frozen elsewhere
    rebuilt.total_energy(moved)
    rebuilt.commit(moved)
    refused = refusal(rebuilt._surface_key)
    assert not rebuild_repeats(rebuilt, moved, refused)
    away = convention_refreeze(rebuilt, moved, refused)
    assert away is not None and away is not rebuilt
