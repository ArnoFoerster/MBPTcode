"""Overlap following of a STEOM root
(`gradients.gwbse.steom_projected_adjoint.STEOMProjectedSurface`,
follow='overlap').

With planted right vectors (orthogonal singles of water cc-pVDZ, their order
set by hand), so every overlap is a number the test chose:
- up to the first accepted geometry the root is number `root`; after it, the
  root of largest overlap, also where the order of two roots is exchanged;
- a trial geometry that is not accepted does not move the reference;
- two roots that share the followed one are flagged 'root_following_mixed';
- a geometry that was not evaluated cannot be committed;
- a refreeze and a checkpoint record carry the reference; a walk resumed
  inside its refrozen part stands on the choices decided at the minimum;
- setting the root asks for that number again, so the states of a manifold
  differ; a copy of the surface records and follows its own root;
- follow='index' writes no record and names no following in its identity.

On the real roots of water cc-pVDZ (HF, two lowest singlets, ratio 5): a
surface that follows the second root while its index says the first gives the
second root's energy and force (1e-9 Ha, 1e-8 Ha/bohr), and that force equals
the central difference of the followed energy.

Run: python tests/test_steom_root_following.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.gradients.gwbse import steom_projected_adjoint as spa
from src.gradients.gwbse.state_manifold import StateManifold
from src.gradients.surface import commit
from src.properties.optimize import optimize, restored_surface, surface_record
from src.SingleReference.ADC.eeADC.ee_follow import FollowingWarning
from tests.molecules import WATER
from tests.test_subspace_rpa_adjoint import assert_fd_force

NROOTS = 3
#: Energies (Ha) of the planted roots, ascending as a solver returns them.
LEVELS = np.array([0.30, 0.31, 0.40])


def tight(mol):
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.verbose = 1e-12, 1e-9, 0
    return mf.run()


class PlantedForce:
    """`STEOMProjectedForce` with its right vectors handed in: `ORDER` says
    which character stands at each place, `MIX` turns the first two."""
    ORDER = (0, 1, 2)
    MIX = 0.0

    def __init__(self, mol, mf, window, spin, root, frozen, numerics):
        no, nv = mol.nelectron // 2, mf.mo_coeff.shape[1] - mol.nelectron // 2
        x = np.eye(no * nv)[:NROOTS]
        c, s = np.cos(self.MIX), np.sin(self.MIX)
        x[:2] = [c * x[0] + s * x[1], -s * x[0] + c * x[1]]
        vectors = x[list(self.ORDER)].reshape(NROOTS, no, nv)
        self.root = int(root(vectors) if callable(root) else root)
        self.omega = float(LEVELS[self.root])

    def gradient(self):
        return np.zeros((3, 3)), {}


@pytest.fixture
def planted(monkeypatch):
    monkeypatch.setattr(spa, 'STEOMProjectedForce', PlantedForce)
    monkeypatch.setattr(PlantedForce, 'ORDER', (0, 1, 2))
    monkeypatch.setattr(PlantedForce, 'MIX', 0.0)

    def build(mol=None, **kw):
        mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0) if mol is None else mol
        num = spa.steom_numerics(isdf={'level': 'G2', 'subspace': {'ratio': 5.0}},
                                 bse={'nroots': NROOTS})
        return spa.STEOMProjectedSurface(mol, 'singlet', 1, scf=tight, numerics=num,
                                         **dict({'follow': 'overlap'}, **kw))
    return build


def moved(mol, d):
    x = mol.atom_coords()
    x[1, 2] += d
    return mol.set_geom_(x, unit='Bohr', inplace=False)


def root_at(surface, mol):
    return surface.total_gradient(mol)[2]['followed_root']


def test_a_root_is_followed_through_an_exchange_of_order(planted, monkeypatch):
    surf = planted()
    start = surf.mol0
    assert root_at(surf, start) == 1
    commit(surf, start)
    monkeypatch.setattr(PlantedForce, 'ORDER', (1, 0, 2))
    crossed = moved(start, 0.02)
    assert root_at(surf, crossed) == 0
    commit(surf, crossed)
    assert root_at(surf, moved(start, 0.03)) == 0
    assert [e['index'] for e in surf.follow_log] == [1, 0, 0]
    by_index = planted(follow='index')
    assert by_index.excitation(crossed) == LEVELS[1]


def test_a_rejected_trial_does_not_move_the_reference(planted, monkeypatch):
    surf = planted()
    start = surf.mol0
    root_at(surf, start)
    commit(surf, start)
    held = surf.followed
    # past 45 degrees the neighbour is the best match at the trial
    monkeypatch.setattr(PlantedForce, 'MIX', np.deg2rad(50.0))
    assert root_at(surf, moved(start, 0.2)) == 0
    assert surf.followed is held
    monkeypatch.setattr(PlantedForce, 'MIX', 0.0)
    assert root_at(surf, moved(start, 0.01)) == 1


def test_two_roots_that_share_the_followed_one_are_flagged(planted, monkeypatch):
    surf = planted()
    root_at(surf, surf.mol0)
    commit(surf, surf.mol0)
    monkeypatch.setattr(PlantedForce, 'MIX', np.deg2rad(44.0))
    with pytest.warns(FollowingWarning):
        diags = surf.total_gradient(moved(surf.mol0, 0.01))[2]
    assert [f['flag'] for f in diags['flags']] == ['root_following_mixed']


def test_only_an_evaluated_geometry_is_committed(planted):
    surf = planted()
    with pytest.raises(RuntimeError, match='no root was taken'):
        commit(surf, surf.mol0)
    root_at(surf, surf.mol0)
    commit(surf, surf.mol0)
    commit(surf, surf.mol0)
    with pytest.raises(RuntimeError, match='no root was taken'):
        commit(surf, moved(surf.mol0, 0.01))


def test_a_refreeze_and_a_record_carry_the_reference(planted, monkeypatch):
    surf = planted()
    root_at(surf, surf.mol0)
    commit(surf, surf.mol0)
    monkeypatch.setattr(PlantedForce, 'ORDER', (1, 0, 2))
    there = moved(surf.mol0, 0.02)
    assert root_at(surf.refreeze(there), there) == 0
    resumed = restored_surface(planted(), surface_record(surf))
    assert root_at(resumed, there) == 0
    # without the record it is number `root` again
    assert root_at(planted(), there) == 1


@pytest.mark.parametrize('follow', ['index', 'overlap'])
def test_a_resume_inside_the_refrozen_walk(planted, monkeypatch, follow):
    # planted singles of constant omega: the walk relaxes E_HF
    monkeypatch.setattr(PlantedForce, 'gradient',
                        lambda self: (np.zeros((3, 3)), {'omega': self.omega}))
    mol = gto.M(atom='O 0 0 0.1173; H 0 0.80 -0.45; H 0 -0.72 -0.50', basis='cc-pvdz', verbose=0)
    states = []
    _, whole = optimize(planted(mol=mol, follow=follow), mol, refreeze=1, nudge=0, verbose=False,
                        checkpoint=states.append)
    assert whole['converged']
    inside = [s for s in states if s['pass'] >= 1 and not s.get('rebuild')]
    end, resumed = optimize(planted(mol=mol, follow=follow), mol, refreeze=1, nudge=0,
                            verbose=False, resume=inside[0])
    a, b = whole['final_surface'].frozen, resumed['final_surface'].frozen
    assert np.array_equal(a.sel, b.sel) and np.array_equal(a.keep, b.keep) and a.dim == b.dim
    x = end.atom_coords()
    assert np.abs(np.asarray(a.frames.at(x)) - np.asarray(b.frames.at(x))).max() < 1e-8


def test_the_states_of_a_manifold_are_their_own_roots(planted):
    surf = planted()
    root_at(surf, surf.mol0)
    commit(surf, surf.mol0)
    gap = StateManifold(surf, states=(0, 1)).gaps()[(0, 1)]
    assert abs(gap - (LEVELS[1] - LEVELS[0])) < 1e-8


def test_a_copy_records_and_follows_its_own_root(planted):
    man = StateManifold(planted(), states=(0, 1))
    low, high = man.surface(0), man.surface(1)
    start = low.mol0
    assert (root_at(low, start), root_at(high, start)) == (0, 1)
    commit(low, start)
    assert np.array_equal(surface_record(low)['followed']['T'], low.followed.T)
    assert surface_record(high)['followed'] is None
    assert root_at(low, moved(start, 0.01)) == 0


def test_index_following_is_the_default(planted):
    surf = planted(follow='index')
    assert surface_record(surf) is None
    assert 'follow' not in surf.identity()
    assert planted().identity()['follow'] == 'overlap'
    assert 'followed_root' not in surf.total_gradient()[2]
    with pytest.raises(ValueError, match='follow must be'):
        planted(follow='energy')


def test_the_followed_roots_force_is_its_energys():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    num = spa.steom_numerics(isdf={'level': 'G2', 'subspace': {'ratio': 5.0, 'prune_tol': 1e-8}},
                             bse={'nroots': 4})

    def surface(**kw):
        return spa.STEOMProjectedSurface(mol, 'singlet', 1, scf=tight, numerics=num, **kw)

    second, surf = surface(), surface(follow='overlap')
    surf.excitation()
    commit(surf, mol)
    surf._root = 0                      # the index alone: setting `root` would drop the followed state
    g, omega, diags = surf.excitation_gradient()
    g_index, omega_index, _ = second.excitation_gradient()
    assert diags['followed_root'] == 1
    assert abs(omega - omega_index) < 1e-9 and np.abs(g - g_index).max() < 1e-8
    x0, d = mol.atom_coords(), np.zeros((3, 3))
    d[1, 1] = 1.0

    def f(x):
        return surf.excitation(mol.set_geom_(x, unit='Bohr', inplace=False))

    assert_fd_force(g[1, 1], f, x0, d, label='followed root')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
