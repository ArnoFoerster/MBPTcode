"""A walk whose last solvation loop did not converge does not report its
minimum as converged (`SolvatedSurface.confirm`, `optimize.confirmed_minimum`).

A loop that stops at its cap, or stops as it cycles, returns its last cycle
with converged False and 'solvation_loop_not_converged'; the force there is
the last cycle's. The walk's converged geometry is then not a minimum of G_eq:
the surface names the flag at `confirm`, and the walk's record says
converged False with the flag in its status. A converged loop (or one its
caller's criterion stopped, converged at that criterion) confirms as before.

Run: python -m pytest -q tests/test_walk_unconverged_loop_not_confirmed.py
"""
import types

from pyscf import gto

from src.gradients.solvated_surface import SolvatedSurface
from src.properties.optimize import confirmed_minimum


NOT_CONVERGED = {'flag': 'solvation_loop_not_converged',
                 'message': 'the solvation loop did not converge in 13 cycles'}


def surface_after(converged, flags=(), confirm=None):
    """A surface whose last evaluation is a loop result at a water geometry,
    without running the loop."""
    mol = gto.M(atom='O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59',
                basis='sto-3g', verbose=0)
    s = object.__new__(SolvatedSurface)
    s._label, s.flags = 'toy', []
    state = types.SimpleNamespace()
    if confirm is not None:
        state.confirm = confirm
    r = types.SimpleNamespace(converged=converged, flags=list(flags))
    s.last = dict(mol=mol, state=state, result=r)
    return s, mol


def test_an_unconverged_loop_is_named_at_the_minimum():
    s, mol = surface_after(False, [NOT_CONVERGED])
    got = s.confirm(mol)
    assert got == [NOT_CONVERGED]
    assert s.flags_at(mol) == ['solvation_loop_not_converged']


def test_the_walk_record_is_not_converged_there():
    s, mol = surface_after(False, [NOT_CONVERGED])
    info = confirmed_minimum(s, mol, {'converged': True, 'status': 'ok'})
    assert info['converged'] is False
    assert 'solvation_loop_not_converged' in info['status']
    assert info['walk_flags'] == [NOT_CONVERGED]


def test_a_converged_loop_confirms_and_the_model_still_speaks():
    s, mol = surface_after(True)
    assert s.confirm(mol) == []
    own = {'flag': 'state_not_followed', 'message': 'another state'}
    s, mol = surface_after(True, confirm=lambda m: [own])
    assert s.confirm(mol) == [own]
    s, mol = surface_after(False, [NOT_CONVERGED], confirm=lambda m: [own])
    assert s.confirm(mol) == [NOT_CONVERGED, own]


def test_a_loop_without_its_flag_is_still_named():
    s, mol = surface_after(False)
    got = s.confirm(mol)
    assert [f['flag'] for f in got] == ['solvation_loop_not_converged']
