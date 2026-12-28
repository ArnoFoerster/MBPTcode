"""The cross term of the one-shot state-specific scheme on the dRPA ground state
(`gradients.gwbse.one_shot_solvation`): water/cc-pVDZ on BHandHLYP, S1 and T1.

With F = E_0 - E_ref, lam the potential of its density on the cavity, v_x the
one of the excitation's relaxed density and dq = Q V[p] the charges the scheme
moves:

  * C is F in q0 + dq less F in q0, F evaluated by the state model of the
    loop in those charges. It is part of the free energy, the absorption and the
    emission once each.
  * In a weak continuum (eps_static 1.2 and 1.1 at eps_inf = 1) the converged
    loops on the dRPA ground state and on the reference differ by

        F(q0) + lam . Q v_x + 1/2 lam . Q lam + O(Q^2)

    and the scheme's two energies by F(q0) + C = F(q0) + lam . dq + O(Q^2).
    The scheme leaves out 1/2 lam . Q lam and takes the screened response of the
    unrelaxed density for the relaxed one. With both differences added the
    remainder is of second order: Q changes by 1.9 between the two constants, so
    it shrinks 3.6 times, at least 3 here, for S1 and T1, and it shrinks for
    their gap. That sum does not depend on dq to first order, so dq is judged
    by itself: lam . dq has the sign of lam . Q v_x and at least half and at
    most one and a half times its size.

Run: python -m pytest tests/test_one_shot_cross_term.py
"""
import numpy as np
import pytest

from src.environments import solvation_loop as sl
from src.gradients.gwbse.one_shot_solvation import one_shot
from src.gradients.gwbse.state_model import GWBSEState
from tests.one_shot_cases import continuum
from tests.test_gwbse_solvation_loop import make_scf, molecule, numerics

XC = 'bhandhlyp'
SPINS = ('singlet', 'triplet')


@pytest.fixture(scope='module')
def mol():
    return molecule()


def model(mol, spin, ground, field=None):
    """The lowest root of `spin` (None: the ground state), a singlet with its
    linear response in `field` where one is given."""
    lr = (field.transition_environment()
          if spin == 'singlet' and field is not None else None)
    return GWBSEState(mol, lambda m: make_scf(m, XC), spin, 0,
                      lr_environment=lr, numerics=numerics(mol), ground=ground)


@pytest.mark.parametrize('spin', SPINS)
def test_it_is_the_correction_in_the_moved_charges(mol, spin):
    field = continuum(mol)
    reference = model(mol, None, 'dft')
    g_0 = sl.equilibrate(reference, field, settle=True)
    state = model(mol, spin, 'rpa', field)
    r = one_shot(reference, state, field, ground_loop=g_0)
    drpa, plain = model(mol, None, 'rpa'), model(mol, None, 'dft')

    def correction(q):
        return drpa(*field.operator(q)).energy - plain(*field.operator(q)).energy
    f_0, f_1 = correction(g_0.q), correction(state.moved[0])
    print(f'\n{spin}: C {r["cross"]:.9f} against {f_1 - f_0:.9f} Ha, '
          f'|dq| {np.linalg.norm(state.moved[0] - g_0.q):.2e} e')
    assert abs(r['cross'] - (f_1 - f_0)) < 1e-8 < 1e-2 * abs(r['cross'])
    assert abs(r['ground']['correction'] - f_0) < 1e-8
    eq, vertical = r['equilibrium'], r['vertical']
    for energy, term in ((eq['excitation'], eq['term']),
                         (vertical['excitation'], vertical['term']),
                         (r['emission'], 2.0 * eq['term'] - vertical['term'])):
        assert abs(energy - (r['omega'] + term + r['cross'])) < 1e-12
    assert abs(eq['G'] - (r['G_0'] + eq['excitation'])) < 1e-11
    state.release_work()
    assert state.moved is None


def remainder(mol, eps, spin):
    """What the loops' difference keeps beyond the first order (module
    docstring), Hartree."""
    field = continuum(mol, eps_static=eps, eps_inf=1.0)
    reference = model(mol, None, 'dft')
    g_0 = sl.equilibrate(reference, field, settle=True)
    state = model(mol, spin, 'rpa')
    r = one_shot(reference, state, field, ground_loop=g_0,
                 relaxed_density=True)
    # the answer one_shot took its relaxed density from, read back
    relaxed = state(*field.operator(g_0.q)).info['delta_density']
    lam = field.electronic_potential(
        state.ground_chain.correlation_density(mol, state.mf)[0])
    v_x = field.electronic_potential(relaxed)
    dq = state.moved[0] - g_0.q
    scheme = r['ground']['correction'] + r['cross']
    relaxed_part = float(lam @ field.charges(v_x))
    print(f'\n{spin} eps {eps}: lam . dq {float(lam @ dq):.3e}, of the relaxed '
          f'density {relaxed_part:.3e} Ha')
    # 1.01 to 1.04 for water: a factor in dq cancels in the sum below
    assert 0.9 < float(lam @ dq) / relaxed_part < 1.1
    density = relaxed_part - float(lam @ dq)
    own = 0.5 * float(lam @ field.charges(lam))
    loops = {ground: sl.equilibrate(model(mol, spin, ground), field, q0=g_0.q,
                                    settle=True)
             for ground in ('dft', 'rpa')}
    assert all(loop.converged for loop in loops.values())
    left = loops['rpa'].energy - loops['dft'].energy - scheme
    out = left - density - own
    print(f'{spin} eps {eps}: C {r["cross"]:.3e}, loops less scheme '
          f'{left:.3e} = density {density:.3e} + own {own:.3e} + remainder '
          f'{out:.3e} Ha')
    assert abs(out) < 0.2 * abs(relaxed_part)
    return out


def test_the_remainder_against_the_loops_is_of_the_next_order(mol):
    left = {(spin, eps): remainder(mol, eps, spin)
            for spin in SPINS for eps in (1.2, 1.1)}
    for spin in SPINS:
        assert abs(left[spin, 1.2]) > 3.0 * abs(left[spin, 1.1]), left
    gap = {eps: left['singlet', eps] - left['triplet', eps]
           for eps in (1.2, 1.1)}
    print(f'\ngap: {gap[1.2]:.3e} and {gap[1.1]:.3e} Ha')
    assert abs(gap[1.2]) > abs(gap[1.1])
