"""The dense quasi-boson surface's orbitals without a quasiparticle that are
near-degenerate in the mean field carry one blended shift
(`qp_frozen_blend.FrozenShiftBlend`).

Water/cc-pVDZ's frozen virtuals 19 and 20 (pole strength below 0.5 at the
reference) lie 0.09 Ha apart in the mean field. The tests widen the
Kohn-Sham pair rule to reach them. They check that:
  - inside Delta1 the two carry one shift, the mean of their reference shifts,
    so the BSE diagonal in their span is eps + s 1 and rotating the two into
    each other leaves the energy unchanged (on the frozen shifts as they were,
    the two shifts differ by 0.03 Ha);
  - inside the switch the force is the derivative of the energy, in the
    diagonal and the coupled modes (the blend moves with eps);
  - under the default rule nothing is blended and the shifts are the
    reference's, bitwise;
  - the Hessian route refuses a blended solve.
"""
import warnings

import numpy as np
import pytest

from tests.test_qb_frozen_shift import moved, rhf, surface, water

#: Ha: a rule whose Delta1 lies above 19/20's gap (0.09 to 0.10) and whose Delta2 below every
#: other frozen gap (20/21: 0.148 to 0.153), so the two carry one shift
ONE = (0.12, 0.145)
#: Ha: a rule whose switch holds 19/20's gap (weight between 0 and 1)
PART = (0.02, 0.12)
H = 2e-4
FD_TOL = 5e-9


def test_two_frozen_orbitals_inside_delta1_carry_one_shift():
    warnings.simplefilter('ignore')
    mol = water()
    s = surface(mol, 'diagonal', qp_ks_block=ONE)
    shift = s.qp_frozen
    assert {19, 20} <= set(shift)
    assert abs(shift[19] - shift[20]) > 1e-2
    m = moved(mol, 0.02)
    mf = rhf(m)
    b = s._solve(m, mf)[0]
    eps = mf.mo_energy
    d19, d20 = b.eps_qp[19] - eps[19], b.eps_qp[20] - eps[20]
    assert abs(d19 - d20) < 1e-14, (d19, d20)
    rec = s.qp_frozen_blend_record
    pair = [r for r in rec if r['orbitals'] == [19, 20]]
    assert pair and pair[0]['weight'] == 1.0


@pytest.mark.parametrize('mode', ['diagonal', 'A_sw'])
def test_the_force_is_the_derivative_inside_the_switch(mode):
    warnings.simplefilter('ignore')
    mol = water()
    s = surface(mol, mode, qp_ks_block=PART)
    grad, _, diag = s.total_gradient()
    w = [r['weight'] for r in diag['qp_frozen_shift_blended']
         if r['orbitals'] == [19, 20]]
    assert w and 0.0 < w[0] < 1.0, diag['qp_frozen_shift_blended']
    for atom, axis in ((0, 2), (1, 1), (2, 0)):
        def e(h):
            c = mol.atom_coords().copy()
            c[atom, axis] += h
            return s.total_energy(mol.set_geom_(c, unit='Bohr', inplace=False))
        d1 = (e(H) - e(-H)) / (2 * H)
        d2 = (e(2 * H) - e(-2 * H)) / (4 * H)
        fd = (4 * d1 - d2) / 3
        assert abs(grad[atom, axis] - fd) < FD_TOL, (atom, axis, grad[atom, axis], fd)


def test_far_apart_frozen_orbitals_keep_their_reference_shifts():
    warnings.simplefilter('ignore')
    mol = water()
    s = surface(mol, 'diagonal')
    m = moved(mol, 0.02)
    mf = rhf(m)
    b = s._solve(m, mf)[0]
    assert b.qp_frozen_blend is None and s.qp_frozen_blend_record is None
    for p, shift in s.qp_frozen.items():
        assert b.eps_qp[p] == mf.mo_energy[p] + shift


def test_the_blend_is_the_identity_without_a_near_pair():
    from src.gradients.gwbse.qp_frozen_blend import FrozenShiftBlend
    blend = FrozenShiftBlend(np.array([-1.0, 0.1, 0.5, 0.9]), {1: 0.01, 2: -0.02, 3: 0.03}, 1,
                             (2e-3, 6e-3))
    assert not blend.active
    assert blend.shifts == {1: 0.01, 2: -0.02, 3: 0.03}
    assert not blend.eps_adjoint(np.ones(4), 4).any()


def test_the_blend_slope_is_its_derivative():
    from src.gradients.gwbse.qp_frozen_blend import FrozenShiftBlend
    eps = np.array([-1.0, 0.300, 0.303, 0.3045, 0.9])
    frozen = {1: 0.01, 2: -0.02, 3: 0.05, 4: 0.2}
    rule = (2e-3, 6e-3)
    c = np.array([0.0, 0.3, -0.7, 0.4, 1.1])
    blend = FrozenShiftBlend(eps, frozen, 1, rule)
    assert blend.active
    adj = blend.eps_adjoint(c, len(eps))
    h = 1e-7
    for r in range(len(eps)):
        val = []
        for sign in (1, -1):
            e = eps.copy()
            e[r] += sign * h
            sh = FrozenShiftBlend(e, frozen, 1, rule).shifts
            val.append(sum(c[p] * sh[p] for p in sh))
        assert abs((val[0] - val[1]) / (2 * h) - adj[r]) < 1e-7, r


def test_the_hessian_route_refuses_a_blended_solve():
    from src.gradients.gwbse.quasi_boson_tangent import OmegaTangent
    warnings.simplefilter('ignore')
    mol = water()
    s = surface(mol, 'diagonal', qp_ks_block=ONE)
    m = moved(mol, 0.02)
    b = s._solve(m, rhf(m))[0]
    with pytest.raises(NotImplementedError, match='blended shifts'):
        OmegaTangent(b, 0, np.zeros((1, 1, 1, 1)))
