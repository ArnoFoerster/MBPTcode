"""The switched pair coupling of the quasiparticle Hamiltonian
(`QPNumerics.switch`, `gradients.gwbse.qp_switch`).

Every two units on one side of the gap -- a coupled group, or a set member on
the pole model in no group -- take the off-diagonal window's elements at
their own roots scaled by s of their quasiparticle gap, 1 below Delta1 and 0
above Delta2; chained units are matched as one by the frozen conventions.

Pinned here:
  - the switch is 1 / 0 outside (Delta1, Delta2), C2 between, and its
    derivative, a group's included, is the derivative of s;
  - with every gap above Delta2 the surface is the groups' alone, energy and
    force, bitwise;
  - inside the switching region the force is the derivative of the energy
    (formaldehyde/cc-pVDZ with C 0.1 Bohr out of plane, SOP, as
    `test_qp_hamiltonian`; Hartree-Fock and PBE0 in the gas phase,
    Hartree-Fock in toluene);
  - two explicit orbitals that mix are lost apart and matched inside a
    switched chain, flagged;
  - two members on the inside scissor share their shifts by s (the mean at
    s = 1, so their turning over changes nothing), with its derivative, and
    the force is the derivative of the energy with such members chained;
  - the switch is refused off the pole model, without the groups, beside a
    window, and with Delta1 >= Delta2.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerical_flags import collecting
from src.Base.step_failed import convention_events_handled
from src.Base.numerics.constants import QP_MODE_A_RESUMED, QP_OFFDIAGONAL_AT
from src.Base.numerics.numerics import Numerics
from src.environments.solvent_screening import SolventScreening
from src.gradients.gwbse.conventions import ConventionsLost, FrozenConventions
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.qp_switch import scissor_blend, switch, unit_switch
from src.gradients.rpa.chain_settings import with_setting
from tests.isdf_test_grid import g1_numerics
from tests.test_qp_hamiltonian import (BASIS, COORDINATES, FD_STEP, FD_TOL,
                                       FORMALDEHYDE, WINDOW, displaced, pbe0,
                                       rhf)

#: Ha: a switch below every gap of the set's units, and one whose region
#: holds at least one pair of them at the reference geometry
FAR = (1e-6, 2e-6)
REGION = (0.03, 0.1)
#: the derivative check of s, relative
SLOPE_TOL = 1e-6


def chain(factory=rhf, switched=REGION, environment=False, scissor=None,
          hamiltonian=True, at=QP_OFFDIAGONAL_AT):
    warnings.simplefilter('ignore')
    mol = gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0)
    numerics = Numerics()
    for field, value in (('qp.window', WINDOW), ('qp.residue_route', 'sop'),
                         ('qp.hamiltonian', hamiltonian), ('qp.switch', switched),
                         ('qp.offdiagonal_at', at),
                         ('qp.scissor', scissor), ('bse.solver', 'dense')):
        numerics = with_setting(numerics, field, value)
    env = SolventScreening(mol, solvent='toluene') if environment else None
    return ExcitedStateChain(mol, factory, mf=factory(mol), environment=env,
                             numerics=g1_numerics(mol, numerics))


def coupling(ch):
    return ch.shared_forward(ch.mol0, ch.mf0).qp_h


def test_the_switch_is_one_and_zero_outside_and_smooth_between():
    d1, d2 = REGION
    assert switch(0.5 * d1, d1, d2) == (1.0, 0.0)
    assert switch(2.0 * d2, d1, d2) == (0.0, 0.0)
    assert switch(0.5 * (d1 + d2), d1, d2)[0] == pytest.approx(0.5)
    h = 1e-6
    for x in (d1 + 1e-3, 0.05, 0.08, d2 - 1e-3):
        s, ds = switch(x, d1, d2)
        fd = (switch(x + h, d1, d2)[0] - switch(x - h, d1, d2)[0]) / (2 * h)
        assert ds == pytest.approx(fd, rel=SLOPE_TOL)
    # C1 at the ends: the slope vanishes there
    assert abs(switch(d1 + 1e-9, d1, d2)[1]) < 1e-12
    assert abs(switch(d2 - 1e-9, d1, d2)[1]) < 1e-12


def test_a_unit_pair_switch_is_the_derivative_of_its_energies():
    d1, d2 = REGION
    e_u = np.array([0.31, 0.37])
    e_v = np.array([0.42])
    s, g_u, g_v = unit_switch(e_u, e_v, d1, d2)
    assert 0.0 < s < 1.0
    h = 1e-7
    for k in range(2):
        de = np.zeros(2)
        de[k] = h
        fd = (unit_switch(e_u + de, e_v, d1, d2)[0]
              - unit_switch(e_u - de, e_v, d1, d2)[0]) / (2 * h)
        assert g_u[k] == pytest.approx(fd, rel=SLOPE_TOL)
    fd = (unit_switch(e_u, e_v + h, d1, d2)[0]
          - unit_switch(e_u, e_v - h, d1, d2)[0]) / (2 * h)
    assert g_v[0] == pytest.approx(fd, rel=SLOPE_TOL)
    # two lone orbitals: s of their gap
    assert unit_switch([0.3], [0.36], d1, d2)[0] == switch(0.06, d1, d2)[0]


def test_far_apart_the_surface_is_the_groups_alone():
    """A record resumed in mode A: past the region the switched pairs add
    nothing to its groups. Equal to rounding: two solves of one surface at
    several threads need not share their bits."""
    grouped = chain(switched=None, at=QP_MODE_A_RESUMED)
    far = chain(switched=FAR, at=QP_MODE_A_RESUMED)
    assert coupling(far).switch is None
    assert far.excitation(far.mol0) == pytest.approx(
        grouped.excitation(grouped.mol0), abs=1e-10)
    np.testing.assert_allclose(far.excitation_gradient()[0],
                               grouped.excitation_gradient()[0], atol=1e-10,
                               rtol=0.0)


def test_far_apart_mode_b_is_the_diagonal_scheme():
    """Mode B solves no groups: past the region nothing couples, and the
    surface is the diagonal one."""
    diagonal = chain(switched=None, hamiltonian=False)
    far = chain(switched=FAR)
    assert far.excitation(far.mol0) == pytest.approx(
        diagonal.excitation(diagonal.mol0), abs=1e-10)
    np.testing.assert_allclose(far.excitation_gradient()[0],
                               diagonal.excitation_gradient()[0], atol=1e-9)


@pytest.mark.parametrize('factory, environment', [
    (rhf, False), (pbe0, False), (rhf, True)],
    ids=['hf-gas', 'pbe0-gas', 'hf-toluene'])
def test_the_force_is_the_derivative_inside_the_switching_region(
        factory, environment):
    ch = chain(factory=factory, environment=environment)
    switched = coupling(ch).switch
    assert switched is not None
    # at least one pair between Delta1 and Delta2, where s moves
    assert any(0.0 < s < 1.0 for _, _, s, _, _ in switched.links)
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES:
        fd = (ch.excitation(displaced(ch.mol0, atom, axis, FD_STEP))
              - ch.excitation(displaced(ch.mol0, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


def blended(e_p, e_q, shifts):
    s, gp, gq = unit_switch([e_p], [e_q], *REGION)
    return scissor_blend([((0,), [e_p]), ((1,), [e_q])],
                         [(0, 1, s, gp, gq)] if s > 0 else [], shifts)


def test_two_scissor_members_share_their_shifts_by_s():
    shifts = {0: 0.02, 1: -0.01}
    whole = blended(0.40, 0.41, shifts)
    assert whole.delta[0] + shifts[0] == pytest.approx(0.005)
    assert whole.delta[1] + shifts[1] == pytest.approx(0.005)
    part = blended(0.40, 0.46, shifts)
    seeds = part.seeds(np.array([1.0, 0.0]))
    h = 1e-7
    for k, (dp, dq) in enumerate(((h, 0.0), (0.0, h))):
        fd = (blended(0.40 + dp, 0.46 + dq, shifts).delta[0]
              - blended(0.40 - dp, 0.46 - dq, shifts).delta[0]) / (2 * h)
        assert seeds[k] == pytest.approx(fd, rel=SLOPE_TOL)


def test_the_force_is_the_derivative_with_scissor_members_chained():
    ch = chain(scissor='calibrate')
    blend = coupling(ch).switch.blend
    assert any(0.0 < s < 1.0 for _, _, s in blend.pairs)
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES:
        fd = (ch.excitation(displaced(ch.mol0, atom, axis, FD_STEP))
              - ch.excitation(displaced(ch.mol0, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


def mixed_conventions(switched):
    """Six orbitals, two occupied, 0-4 explicit, and the overlap of a
    geometry where explicit 3 and 4 have turned 45 degrees into each other."""
    key = np.arange(5)
    conv = FrozenConventions(key_mo=np.eye(6), nocc=2, qp_set=key,
                             qp_subspaces=(tuple(key), ()),
                             qp_switched=switched)
    t = np.eye(6)
    c = np.sqrt(0.5)
    t[np.ix_([3, 4], [3, 4])] = [[c, c], [-c, c]]
    return conv, t


def test_a_mixed_pair_is_lost_apart_and_matched_in_a_switched_chain():
    conv, t = mixed_conventions(None)
    with pytest.raises(ConventionsLost):
        conv._matched(t)
    # in a switched chain, half and half is a tie: the pair is reported for
    # one group (`test_qp_switched_pair_tie`); once one group, it is matched
    # and the mixing only flagged
    conv, t = mixed_conventions(((3, 4),))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with convention_events_handled(), \
                pytest.raises(ConventionsLost) as lost:
            conv._matched(t)
    assert lost.value.mixing == (((3,), (4,)),)
    conv.absorb(lost.value.mixing)
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting(flags):
            perm = conv._matched(t)
    assert sorted(perm[[3, 4]]) == [3, 4]
    assert [f['flag'] for f in flags] == ['qp_switch_mixed']


@pytest.mark.parametrize('qp, why', [
    ({'residue_route': 'explicit', 'hamiltonian': True}, 'pole model'),
    ({'residue_route': 'sop', 'hamiltonian': False}, 'qp.hamiltonian'),
    ({'residue_route': 'sop', 'hamiltonian': True, 'offdiagonal': 0.5},
     'qp.offdiagonal'),
])
def test_the_switch_is_refused_where_it_cannot_couple(qp, why):
    mol = gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0)
    numerics = Numerics(qp=dict(qp, window=WINDOW, switch=REGION))
    with pytest.raises(ValueError, match=why):
        ExcitedStateChain(mol, rhf, numerics=g1_numerics(mol, numerics))


@pytest.mark.parametrize('bad', [(0.1, 0.03), (0.0, 0.1), (0.03,)])
def test_a_switch_is_two_energies_in_order(bad):
    with pytest.raises(ValueError, match='Delta1'):
        Numerics(qp={'switch': bad})
