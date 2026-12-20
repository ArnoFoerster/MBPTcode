"""The off-diagonal quasiparticle window in the excited-state chain
(`QPNumerics.offdiagonal`, `gradients.gwbse.qp_window`).

Every two orbitals of the explicit set on one side of the gap with
|eps - mu| below the window are coupled by the off-diagonal elements of
Sigma^c at their own roots (broadened by eta), each keeping its root, or its
group's Hamiltonian, on the diagonal; the BSE reads them as it reads the
groups' (A_ia,jb += delta_ij H_ab - delta_ab H_ij).

Pinned here on formaldehyde/cc-pVDZ with C 0.1 Bohr out of plane, SOP on a
frontier set, as `test_qp_hamiltonian`:
  - a window with no two members is the diagonal route, energy and force;
  - the window is frozen with the set; where it reaches past the set its
    orbitals there enter at their scissored energies, on poles fitted to
    their own diagonal contractions, and the force is still the derivative;
  - with the groups on, the window leaves their solved H as it was;
  - the force is the derivative of the energy on Hartree-Fock (Sigma^c_pq
    alone) and PBE0 (<p|Sigma_x - v_xc|q> too), without and with the groups,
    and in toluene (PCM, <p|Sigma^env|q> on the window's pairs);
  - the dense and the matrix-free Casida solves agree;
  - over two simulated ranks on sliced factors the force is the whole
    layout's;
  - the window is cut at QP_OFFDIAGONAL_CUT (20 eV) by default (True, or
    --qp-offdiagonal alone); the orbitals past a window, and members on
    fitted poles past the cut in a wider one, are warned about and
    recorded.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto, lib

from src.Base import numerical_flags
from src.Base.numerics.constants import QP_OFFDIAGONAL_CUT
from src.Base.numerics.constants import QP_MODE_A_RESUMED
from src.Base.numerics.numerics import Numerics, QPNumerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.environments.solvent_screening import SolventScreening
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.rpa.chain_settings import with_setting
from src.gradients.gwbse.qp_window import gap_distance
from tests.isdf_test_grid import g1_numerics
from tests.photophysics_cases import declaration
from tests.pins import assert_same
from tests.test_qp_hamiltonian import (BASIS, COORDINATES, FD_STEP, FD_TOL,
                                       FORMALDEHYDE, PAIR, displaced, pbe0,
                                       rhf)

#: the set, and a window (Ha) inside it: orbitals 4-11 on Hartree-Fock
SET = list(range(4, 18))
WINDOW = 0.6
#: a set and window reaching the group (12, 13) as well
WIDE_SET = list(range(3, 18))
WIDE_WINDOW = 0.85
#: a set the window (orbitals 4-11) reaches past: orbital 4 is outside it
PAST_SET = list(range(5, 18))
#: a window holding no orbital
EMPTY_WINDOW = 1e-3
#: Ha: the smallest window element the coupled surface carries, at least
COUPLED = 1e-4
#: Ha: matrix-free roots against the dense ones
DAVIDSON_TOL = 1e-7
#: Ha: a group's H with and without the window around it
GROUP_ROUND_OFF = 1e-12
#: Ha: an element with orbital 4 at its scissored energy against its root
SCISSORED_TOL = 2e-3
RANKS = 2
LAYOUT_TOL = 1e-9
#: Ha: a window past the cut, reaching the set's farthest orbitals
PAST_CUT = 1.5


def chain(factory=rhf, offdiagonal=WINDOW, qp_hamiltonian=False,
          qp_window=SET, solver='dense', environment=False, numerics=None,
          outside_scissor='tiers'):
    warnings.simplefilter('ignore')
    mol = gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0)
    numerics = Numerics() if numerics is None else numerics
    for field, value in (('qp.window', qp_window), ('qp.residue_route', 'sop'),
                         ('qp.hamiltonian', qp_hamiltonian),
                         ('qp.offdiagonal', offdiagonal),
                         ('qp.outside_scissor', outside_scissor),
                         # the window, or the groups alone: no switched pairs
                         ('qp.switch', None),
                         ('bse.solver', solver)):
        numerics = with_setting(numerics, field, value)
    env = SolventScreening(mol, solvent='toluene') if environment else None
    return ExcitedStateChain(mol, factory, mf=factory(mol), environment=env,
                             numerics=g1_numerics(mol, numerics))


def coupling(ch):
    return ch.shared_forward(ch.mol0, ch.mf0).qp_h


def assert_fd(ch):
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES:
        fd = (ch.excitation(displaced(ch.mol0, atom, axis, FD_STEP))
              - ch.excitation(displaced(ch.mol0, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


def test_a_window_without_pairs_is_the_diagonal_route():
    diagonal = chain(offdiagonal=None)
    om, grad = diagonal.excitation(), diagonal.excitation_gradient()[0]
    empty = chain(offdiagonal=EMPTY_WINDOW)
    assert_same(empty.excitation(), om, quantity='energy', label='excitation')
    assert coupling(empty) is None
    assert_same(empty.excitation_gradient()[0], grad, quantity='gradient',
                label='excitation gradient')


def test_the_window_is_frozen_with_the_set():
    ch = chain()
    om = ch.excitation()
    key, members = ch.resolved.qp_offdiagonal
    assert members == tuple(range(4, 12))
    h = coupling(ch).h
    assert np.allclose(h, h.T, atol=0, rtol=0)
    assert not np.diag(h).any()
    nocc = ch.nocc
    assert not h[:nocc, nocc:].any()
    assert np.abs(h).max() > COUPLED
    assert abs(om - chain(offdiagonal=None).excitation()) > COUPLED
    ch.excitation(displaced(ch.mol0, 1, 0, 0.05))
    assert ch.resolved.qp_offdiagonal[1] == members


def test_a_window_past_the_set_takes_the_scissored_energies():
    ch = chain(qp_window=PAST_SET)
    shared = ch.shared_forward(ch.mol0, ch.mf0)
    record = ch.conventions.qp_offdiagonal_record
    assert ch.resolved.qp_offdiagonal[1] == tuple(range(4, 12))
    assert record['scissored'] == [4] and 4 in record['fitted_poles']
    assert set(ch.resolved.qp_offdiagonal_poles) == set(
        record['fitted_poles'])
    # its nearest pole, and whether that lies within the broadening
    distance = record['pole_distance_Ha']
    assert set(distance) == {4} and distance[4] > 0.0
    assert (4 in record['within_eta']) == (distance[4] < record['eta_Ha'])
    assert set(record['within_eta']) <= set(record['members'])
    unit, = [u for u in shared.qp_h.window.units if u.orbitals == (4,)]
    # gas phase: its BSE diagonal is the scissored energy it enters at
    assert unit.h[0, 0] == shared.eps_qp[4] != shared.eps[4]
    assert np.abs(shared.qp_h.h[4, :ch.nocc]).max() > COUPLED
    # the same coupling as with orbital 4 solved: within its scissor's error
    solved = coupling(chain()).h
    assert np.abs(shared.qp_h.h - solved).max() < SCISSORED_TOL


@pytest.mark.parametrize('outside_scissor', ['tiers', 'curve'])
def test_the_force_is_the_derivative_past_the_set(outside_scissor):
    assert_fd(chain(qp_window=PAST_SET, outside_scissor=outside_scissor))


def test_the_window_is_refused_off_the_pole_model():
    mol = gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0)
    with pytest.raises(ValueError, match='pole model'):
        ExcitedStateChain(mol, rhf, mf=rhf(mol), numerics=g1_numerics(
            mol, Numerics(qp={'window': SET, 'residue_route': 'explicit',
                              'offdiagonal': WINDOW})))


def test_the_window_leaves_the_groups_as_solved():
    """A record resumed in mode A (the groups solved at their roots)."""
    mode_a = Numerics(qp={'offdiagonal_at': QP_MODE_A_RESUMED})
    grouped = coupling(chain(offdiagonal=None, qp_hamiltonian=True,
                             qp_window=WIDE_SET, numerics=mode_a))
    both = chain(offdiagonal=WIDE_WINDOW, qp_hamiltonian=True,
                 qp_window=WIDE_SET, numerics=mode_a)
    coupled = coupling(both)
    assert [g.orbitals for g in coupled.groups] == [PAIR]
    assert any(u.group is not None for u in coupled.window.units)
    # the window's orbitals outside the set join the set pass's
    # contractions, which moves the groups' by round-off only
    for g, ref in zip(coupled.groups, grouped.groups):
        assert np.allclose(g.h, ref.h, rtol=0, atol=GROUP_ROUND_OFF)
    p, q = PAIR
    assert abs(coupled.h[p, q] - grouped.h[p, q]) < GROUP_ROUND_OFF


@pytest.mark.parametrize('factory,grouped', [(rhf, False), (rhf, True),
                                             (pbe0, False)],
                         ids=['hf', 'hf-groups', 'pbe0'])
def test_the_force_is_the_derivative_of_the_energy(factory, grouped):
    if grouped:
        ch = chain(factory, offdiagonal=WIDE_WINDOW, qp_hamiltonian=True,
                   qp_window=WIDE_SET)
    else:
        # PBE0's orbital 3 lies inside the window
        ch = chain(factory, qp_window=SET if factory is rhf else WIDE_SET)
    assert_fd(ch)


def test_the_force_is_the_derivative_in_a_continuum():
    assert_fd(chain(environment=True))


def test_dense_and_matrix_free_casida_agree():
    dense = chain()
    free = chain(solver='davidson',
                 numerics=Numerics(bse={'nroots': 4, 'conv_tol': 1e-9}))
    assert abs(dense.excitation() - free.excitation()) < DAVIDSON_TOL


@pytest.mark.parametrize('environment', [False, True], ids=['gas', 'toluene'])
def test_sliced_factors_over_ranks_are_the_whole_layout(environment):
    def rank(comm):
        converged = {}

        def factory(mol):
            key = np.asarray(mol.atom_coords()).tobytes()
            if key not in converged:
                converged[key] = rhf(mol)
            return converged[key]

        out = {}
        for tag, sliced in (('whole', None), ('sliced', True)):
            ch = chain(factory, solver='davidson', environment=environment,
                       numerics=Numerics(bse={'nroots': 4, 'conv_tol': 1e-9},
                                         layout={'sliced': sliced}))
            grad, diags = ch.excitation_gradient()
            out[tag] = (grad, diags['omega'])
        return out

    warnings.simplefilter('ignore')
    threads = lib.num_threads()
    lib.num_threads(1)
    try:
        results = run_simulated(rank, RANKS)
    finally:
        lib.num_threads(threads)
    for res in results:
        assert abs(res['sliced'][1] - res['whole'][1]) < LAYOUT_TOL
        assert np.abs(res['sliced'][0] - res['whole'][0]).max() < LAYOUT_TOL


def test_scissored_orbitals_at_a_crossing_are_flagged():
    """Scissored window orbitals keep their poles by index (the outside block
    is not tracked orbital by orbital): two of them on one side within the
    degeneracy tolerance are flagged, two on opposite sides are not."""
    from types import SimpleNamespace
    from src.gradients.gwbse.qp_set import QuasiparticleSet
    qp_set = QuasiparticleSet(SimpleNamespace(degeneracy_tol=1e-3, nocc=2))
    eps = np.array([-1.0, -0.9995, 0.5, 2.0, 2.0005])
    with pytest.warns(RuntimeWarning, match=r'\[\(0, 1\), \(3, 4\)\]'):
        qp_set._flag_far_crossings(eps, [0, 1, 3, 4])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        qp_set._flag_far_crossings(eps, [1, 2])


def test_the_default_window_is_the_cut():
    assert QPNumerics(offdiagonal=True).offdiagonal == QP_OFFDIAGONAL_CUT
    assert QPNumerics(offdiagonal=False).offdiagonal is None
    assert QP_OFFDIAGONAL_CUT == pytest.approx(20.0 / 27.211386, rel=1e-6)
    assert (declaration('--qp-offdiagonal').numerics.qp.offdiagonal
            == QP_OFFDIAGONAL_CUT)
    assert declaration().numerics.qp.offdiagonal is None


def window_cut_flags(offdiagonal):
    """The chain's window record, and the flags its first forward raised."""
    flags = []
    with numerical_flags.collecting(flags):
        ch = chain(offdiagonal=offdiagonal)
        ch.shared_forward(ch.mol0, ch.mf0)
    return ch, ch.conventions.qp_offdiagonal_record, [
        f['flag'] for f in flags]


def test_the_orbitals_past_the_window_are_warned_about_and_recorded():
    ch, record, flags = window_cut_flags(WINDOW)
    distance = gap_distance(ch.mf0.mo_energy, ch.nocc)
    assert record['cut_Ha'] == QP_OFFDIAGONAL_CUT
    assert record['left_out'] == int((distance >= WINDOW).sum()) > 0
    assert record['fitted_beyond_cut'] == []
    assert flags.count('qp_offdiagonal_window_cut') == 1


def test_fitted_members_past_the_cut_are_warned_about_and_recorded():
    ch, record, flags = window_cut_flags(PAST_CUT)
    distance = gap_distance(ch.mf0.mo_energy, ch.nocc)
    beyond = [p for p in record['fitted_poles']
              if distance[p] >= QP_OFFDIAGONAL_CUT]
    assert beyond and record['fitted_beyond_cut'] == beyond
    assert record['left_out'] == int((distance >= PAST_CUT).sum())
    assert flags.count('qp_offdiagonal_window_cut') == 1
