"""Mode B's force at the size it is meant for (`QPNumerics.offdiagonal_at`
'mu'): water and formaldehyde, aug-cc-pVDZ, LRC-wPBEh, BSE in the
Tamm-Dancoff approximation, gas phase, the admitted quasiparticle set with
the outside curve, the groups on, and either the default off-diagonal window
(QP_OFFDIAGONAL_CUT, 20 eV) or the switched pairs (QP_SWITCH, the scheme
A_sw). The lowest singlet's and triplet's analytic force against central
differences of the same surface, and the formaldehyde excitations against
their pins (tests/qp_mode_b_pins.json).

At mid-gap every element lies between the poles of Sigma^c, so the window's
far members, which in mode A sit within the broadening of a pole of their
model and curve the surface, need no Richardson difference here.
"""
import json
import pathlib
import warnings

import pytest
from pyscf import gto

from src.Base.numerics.constants import QP_OFFDIAGONAL_CUT, QP_SWITCH
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.excited_state import ExcitedStateChain
from tests.isdf_test_grid import g1_numerics
from tests.pins import assert_pin, recorded_blas
from tests.test_qp_hamiltonian import displaced
from tests.test_qp_offdiagonal_window_fd import (BASIS, COORDINATES, FD_STEP,
                                                 FD_TOL, FORMALDEHYDE, WATER,
                                                 lrc_wpbeh)

#: the mode B excitations, recorded with their BLAS
PIN_FILE = pathlib.Path(__file__).resolve().parent / 'qp_mode_b_pins.json'

#: the arms: the window at the cut, and the switched pairs (A_sw)
ARMS = {'F1': {'offdiagonal': QP_OFFDIAGONAL_CUT, 'switch': None},
        'A_sw': {'offdiagonal': None, 'switch': tuple(QP_SWITCH)}}


def chain(name, arm, spin):
    mol = gto.M(atom={'water': WATER, 'formaldehyde': FORMALDEHYDE}[name],
                basis=BASIS, verbose=0)
    numerics = Numerics(qp={'window': 'admitted', 'residue_route': 'sop',
                            'hamiltonian': True, 'outside_scissor': 'curve',
                            'offdiagonal_at': 'mu', **ARMS[arm]},
                        bse={'solver': 'dense'})
    return ExcitedStateChain(mol, lrc_wpbeh, mf=lrc_wpbeh(mol), spin=spin,
                             bse_tda=True, numerics=g1_numerics(mol, numerics))


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
@pytest.mark.parametrize('arm', list(ARMS))
@pytest.mark.parametrize('name', ['water', 'formaldehyde'])
def test_the_mode_b_force_is_the_derivative(name, arm, spin):
    warnings.simplefilter('ignore')
    ch = chain(name, arm, spin)
    mol = ch.mol0
    grad = ch.excitation_gradient()[0]
    window = ch.shared_forward(ch.mol0, ch.mf0).qp_h.window
    assert window is not None and window.mu is not None
    for atom, axis in COORDINATES[name]:
        fd = (ch.excitation(displaced(mol, atom, axis, FD_STEP))
              - ch.excitation(displaced(mol, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
@pytest.mark.parametrize('arm', list(ARMS))
def test_the_mode_b_excitations_hold_their_pins(arm, spin):
    warnings.simplefilter('ignore')
    pin = json.loads(PIN_FILE.read_text())['formaldehyde'][arm][spin]
    assert_pin(chain('formaldehyde', arm, spin).excitation(), pin,
               recorded_blas(PIN_FILE), quantity='root',
               label=f'formaldehyde {arm} {spin}')


@pytest.mark.parametrize('name,arm', [('water', 'F1'), ('formaldehyde', 'A_sw')])
def test_the_difference_holds_at_a_fifth_of_the_step(name, arm):
    """Without a group solved at its own eigenvalues the surface is smooth
    on the scale of the step: central differences at FD_STEP and FD_STEP/5
    agree with each other and with the force."""
    warnings.simplefilter('ignore')
    ch = chain(name, arm, 'singlet')
    mol = ch.mol0
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES[name]:
        fd = [(ch.excitation(displaced(mol, atom, axis, h))
               - ch.excitation(displaced(mol, atom, axis, -h))) / (2 * h)
              for h in (FD_STEP, FD_STEP / 5)]
        assert abs(fd[0] - fd[1]) < FD_TOL, (atom, axis, fd)
        assert abs(fd[1] - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                        grad[atom, axis])
