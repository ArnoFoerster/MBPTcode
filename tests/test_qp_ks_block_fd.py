"""The Kohn-Sham pair rule's force (`QPNumerics.ks_block`, `qp_ks_block`):
water and formaldehyde, aug-cc-pVDZ, LRC-wPBEh, BSE in the Tamm-Dancoff
approximation, gas phase, the admitted set with the outside curve, in mode B
on the window at the cut (F1) and on the switched pairs (A_sw). The rule is
widened to a Kohn-Sham gap of WIDE Ha so that pairs of these small molecules
lie inside it, at full weight and on the blend; the lowest singlet's
analytic force against central differences at FD_STEP and FD_STEP / 5."""
import warnings

import pytest
from pyscf import gto

from src.Base.numerics.constants import QP_OFFDIAGONAL_CUT, QP_SWITCH
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.excited_state import ExcitedStateChain
from tests.isdf_test_grid import g1_numerics
from tests.test_qp_hamiltonian import displaced
from tests.test_qp_offdiagonal_window_fd import (BASIS, COORDINATES, FD_STEP,
                                                 FD_TOL, FORMALDEHYDE, WATER,
                                                 lrc_wpbeh)

#: Ha: the rule's (Delta1, Delta2), wide enough to take pairs of the set
WIDE = (0.02, 0.12)

ARMS = {'F1': {'offdiagonal': QP_OFFDIAGONAL_CUT, 'switch': None},
        'A_sw': {'offdiagonal': None, 'switch': tuple(QP_SWITCH)}}


def chain(name, arm, spin='singlet'):
    mol = gto.M(atom={'water': WATER, 'formaldehyde': FORMALDEHYDE}[name],
                basis=BASIS, verbose=0)
    numerics = Numerics(qp={'window': 'admitted', 'residue_route': 'sop',
                            'hamiltonian': True, 'outside_scissor': 'curve',
                            'offdiagonal_at': 'mu', 'ks_block': WIDE,
                            **ARMS[arm]},
                        bse={'solver': 'dense'})
    return ExcitedStateChain(mol, lrc_wpbeh, mf=lrc_wpbeh(mol), spin=spin,
                             bse_tda=True, numerics=g1_numerics(mol, numerics))


@pytest.mark.parametrize('arm', list(ARMS))
@pytest.mark.parametrize('name', ['water', 'formaldehyde'])
def test_the_pair_rule_force_is_the_derivative(name, arm):
    warnings.simplefilter('ignore')
    ch = chain(name, arm)
    mol = ch.mol0
    grad = ch.excitation_gradient()[0]
    block = ch.shared_forward(ch.mol0, ch.mf0).qp_h.ks_block
    assert block is not None and block.pairs, ch.qp_ks_block_pairs
    weights = [(pr.p, pr.q, round(pr.b, 4), round(pr.s, 4))
               for pr in block.pairs]
    for atom, axis in COORDINATES[name]:
        fd = [(ch.excitation(displaced(mol, atom, axis, h))
               - ch.excitation(displaced(mol, atom, axis, -h))) / (2 * h)
              for h in (FD_STEP, FD_STEP / 5)]
        assert abs(fd[0] - fd[1]) < FD_TOL, (atom, axis, fd, weights)
        assert abs(fd[1] - grad[atom, axis]) < FD_TOL, (
            atom, axis, fd, grad[atom, axis], weights)


def test_the_rule_is_off_without_off_diagonal_elements_and_in_mode_a():
    for qp in ({'hamiltonian': False, 'switch': None},
               {'offdiagonal_at': 'roots_resumed'}):
        assert Numerics(qp=qp).qp.ks_block is None
    assert Numerics().qp.ks_block is not None


def test_a_record_without_the_rule_resumes_without_it():
    from src.Base.utils.record_compat import DATACLASS_ABSENT
    assert DATACLASS_ABSENT['QPNumerics']['ks_block'] is None
    on, off = Numerics(), Numerics(qp={'ks_block': None})
    assert on.identity() != off.identity()
    assert 'ks_block' not in str(off.identity())
