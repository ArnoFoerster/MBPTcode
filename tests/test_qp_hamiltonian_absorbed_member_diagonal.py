"""An orbital absorbed into a quasiparticle-Hamiltonian group at a refreeze
is matched with the group but solved on its own diagonal root: the
Hamiltonian couples the window's pairs alone.

WHAT BREAKS IF THIS FAILS. A convention refreeze absorbs the orbitals a
group mixed with (`ExcitedStateChain.absorb_groups`, filled to the group's
window). Coupled in the quasiparticle Hamiltonian, each brings its elements
Sigma_pq - v_xc,pq into the BSE kernel, between i->p and i->q, which move a
state with amplitude on both at FIRST order: water aug-cc-pVDZ, LRC-wPBEh,
the LUMO coupled to an orbital 3.7 eV above it (H_pq -236 meV) moved S1 up by
151 meV against the diagonal roots of every orbital, and DMABN's S1 moved by
0.52 eV at one geometry when a walk's refreeze absorbed an orbital 0.9 eV
above its group. The surface must not depend on how a refreeze drew its
groups.

Formaldehyde/cc-pVDZ, DF Hartree-Fock, set 4-17, whose window freezes the
pair (12, 13) (`test_qp_hamiltonian`): absorbing (9, 12, 13), 9 a virtual
0.48 Ha below the pair, matches the unit 9-13 and still couples (12, 13)
alone, so the state is the plain chain's (14-17 leave the pole model, so no
group reaches them). An absorbed orbital INSIDE the window is not coupled
either: the set without 13, absorbing (12, 13), is the full set with nothing
coupled, not the full set with the window's pair coupled (DMABN: the orbitals
a refreeze absorbed lay within the window of the frontier pair, and a window
drawn on the grown set coupled them).
"""
import numpy as np

from tests.test_qp_hamiltonian import PAIR, WINDOW, chain

#: Ha: one chain's energy against another's on the same set and couplings
SAME = 1e-9
#: Ha: below what coupling 9-11 into the pair moves the state by (3.6e-5 Ha
#: measured), the size this test tells apart from SAME
MOVED = 1e-5
#: Ha: below what coupling the window's pair (12, 13) moves the state by
#: (2.3e-5 Ha measured)
MOVED_PAIR = 1e-5


def test_an_absorbed_member_keeps_its_diagonal_root():
    omega = chain(qp_hamiltonian=True).excitation()
    grown = chain(qp_hamiltonian=True)
    grown.absorb_groups(((9, 12, 13),))
    got = grown.excitation()
    assert abs(got - omega) < SAME, (got, omega)
    # matched as one unit, the orbitals between filled in, coupled as before
    assert grown.resolved.qp_subspaces[1] == ((9, 10, 11, 12, 13),)
    assert grown.resolved.qp_coupled == (PAIR,)
    record = grown.conventions.qp_subspace_record
    assert record['coupled'] == [list(PAIR)]
    assert record['diagonal'] == [9, 10, 11]


def test_coupling_the_absorbed_members_would_move_the_state():
    """The same chain with the whole unit coupled, as before: the state moves
    by more than MOVED, so the test above tells the two apart."""
    plain = chain(qp_hamiltonian=True)
    omega = plain.excitation()
    grown = chain(qp_hamiltonian=True)
    grown.absorb_groups(((9, 12, 13),))
    freeze = grown.conventions.freeze_subspaces

    def whole(view, key, groups, record, coupled=None):
        freeze(view, key, groups, record, coupled=None)
    grown.conventions.freeze_subspaces = whole
    got = grown.excitation()
    assert grown.resolved.qp_coupled == ((9, 10, 11, 12, 13),)
    assert abs(got - omega) > MOVED, (got, omega)


def uncoupled(ch):
    """`ch` with its groups matched as drawn and nothing coupled."""
    freeze = ch.conventions.freeze_subspaces

    def diagonal(view, key, groups, record, coupled=None):
        freeze(view, key, groups, record, coupled=())
    ch.conventions.freeze_subspaces = diagonal
    return ch


def test_an_orbital_absorbed_inside_the_window_keeps_its_diagonal_root():
    omega = uncoupled(chain(qp_hamiltonian=True)).excitation()
    grown = chain(qp_hamiltonian=True,
                  qp_window=[p for p in WINDOW if p != PAIR[1]])
    grown.absorb_groups((PAIR,))
    got = grown.excitation()
    assert abs(got - omega) < SAME, (got, omega)
    assert grown.resolved.qp_subspaces[1] == (PAIR,)
    assert grown.resolved.qp_coupled == ()
    # the window would couple the pair: the state the test tells apart
    coupled = chain(qp_hamiltonian=True).excitation()
    assert abs(coupled - omega) > MOVED_PAIR, (coupled, omega)
