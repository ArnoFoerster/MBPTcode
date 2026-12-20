"""The switched pairs a forward read ride on the next forward's frequency pass
(`QuasiparticleSet._forward_pairs`, `_switch_candidates`).

The switch reads each switched pair's contraction from the forward's tape where
the forward took it, and takes the rest on a second pass of solves and slice
fetches over the same frequencies (`pair_contractions`). A forward takes the
pairs the last forward of its set read, as many as fit in its memory share,
so from the second forward on the switch reads them all from the tape. Each
pair is its own contraction on the same solve: the bits do not change.

On the switch tests' chain (formaldehyde/cc-pVDZ, Hartree-Fock, SOP, groups,
switch (0.03, 0.1): five switched pairs), at the reference and at C moved
0.01 Bohr along z:
  - the quasiparticle Hamiltonian and the switched elements are the bits of a
    chain whose forwards take no switched pair (the code before this);
  - the second forward's switch takes no pair on a second pass;
  - with no memory left for them the forward takes none, the switch takes
    them on its second pass, and the bits are the same;
  - taken pairs above QP_SWITCH_FORWARD_EXCESS times the pairs read stop the
    next forward's taking.
"""
import numpy as np
import pytest

from src.Base.numerics.constants import QP_SWITCH_FORWARD_EXCESS
from src.gradients.gwbse import qp_set as qs
from src.gradients.gwbse import qp_space_time
from tests.test_qp_hamiltonian import displaced
from tests.test_qp_switch import chain, rhf


@pytest.fixture
def second_pass(monkeypatch):
    """The number of switched pairs `pair_contraction_blocks` takes on a
    second pass, per call, in order."""
    counts = []
    real = qp_space_time.pair_contractions

    def counted(tape, grid, pairs, tile_gb=None, comm=None):
        held = tape.pair_wcs or {}
        counts.append(sum(1 for ij in pairs if tuple(ij) not in held))
        return real(tape, grid, pairs, tile_gb, comm)
    monkeypatch.setattr(qp_space_time, 'pair_contractions', counted)
    return counts


def forwards(ch, counts):
    """[(H, switched elements, pairs on a second pass)] of the forwards at
    the reference and at C + 0.01 Bohr z."""
    out = []
    for mol in (ch.mol0, displaced(ch.mol0, 1, 2, 0.01)):
        mf = ch.mf0 if mol is ch.mol0 else rhf(mol)
        del counts[:]
        qp_h = ch.shared_forward(mol, mf).qp_h
        out.append((np.array(qp_h.h), dict(qp_h.switch.full), sum(counts)))
    return out


def same_bits(a, b):
    for (ha, fa, _), (hb, fb, _) in zip(a, b):
        assert np.array_equal(ha, hb)
        assert fa.keys() == fb.keys()
        assert all(fa[ab] == fb[ab] for ab in fa)


def test_the_second_forward_reads_every_switched_pair_from_its_tape(
        second_pass, monkeypatch):
    taken = forwards(chain(), second_pass)
    assert len(taken[0][1]) > 0
    # the first forward has no switch read before it; the second takes all
    assert taken[0][2] == len(taken[0][1])
    assert taken[1][2] == 0
    monkeypatch.setattr(qs.QuasiparticleSet, '_switch_candidates',
                        lambda self, key, pos, norb: ())
    alone = forwards(chain(), second_pass)
    assert alone[1][2] == len(alone[1][1])
    same_bits(taken, alone)


def test_with_no_memory_left_the_switch_takes_its_pairs_again(second_pass,
                                                              monkeypatch):
    real = qs.least_left_mb
    monkeypatch.setattr(qs, 'least_left_mb', lambda max_memory, comm: 0.0)
    short = forwards(chain(), second_pass)
    assert short[1][2] == len(short[1][1])
    monkeypatch.setattr(qs, 'least_left_mb', real)
    same_bits(short, forwards(chain(), second_pass))


def test_pairs_taken_far_beyond_those_read_stop_the_next_taking():
    qps = qs.QuasiparticleSet.__new__(qs.QuasiparticleSet)
    key = (1, 2, 3, 4)
    many = tuple((i, j) for i in range(4) for j in range(i + 1, 4))
    read = [(1, 2)]
    assert len(many) > QP_SWITCH_FORWARD_EXCESS * len(read)
    qps._switch_taken = (key, many)
    qps._note_switch_read(key, read, [(0, 1)], {(0, 1): None})
    assert qps._switch_read == ()
    qps._switch_taken = (key, ((0, 1),))
    qps._note_switch_read(key, read, [(0, 1)], {(0, 1): None})
    assert qps._switch_read == ((1, 2),)
