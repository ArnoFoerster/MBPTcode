"""The switched pairs' second pass by column-block Gram products
(`gram_pair_contraction`, `qp_space_time.pair_contraction_blocks`).

wc_ij[k, q] = Y_i[:, q]^T Y_j[:, q] - B_i[:, q]^T B_j[:, q], Y = U^-T B with
U^T U = 1 - chi0(i nu_k): every state's columns move once a frequency group
and one triangular solve serves them all, where the streamed kernel fetches
every left state again for each round of PAIR_TILE_MEMBERS right members.

WHAT BREAKS IF THIS FAILS. At hundreds of switched states (ACRXTN + 4 mCP,
aug-cc-pVDZ: 557 states, 64,914 pairs) the streamed second pass moved the
left slices for every round and ran for more than 13 h on 4 x 48 cores at a
tenth of them busy. Over QP_PAIR_GRAM_MEMBERS states the switch takes this
kernel instead, and its numbers must be the screened contractions to the
last places, the same bits at any rank count, and every switched pair made
by the one kernel whatever memory is left.

Gated:
  * synthetic screening (`test_pair_tiles`: 60 aux, 300 orbitals, three
    frequencies, 40 states), dense, banded and sparse pair lists, column
    blocks of one, a few and every column: within REF_RTOL of the per-pair
    column dot on a full-width solve;
  * on a GEMM whose result depends on the call's shape, over 1 to 4
    simulated ranks: every rank's rows put together are the serial rows
    bitwise, each rank's verdict gathered;
  * its progress callback: once a frequency and column block, counted to
    the total;
  * the route: `gram_route` at QP_PAIR_GRAM_MEMBERS states, and over it the
    forward takes no switched pair on its solves (`_switch_candidates`);
  * formaldehyde/cc-pVDZ, Hartree-Fock, SOP, the switch tests' chain, the
    route forced for its switched pairs: S1 and its force within GRAM_TOL of
    the streamed route's.

Run: python -m pytest tests/test_pair_gram.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import src.SingleReference.GW.contour_deformation as cd  # noqa: E402
from src.Base.numerics.constants import QP_PAIR_GRAM_MEMBERS  # noqa: E402
from src.Base.utils.parallel.mpi_grid import OwnedSlices  # noqa: E402
from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402
from src.SingleReference.LinearResponse.space_time import (  # noqa: E402
    layout_numerics, team_frequencies)
from src.gradients.gwbse import qp_set as qs  # noqa: E402
from src.gradients.gwbse import qp_space_time  # noqa: E402
from tests.test_pair_tiles import (NAUX, NFREQ, NORB, REF_RTOL,  # noqa: E402
                                   ShapeSensitiveNumpy, pair_lists,
                                   reference, screening)

#: S1 and its force, Gram route against the streamed one (Ha, Ha/Bohr): two
#: associations of the same products, measured 1.0e-15 Ha on S1 and
#: 3.4e-13 Ha/Bohr on the force of this chain.
GRAM_TOL = 1e-10


def held(slices, comm=None):
    owned = OwnedSlices(len(slices), slices[0].shape, comm)
    for i in owned.mine():
        owned.put(i, slices[i])
    return owned


def padded(ks, rows):
    out = np.zeros((rows.shape[0], NFREQ, NORB))
    out[:, ks] = rows
    return out


def gram(slices, chi0, pairs, tile_gb, comm=None, ks=None):
    ks = list(range(NFREQ)) if ks is None else ks
    got = cd.gram_pair_contraction(
        None, np.zeros((NFREQ, 1)), held(slices, comm), pairs,
        numerics=layout_numerics(tile_gb),
        freq_indices=None if comm is None else ks,
        blocks=[(ks, chi0[ks] if ks else np.empty((0, NAUX, NAUX)))])
    return padded(*got)


# a column costs (40 + 3 x members) x 60 x 8 bytes: these budgets give one,
# a few and every column a block
@pytest.mark.parametrize('tile_gb', [1e-9, 2e-4, 1.0])
@pytest.mark.parametrize('which', ['dense', 'band', 'sparse'])
def test_gram_is_the_screened_contraction(which, tile_gb):
    _, _, slices, chi0 = screening()
    pairs = pair_lists()[which]
    want = np.array(reference(slices, chi0, pairs))
    got = gram(slices, chi0, pairs, tile_gb)
    scale = np.abs(want).max()
    assert np.abs(got - want).max() < REF_RTOL * scale, (which, tile_gb)


@pytest.mark.parametrize('size', [1, 2, 3, 4])
def test_ranks_put_together_are_the_serial_bits(monkeypatch, size):
    monkeypatch.setattr(cd, 'np', ShapeSensitiveNumpy())
    _, _, slices, chi0 = screening()
    pairs = pair_lists()['band']
    want = gram(slices, chi0, pairs, 2e-4)

    def run(comm):
        ks = team_frequencies(NFREQ, comm.Get_rank(), size, 1)
        return gram(slices, chi0, pairs, 2e-4, comm, ks)
    parts = run_simulated(run, size)
    # each rank's rows of its frequencies, zeros elsewhere: their sum is the
    # whole; every rank's verdict on its own rows, gathered
    verdicts = []
    for r, part in enumerate(parts):
        ks = team_frequencies(NFREQ, r, size, 1)
        verdicts.append(np.array_equal(part[:, ks], want[:, ks]))
    assert all(verdicts), verdicts
    assert np.array_equal(sum(parts), want)


def test_the_route_and_no_switched_pair_on_the_forward(monkeypatch):
    few = [(i, i + 1) for i in range(QP_PAIR_GRAM_MEMBERS - 2)]
    many = [(i, i + 1) for i in range(QP_PAIR_GRAM_MEMBERS - 1)]
    assert not qp_space_time.gram_route(few)
    assert qp_space_time.gram_route(many)
    qps = qs.QuasiparticleSet.__new__(qs.QuasiparticleSet)
    key = tuple(range(QP_PAIR_GRAM_MEMBERS + 1))
    pos = {p: p for p in key}
    qps._switch_read = tuple(many)
    assert qps._switch_candidates(key, pos, 10) == ()
    # under the count the forward still takes them (no budget known here)
    qps.__dict__.pop('_switch_taken')
    monkeypatch.setattr(qs, 'allocation_max_memory_mb',
                        lambda default=None: None)
    qps.chain = type('C', (), {'mf0': None})()
    qps._switch_read = tuple(few)
    assert qps._switch_candidates(key, pos, 10) == tuple(few)


def s1_and_force(monkeypatch, members):
    from tests.test_qp_switch import chain
    monkeypatch.setattr(qp_space_time, 'QP_PAIR_GRAM_MEMBERS', members)
    ch = chain()
    return ch.excitation(ch.mol0), np.asarray(ch.excitation_gradient()[0])


def test_the_switch_chain_on_the_gram_route(monkeypatch):
    calls = []
    real = cd.gram_pair_contraction

    def counted(*a, **k):
        calls.append(len(a[3]))
        return real(*a, **k)
    monkeypatch.setattr(qp_space_time, 'gram_pair_contraction', counted)
    e0, g0 = s1_and_force(monkeypatch, 10 ** 9)
    assert not calls
    e1, g1 = s1_and_force(monkeypatch, 2)
    assert calls and max(calls) > 0
    assert abs(e1 - e0) < GRAM_TOL, (e1, e0)
    assert np.abs(g1 - g0).max() < GRAM_TOL, np.abs(g1 - g0).max()


def test_progress_counts_every_solve():
    _, _, slices, chi0 = screening()
    pairs = pair_lists()['band']
    seen = []
    cd.gram_pair_contraction(
        None, np.zeros((NFREQ, 1)), held(slices), pairs,
        numerics=layout_numerics(2e-4),
        blocks=[(list(range(NFREQ)), chi0)],
        progress=lambda done, total: seen.append((done, total)))
    total = seen[-1][1]
    assert total > NFREQ and total % NFREQ == 0
    assert seen == [(n, total) for n in range(1, total + 1)]
