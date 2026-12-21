"""The photophysics command line on the AO-product fit (--pivot-points,
--isdf-test-set).

Gates:
  * the options reach the declaration's one Numerics: with no test set named
    the --grid-accuracy level is the AO-product fit (on --pivot-points, else
    the default count), with --isdf-test-set duchemin_blase the Duchemin-Blase
    set, every fit by rows, the factors sliced and the adjoint the grid's;
  * a pivot count beside the Duchemin-Blase set is refused by name;
  * the chain the command line declares runs on that fit: water/cc-pVDZ
    Hartree-Fock, 250 points pivoted from the G3 parent, over two and three
    simulated ranks, its S1 force on the sliced row fit with the grid adjoint
    the whole layout's replicated fit with the explicit adjoint within 1e-9
    Ha/Bohr (two realizations and two adjoints, which agree to rounding), on
    every rank rank 0's force, both chains on the 250 AO-product points.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import threading

import numpy as np
import pytest

from src.Base.factorization import ao_product_fit
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.gwbse.excited_state import ExcitedStateChain
from tests.photophysics_cases import declaration
from tests.pins import RECORDING_BLAS, bar_under
from tests.test_chain_sliced_factors import (H2O_DISPLACED,
                                             one_mean_field_per_geometry,
                                             own_water)
from tests.threads_helper import pyscf_one_thread  # noqa: F401  (fixture)

AO_FIT = ('--isdf-test-set', 'ao_products', '--pivot-points', '250')
#: Ha/Bohr: the grid adjoint against the explicit one on one fit, on the
#: recording BLAS (the gradient class bar elsewhere: 1.33e-9 measured on
#: OpenBLAS at 2 and 3 ranks).
ADJOINT_TOL = 1e-9
#: Ha: omega of the two routes on the recording BLAS; elsewhere the root class
#: bar (1.6e-10 measured on OpenBLAS). At two threads the gap moves from run to
#: run (3.3e-10 seen); at one thread, where the CI runs, it is 6.7e-12.
OMEGA_TOL = 1e-10


def test_the_options_select_the_ao_product_fit():
    n = declaration(*AO_FIT).numerics
    assert (n.isdf.level, n.isdf.test_set, n.isdf.pivot_points) == ('G3', 'ao_products', 250)
    assert n.isdf.fit == 'rows' and n.layout.sliced and n.bse.adjoint == 'grid'
    assert declaration('--pivot-points', '250').numerics.identity() == n.identity()
    plain = declaration().numerics
    assert (plain.isdf.fit, plain.isdf.pivot_points) == ('rows', None)
    assert plain.isdf.test_set_named() == 'ao_products'
    duchemin_blase = declaration('--isdf-test-set', 'duchemin_blase').numerics
    assert (duchemin_blase.isdf.fit, duchemin_blase.isdf.test_set) == ('rows', 'duchemin_blase')
    assert len({n.identity(), plain.identity(), duchemin_blase.identity()}) == 3


def test_a_pivot_count_beside_the_duchemin_blase_set_is_refused():
    with pytest.raises(SystemExit, match='duchemin_blase'):
        declaration('--isdf-test-set', 'duchemin_blase', '--pivot-points', '250')


def recording_pivots(monkeypatch):
    """Every `column_pivots` call's (pivot order, residual diagonal at each
    pivot), per thread (a simulated rank), in call order."""
    calls = {}
    pivot = ao_product_fit.column_pivots

    def recorded(*args, scores=None, **kwargs):
        scores = [] if scores is None else scores
        order = pivot(*args, scores=scores, **kwargs)
        calls.setdefault(threading.get_ident(), []).append(
            (np.array(order), np.array(scores)))
        return order
    monkeypatch.setattr(ao_product_fit, 'column_pivots', recorded)
    return calls


def where_pivots_part(a, b):
    """One line on two routes' pivot selections: the counts and, where they
    part, the first differing position and the two pivots' scores there."""
    if len(a) != len(b):
        return (f'pivot calls {len(a)} against {len(b)}: no two selections '
                'to compare')
    for k, ((oa, sa), (ob, sb)) in enumerate(zip(a, b)):
        n = min(len(oa), len(ob))
        part = np.flatnonzero(oa[:n] != ob[:n])
        if len(oa) != len(ob) or part.size:
            i = int(part[0]) if part.size else n
            at = (f'; first differs at {i}: point {oa[i]} score {sa[i]:.17g} '
                  f'against point {ob[i]} score {sb[i]:.17g}' if part.size else '')
            return f'call {k}: {len(oa)} against {len(ob)} pivots{at}'
    return 'the same pivots'


@pytest.mark.parametrize('size', [2, 3])
def test_the_declared_chain_runs_on_the_ao_product_fit(size, pyscf_one_thread,
                                                        monkeypatch):
    """The production fit (grid-sliced rows, grid adjoint) against the
    replicated whole fit with the explicit adjoint; a miss names where the two
    routes' pivot selections part (a flipped near-tie moves the force far past
    round-off)."""
    calls = recording_pivots(monkeypatch)
    production = declaration(*AO_FIT).numerics
    whole = production.derive('the replicated fit, the whole layout and the '
                              'explicit adjoint', isdf={'fit': 'replicated'},
                              layout={'sliced': None}, bse={'adjoint': 'explicit'})

    def rank(comm):
        out = {}
        scf_factory = one_mean_field_per_geometry()
        for tag, numerics in (('production', production), ('whole', whole)):
            mol = own_water()
            chain = ExcitedStateChain(mol, scf_factory, mf=scf_factory(mol),
                                      numerics=numerics)
            g, d = chain.excitation_gradient(own_water(H2O_DISPLACED))
            fz = chain.factorization
            out[tag] = (np.asarray(g), float(d['omega']), (fz.test_set, fz.M),
                        calls.pop(threading.get_ident(), []))
        return out

    res = run_simulated(rank, size)
    omega_bar = bar_under(RECORDING_BLAS, OMEGA_TOL, quantity='root')
    for r, out in enumerate(res):
        miss = float(np.abs(out['production'][0] - out['whole'][0]).max())
        gap = abs(out['production'][1] - out['whole'][1])
        print(f'[info] {size} ranks, rank {r}: grid-sliced minus explicit-whole '
              f'S1 force {miss!r} Ha/Bohr, omega {out["production"][1]!r} '
              f'against {out["whole"][1]!r}, gap {gap!r} Ha')
        assert miss <= bar_under(RECORDING_BLAS, ADJOINT_TOL, quantity='gradient'), (
            'S1 force', miss, where_pivots_part(out['production'][3], out['whole'][3]))
        assert gap <= omega_bar, (
            'omega', gap, omega_bar,
            where_pivots_part(out['production'][3], out['whole'][3]))
        assert out['production'][2] == out['whole'][2] == ('ao_products', 250)
        assert np.array_equal(out['production'][0], res[0]['production'][0])
