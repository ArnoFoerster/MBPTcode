"""An explicit orbital the reference finds no quasiparticle for leaves the
set (`QuasiparticleSet.demote_low_weight`).

The admitted set is named from the mean-field spectrum (the pole condition)
before anything is solved, so it cannot know whether an orbital's weight is
split over two roots, none above QP_WINDOW_Z_MIN. Followed along a walk, such
an orbital would switch between them (`find_qp_root`) and step the surface;
decided at the reference instead, it carries the outside treatment from the
start: its nearest solved orbital's frozen scissor, or the outside curve
beyond the window.

The case is `test_qp_root_demotion`'s ethylene/cc-pVDZ admitted-set SOP S1,
with orbital 17's root planted at Z = 0.3 (no quasiparticle, a valid pole
strength): the reference warns ('qp_low_weight_outside'), orbital 17 leaves
the explicit set, is recorded with its Z, root and route, and gets a finite
outside quasiparticle energy; the set is solved again without it, and a
displaced geometry decides nothing more. A root of pole strength outside
(0, 1] stays as solved (`test_qp_root_demotion`).

The same chain built from its Numerics alone, no declared set: the default
window 'admitted' is the admitted set, and it demotes orbital 17 as the
declared one does; the same orbitals as an explicit window are solved as
named, orbital 17 kept.

A degenerate level is one quasiparticle (`degenerate_partners_leave`): the
partner of a pi-pair member with no quasiparticle leaves with it, recorded
with the member it follows, unless the pair holds a member kept for a
convention, where it stays whole; a cut alone at any bend of a linear
molecule leaves the two partners rotating into each other across the set's
edge.
"""
import functools
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.numerics.constants import QP_WINDOW_Z_MIN
from src.SingleReference.GW import contour_deformation, sum_over_poles
from src.gradients.gwbse.diagnostics import qp_bookkeeping
from src.gradients.gwbse.qp_set import degenerate_partners_leave
from src.Base.numerics.numerics import numerics_of
from src.gradients.gwbse.excited_state import ExcitedStateChain
from pyscf import gto
from tests.test_qp_root_demotion import (ETHYLENE, FLAGGED, N_POLES, NFREQ_CD,
                                         ethylene_case, factory)

#: The planted pole strength: a valid Z, no quasiparticle.
LOW_Z = 0.3


def plant_low_weight(real):
    """`qp_energy_sop` returning orbital 17's root with Z = LOW_Z."""
    @functools.wraps(real)
    def planted(p, *args, **kwargs):
        w, z = real(p, *args, **kwargs)
        return (w, LOW_Z) if p == FLAGGED else (w, z)
    return planted


@pytest.fixture(scope='module')
def ethylene():
    with pytest.MonkeyPatch.context() as patch:
        planted = plant_low_weight(sum_over_poles.qp_energy_sop)
        patch.setattr(sum_over_poles, 'qp_energy_sop', planted)
        patch.setattr(contour_deformation, 'qp_energy_sop', planted)
        mol, surface, chain = ethylene_case()
        with pytest.warns(RuntimeWarning, match='no quasiparticle'):
            chain.excitation(mol, chain.mf0)
        yield mol, surface, chain


def test_the_orbital_leaves_the_set_and_is_recorded(ethylene):
    mol, surface, chain = ethylene
    assert FLAGGED not in set(int(p) for p in chain.resolved.qp_set)
    low = chain.resolved.qp_low_weight
    assert set(low) == {FLAGGED}
    assert low[FLAGGED]['z'] == LOW_Z <= QP_WINDOW_Z_MIN
    assert low[FLAGGED]['route'] == 'sop' and np.isfinite(low[FLAGGED]['root'])
    book = qp_bookkeeping(surface, mol)
    assert book['qp_low_weight'][FLAGGED]['z'] == LOW_Z
    assert FLAGGED in book['outside']
    # every other explicit root is the quasiparticle it was
    assert all(z > QP_WINDOW_Z_MIN for z in chain.qp_diagnostics['z'].values())


def test_a_displaced_geometry_decides_nothing_more(ethylene):
    mol, _, chain = ethylene
    before = sorted(int(p) for p in chain.resolved.qp_set)
    crd = mol.atom_coords().copy()
    crd[0, 2] += 1e-2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        chain.excitation(mol.set_geom_(crd, unit='Bohr', inplace=False))
    assert not any('no quasiparticle (pole strength' in str(w.message)
                   for w in caught)
    assert sorted(int(p) for p in chain.resolved.qp_set) == before
    assert set(chain.resolved.qp_low_weight) == {FLAGGED}


@pytest.mark.parametrize('named', ['admitted', 'explicit'])
def test_a_chain_on_the_admitted_window_demotes_as_the_declared_set(named):
    with pytest.MonkeyPatch.context() as patch:
        planted = plant_low_weight(sum_over_poles.qp_energy_sop)
        patch.setattr(sum_over_poles, 'qp_energy_sop', planted)
        patch.setattr(contour_deformation, 'qp_energy_sop', planted)
        _, _, declared = ethylene_case()
        admitted = tuple(int(p) for p in declared.resolved.qp_set)
        assert FLAGGED in admitted
        mol = gto.M(atom=ETHYLENE, unit='Bohr', basis='cc-pvdz', verbose=0,
                    max_memory=4000)
        settings = {'grid_accuracy': 'G3', 'n_poles': N_POLES,
                    'nfreq_cd': NFREQ_CD, 'residue_route': 'sop'}
        if named == 'explicit':
            settings['qp_window'] = admitted
        chain = ExcitedStateChain(mol, factory, bse_tda=True,
                                  numerics=numerics_of(settings))
        assert tuple(int(p) for p in chain.resolved.qp_set) == admitted
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            chain.excitation(mol, chain.mf0)
    demoted = any('no quasiparticle (pole strength' in str(w.message)
                  for w in caught)
    kept = set(int(p) for p in chain.resolved.qp_set)
    if named == 'admitted':
        assert demoted and FLAGGED not in kept
        assert set(chain.resolved.qp_low_weight) == {FLAGGED}
    else:
        assert not demoted and kept == set(admitted)


def test_a_degenerate_partner_leaves_with_the_member_it_shares_a_level_with():
    # 15 and 16 alone, 17/18 a pi pair, 19/20 a pi pair cut whole
    eps = np.array([0.0] * 15 + [0.05, 0.08, 0.12, 0.12, 0.19, 0.19])
    members = list(range(15, 21))
    z = {p: 0.8 for p in members}
    z.update({17: 0.33, 19: 0.2, 20: 0.2})
    roots = {p: float(eps[p]) - 0.01 for p in members}
    low = {p: {'z': z[p], 'root': roots[p], 'route': 'sop', 'reason': 'low'}
           for p in (17, 19, 20)}
    out = degenerate_partners_leave(low, members, eps, z, roots, {}, set())
    assert sorted(out) == [17, 18, 19, 20]
    assert out[18]['z'] == 0.8 and out[18]['root'] == roots[18]
    assert out[18]['reason'] == ('degenerate with orbital 17, which has no '
                                 'quasiparticle')
    assert all(out[p] == low[p] for p in low)
    kept = degenerate_partners_leave(low, members, eps, z, roots, {}, {18})
    assert sorted(kept) == [19, 20]
    assert degenerate_partners_leave({}, members, eps, z, roots, {}, set()) \
        == {}
