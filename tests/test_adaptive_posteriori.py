"""Gates for the adaptive explicit set's check at the end of a walk
(`gradients.gwbse.diagnostics.adaptive_check`, `ExcitedStateChain.
posteriori_check`).

The partition is frozen at the reference geometry; at the walk's last
geometry R* one analytic-continuation GW, calibrated on R*'s own explicit
roots, and R*'s exact weights give the followed state's first-order budget
with the frozen map. It records and warns; it never reselects.

Formaldehyde/cc-pVDZ (HF, G1 ISDF, SOP, admitted candidates, 1 meV): at a
geometry 0.01 Bohr off R0 the budget stays inside the tolerance and nothing
warns; the continuation at R* moved on the hole the followed state
weighs most, by three tolerances' worth of first-order error, makes the
check warn and say so, and the frozen partition and
the surface's energy at R* are untouched by either. A hole with no continued
root at R*, or with a satellite's, is named and flagged, and the budget is
that of the other holes.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

import src.gradients.gwbse.qp_set as qp_set_module
from src.Base.numerical_flags import collecting
from src.Base.numerics.numerics import Numerics
from src.Base.numerics.constants import ADAPTIVE_QP_TOL_MEV, HARTREE_TO_MEV
from src.Base.declaration import QPStates
from src.Base.factorization.separable_ri import resolve_isdf_grid
from src.SingleReference.GW.qp_selection import first_order_weights
from src.SingleReference.GW.qp_states import resolve_qp_states
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.diagnostics import adaptive_check
from tests.isdf_test_grid import g1_numerics
from tests.reference_scf import rhf_df_jkfit

ATOM = ('C 0 0 0; O 0 0 1.205; H 0 0.9429 -0.5876; H 0 -0.9429 -0.5876')
#: the first-order error, in units of the tolerance, that an AC error put
#: on the most heavily weighted hole at R* stands for
HOLE_KICK_TOLS = 3.0


#: Hartree: how far off the hole's own root a planted satellite lies
SATELLITE_OFF = 0.07


@pytest.fixture(scope='module')
def walked():
    """(the adaptive chain frozen at R0, R*), the chain evaluated at R*."""
    warnings.simplefilter('ignore')
    mol = gto.M(atom=ATOM, basis='cc-pvdz', verbose=0)
    mf = rhf_df_jkfit(mol)
    eps = np.asarray(mf.mo_energy, float)
    elements = sorted({mol.atom_pure_symbol(i) for i in range(mol.natm)})
    counts, n_start = resolve_isdf_grid('G1', 'cc-pvdz', elements,
                                        auxbasis='cc-pvdz-ri')
    window = list(resolve_qp_states(QPStates('adaptive'), eps,
                                    mol.nelectron // 2,
                                    degeneracy_tol=1e-4).explicit)
    chain = ExcitedStateChain(
        mol, rhf_df_jkfit, mf=mf,
        numerics=g1_numerics(mol, Numerics(isdf={'counts': counts, 'n_start': n_start},
                                           qp={'window': window, 'residue_route': 'sop', 'scissor': 'calibrate', 'select': QPStates('adaptive', targets=(('singlet', 0), ('triplet', 0)))},
                                           bse={'solver': 'dense'})))
    chain.energy(mol, mf)
    end = mol.copy()
    end.set_geom_(mol.atom_coords() + 0.01 * np.array(
        [[0.3, -0.2, 0.1], [0.0, 0.4, -0.3], [0.2, 0.1, 0.0],
         [-0.1, 0.0, 0.2]]), unit='Bohr')
    return chain, end


def test_the_check_records_and_stays_quiet_inside_the_budget(walked):
    chain, end = walked
    part = chain.resolved.qp_partition
    e_before = chain.energy(end)[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        check = adaptive_check(chain, end)
    assert not any('over its' in str(w.message) for w in caught)
    assert not check['exceeds_tol']
    (row,) = check['targets']
    assert (row['spin'], row['root']) == ('singlet', 0)
    assert 0.0 < row['budget_meV'] <= ADAPTIVE_QP_TOL_MEV
    assert check['calibration']['passed']
    assert set(check['ac_shift_eV']) == set(part.candidates)
    assert check['orbital_map_changed'] == {}
    assert chain.resolved.qp_partition is part
    assert chain.energy(end)[0] == e_before


def test_posteriori_check_warns(walked, monkeypatch):
    chain, end = walked
    part = chain.resolved.qp_partition
    solution = chain.follower.forward(end, chain.mean_field(end)[1])[1]
    n = first_order_weights(solution.x[:, 0], solution.y[:, 0], chain.nocc,
                            len(chain.mf0.mo_energy))
    hole = max(part.holes, key=lambda p: abs(n[p]))
    kick = HOLE_KICK_TOLS * ADAPTIVE_QP_TOL_MEV / HARTREE_TO_MEV / abs(n[hole])
    real = qp_set_module.ac_quasiparticle_shifts

    def kicked(*args, **kwargs):
        a, z = real(*args, **kwargs)
        a[hole] += kick
        return a, z
    monkeypatch.setattr(qp_set_module, 'ac_quasiparticle_shifts', kicked)
    e_before = chain.energy(end)[0]
    with pytest.warns(RuntimeWarning, match='over its'):
        check = adaptive_check(chain, end)
    assert check['exceeds_tol']
    (row,) = check['targets']
    assert row['budget_meV'] > ADAPTIVE_QP_TOL_MEV
    assert row['largest_terms_meV'][0][0] == [hole]
    assert chain.resolved.qp_partition is part
    assert chain.energy(end)[0] == e_before


@pytest.mark.parametrize('planted', ['failed', 'satellite'])
def test_a_hole_that_cannot_be_judged_is_named(walked, monkeypatch, planted):
    chain, end = walked
    part = chain.resolved.qp_partition
    whole = adaptive_check(chain, end)
    (row,) = whole['targets']
    assert whole['unjudged_holes'] == {} and whole['exceeds_tol'] is False
    block, term = row['largest_terms_meV'][0]
    hole = block[0]
    real = qp_set_module.ac_quasiparticle_shifts

    def spoilt(*args, **kwargs):
        a, z = real(*args, **kwargs)
        if planted == 'failed':
            a[hole], z[hole] = np.nan, np.nan
        else:
            a[hole], z[hole] = a[hole] + SATELLITE_OFF, 0.2
        return a, z
    monkeypatch.setattr(qp_set_module, 'ac_quasiparticle_shifts', spoilt)
    e_before = chain.energy(end)[0]
    flags = []
    with collecting(flags), pytest.warns(RuntimeWarning, match='cannot judge'):
        check = adaptive_check(chain, end)
    assert [f['flag'] for f in flags] == ['adaptive_hole_unjudged']
    assert list(check['unjudged_holes']) == [hole]
    assert check['exceeds_tol'] is None
    (left,) = check['targets']
    assert left['budget_meV'] == pytest.approx(row['budget_meV'] - term,
                                               abs=1e-9)
    assert hole not in [p for b, _ in left['largest_terms_meV'] for p in b]
    assert chain.resolved.qp_partition is part
    assert chain.energy(end)[0] == e_before
