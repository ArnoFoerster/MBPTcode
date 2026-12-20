"""The two photophysics drivers, GW-BSE (`stages`) and the correlated-method one
(`method_stages`), treat the same situation the same way. No SCF runs: records
are written by hand and the electronics are stand-ins.

  1. A stored walk that ran out of steps while still descending is set aside
     with what is built on its minimum, its progress kept, in both drivers; a
     plain unconverged walk takes its progress with it in both; a converged
     walk and an unasked stage stay (`walk_policy`).
  2. A refused Duschinsky block is recorded under 'duschinsky' by both rate
     stages and the table stands.
  3. The correlated-method vib stage follows roots by `state_identity` and
     checks the dominant slope at dq/2 as the GW-BSE stage does; both flag
     'vib_derivative_noise'.
  4. Every correlated-method stage runs in one flag collection: a flag raised
     anywhere in the stage reaches its record.

Run: python -m pytest tests/test_driver_parity.py
"""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerical_flags import flag
from src.photophysics import method_stages as ms, rate_models, stages, uisc
from src.photophysics.store import Store
from tests.photophysics_cases import run_of
from tests.test_method_stages import new_run, plugin

STATUS = 'max cycles'
FLAGS = {'converged': {},
         'unconverged': {'walk_not_converged': STATUS},
         'descending': {'walk_budget_exhausted_descending': 'out of steps'}}
EVERY = ('s0', 'hess', 'vert', 's1', 's1_walked', 's1_progress', 't1', 't1_walked',
         't1_progress', 'rate')


def stems(names):
    return {n.split('.')[0] for n in names}


def stored_gw_bse(run, kind):
    for name in EVERY:
        flagged = kind != 'converged' and name == 's1'
        record = {'numerical_flags': FLAGS[kind] if flagged else {},
                  'coords_bohr': np.zeros((2, 3))}
        run.write(name, record if not name.endswith('_walked') else {'info': record})


def stored_method(run, kind):
    for name in EVERY:
        flagged = kind != 'converged' and name == 's1'
        if name.endswith('_walked'):
            run.write(name, {'walk': {}, 'flags': FLAGS[kind] if flagged else {}})
        else:
            run.write(name, {'numerical_flags': FLAGS[kind] if flagged else {},
                             'coords_bohr': np.zeros((2, 3))})


@pytest.mark.parametrize('kind', ['converged', 'unconverged', 'descending'])
def test_both_drivers_set_aside_the_same_names(kind, tmp_path):
    gw = run_of(tmp_path / 'gw')
    stored_gw_bse(gw, kind)
    got_gw = stems(stages.walk_again(gw, stages.STAGE_ORDER).get('s1', ()))
    method = new_run(tmp_path / 'method')
    stored_method(method, kind)
    got = stems(method.walk_again(ms.STAGE_ORDER).get('s1', ()))
    if kind == 'converged':
        assert not got_gw and not got
        return
    # the Hessian and vib stages differ between the drivers; the walk's own
    # records and what is built on its minimum go the same way
    shared = {'s1', 's1_walked', 't1', 't1_walked', 't1_progress', 'rate'}
    assert shared <= got and shared <= got_gw
    assert ('s1_progress' in got) == ('s1_progress' in got_gw) == (kind == 'unconverged')
    for name in ('s0', 'hess', 'vert'):
        assert name not in got and name not in got_gw


def test_a_budget_exhausted_walk_is_set_aside_with_its_progress_kept(tmp_path):
    run = new_run(tmp_path)
    stored_method(run, 'descending')
    out = run.walk_again(('s0', 's1', 't1', 'rate'))
    assert set(out) == {'s1'}
    assert run.store.has('s1_progress')
    for name in ('s1', 's1_walked', 't1', 't1_walked', 'rate'):
        assert not run.store.has(name), name
    for name in ('s0', 'hess', 'vert'):
        assert run.store.has(name), name


def test_a_flagged_walked_record_alone_is_walked_again(tmp_path):
    run = new_run(tmp_path)
    run.write('s0', {'coords_bohr': np.zeros((2, 3)), 'numerical_flags': {}})
    run.write('t1_walked', {'walk': {}, 'flags': FLAGS['unconverged']})
    run.write('rate', {'numerical_flags': {}})
    assert set(run.walk_again(('t1', 'rate'))) == {'t1'}
    assert not run.store.has('t1_walked') and not run.store.has('rate')


# ------------------------------------------------------------------ Duschinsky
def refusing(*_, **__):
    raise rate_models.RateRefused('two soft imaginary modes')


def test_a_refused_duschinsky_block_is_recorded_by_the_gw_bse_rate_stage(
        tmp_path, monkeypatch):
    run = run_of(tmp_path)
    for name in ('hess', 'vert', 's1', 't1'):
        run.write(name, {})
    monkeypatch.setattr(stages, 'GroundModes', SimpleNamespace(from_record=lambda r: r))
    monkeypatch.setattr(stages, 'from_gw_bse_record', lambda r, w: w)
    rules = stages.RATE_RULES['tadf']
    monkeypatch.setitem(stages.RATE_RULES, 'tadf', rules._replace(
        table=lambda run, minima, records: {'k': 1.0}, printer=lambda *a: None))
    monkeypatch.setattr(stages.duschinsky_rates, 'duschinsky_alongside', refusing)
    table = stages.rates(run, hessians=object())
    assert table['duschinsky'] == {'refused': 'two soft imaginary modes'}
    assert table['k'] == 1.0
    assert run.read('rate')['duschinsky']['refused']


# ------------------------------------------------------------------ vib stage
def test_the_method_vib_matches_roots_by_state_identity():
    m = gto.M(atom='O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47', basis='sto-3g', verbose=0)
    w, v = np.linalg.eigh(m.intor_symmetric('int1e_ovlp'))
    mo = (v / np.sqrt(w)) @ v.T          # orthonormal orbitals, moving with the atoms
    nf, nocc = 1, 5
    n = (nocc - nf) * (m.nao - nocc)
    eye = np.eye(n)[:4]
    order = np.array([2, 0, 3, 1])
    signs = np.array([1.0, -1.0, 1.0, -1.0])[:, None]
    p0 = {'mol': m, 'mo': mo, 'frozen': nf, 'nocc': nocc,
          'singles': {'singlet': eye, 'triplet': eye}}
    p = dict(p0, singles={'singlet': eye[order] * signs, 'triplet': eye[order]})
    (o_s, c_s), (o_t, c_t) = ms._singles_match(p0, p)
    # displaced row j is the centre's root order[j]: the centre root i sits at argsort
    assert np.array_equal(o_s, np.argsort(order)) and np.array_equal(o_t, np.argsort(order))
    assert np.allclose(c_s, 1.0) and np.allclose(c_t, 1.0)


def toy_solver(v0, slope):
    """solve(mol) of a linear V along the first Cartesian coordinate."""
    def solve(mol):
        x = float(mol.atom_coords()[0, 0])
        t = np.zeros((2, 2))
        t[0, 0] = v0 + slope * x
        return t, None
    return solve


def identity_match(*_):
    order, cos = np.arange(2), np.ones(2)
    return (order, cos), (order, cos)


def test_the_noise_check_is_part_of_the_shared_crossing_derivative():
    m = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    modes = SimpleNamespace(modes=np.eye(6)[:, :1], masses=np.ones(2),
                            omega=np.array([0.01]))
    model = SimpleNamespace(s_block=2, t_block=2, dq=0.1)
    # V at the operator's noise floor: flagged, kept
    with pytest.warns(RuntimeWarning, match='element noise'):
        v0, dv, overlap, noise = uisc.crossing_derivative(
            toy_solver(1e-13, 0.0), identity_match, m, modes, [0], model, 'S1', 'x2c')
    assert noise['flagged'] and 'element noise' in noise['flagged']
    # a clean linear V: nothing flagged
    v0, dv, overlap, noise = uisc.crossing_derivative(
        toy_solver(1e-6, 0.0), identity_match, m, modes, [0], model, 'S1', 'x2c')
    assert noise['flagged'] is None and noise['mode'] == 0


# -------------------------------------------------------------- flag collection
def test_a_flag_raised_in_a_method_stage_reaches_its_record(tmp_path):
    run = new_run(tmp_path)

    def stage(run_):
        flag('somewhere_inside', 'raised below the stage', RuntimeWarning)
        run_.write('s0', {'coords_bohr': np.zeros((2, 3)),
                          'numerical_flags': {'own': 'kept'}})
        return {}

    with pytest.warns(RuntimeWarning):
        record = ms.flagged(run, 's0', stage)
    assert record['numerical_flags'] == {'own': 'kept',
                                         'somewhere_inside': ['raised below the stage']}
    assert run.read('s0')['numerical_flags'] == record['numerical_flags']
