"""What the TADF rate table holds when one of its inputs is missing a piece,
and where it reads a T1 walked in a store of its own.

Pinned here, on synthetic inputs (no SCF):
  - a crossing whose spin-orbit derivative rests on an undefined derivative
    coupling (NaN, two roots closer than COUPLING_GAP_MIN) is Condon only:
    its Herzberg-Teller term is withheld, the reason is in
    `channels_refused` and the table's `numerical_flags`
    ('coupling_gap_undefined'), and every other number of the table is the
    one it has with that derivative set to zero;
  - each Herzberg-Teller channel names its promoting modes, largest part
    first; the per-mode parts sum to the Herzberg-Teller rate;
  - the table says what each rate is built from (`rates.CHANNEL_MODELS`:
    the T2 channel and T1 -> S0 Condon only) and its bath
    (`rate_models.BATH`, the S0 modes);
  - the rate stage reads t1 from a T1 store named beside the run's own, and
    refuses it, naming the difference, under another declaration, another
    R0, another or an unclean commit, or the run's own store; the command
    (`two_stores`) refuses before the S0 Hessian.
"""
import pathlib
import re
import subprocess
import sys
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.photophysics import rate_models, rates, stages, store as store_module
from src.photophysics import two_stores
from src.photophysics.store import Store
from src.properties.vibronic import huang_rhys_from_displacement
from tests.photophysics_cases import declaration, run_in
from tests.test_one_rate_table import TEMPERATURE, minima, synthetic

COMMIT = '0123abcd'


@pytest.fixture
def passing(monkeypatch):
    """Every Franck-Condon guard passes and the Huang-Rhys factors are the
    Cartesian displacement's, as `test_one_rate_table`'s frozen numbers."""
    monkeypatch.setattr(rates, 'fc_lambda_guard', lambda lam_rule, lam: {
        'status': 'computed', 'reason': 'guard passed by the test'})
    monkeypatch.setattr(
        rate_models, 'huang_rhys_curvilinear',
        lambda ref, a, b, *rest: huang_rhys_from_displacement(a, b, *rest))


def table_of(modes, vert, s1, t1, data):
    return rate_models.tadf_rate_table(modes, vert, s1, t1, data['mol0'],
                                       TEMPERATURE, 0.05, 'stacked')


def numbers(tree, where=''):
    """{path: number} of every float of `tree`."""
    if isinstance(tree, dict):
        out = {}
        for k, v in tree.items():
            out.update(numbers(v, f'{where}.{k}'))
        return out
    if isinstance(tree, (list, tuple)):
        out = {}
        for i, v in enumerate(tree):
            out.update(numbers(v, f'{where}[{i}]'))
        return out
    if isinstance(tree, float):
        return {where: tree}
    return {}


# ------------------------------------------------- a withheld HT term
def test_an_undefined_derivative_costs_its_crossing_the_ht_term(passing):
    data = synthetic()
    modes, vert, s1, t1 = minima(data)
    nan = np.full_like(np.asarray(t1.soc_dv_cart, float), np.nan)
    undefined = replace(t1, soc_dv_cart=nan,
                        soc_dv_paths={'triplet2': nan,
                                      'direct': np.zeros_like(nan)})
    with pytest.warns(RuntimeWarning, match='RISC T1->S1.*triplet2'):
        got = table_of(modes, vert, s1, undefined, data)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        zero = table_of(modes, vert, s1, replace(
            t1, soc_dv_cart=None, soc_dv_paths=None), data)
    risc = got['channels']['RISC T1->S1']
    assert risc['dv_dq_rms_cm'] is None and risc['A4_ht_part'] == 0.0
    assert risc['A4_fc_condon_ht'] == risc['A3_fc_condon'] is not None
    assert 'triplet2' in got['channels_refused']['T1']['soc_dv_cart']
    assert 'soc_dv_cart' not in got['channels_refused']['S1']
    assert got['numerical_flags']['coupling_gap_undefined'][0].startswith(
        'RISC T1->S1')
    # every other number is the table's with that derivative left out
    want, have = numbers(zero), numbers(got)
    assert set(want) == set(have)
    assert all(have[k] == v for k, v in want.items())
    for key in ('k_r', 'k_ic', 'k_nr_t1', 'k_risc_t2', 'k_isc_t2'):
        assert got[key] is not None, key
    assert got['channels']['ISC S1->T1']['A4_ht_part'] > 0.0


# ------------------------------------------------- the T2 channel's HT
def with_up(minimum, scale, rng):
    dv = scale * rng.standard_normal(np.shape(minimum.soc_dv_cart))
    return replace(minimum, soc_dv_up_cart=dv,
                   soc_dv_up_paths={'singlet2': 0.5 * dv, 'triplet1': 0.5 * dv})


def test_the_t2_channel_takes_its_herzberg_teller_term(passing):
    data = synthetic()
    modes, vert, s1, t1 = minima(data)
    rng = np.random.default_rng(11)
    warnings.simplefilter('ignore')
    condon = table_of(modes, vert, s1, t1, data)
    got = table_of(modes, vert, with_up(s1, 1e-6, rng),
                   with_up(t1, 1e-6, rng), data)
    assert condon['t2_status'] == got['t2_status'] == 'computed'
    for name, key in (('RISC T2->S1', 'k_risc_t2'), ('ISC S1->T2', 'k_isc_t2')):
        ch, old = got['t2_channels'][name], condon['t2_channels'][name]
        assert old['ht_part'] == 0.0 and old['ht_promoting_modes'] is None
        assert old['condon_ht'] == condon[key]
        # the Condon part is the one the table had, to the bit
        assert ch['condon'] == old['condon']
        assert ch['ht_part'] > 0.0
        assert got[key] == ch['condon_ht'] == ch['condon'] + ch['ht_part']
        assert len(ch['ht_promoting_modes']) == 3
        assert set(ch['dv_dq_rms_by_path_cm']) == {'singlet2', 'triplet1'}
    risc = got['t2_channels']['RISC T2->S1']
    assert risc['initial_sublevel_average'] == 3
    # the manifold's S1 <-> T2 pairs take the same Herzberg-Teller term
    pairs = {p['pair']: p for p in got['manifold']['RISC']['pairs']}
    assert pairs['T2->S1']['herzberg_teller']
    assert pairs['T2->S1']['k'] > {p['pair']: p for p in condon['manifold'][
        'RISC']['pairs']}['T2->S1']['k']
    assert 'soc_dv_up_cart' not in got['channels_refused']['T1']
    assert 'T2 channel Condon only' in condon['channels_refused']['T1'][
        'soc_dv_up_cart']


def test_an_undefined_t2_derivative_costs_only_that_ht_term(passing):
    data = synthetic()
    modes, vert, s1, t1 = minima(data)
    rng = np.random.default_rng(11)
    nan = np.full(np.shape(t1.soc_dv_cart), np.nan)
    t1_up = replace(t1, soc_dv_up_cart=nan,
                    soc_dv_up_paths={'triplet1': nan,
                                     'singlet2': np.zeros_like(nan)})
    with pytest.warns(RuntimeWarning, match='RISC T2->S1.*triplet1'):
        got = table_of(modes, vert, with_up(s1, 1e-6, rng), t1_up, data)
    assert got['t2_channels']['RISC T2->S1']['ht_part'] == 0.0
    assert got['t2_channels']['ISC S1->T2']['ht_part'] > 0.0
    assert 'triplet1' in got['channels_refused']['T1']['soc_dv_up_cart']
    assert any(x.startswith('RISC T2->S1') for x in
               got['numerical_flags']['coupling_gap_undefined'])
    assert got['channels']['RISC T1->S1']['A4_ht_part'] > 0.0


# ------------------------------------------------- promoting modes
def test_each_ht_channel_names_its_promoting_modes(passing):
    data = synthetic()
    got = table_of(*minima(data), data)
    for name in ('ISC S1->T1', 'RISC T1->S1'):
        ch = got['channels'][name]
        top = ch['ht_promoting_modes']
        assert len(top) == 3
        shares = [m['share'] for m in top]
        assert shares == sorted(shares, reverse=True) and sum(shares) <= 1.0
        assert {m['omega_cm'] for m in top} <= set(
            (data['omega'] * rates.HARTREE_TO_CM).tolist())
    assert got['channel_models'] is rates.CHANNEL_MODELS
    assert 'Condon only' in got['channel_models']['k_nr_t1']
    assert 'Herzberg-Teller' in got['channel_models']['k_risc_t2, k_isc_t2']
    assert got['bath'] == rate_models.BATH
    assert got['herzberg_teller_model'] == rates.HT_MODEL
    assert 'two-path truncated' in rates.HT_MODEL


def test_the_per_mode_parts_sum_to_the_ht_rate():
    omega = np.array([0.004, 0.0075, 0.012])
    rho = rates.fc_weighted_dos

    def density(e):
        return rho(e, [0.3, 0.1, 0.05], omega, TEMPERATURE,
                   lambda_classical=0.002)
    dv = np.array([2e-6, 5e-7, 1e-6])
    k, k_c, k_h = rates.spin_vibronic_rate(-0.01, 1e-6, dv, omega, density,
                                           TEMPERATURE)
    per_mode = rates.ht_by_mode(-0.01, dv, omega, density, TEMPERATURE)
    assert per_mode.sum() == pytest.approx(k_h, rel=1e-12)
    top = rates.promoting_modes(per_mode, omega, k_h)
    assert top[0]['omega_cm'] == pytest.approx(
        omega[np.argmax(per_mode)] * rates.HARTREE_TO_CM)


# ------------------------------------------------- two stores
@pytest.fixture
def one_commit(monkeypatch):
    """Every record written with the provenance of commit `COMMIT`."""
    held = {'commit': COMMIT}
    monkeypatch.setattr(store_module, 'provenance', lambda: dict(held))
    return held


def write(run, store, *names):
    """Records `names` in `store` under `run`'s stamps: s0 at R0, the
    others empty of flags."""
    for name in names:
        record = ({'coords_bohr': run.mol_in.atom_coords()} if name == 's0'
                  else {'numerical_flags': {}, 'where': str(store.dir)})
        store.write(name, record, run.stamp(name))


@pytest.fixture
def stub_table(monkeypatch):
    """The table's math stubbed: the records it was handed, by stage."""
    monkeypatch.setattr(stages, 'GroundModes',
                        SimpleNamespace(from_record=lambda r: r))
    monkeypatch.setattr(stages, 'from_gw_bse_record', lambda r, w: r)
    rules = stages.RATE_RULES['tadf']
    monkeypatch.setitem(stages.RATE_RULES, 'tadf', rules._replace(
        table=lambda run, minima, records: {'read': minima},
        printer=lambda *a: None))


def two(tmp_path, *t1_extra):
    """(the run on the S1 store, the T1 store): s0, hess, vert, s1 in the
    one, s0 and t1 in the other, the T1 store's written under the
    declaration with `t1_extra` options."""
    d = declaration('--r0', 'input')
    run = run_in(tmp_path / 's1', d)
    write(run, run.store, 's0', 'hess', 'vert', 's1')
    other = declaration('--r0', 'input', *t1_extra)
    t1_run = run_in(tmp_path / 't1', other)
    write(t1_run, t1_run.store, 's0', 't1')
    return run, Store(tmp_path / 't1', d)


def test_the_table_reads_t1_from_the_t1_store(tmp_path, one_commit,
                                              stub_table):
    run, t1_store = two(tmp_path)
    table = stages.rates(run, t1_store=t1_store)
    hess, vert, s1, t1 = table['read']
    assert s1['where'] == str(run.store.dir)
    assert t1['where'] == str(t1_store.dir)
    assert table['t1_store'] == str(t1_store.dir)
    # no t1 record in the run's own store is read or needed
    assert not run.store.has('t1')


def test_a_t1_store_of_another_declaration_is_refused(tmp_path, one_commit,
                                                      stub_table):
    run, t1_store = two(tmp_path, '--nudge', '0.03')
    with pytest.raises(stages.T1StoreRefused, match='nudge_bohr'):
        stages.rates(run, t1_store=t1_store)


def test_a_t1_store_of_another_r0_is_refused(tmp_path, one_commit,
                                             stub_table):
    run, t1_store = two(tmp_path)
    moved = run.mol_in.atom_coords() + 1e-9
    t1_store.write('s0', {'coords_bohr': moved}, run.stamp('s0'))
    with pytest.raises(stages.T1StoreRefused, match='another R0'):
        stages.rates(run, t1_store=t1_store)


@pytest.mark.parametrize('commit', ['89abcdef', 'unknown', COMMIT + '+dirty'])
def test_records_of_another_commit_are_refused(tmp_path, one_commit,
                                               stub_table, commit):
    run, t1_store = two(tmp_path)
    one_commit['commit'] = commit
    write(run, t1_store, 't1')
    with pytest.raises(stages.T1StoreRefused,
                       match=f't1 .*{re.escape(commit)}'):
        stages.rates(run, t1_store=t1_store)


def test_the_run_s_own_store_is_no_t1_store(tmp_path, one_commit,
                                            stub_table):
    run, _ = two(tmp_path)
    with pytest.raises(stages.T1StoreRefused, match='own store'):
        stages.rates(run, t1_store=run.store)


def test_the_uisc_model_reads_one_store(tmp_path, one_commit):
    run, t1_store = two(tmp_path)
    run.declaration = SimpleNamespace(rate_model=SimpleNamespace(name='uisc'))
    with pytest.raises(stages.StageRefused, match='TADF table alone'):
        stages.rates(run, t1_store=t1_store)


def test_the_command_refuses_before_the_hessian(tmp_path, one_commit,
                                                monkeypatch):
    run, _ = two(tmp_path, '--nudge', '0.03')
    t1_store = Store(tmp_path / 't1', run.declaration)
    monkeypatch.setattr(stages, 'ground_modes', lambda run: pytest.fail(
        'the Hessian was computed before the T1 store was checked'))
    with pytest.raises(stages.T1StoreRefused, match='nudge_bohr'):
        two_stores.rate_from_two_stores(run.declaration, run.store, t1_store,
                                        max_memory=4000)
    run.store.set_aside(['s1.json'], 'aside')
    with pytest.raises(stages.StageRefused, match='needs s1'):
        two_stores.rate_from_two_stores(run.declaration, run.store, t1_store,
                                        max_memory=4000)


def test_the_command_line_names_the_t1_store(tmp_path):
    from tests.photophysics_cases import argv
    with pytest.raises(SystemExit):
        two_stores.parser().parse_args(argv(out=tmp_path))
    args = two_stores.parser().parse_args(
        argv(out=tmp_path) + ['--t1-out', str(tmp_path / 't1')])
    assert args.t1_out == str(tmp_path / 't1')
    with pytest.raises(SystemExit, match='no --stages'):
        two_stores.main(argv(out=tmp_path) + ['--t1-out', 'x', '--stages',
                                              'rate'])


def test_python_m_reaches_the_rates_command():
    repo = pathlib.Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, '-m', 'src.photophysics', 'rates',
                          '--help'], cwd=repo, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert '--t1-out' in out.stdout and '--rate-model' in out.stdout
    assert 'python -m src.photophysics rates' in out.stdout


def test_the_command_takes_the_run_s_recipe(tmp_path, one_commit,
                                            monkeypatch):
    run, t1_store = two(tmp_path)
    seen = []

    def resolving(declaration, stages_):
        seen.append(stages_)
        return declaration
    monkeypatch.setattr(two_stores, 'resolved_declaration', resolving)
    two_stores.rate_from_two_stores(run.declaration, run.store, t1_store,
                                    max_memory=4000, dry_run=True)
    assert seen == [two_stores.STAGES]
