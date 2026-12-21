"""The search behind the ISDF radii table, and the tool that ships its rows.

Gated:
  * the analytic gradient of the atomic fit error (`fit_error_coulomb_grad`,
    `atomic_radii_adjoint`) against central differences in single radii of
    every shell, oxygen/cc-pVDZ at 8,5,3,1;
  * a seeded search with no shapes of its own returns its seed's fit error
    or better, and the seed is clipped into the box;
  * `optimize_radii_table.merge` adds a shard's row under its physics key
    with the table's record fields, leaves every existing row's bytes as
    they were, and refuses a key the table already holds;
  * a chain written box by box resumes from its last box, seeded from that
    box's best fit (no worse in the wider box), and refuses a ladder that
    would go back inside a box already run;
  * no grid the search returns has two radii of one sub-shell closer than
    ISDF_RADII_MIN_GAP (`SeparatedRadii`): hydrogen/cc-pVDZ at 16,10,6,2 in
    the 5 Bohr box, where the free log-radius search returned two A1 shells
    at one radius (gap 0) and two at 2.8e-2; the separated variables
    decode inside the box with every gap at the floor or above, map a sound
    grid back to itself and carry the gradient (central differences);
  * the floor widens where shells resolve worse (`ResolvabilityWarp`:
    carbon/def2-TZVPP at 0.05 Bohr) and is ISDF_RADII_MIN_GAP in the valence
    region;
  * a chain returns the same bits whatever the caller's BLAS thread count
    (`one_thread`), and the gate breaks score ties by fit error, then by order;
  * no row a production accuracy level reaches has collapsed shells
    (`collapsed_shells`; carbon def2-tzvpp/-ri 40,25,15,5 holds three A1
    shells within 7e-4 Bohr of 2.2857 Bohr): an expected failure until the
    shipped rows are re-optimized. `merge` refuses a shard that has them,
    and with `replace` replaces only rows the table holds, recording why.

Run: pytest tests/test_isdf_radii_search.py
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest
from pyscf import df, gto

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from src.Base.factorization.separable_ri import (start_radii,  # noqa: E402
                                                 atomic_points, build_D_F,
                                                 fit_test_set_layout,
                                                 SeparatedRadii,
                                                 collapsed_shells,
                                                 shipped_radii)
from src.Base.numerics.constants import (ISDF_GRID_ACCURACY,  # noqa: E402
                                         ISDF_RADII_MIN_GAP)
from src.gradients.isdf_radii_search import (atomic_radii_adjoint,  # noqa: E402
                                             fit_error_coulomb_grad)

COUNTS = {'A1': 8, 'A2': 5, 'A3': 3, 'B1': 1}
#: Central differences in one radius against the analytic derivative,
#: relative: the fit adjoint applies the Gram matrix's inverse twice, so its
#: accuracy follows the condition number the Tikhonov floor leaves (a few
#: 1e-6 relative at the production floor), and the difference step adds its
#: own truncation.
GRADIENT_BAR = 1e-4


def tool():
    spec = importlib.util.spec_from_file_location(
        'optimize_radii_table',
        os.path.join(ROOT, 'tools', 'isdf_grid', 'optimize_radii_table.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def oxygen():
    atom = gto.M(atom='O 0 0 0', basis='cc-pvdz', verbose=0)
    return atom, df.addons.make_auxmol(atom, auxbasis='cc-pvdz-ri')


def test_gradient_is_the_fit_errors_derivative():
    atom, aux = oxygen()
    radii = start_radii(COUNTS, 0.05, 5.0, 1)
    pts = atomic_points(radii)
    layout = fit_test_set_layout(atom, pts)
    F = build_D_F(atom, aux, pts)[1]
    _, P = fit_error_coulomb_grad(atom, aux, pts, layout=layout, F=F)
    grad = atomic_radii_adjoint(radii, P)
    h = 1e-5
    for shell, i in (('A1', 0), ('A1', 5), ('A2', 2), ('A3', 1), ('B1', 0)):
        def energy(step):
            moved = {k: np.array(v, float) for k, v in radii.items()}
            moved[shell][i] += step
            return fit_error_coulomb_grad(atom, aux, atomic_points(moved),
                                          layout=layout, F=F)[0]
        fd = (energy(h) - energy(-h)) / (2 * h)
        assert abs(fd - grad[shell][i]) <= GRADIENT_BAR * abs(fd), (shell, i)


def test_a_seeded_search_keeps_its_seed():
    search = tool().search_atomic_radii
    best, fit, cands = search('O', 'cc-pvdz', 'cc-pvdz-ri', COUNTS,
                                           5.0, n_start=1, maxiter=40)
    again, fit_again, seeded = search(
        'O', 'cc-pvdz', 'cc-pvdz-ri', COUNTS, 5.0, n_start=0, maxiter=40,
        seed_radii=best)
    assert len(seeded) == 1 and fit_again <= fit
    # a seed outside the box is clipped into it
    wide = {k: np.asarray(v) * 3.0 for k, v in best.items()}
    out = search('O', 'cc-pvdz', 'cc-pvdz-ri', COUNTS, 5.0,
                              n_start=0, maxiter=1, seed_radii=wide)[0]
    assert max(float(np.max(v)) for v in out.values()) <= 5.0 + 1e-12


def shard(element='Kr', basis='def2-tzvpp'):
    radii = {k: list(np.linspace(0.2, 4.0, COUNTS[k])) for k in COUNTS}
    box = lambda r, fit, score: {  # noqa: E731
        'r_max': r, 'seeded': r > 5.0,
        'candidates': [{'fit_error': fit, 'score_mHa_per_atom': score},
                       {'fit_error': fit / 2, 'score_mHa_per_atom': score * 3}],
        'chosen': 0, 'best_by_fit': 1, 'radii': radii, 'best_fit_radii': radii,
        'seconds': 1.0}
    return {'element': element, 'basis': basis, 'auxbasis': basis + '-ri',
            'counts': COUNTS, 'n_start': 8, 'maxiter': 200, 'r_min': 0.05,
            'gated': True, 'probe': f'{element} probe, 9 atoms',
            'provenance': {'machine': 'a cluster, one node type', 'threads': '1',
                           'mkl_cbwr': 'COMPATIBLE', 'python': '3.11',
                           'numpy': '2'},
            'boxes': [box(5.0, 2e-4, 0.03), box(8.0, 1e-4, 0.01)],
            'settings': {'basin_hopping': 0, 'jac': True, 'l_max_second': 2,
                         'maxiter': 200, 'n_start': 8, 'r_max': 0.0,
                         'r_min': 0.05, 'regularization': 4e-07, 'seed': 0,
                         'step': 0.35, 'temperature': 0.5}}


def test_merge_adds_rows_and_leaves_the_table(tmp_path):
    mod = tool()
    table = tmp_path / 'radii.json'
    shipped = open(mod.TABLE).read()
    table.write_text(shipped)
    # the table's own format: a merge of nothing writes the same bytes
    mod.merge([], str(table))
    assert table.read_text() == shipped
    before = json.loads(table.read_text())['rows']
    path = tmp_path / 'shard.json'
    path.write_text(json.dumps(shard()))
    mod.merge([str(path)], str(table))
    after = json.loads(table.read_text())
    key = 'Kr|def2-tzvpp|def2-tzvpp-ri|8,5,3,1'
    assert set(after['rows']) == set(before) | {key}
    for k, row in before.items():
        assert json.dumps(after['rows'][k], sort_keys=True) == \
            json.dumps(row, sort_keys=True)
    row = after['rows'][key]
    reference = next(iter(before.values()))
    assert set(row) == set(reference) | {'provenance'}
    assert row['provenance']['threads'] == '1'
    # the box whose gated grid scores best, the other box rejected
    assert row['optimizer']['r_max'] == 8.0
    assert row['selection']['by'] == 'exchange_probe_across_r_max'
    assert row['selection']['best_by_fit']['r_max'] == 8.0
    assert [e['r_max'] for e in row['selection']['rejected']] == [5.0]
    assert row['points'] == 6 * 8 + 8 * 5 + 12 * 3 + 24 * 1
    with pytest.raises(SystemExit, match='already in the table'):
        mod.merge([str(path)], str(table))


def test_a_chain_resumes_from_its_last_box(tmp_path):
    pytest.importorskip('threadpoolctl')     # a chain runs on one thread
    mod = tool()
    out = str(tmp_path / 'O.json')
    first = mod.run_chain('O', 'cc-pvdz', COUNTS, boxes=(5.0,), n_start=1,
                          maxiter=20, gate=False, out=out)
    assert [b['r_max'] for b in first['boxes']] == [5.0]
    again = mod.run_chain('O', 'cc-pvdz', COUNTS, boxes=(5.0, 8.0), n_start=1,
                          maxiter=20, gate=False, out=out)
    assert [b['r_max'] for b in again['boxes']] == [5.0, 8.0]
    assert again['boxes'][0] == first['boxes'][0]
    assert again['boxes'][1]['seeded']
    # the seed holds containment: the wider box fits no worse
    best = [b['candidates'][b['best_by_fit']]['fit_error'] for b in again['boxes']]
    assert best[1] <= best[0]
    with pytest.raises(SystemExit, match='narrow to wide'):
        mod.run_chain('O', 'cc-pvdz', COUNTS, boxes=(6.0,), n_start=1,
                      maxiter=20, gate=False, out=out)


#: Rows not produced by the radii search: literature grids, kept as published.
PUBLISHED_TIERS = ('duchemin-blase-2019',)


def test_the_search_cannot_collapse_shells():
    mod = tool()
    counts = mod.parse_counts('16,10,6,2')
    _, _, cands = mod.search_atomic_radii('H', 'cc-pvdz', 'cc-pvdz-ri', counts,
                                          5.0, n_start=8)
    assert len(cands) == 8
    for radii, _ in cands:
        assert collapsed_shells(radii) == []
        for r in radii.values():
            r = np.sort(r)
            assert r[0] >= 0.05 * (1 - 1e-12) and r[-1] <= 5.0 * (1 + 1e-12)


def test_separated_radii_keep_the_floor_and_the_gradient():
    counts = {'A1': 16, 'A2': 10, 'A3': 6, 'B1': 2}
    space = SeparatedRadii(counts, 0.05, 5.0)
    rng = np.random.default_rng(0)
    for _ in range(100):
        radii = space.decode(rng.normal(scale=8.0, size=space.size))
        assert collapsed_shells(radii) == []
        assert all(r.min() >= 0.05 * (1 - 1e-12) and r.max() <= 5.0 * (1 + 1e-12)
                   for r in radii.values())
    sound = start_radii(counts, 0.05, 5.0, 0)
    back = space.decode(space.encode(sound))
    for k in sound:
        np.testing.assert_allclose(back[k], np.sort(sound[k]), rtol=1e-10)
    # a collapsed seed comes back separated
    flat = {k: np.full(n, 1.0) for k, n in counts.items()}
    assert collapsed_shells(space.decode(space.encode(flat))) == []
    x = rng.normal(size=space.size)
    c = {k: rng.normal(size=len(v)) for k, v in space.decode(x).items()}

    def F(x):
        return sum(np.sum(c[k] * np.log(v) ** 2) for k, v in space.decode(x).items())
    g = space.chain(x, {k: 2 * c[k] * np.log(v) for k, v in space.decode(x).items()})
    fd = np.array([(F(x + 1e-6 * e) - F(x - 1e-6 * e)) / 2e-6
                   for e in np.eye(space.size)])
    np.testing.assert_allclose(g, fd, atol=1e-7 * np.abs(fd).max())
    with pytest.raises(ValueError, match='cannot be'):
        SeparatedRadii({'A1': 200}, 0.05, 5.0)


def production_rows(rows):
    """{key: row} of every row a production accuracy level reaches
    (ISDF_GRID_ACCURACY: a level's counts at its basis, any element)."""
    reached = {(basis, ','.join(map(str, counts)))
               for basis, levels in ISDF_GRID_ACCURACY.items()
               for counts in levels.values()}
    return {k: row for k, row in rows.items()
            if (k.split('|')[1], k.split('|')[3]) in reached}


@pytest.mark.xfail(strict=True, reason=(
    'the shipped production rows predate the separated search and 171 of '
    'them hold collapsed shells; they are kept as they are until the table '
    'is re-optimized, and this mark goes with them'))
def test_no_production_row_has_collapsed_shells():
    # Rows no level reaches are asked for by explicit counts only and are
    # not checked here; the merge refuses new collapsed rows of any kind.
    rows = production_rows(shipped_radii())
    assert len(rows) >= 200          # 210 production rows
    bad = {k: collapsed_shells(row['radii']) for k, row in rows.items()
           if row.get('tier') not in PUBLISHED_TIERS}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, (f'{len(bad)} production rows have shells closer than '
                     f'{ISDF_RADII_MIN_GAP:g}, e.g. '
                     + '; '.join(f'{k}: {v[:2]}' for k, v in sorted(bad.items())[:5]))


def test_merge_refuses_collapsed_rows_and_replaces_by_reason(tmp_path):
    mod = tool()
    table = tmp_path / 'radii.json'
    table.write_text(open(mod.TABLE).read())
    bad = shard()
    for b in bad['boxes']:
        b['radii'] = dict(b['radii'], A1=[1.0, 1.0001] + b['radii']['A1'][2:])
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match='closer than'):
        mod.merge([str(path)], str(table))
    good = tmp_path / 'good.json'
    good.write_text(json.dumps(shard()))
    with pytest.raises(SystemExit, match='not in the table'):
        mod.merge([str(good)], str(table), replace='a test')
    mod.merge([str(good)], str(table))
    first = json.loads(table.read_text())
    again = shard()
    again['boxes'][1]['radii'] = {k: list(np.geomspace(0.1, 6.0, len(v)))
                                  for k, v in again['boxes'][1]['radii'].items()}
    good.write_text(json.dumps(again))
    mod.merge([str(good)], str(table), replace='a test', date='2000-01-01')
    after = json.loads(table.read_text())
    key = 'Kr|def2-tzvpp|def2-tzvpp-ri|8,5,3,1'
    assert after['rows'][key]['radii']['A1'] == list(np.geomspace(0.1, 6.0, 8))
    assert after['reoptimized'][-1] == {'date': '2000-01-01', 'reason': 'a test',
                                        'keys': [key]}
    replaced = after['rows'][key]['replaces']
    assert replaced['reason'] == 'a test' and replaced['date'] == '2000-01-01'
    assert json.dumps(replaced['row'], sort_keys=True) == \
        json.dumps(first['rows'][key], sort_keys=True)
    for k, row in first['rows'].items():
        if k != key:
            assert json.dumps(after['rows'][k], sort_keys=True) == \
                json.dumps(row, sort_keys=True)


def test_the_chain_is_the_same_at_any_thread_count(tmp_path):
    # summed in another order, the descent lands in another minimum (a
    # carbon def2-TZVPP chain at 2 and 16 threads returned another row);
    # `one_thread` pins every pool for the search, whatever the caller's count
    threadpool_limits = pytest.importorskip('threadpoolctl').threadpool_limits
    mod = tool()
    rows = []
    for threads in (1, 4):
        with threadpool_limits(limits=threads):
            rows.append(mod.run_chain('O', 'cc-pvdz', COUNTS, boxes=(5.0,),
                                      n_start=2, maxiter=15, gate=False,
                                      out=str(tmp_path / f'O{threads}.json')))
    assert json.dumps(rows[0]['boxes'][0]['radii']) == \
        json.dumps(rows[1]['boxes'][0]['radii'])


def test_the_gate_breaks_ties_by_fit_then_order():
    pick = tool().pick
    assert pick([1.0, 1.5], [9.0, 1.0]) == 0
    # within SCORE_TIE: the smaller fit error, then the earlier index
    assert pick([1.0, 1.01, 3.0], [9.0, 2.0, 1.0]) == 1
    assert pick([1.0, 1.0], [2.0, 2.0]) == 0


def test_the_floor_widens_where_shells_resolve_worse():
    from src.Base.factorization.separable_ri import ResolvabilityWarp
    atom = gto.M(atom='C 0 0 0', basis='def2-tzvpp', verbose=0)
    aux = df.addons.make_auxmol(atom, auxbasis='def2-tzvpp-ri')
    warp = ResolvabilityWarp(atom, aux, 0.05, 20.0)
    g = np.log1p(ISDF_RADII_MIN_GAP)

    def floor(r):
        return float(np.exp(warp.inv(warp.fwd(np.log(r)) + g)) / r - 1)
    # 1 - c = a delta^2 with a = 9.6e-3 at 0.05 Bohr, a > 1 at 2.3 Bohr
    assert floor(0.05) > 0.2
    assert abs(floor(2.285) - ISDF_RADII_MIN_GAP) < 1e-6
    counts = {'A1': 40, 'A2': 25, 'A3': 15, 'B1': 5}
    space = SeparatedRadii(counts, 0.05, 8.0, warp=warp)
    radii = space.decode(np.random.default_rng(1).normal(size=space.size))
    assert collapsed_shells(radii) == []
    assert sum(r < 0.2 for r in radii['A1']) <= 6
