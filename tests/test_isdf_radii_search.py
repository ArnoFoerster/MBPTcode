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
    would go back inside a box already run.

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
                                                 fit_test_set_layout)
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
