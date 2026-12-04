"""Scheme-B runs on water cc-pVDZ in toluene that end in the saddle check.

  1. the saddle check on a scheme-B surface (S0 at its loop minimum): a
     minimum, its displaced forces cached.
  2. the full-BSE T1 single point at the Tamm-Dancoff minimum (scheme-b-eq
     on the full BSE, the triplet walk stopped at the instability): the t1
     record is the full-BSE evaluation there, warned about, flagged and
     labelled with why, with no saddle check and with T2 and T3.

Both on the DF mean field and on ISDF-K (600 pivoted points from the G3
parent).

Run: python -m pytest tests/test_photophysics_scheme_b_saddle.py
"""
import numpy as np
import pytest
from pyscf import gto

from src.photophysics import stages
from tests.photophysics_cases import (SCHEME_B_RUN, WATER_AUG, declaration,
                                      run_in, scf_route)


@pytest.mark.parametrize('route', ['df', 'isdf'])
def test_a_saddle_check_on_a_scheme_b_surface(tmp_path, route):
    """The saddle check (6N differenced forces of the surface) runs on the
    loop's surface: water cc-pVDZ in toluene, its scheme-B S0 minimum is a
    minimum, and every displaced force is kept in the stage's cache."""
    d = declaration(*SCHEME_B_RUN, *WATER_AUG, '--basis', 'cc-pvdz',
                    '--saddle-check', '1', *scf_route(route, 600))
    run = run_in(tmp_path, d)
    stages.ground_minimum(run)
    surface = run.loop_surface('S0', run.mol0, 'saddle check')
    info = {'converged': True, 'numerical_flags': {}}
    mol, info, _, _, record = run.saddle_checked('s1', run.mol0, info, None,
                                                 surface, 0.0)
    assert record['status'] == 'minimum', record['status']
    assert not record['first']['saddle']
    assert 'saddle_check' not in info['numerical_flags']
    assert any(run.store.workdir('hess_s1').iterdir())


@pytest.mark.parametrize('route', ['df', 'isdf'])
def test_a_triplet_walk_stopped_at_the_instability_falls_back(tmp_path, route):
    xyz = tmp_path / 'tda_t1.xyz'
    tda_atoms = 'O 0 0 0.1223; H 0 0.7772 -0.4792; H 0 -0.7772 -0.4792'
    xyz.write_text('3\nwater\n' + tda_atoms.replace('; ', '\n') + '\n')
    options = [o for o in SCHEME_B_RUN if o != '--tda']
    d = declaration(*options, *WATER_AUG, '--basis', 'cc-pvdz', '--saddle-check',
                    '1', '--tda-t1-minimum', str(xyz), *scf_route(route, 600))
    run = run_in(tmp_path, d)
    stages.ground_minimum(run)
    with pytest.warns(stages.TdaSinglePoint):
        t1 = stages.tda_single_point(
            run, None, 'CasidaInstability: min eig(A - B) -1.0e-03', 0.0)
    assert t1['kernel'] == 'bse'
    assert t1['tda_single_point']['reason'].startswith('CasidaInstability')
    assert t1['tda_single_point']['sha256'] == d.policies.tda_t1_minimum.sha256()
    assert 'tda_minimum_single_point' in t1['numerical_flags']
    assert t1['saddle_check']['status'].startswith('not run')
    assert np.allclose(np.asarray(t1['props']['coords_bohr']),
                       run.molecule_at(gto.M(atom=tda_atoms, basis='cc-pvdz')
                                       .atom_coords()).atom_coords())
    assert t1['props']['energy']['T1'] == t1['G_eq']
    assert set(t1['triplets_above']) == {'T2', 'T3'}
