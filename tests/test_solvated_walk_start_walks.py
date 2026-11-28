"""The solvated driver's T1 walk from a given start (--walk-start T1=PATH)
reaches the minimum its walk from the S0 minimum (the seeded nudge) reaches.
Formaldehyde, ADC(2) on DF-MP2, cc-pVDZ / cc-pvdz-ri / cc-pvdz-jkfit, frozen
core, in the gas phase and in toluene (IEF-PCM, --loop-starts multi), no
saddle check.

Two driver runs (`main`), one without the option and one from a
pyramidalized start with a stretched CO bond (a stand-in for another method's
minimum):

  - the S0 minimum and the absorption are the same in both (the option
    touches the excited walks only);
  - in each medium the two T1 minima agree within the walk's bar: placed
    on each other (rotation, and the mirror image the nudge may pick), every
    atom to WALK_GEOMETRY_TOL Bohr, and G_eq of the nudged walk's shape in
    the given walk's frame to the given walk's G within WALK_G_TOL Ha (the
    force bar across that distance). In a continuum the frame matters: the
    discretized cavity moves G_eq of one shape under a rigid rotation by up
    to about 1e-5 Ha here, so the two records' G, taken in different
    frames, are not compared;
  - the record names each start ('S0 minimum', or the file's path and
    sha256), and in toluene the given start's first loop ran from S0's and
    the singlet's charges there.

Run: python -m pytest -s tests/test_solvated_walk_start_walks.py
"""
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import BOHR_TO_ANGSTROM, GEOM_OPT_CONV
from src.photophysics import solvated
from tests.adc_common import check

#: Formaldehyde, Angstrom: the S0 start, and the T1 walk's given start.
H2CO = [('C', (0.0, 0.0, 0.0)), ('O', (0.0, 0.0, 1.205)),
        ('H', (0.0, 0.94, -0.587)), ('H', (0.0, -0.94, -0.587))]
GIVEN = [('C', (0.0, 0.0, 0.0)), ('O', (0.0, 0.0, 1.31)),
         ('H', (0.35, 0.94, -0.55)), ('H', (0.35, -0.94, -0.55))]
#: Two walks converged to GEOM_OPT_CONV stop within a few of its steps of
#: the minimum and of each other, and their G differ by at most the force
#: bar across that distance (the loops run to 1e-11 Ha, far below it).
WALK_GEOMETRY_TOL = 3 * GEOM_OPT_CONV['step_max']
WALK_G_TOL = GEOM_OPT_CONV['opt_grad_max'] * WALK_GEOMETRY_TOL


def _write(path, atoms):
    path.write_text(f'{len(atoms)}\n\n'
                    + '\n'.join(f'{a} {x} {y} {z}' for a, (x, y, z) in atoms) + '\n')
    return str(path)


def _placed(geometry, on):
    """(geometry, Angstrom, placed on `on` by the rotation or rotation and
    mirror image that fits it best, the largest atom deviation in Bohr)."""
    x = np.array([g[1:] for g in geometry], float)
    y = np.array([g[1:] for g in on], float)
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    moved = (x - x.mean(0)) @ (vt.T @ u.T).T + y.mean(0)
    dev = np.max(np.linalg.norm(moved - y, axis=1)) / BOHR_TO_ANGSTROM
    return [[g[0], *map(float, r)] for g, r in zip(geometry, moved)], dev


def _argv(tmp_path, out, *extra):
    return ['--xyz', _write(tmp_path / 'h2co.xyz', H2CO), '--basis', 'cc-pvdz',
            '--environment', 'toluene', '--states', 'triplet', '--saddle-check', '0',
            '--max-memory', '4000', '--out', str(tmp_path / out), *extra]


def _run(tmp_path, out, *extra):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        assert solvated.main(_argv(tmp_path, out, *extra)) == 0
    with open(tmp_path / out) as fh:
        return json.load(fh)


def _g_eq(tmp_path, medium, geometry):
    """G_eq of T1 at `geometry` (Angstrom) on a surface built there, the
    driver's settings."""
    args = solvated._parse_args(_argv(tmp_path, 'probe.json'))
    solvated._resolve_basis(args)
    mol = solvated._mol_of(geometry, args.basis, args.max_memory)
    solvated._check_args(args, mol)
    loop_kw = dict(numerics=solvated.adc2_numerics(args))
    make_field, make_state = solvated._factories(args, medium, loop_kw)
    surf = solvated.SolvatedSurface(mol, make_field, make_state('triplet'),
                                    make_ground=make_state('S0'), **loop_kw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return surf.total_energy(mol)


def test_a_given_start_reaches_the_s0_nudge_minimum(tmp_path):
    nudged = _run(tmp_path, 'nudged.json')
    path = _write(tmp_path / 't1_start.xyz', GIVEN)
    given = _run(tmp_path, 'given.json', '--walk-start', f'T1={path}')
    assert given['walk_start'] == {'T1': solvated._sha256(path)}
    for medium in ('gas', 'toluene'):
        a, b = nudged[medium], given[medium]
        # two runs of one S0 walk and one vertical: equal to the solves'
        # reproducibility, not bit for bit (2e-13 Ha apart at 16 threads)
        assert abs(a['S0']['G'] - b['S0']['G']) < 1e-10
        assert [g[0] for g in a['S0']['geometry']] == [g[0] for g in b['S0']['geometry']]
        assert np.abs(np.array([g[1:] for g in a['S0']['geometry']], float)
                      - np.array([g[1:] for g in b['S0']['geometry']], float)).max() < 1e-8
        assert abs(a['T1']['absorption_eV'] - b['T1']['absorption_eV']) < 1e-8
        ma, mb = a['T1']['minimum'], b['T1']['minimum']
        assert ma['converged'] and mb['converged']
        assert ma['walk_start'] == 'S0 minimum'
        assert mb['walk_start'] == {'path': path, 'sha256': solvated._sha256(path)}
        placed, dr = _placed(ma['geometry'], mb['geometry'])
        dG = abs(_g_eq(tmp_path, medium, placed) - mb['G'])
        print(f"{medium}: T1 minimum from the S0 nudge {ma['cycles']} steps, from the "
              f"given start {mb['cycles']}; max atom deviation {dr:.1e} Bohr, |dG| in one "
              f"frame {dG:.1e} Ha (records: {abs(ma['G'] - mb['G']):.1e} Ha); adiabatic "
              f"{a['T1']['adiabatic_eV']:.6f} / {b['T1']['adiabatic_eV']:.6f} eV")
        assert check(dr < WALK_GEOMETRY_TOL, f'{medium}: the same T1 minimum (geometry)',
                     f'{dr:.1e} Bohr')
        assert check(dG < WALK_G_TOL, f'{medium}: the same T1 minimum (G)', f'{dG:.1e} Ha')
        if medium == 'gas':
            assert 'start_loop_starts' not in mb
        else:
            print(f"toluene start loops: {mb['start_loop_starts']}, kept {mb['start_loop_kept']}")
            assert {s['start'] for s in mb['start_loop_starts']} == {'default', 'partner'}


if __name__ == '__main__':
    sys.exit(pytest.main(['-s', __file__]))
