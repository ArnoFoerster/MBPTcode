"""An imaginary mode of the S0 Hessian at R0 is warned about, not refused.

R0 is the geometry the run declares. Under `--r0 input` it is the input
structure as it is, often another method's or another state's, where the S0
energy can curve down: LRC-wPBEh/def2-TZVPP analytic-DF at
the input R0, nitrosomethane and trifluoronitrosomethane -1.29e-2 Ha/Bohr^2,
h2c3 -2.95e-2. The hess stage wrote 'hess_failed' and raised StageRefused,
so the arm that only wanted the Hessian as a file never got one. Now
(`vibronic.flag_ground_modes`):

  * the stage writes 'hess' with the Hessian as computed, its `saddle` count
    and lowest curvature, and flags 'hess_imaginary_at_r0' with a
    RuntimeWarning;
  * a Hessian with no imaginary mode is not flagged;
  * a rate's bath built on those modes still refuses the imaginary one
    (`franck_condon.require_vibrational_modes`): no rate is defined there.

FAILS on main 6f574a17: StageRefused '1 imaginary modes at R0'.

Water, an external spring Hessian (`test_photophysics_scheme_b.spring_hessian`)
read at R0, with one internal direction turned down.
"""
import warnings

import numpy as np
import pytest

from src.photophysics.stages import flag_scfs, ground_modes
from src.properties.duschinsky import CartesianHessian
from src.properties.franck_condon import require_vibrational_modes
from tests.photophysics_cases import declaration, run_at_r0, run_of
from tests.test_duschinsky import write_orca_hessian
from tests.test_photophysics_scheme_b import spring_hessian

#: Ha/Bohr^2: how far the softest internal direction is turned below zero
TURN_DOWN = 0.05


def turned_down(mol, hess):
    """`hess` (natm, 3, natm, 3 or 3N x 3N) with its softest internal
    eigenvalue (rigid-body null space excluded) set to -TURN_DOWN."""
    n = 3 * mol.natm
    h = np.asarray(hess, float)
    if h.ndim == 4:
        h = h.transpose(0, 1, 2, 3).reshape(n, n)
    h = h.reshape(n, n)
    h = 0.5 * (h + h.T)
    w, v = np.linalg.eigh(h)
    internal = np.flatnonzero(np.abs(w) > 1e-8 * np.abs(w).max())
    k = internal[np.argmin(w[internal])]
    return h + (-TURN_DOWN - w[k]) * np.outer(v[:, k], v[:, k])


def hess_stage(tmp_path, down):
    mol = run_of(tmp_path / 'probe').mol_in
    hess = np.asarray(spring_hessian(mol), float)
    if down:
        hess = turned_down(mol, hess)
    path = tmp_path / 's0.hess'
    write_orca_hessian(path, CartesianHessian(mol, hess))
    d = declaration('--ground', 'dft', '--hessian', 'external',
                    '--hessian-file', str(path))
    run = run_at_r0(tmp_path / 'store', d)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        flag_scfs(run, 'hess', ground_modes)
    return run.read('hess'), caught


def test_an_imaginary_mode_at_r0_is_flagged_and_the_hessian_kept(tmp_path):
    record, caught = hess_stage(tmp_path, down=True)
    assert record['saddle']['negative_modes'] == 1
    assert record['saddle']['lowest_curvature'] < 0.0
    flags = record.get('numerical_flags') or {}
    assert 'hess_imaginary_at_r0' in flags
    assert '1 imaginary modes at R0' in str(flags['hess_imaginary_at_r0'])
    assert any('1 imaginary modes at R0' in str(w.message) for w in caught)


def test_a_minimum_is_not_flagged(tmp_path):
    record, _ = hess_stage(tmp_path, down=False)
    assert record['saddle']['negative_modes'] == 0
    assert 'hess_imaginary_at_r0' not in (record.get('numerical_flags') or {})


def test_a_rate_bath_still_refuses_the_imaginary_mode(tmp_path):
    record, _ = hess_stage(tmp_path, down=True)
    omega = np.asarray(record['omega'], float)
    with pytest.raises(ValueError, match='imaginary'):
        require_vibrational_modes(omega[omega != 0.0], 'rate bath')
