"""Every SCF of the photophysics chain stops at the floor of its orbital
gradient, and reports how it ended the same way serial or over the ranks
(src.photophysics.chain.mean_field_factory, src.gradients.reference_mean_field
.converged_factory, src.Base.pyscf.scf_convergence.report_scf_outcome).

WHAT BREAKS IF THIS FAILS. A 2734-AO ISDF-K mean field (ACRXTN + 2 mCP,
LRC-wPBEh/aug-cc-pVDZ, 8 ranks) reached |g| 2.1e-9 at cycle 33 and then
wandered at 1.4-2.8e-9 against conv_tol_grad 1e-9 for 167 more cycles (~4500 s
on 192 cores) to its cycle cap, and went on unflagged: the floor stop
(`GradientFloorStop`) was installed by the solvation loop's state models
alone, and the route over the ranks (`converged_factory`) never read
`mf.converged`, where the serial route flags 'scf_not_converged'. Now:

1. the chain's factory installs the floor stop on every mean field it builds
   (not under a Newton finish, which ends on its own steps);
2. a chain SCF whose reported |g| sits on a floor of 3 x conv_tol_grad stops
   well inside its cycle cap, flagged 'scf_grad_floor', its SCFHistory run
   carrying the |g| (the stage record counts it), on the route over the
   ranks (`converged_factory`) as on the serial one;
3. a chain SCF out of cycles on the route over the ranks is flagged
   'scf_not_converged' (SCFNotConverged), its history marked;
4. a chain SCF that meets pyscf's own test ends in the same cycle with the
   same bits with and without the floor stop.

Water cc-pVDZ, the photophysics test declaration with density-fitted J and K
(route 'df'); the floor is a deterministic vector of the given norm added to
the orbital gradient pyscf measures (as in test_scf_grad_floor).

Run: python -m pytest -q tests/test_scf_floor_chain.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.pyscf.scf_convergence import (GradientFloorStop, SCFHistory,
                                            SCFNotConverged)
from src.gradients.reference_mean_field import converged_factory
from src.photophysics import chain
from tests.photophysics_cases import run_of
from tests.pins import assert_same


def factory_of(tmp_path, finish=None, **scf):
    run = run_of(tmp_path)
    numerics = run.declaration.numerics.derive(
        'density-fitted SCF for the floor test',
        scf=dict({'route': 'df', 'grid_level': None}, **scf))
    span = ((run.span['n_kept'], run.span['cut'])
            + ((run.span['by'],) if 'by' in run.span else ()))
    histories = []
    make = chain.mean_field_factory(run.declaration.reference, numerics,
                                    run.max_memory, histories, finish=finish,
                                    warm_start=None, span=span, converge=False)
    return run, make, histories, numerics


def floored(mf, level):
    """mf with a deterministic vector of norm level x U(0.8, 1.2) added to the
    orbital gradient pyscf measures each cycle."""
    plain, calls = mf.get_grad, [0]

    def get_grad(mo_coeff, mo_occ, fock=None):
        g = plain(mo_coeff, mo_occ, fock)
        calls[0] += 1
        rng = np.random.default_rng(calls[0])
        v = rng.standard_normal(g.shape)
        return g + v * (level * rng.uniform(0.8, 1.2) / np.linalg.norm(v))
    mf.get_grad = get_grad
    return mf


def converged(make, numerics, mol):
    flags = []
    with warnings.catch_warnings(record=True) as w, collecting(flags):
        warnings.simplefilter('always')
        mf = converged_factory(make, numerics)(mol)
    return mf, [f['flag'] for f in flags], w


def test_the_chain_factory_installs_the_floor_stop(tmp_path):
    """Before: the chain's mean fields had pyscf's own test alone."""
    run, make, _, _ = factory_of(tmp_path)
    assert isinstance(make(run.mol_in).check_convergence, GradientFloorStop)
    run, make, _, _ = factory_of(tmp_path / 'newton', finish='newton')
    assert not isinstance(getattr(make(run.mol_in), 'check_convergence', None),
                          GradientFloorStop)


def test_a_floored_scf_stops_at_the_floor_and_is_flagged(tmp_path):
    """Before: it ran out its 60 cycles, unflagged on this route."""
    run, make, histories, numerics = factory_of(tmp_path, conv_tol=1e-10,
                                                conv_tol_grad=1e-9, max_cycle=60)
    gtol = numerics.scf.conv_tol_grad
    mf, flags, _ = converged(lambda m: floored(make(m), 3 * gtol), numerics,
                             run.mol_in)
    assert mf.converged
    assert flags == ['scf_grad_floor']
    assert mf.check_convergence.fired is not None
    assert len(mf.check_convergence.seen) < 40
    history = mf.callback
    assert isinstance(history, SCFHistory)
    assert history.runs[-1]['grad_floor'] < 10 * gtol


def test_out_of_cycles_over_the_ranks_route_is_flagged(tmp_path):
    """Before: converged_factory carried an unconverged SCF on, unflagged."""
    run, make, _, numerics = factory_of(tmp_path, max_cycle=1)
    mf, flags, w = converged(make, numerics, run.mol_in)
    assert not mf.converged
    assert flags == ['scf_not_converged']
    assert any(issubclass(x.category, SCFNotConverged) for x in w)
    assert mf.callback.not_converged is True


def test_an_scf_that_meets_its_own_test_is_unchanged(tmp_path):
    run, make, _, numerics = factory_of(tmp_path, conv_tol=1e-10,
                                        conv_tol_grad=1e-9, max_cycle=60)
    with_stop = make(run.mol_in)
    without = make(run.mol_in)
    without.check_convergence = None
    for mf in (with_stop, without):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mf.kernel()
    assert with_stop.converged and without.converged
    assert with_stop.check_convergence.fired is None
    # two SCFs of one molecule: a few ulp on the recording BLAS, the energy
    # and vector class bars elsewhere (two DF builds round by free memory)
    assert_same(with_stop.e_tot, without.e_tot, label='e_tot')
    assert_same(with_stop.mo_energy, without.mo_energy, label='mo_energy')
    assert_same(with_stop.mo_coeff, without.mo_coeff, quantity='vector',
                label='mo_coeff')
    assert with_stop.cycles == without.cycles
