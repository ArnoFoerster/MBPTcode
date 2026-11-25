"""The SCF in fixed point charges over ranks is the distributed one.

`PointCharges.mean_field` wraps the factory's gas-phase mean field with the
charges and converges it again. Over more than one rank that SCF runs through
`distributed_mean_field` (the J/K and quadrature divided over the ranks, rank
0's result on every rank), as `SolventScreening.mean_field` converges its
continuum, and not as one replicated pyscf loop per rank. Gated here, water
cc-pVDZ in three charges:

  * two and three simulated ranks converge the serial SCF in the charges
    (energy and density within the distributed SCF's bars), every rank holds
    rank 0's numbers bit for bit, and the run left its distributed handles
  * over ranks the run's Numerics is required
  * in one process the wrapped mean field's own kernel converges it, as before
"""

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import (SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.environments.environment import PointCharges
from tests.molecules import WATER_ROUNDED

BASIS = 'cc-pvdz'
#: three charges a few Angstrom from the water, net +0.2 e
CHARGES = ([[-3.0, 0.0, 0.0], [3.5, 0.5, 0.0], [0.5, 3.0, 1.0]],
           [0.4, -0.5, 0.3])
#: the distributed SCF's bars (tests/test_chain_distributed_scf.py)
ENERGY_FLOOR = 1e-10
DM_FLOOR = 1e-8


def converged(mol):
    """The gas-phase mean field, converged to gradient tolerances."""
    mf = scf.RHF(mol).density_fit(auxbasis=BASIS + '-ri')
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.max_cycle = 200
    mf.kernel()
    return mf


def charged(comm=None, numerics=Numerics()):
    """This rank's own water in the charges: what its mean field holds."""
    mol = gto.M(atom=WATER_ROUNDED, basis=BASIS, verbose=0)
    mf = PointCharges(*CHARGES).mean_field(mol, converged, numerics)
    return dict(e=mf.e_tot, dm=np.asarray(mf.make_rdm1()),
                eps=np.asarray(mf.mo_energy), converged=bool(mf.converged),
                distributed=hasattr(mf, '_distributed'))


@pytest.fixture(scope='module')
def serial():
    return charged()


def test_one_process_is_the_wrapped_kernel(serial):
    """No communicator: the wrapped mean field's own kernel, no distributed
    handles left, and the charges move the energy."""
    assert serial['converged'] and not serial['distributed']
    mol = gto.M(atom=WATER_ROUNDED, basis=BASIS, verbose=0)
    assert abs(serial['e'] - converged(mol).e_tot) > 1e-3


@pytest.mark.parametrize('size', [2, 3])
def test_ranks_converge_the_serial_scf_through_the_distributed_driver(
        serial, size):
    out = run_simulated(lambda comm: charged(comm), size)
    for rank in out:
        assert rank['converged'] and rank['distributed']
        assert abs(rank['e'] - serial['e']) < ENERGY_FLOOR
        assert np.abs(rank['dm'] - serial['dm']).max() < DM_FLOOR
    for rank in out[1:]:
        assert rank['e'] == out[0]['e']
        assert np.array_equal(rank['eps'], out[0]['eps'])
        assert np.array_equal(rank['dm'], out[0]['dm'])


def test_ranks_need_the_runs_numerics():
    def refused(comm):
        try:
            charged(comm, numerics=None)
        except TypeError as exc:
            return str(exc)
        return None
    for text in run_simulated(refused, 2):
        assert text is not None and 'Numerics' in text
