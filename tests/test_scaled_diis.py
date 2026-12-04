"""The SCF DIIS extrapolates on its DIIS matrix scaled to the stored errors.

  the coefficients  do not depend on the scale of the error vectors (the
                    Lagrange multiplier takes it), and are pyscf's where
                    pyscf's cut drops nothing; pyscf's own, on the same errors
                    shrunk below its absolute cut, are an equal-weight average.
  the tight SCF     water/cc-pVDZ RHF converged to the gradient a force asks
                    for (`distributed_mean_field`, no ranks) takes no averaging
                    tail: well under half of pyscf's cycles, at pyscf's energy.
  the state model   a solvation loop's mean field (`state_models.HFState`),
                    restarted from its previous call's density in a field
                    moved by 1e-4 au, extrapolates on the scaled matrix too:
                    no averaging tail, at a fresh SCF's energy in that field.
  the displaced geometry
                    the solvated chain's SCF at water O z - 1.25e-3 Bohr
                    (cc-pVDZ, PCM water), where pyscf's extrapolation stalled
                    on a DIIS matrix graded from one to 1e-38 and LAPACK's
                    dsyevr refused it, converges.

Run as a script, this file hands itself to pytest and exits with its verdict.
"""
import sys

import numpy as np
import pytest
from pyscf import gto, lib, scf
from pyscf.scf import diis as scf_diis
from threadpoolctl import threadpool_limits

from src.Base.factorization.distributed_df import distributed_mean_field
from src.Base.pyscf.scaled_diis import ScaledCDIIS, diis_coefficients
from tests.molecules import WATER_ROUNDED_LOW

#: Agreement of coefficients from two solves of one DIIS matrix (pyscf's and
#: the scaled one): the five-vector matrix below has a condition number of
#: about 1e6.
ROUND_OFF = 1e-9

#: The tight thresholds of the chain's mean field in the force tests.
CONV_TOL, CONV_TOL_GRAD = 1e-13, 1e-11


def bordered(errors):
    """The bordered DIIS matrix of a list of error vectors, pyscf's layout."""
    nd = len(errors)
    h = np.zeros((nd + 1, nd + 1))
    h[0, 1:] = h[1:, 0] = 1
    h[1:, 1:] = [[np.dot(a, b) for b in errors] for a in errors]
    return h


def converging_errors(scale):
    """Eight error vectors shrinking linearly, as an SCF's near its end,
    times `scale`."""
    rng = np.random.default_rng(3)
    slow = rng.standard_normal(40)
    return [scale * (0.5 ** k * slow + 0.1 ** k * rng.standard_normal(40))
            for k in range(8)]


def test_coefficients_do_not_depend_on_the_error_scale():
    """Scales that are powers of two scale the DIIS matrix exactly, so the
    coefficients are the same bits."""
    ref = diis_coefficients(bordered(converging_errors(1.0)))
    for scale in (2.0 ** -14, 2.0 ** -30, 2.0 ** -40):
        got = diis_coefficients(bordered(converging_errors(scale)))
        assert np.array_equal(got, ref), scale


def pyscf_coefficients(h):
    """pyscf's coefficients of the bordered matrix h: its own extrapolation
    of the unit vectors."""
    class Stored:
        _H, verbose, stdout = h, 0, sys.stdout

        def get_vec(self, i):
            return np.eye(h.shape[0] - 1)[i]

    return lib.diis.DIIS.extrapolate(Stored(), h.shape[0] - 1)


def test_coefficients_are_pyscfs_where_its_cut_drops_nothing():
    h = bordered(converging_errors(1.0)[:5])
    want = pyscf_coefficients(h)
    assert np.abs(diis_coefficients(h) - want).max() <= ROUND_OFF * np.abs(want).max()


def test_pyscfs_cut_averages_small_errors():
    """What the scaling removes: pyscf's cut is absolute, so on errors of
    1e-9 it keeps the border alone and weights every vector equally."""
    h = bordered(converging_errors(1e-9))
    nd = h.shape[0] - 1
    assert np.allclose(pyscf_coefficients(h), 1 / nd)
    assert not np.allclose(diis_coefficients(h), 1 / nd)


def tight_water():
    return tight_rhf(gto.M(atom=WATER_ROUNDED_LOW, basis='cc-pvdz', verbose=0))


def tight_rhf(mol):
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = CONV_TOL, CONV_TOL_GRAD, 200
    return mf


def test_tight_scf_takes_no_averaging_tail():
    with threadpool_limits(limits=1):
        plain = tight_water()
        plain.kernel()
        mf = tight_water()
        distributed_mean_field(mf)
    assert plain.converged and mf.converged
    assert mf.DIIS is scf_diis.CDIIS, 'the install was not taken back'
    # measured: 14 cycles against pyscf's 40
    assert mf.cycles <= plain.cycles // 2, (mf.cycles, plain.cycles)
    assert abs(mf.e_tot - plain.e_tot) <= 1e-11


def test_displaced_solvated_chain_converges():
    from src.Base.numerics.numerics import Numerics
    from src.environments.solvent_screening import SolventScreening
    from src.gradients.gwbse.rpa_bse_surface import MeanFieldQPSurface
    from tests.isdf_test_grid import g1_numerics

    def factory(mol):
        mf = scf.RHF(mol)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = CONV_TOL, CONV_TOL_GRAD, 200
        mf.kernel()
        return mf

    with threadpool_limits(limits=1):
        mol = gto.M(atom=WATER_ROUNDED_LOW, basis='cc-pvdz', verbose=0)
        surface = MeanFieldQPSurface(
            mol, factory, state=0, environment=SolventScreening(mol, solvent='water'),
            equilibrium=True,
            numerics=g1_numerics(mol, Numerics(bse={'solver': 'dense'})))
        e0 = surface.total_energy(mol)
        shifted = mol.copy()
        d = np.zeros((3, 3))
        d[0, 2] = -1.25e-3
        shifted.set_geom_(mol.atom_coords() + d, unit='Bohr')
        shifted.build(False, False)
        e = surface.total_energy(shifted)
    assert np.isfinite(e)
    # O moves down 1.25e-3 Bohr against a force of about -0.016 Ha/Bohr
    assert 0 < e - e0 < 1e-4


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))


def test_a_restarted_state_model_takes_no_averaging_tail():
    from src.gradients.state_models import HFState
    with threadpool_limits(limits=1):
        mol = gto.M(atom=WATER_ROUNDED_LOW, basis='cc-pvdz', verbose=0)
        state = HFState(mol, tight_rhf)
        assert state.mf.DIIS is ScaledCDIIS
        field = 1e-4 * mol.intor('int1e_r')[2]
        state(np.zeros_like(field), 0.0)
        moved = state(field, 0.0)
        cycles = state.mf.cycles
        fresh = tight_rhf(mol)
        h1 = fresh.get_hcore() + field
        fresh.get_hcore = lambda *a, **k: h1
        fresh.kernel()
    assert state.mf.converged and fresh.converged
    # measured: 12 cycles from the previous density, 45 on pyscf's extrapolation
    assert cycles <= 20, cycles
    assert abs(moved.energy - fresh.e_tot) <= 1e-11
