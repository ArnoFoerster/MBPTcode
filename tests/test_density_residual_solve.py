"""The orbital-density check's RI fit is solved once, and refused where it
does not fit in memory.

`orbital_density_residual` measures the separable-RI factors against the
RI-V fit of each orbital density, whose solve takes the (naux, naux) metric.
Every rank solving it holds that metric, its factor and the projections once
per rank, a node's memory many times over at a few ten thousand auxiliary
functions. Gated here, water/cc-pVDZ Hartree-Fock:

  * serially the residuals are the plain formula's bits: root V^-1 (P|pp)
    against the fitted densities, `scipy.linalg.solve` on a fresh metric
  * over two and three simulated ranks the fit is solved on one rank only,
    and every rank returns the serial residuals' bits
  * a working set (`residual_solve_bytes`) above `max_memory` is refused
    with MemoryError, serially and on every rank, before the metric is
    formed
  * handed the environment in place of its root, the solving rank forms the
    dressed root itself, to the given root's bits, and the front end's check
    on factors held as grid rows forms it once, not once a rank

The same properties under real ranks: tests/test_density_residual_solve_mpi.py.
"""

import numpy as np
import pytest
import scipy.linalg
from pyscf import df, gto, scf

from src.Base.factorization import separable_ri
from src.Base.factorization.separable_ri import (aux_metric_sqrt,
                                                 orbital_density_residual,
                                                 residual_solve_bytes)
from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.molecules import WATER

BASIS, AUXBASIS = 'cc-pvdz', 'cc-pvdz-ri'


@pytest.fixture(scope='module')
def water():
    """(mol, auxmol, orbitals, fitted): Hartree-Fock orbitals and a fixed
    stand-in for the fitted densities, the RI ones perturbed."""
    mol = gto.M(atom=WATER, basis=BASIS, verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis=AUXBASIS)
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    auxmol = df.addons.make_auxmol(mol, AUXBASIS)
    orbitals = np.asarray(mf.mo_coeff, float)
    b_ri = _plain_ri(mol, auxmol, orbitals)
    ramp = np.linspace(-1.0, 1.0, b_ri.size).reshape(b_ri.shape)
    return mol, auxmol, orbitals, b_ri * (1.0 + 1e-3 * ramp)


def _plain_ri(mol, auxmol, orbitals):
    """root V^-1 (P|pp), every integral at once."""
    V = auxmol.intor('int2c2e', aosym='s1')
    g = df.incore.aux_e2(mol, auxmol, intor='int3c2e', aosym='s1')
    proj = np.einsum('mp,mnP,np->Pp', orbitals, g, orbitals)
    return aux_metric_sqrt(auxmol, V=V) @ scipy.linalg.solve(V, proj,
                                                            assume_a='pos')


def _residuals(comm, mol, auxmol, orbitals, fitted):
    return orbital_density_residual(mol, auxmol, orbitals, None, None,
                                    fitted=fitted, comm=comm)


def _refusal(comm, mol, auxmol, orbitals, fitted):
    """The MemoryError's text this rank raised, None where it ran."""
    try:
        _residuals(comm, mol, auxmol, orbitals, fitted)
    except MemoryError as exc:
        return str(exc)
    return None


def _counting_solves(monkeypatch):
    """A list that grows by one at every `scipy.linalg.solve` the module
    makes."""
    calls, solve = [], scipy.linalg.solve

    def counted(*args, **kwargs):
        calls.append(1)
        return solve(*args, **kwargs)
    monkeypatch.setattr(separable_ri.scipy.linalg, 'solve', counted)
    return calls


def test_serial_residuals_are_the_plain_formula(water):
    """One process: the residuals are the plain RI formula's, to the bit
    where the three-centre pass is one block (water's)."""
    mol, auxmol, orbitals, fitted = water
    rel, absolute = _residuals(None, mol, auxmol, orbitals, fitted)
    b_ri = _plain_ri(mol, auxmol, orbitals)
    want = ((fitted - b_ri) ** 2).sum(axis=0)
    np.testing.assert_allclose(absolute, want, rtol=1e-10, atol=0)
    np.testing.assert_allclose(rel, want / (b_ri ** 2).sum(axis=0),
                               rtol=1e-10, atol=0)
    assert rel.max() > 0


@pytest.mark.parametrize('size', [2, 3])
def test_one_rank_solves_and_every_rank_has_its_bits(water, size,
                                                     monkeypatch):
    """Over `size` simulated ranks the fit is solved once, and every rank
    returns the serial residuals bit for bit."""
    mol, auxmol, orbitals, fitted = water
    serial = _residuals(None, mol, auxmol, orbitals, fitted)
    calls = _counting_solves(monkeypatch)
    per_rank = run_simulated(_residuals, size, mol, auxmol, orbitals, fitted)
    assert len(calls) == 1
    for rel, absolute in per_rank:
        assert np.array_equal(rel, serial[0])
        assert np.array_equal(absolute, serial[1])


@pytest.mark.parametrize('size', [1, 2, 3])
def test_a_solve_above_max_memory_is_refused_on_every_rank(water, size,
                                                           monkeypatch):
    """A working set above max_memory raises MemoryError on every rank,
    naming the need and the bound, before any metric is formed."""
    mol, auxmol, orbitals, fitted = water
    small = mol.copy()
    need = residual_solve_bytes(auxmol.nao_nr(), orbitals.shape[1], True)
    small.max_memory = 0.5 * need / 1e6
    calls = _counting_solves(monkeypatch)
    verdicts = ([_refusal(None, small, auxmol, orbitals, fitted)] if size == 1
                else run_simulated(_refusal, size, small, auxmol, orbitals,
                                   fitted))
    assert len(verdicts) == size
    for text in verdicts:
        assert text is not None and 'max_memory' in text
        assert f'{need / 1e6:.1f} MB' in text
    assert not calls
    # at the need itself it runs
    small.max_memory = need / 1e6
    rel, _ = _residuals(None, small, auxmol, orbitals, fitted)
    assert np.array_equal(rel, _residuals(None, mol, auxmol, orbitals,
                                          fitted)[0])


# ---------------------------------------------------------------------------
# The dressed root, formed by the solving rank alone
# ---------------------------------------------------------------------------

def _counting_roots(monkeypatch):
    """A list that grows by one at every `aux_metric_sqrt` the check and the
    front end's `_represented` form."""
    from src.SingleReference.GW import space_time
    calls, sqrt = [], separable_ri.aux_metric_sqrt

    def counted(*args, **kwargs):
        calls.append(1)
        return sqrt(*args, **kwargs)
    monkeypatch.setattr(separable_ri, 'aux_metric_sqrt', counted)
    monkeypatch.setattr(space_time, 'aux_metric_sqrt', counted)
    return calls


@pytest.fixture(scope='module')
def screened(water):
    """A dielectric continuum around the water: a dressed metric root."""
    from src.environments.solvent_screening import SolventScreening
    mol = water[0]
    return SolventScreening(mol, eps=2.0)


@pytest.mark.parametrize('dressed', [False, True])
def test_the_environment_route_is_the_given_roots_bits(water, screened,
                                                       dressed):
    """Handing the environment is handing its root: the same residuals to
    the bit, the root formed inside the solve from the metric it holds."""
    mol, auxmol, orbitals, fitted = water
    env = screened if dressed else None
    given = orbital_density_residual(mol, auxmol, orbitals, None, None,
                                     root=aux_metric_sqrt(auxmol, env),
                                     fitted=fitted)
    formed = orbital_density_residual(mol, auxmol, orbitals, None, None,
                                      fitted=fitted, environment=env)
    assert np.array_equal(given[0], formed[0])
    assert np.array_equal(given[1], formed[1])
    if dressed:
        bare = orbital_density_residual(mol, auxmol, orbitals, None, None,
                                        fitted=fitted)
        assert not np.array_equal(bare[1], formed[1])


def test_a_root_and_an_environment_together_are_refused(water, screened):
    mol, auxmol, orbitals, fitted = water
    with pytest.raises(ValueError, match='not both'):
        orbital_density_residual(mol, auxmol, orbitals, None, None,
                                 root=aux_metric_sqrt(auxmol), fitted=fitted,
                                 environment=screened)


@pytest.fixture(scope='module')
def water_factors(water):
    """The water's mean field and its whole separable factors, unrefused."""
    from tests.isdf_test_grid import duchemin_blase, g1
    from src.SingleReference.GW.space_time import unrefused_separable_factors
    mol = water[0]
    mf = scf.RHF(mol).density_fit(auxbasis=AUXBASIS)
    mf.conv_tol = 1e-10
    mf.kernel()
    whole = unrefused_separable_factors(mf, mol, auxbasis=AUXBASIS,
                                        counts=g1(mol),
                                        numerics=duchemin_blase(), comm=None)
    return mf, whole


def _represented_on_rows(comm, mol, auxmol, mf, whole):
    from src.Base.factorization.sliced_factors import SlicedFactors
    from src.SingleReference.GW.space_time import _represented
    _represented(SlicedFactors.from_whole(whole, comm), mf, mol, auxmol,
                 comm)
    return True


@pytest.mark.parametrize('size', [2, 3])
def test_the_front_end_forms_the_root_once_over_ranks(water, water_factors,
                                                      size, monkeypatch):
    """`separable_factors`' check on factors held as grid rows forms the
    metric root once, on the rank that solves the fit, not once a rank."""
    mol, auxmol = water[0], water[1]
    mf, whole = water_factors
    calls = _counting_roots(monkeypatch)
    assert all(run_simulated(_represented_on_rows, size, mol, auxmol, mf,
                             whole))
    assert len(calls) == 1
