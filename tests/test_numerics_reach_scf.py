"""The run's Numerics reaches every SCF it converges, whoever built the factory.

The settings that act on a mean field's SCF -- the layout's shared eigensolve
(`layout.shared_eigensolve_min`) and the gas prelude's thresholds before a
continuum's (`scf.prelude_tol`) -- are read off the one Numerics the run hands
down: through `converged_factory`, the environment seam's `mean_field`, the
reference mean field of the surface factory and of a chain
(`ReferenceMeanField`), `MeanFieldSurface` and its refreeze, the photophysics
chain's `solvated`, and the property layer's `relax_ground_state`.

Each path is run on a Numerics whose two fields hold values no default holds,
and `distributed_df._converged_mean_field` -- the one funnel of every SCF the
seam converges, serial or over ranks -- records the Numerics it was handed and
the thresholds the mean field carried. Over two simulated ranks the layout's
value reaches `elpa_ranks` and the distributed DF handle. The forces read the
same object: the fitted metric factors of the mean-field force (through
`MeanFieldSurface`) and of the DF-MP2 correlation force (its whitening and
the Fock skeleton of its Lagrangian) are solved on the run's Numerics. A
missing Numerics is refused on each entry.

WHAT BREAKS THE GATE. Any link of the chain that drops the Numerics (a caller
passing none, a default put back on the way) leaves None in the record, and
the default prelude thresholds in place of the run's.
"""
import warnings

import pytest
from pyscf import gto, scf

from src.Base.environment_seam import NoEnvironment
from src.Base.factorization import distributed_df
from src.Base.factorization.distributed_df import mark_prelude
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.mpi_grid import distributed
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.environments.solvent_screening import SolventScreening
from src.gradients import df_correlation_force, skeleton_tiles
from src.gradients.adc.fragment_adc2 import ADC2FragmentMethod
from src.gradients.gwbse.surface_factory import reference_mean_field
from src.gradients.mean_field_surface import MeanFieldSurface
from src.gradients.reference_mean_field import converged_factory
from src.photophysics import chain
from src.properties.optimize import relax_ground_state
from tests.molecules import WATER_DISTORTED

#: A shared-eigensolve dimension no default holds, far above any matrix here,
#: so the eigensolves stay on LAPACK and the SCFs are the default ones.
LAYOUT_MIN = 10 ** 6
#: Prelude thresholds other than SCF_PRELUDE_TOL.
PRELUDE_TOL = (1e-5, 1e-2)
#: The mean field's own thresholds.
OWN_TOL = (1e-10, 1e-6)
RUN = Numerics(layout={'shared_eigensolve_min': LAYOUT_MIN},
               scf={'prelude_tol': PRELUDE_TOL})


def water(shift=0.0):
    """Water, asymmetric, STO-3G; the oxygen moved by `shift` Angstrom."""
    mol = gto.M(atom=WATER_DISTORTED, basis='sto-3g', verbose=0)
    if not shift:
        return mol
    coords = mol.atom_coords(unit='Angstrom')
    coords[0, 1] += shift
    return gto.M(atom=[(mol.atom_symbol(i), coords[i])
                       for i in range(mol.natm)], basis='sto-3g', verbose=0)


def rhf(mol):
    """A density-fitted RHF built and not run, marked as a prelude (as the
    production factory marks its own)."""
    mf = scf.RHF(mol).density_fit(auxbasis='def2-universal-jkfit')
    mf.conv_tol, mf.conv_tol_grad = OWN_TOL
    return mark_prelude(mf)


@pytest.fixture
def seen(monkeypatch):
    """[{'numerics', 'tol', 'solvent'}] of every SCF the seam converges."""
    calls = []
    original = distributed_df._converged_mean_field

    def spy(mf, comm, dm0, split_grid, numerics=None):
        calls.append({'numerics': numerics,
                      'tol': (mf.conv_tol, mf.conv_tol_grad),
                      'solvent': hasattr(mf, 'with_solvent')})
        return original(mf, comm, dm0, split_grid, numerics)
    monkeypatch.setattr(distributed_df, '_converged_mean_field', spy)
    warnings.simplefilter('ignore')
    return calls


def continuum(mol):
    return SolventScreening(mol, solvent='toluene')


def assert_run(calls, n, continuum_scfs=0):
    """`n` SCFs, every one on RUN; each continuum's gas prelude at the run's
    prelude thresholds and the continuum's SCF at its own."""
    assert len(calls) == n
    assert all(c['numerics'] is RUN for c in calls)
    for c in calls:
        if c['solvent']:
            assert c['tol'] == OWN_TOL
    gas = [c for c in calls if not c['solvent']]
    assert sum(c['solvent'] for c in calls) == continuum_scfs
    if continuum_scfs:
        assert all(c['tol'] == PRELUDE_TOL for c in gas)
    else:
        assert all(c['tol'] == OWN_TOL for c in gas)


def test_environment_seam(seen):
    """The gas phase and a continuum: the factory's SCF and the continuum's
    re-converge both on the run's Numerics."""
    mol = water()
    with distributed(None):
        NoEnvironment().mean_field(mol, converged_factory(rhf, RUN), RUN)
        assert_run(seen, 1)
        seen.clear()
        mf = continuum(mol).mean_field(mol, converged_factory(rhf, RUN), RUN)
    assert mf.converged and hasattr(mf, 'with_solvent')
    assert_run(seen, 2, continuum_scfs=1)


def test_reference_mean_fields(seen):
    """The surface factory's reference, and a chain's reference and its SCF
    at a displaced geometry (`ReferenceMeanField`)."""
    with distributed(None):
        reference_mean_field(water(), rhf, continuum(water()), RUN)
        assert_run(seen, 2, continuum_scfs=1)
        seen.clear()
        method = ADC2FragmentMethod(water(), rhf, auxbasis='cc-pvdz-ri',
                                    numerics=RUN)
        method.mean_field(water(0.02))
    assert_run(seen, 2)


def test_mean_field_surface(seen):
    """`MeanFieldSurface` in a continuum, and the surface it refreezes to."""
    with distributed(None):
        surface = MeanFieldSurface(water(), rhf, environment=continuum(water()),
                                   numerics=RUN)
        surface.mean_field()
        moved = water(0.02)
        surface.refreeze(moved).mean_field(moved)
    assert_run(seen, 4, continuum_scfs=2)


def test_photophysics_and_properties(seen):
    """The photophysics chain's solvated factory, and a property-layer
    relaxation in a continuum (one step)."""
    with distributed(None):
        chain.solvated(continuum(water()), converged_factory(rhf, RUN),
                       RUN)(water())
        assert_run(seen, 2, continuum_scfs=1)
        seen.clear()
        relax_ground_state(water(), rhf, engine='cartesian',
                           environment=continuum(water()),
                           numerics=RUN.derive('one step',
                                               walk={'ground_max_cycle': 1}))
    assert seen and all(c['numerics'].layout.shared_eigensolve_min
                        == LAYOUT_MIN for c in seen)
    assert all(c['tol'] == (PRELUDE_TOL if not c['solvent'] else OWN_TOL)
               for c in seen)


def test_layout_reaches_the_shared_eigensolve(monkeypatch):
    """Over two ranks the run's layout reaches the SCF's shared eigensolve
    (`elpa_ranks`) and the distributed DF handle the SCF leaves behind."""
    asked = []
    original = distributed_df.elpa_ranks

    def spy(n, comm, numerics=None):
        asked.append(numerics)
        return original(n, comm, numerics)
    monkeypatch.setattr(distributed_df, 'elpa_ranks', spy)

    def one_rank(comm):
        mf = converged_factory(rhf, RUN)(water())
        return mf.e_tot, mf._distributed[0].numerics

    out = run_simulated(one_rank, 2)
    assert asked and all(n is RUN for n in asked)
    assert all(handle is RUN for _, handle in out)
    assert out[0][0] == out[1][0]


def test_forces_read_the_run_numerics(monkeypatch):
    """The metric factors of the mean-field force and of the DF-MP2
    correlation force are solved on the run's Numerics."""
    asked = []

    def spying(module):
        original = module.rank0_metric_factor

        def spy(*args, numerics=None, **kwargs):
            asked.append(numerics)
            return original(*args, numerics=numerics, **kwargs)
        monkeypatch.setattr(module, 'rank0_metric_factor', spy)
    spying(skeleton_tiles)
    spying(df_correlation_force)
    warnings.simplefilter('ignore')
    with distributed(None):
        surface = MeanFieldSurface(water(), rhf, numerics=RUN)
        surface.total_gradient()
        assert asked and all(n is RUN for n in asked)
        asked.clear()
        mf = converged_factory(rhf, RUN)(water())
        df_correlation_force.mp2_force(mf, mf.mol, 0, 'cc-pvdz-ri',
                                       numerics=RUN)
    assert len(asked) >= 2 and all(n is RUN for n in asked)


def test_missing_numerics_is_refused():
    """Every entry refuses a run without its Numerics."""
    mol = water()
    with pytest.raises(TypeError):
        converged_factory(rhf, None)
    with pytest.raises(TypeError):
        continuum(mol).mean_field(mol, rhf, None)
    with pytest.raises(TypeError):
        reference_mean_field(mol, rhf, None, None)
    with pytest.raises(TypeError):
        MeanFieldSurface(mol, rhf, numerics=None)
    with pytest.raises(TypeError):
        relax_ground_state(mol, rhf, numerics=None)
