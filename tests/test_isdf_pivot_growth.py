"""The AO-product fit grows a default pivot count where its factors miss an
orbital density, and refuses an explicit one (`ao_product_fit.on_grown_pivots`,
`factor_chain.FrozenFactorization`).

Water/cc-pVDZ Hartree-Fock on the G1 grid, with the default count made
DEFAULT points (ISDF_PIVOT_FRACTION 0, DEFAULT / 3 per atom): there the
factors miss a virtual density beyond ISDF_ORBITAL_RESIDUAL_TOL, and on the
grown count (ISDF_PIVOT_GROWTH times as many) they pass. Gated:

  - the front end (`separable_factors`) grows the default count, flags it,
    and its factors are those of the grown count asked for explicitly;
  - an explicit count is refused as it is, on the front end and on a chain;
  - a chain grows its factorization at the reference in place before any
    factors are served, records the grown count (`to_record`, `held_grid`),
    and its energy and force are those of a chain on the grown count asked
    for explicitly, bit for bit; a record without growth keeps its fields;
  - away from the reference the chain raises `PivotsShort`; a walk refreezes
    at its last accepted geometry on the grown count, records the event with
    both counts, and every later rebuild carries the count.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

import src.Base.factorization.ao_product_fit as ao_product_fit
from src.Base.factorization.separable_ri import UnrepresentedOrbitals
from src.Base.numerics.constants import (ISDF_PIVOT_GROWTH,
                                         SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.numerics.numerics import Numerics
from src.Base.numerical_flags import collecting
from src.SingleReference.GW.space_time import separable_factors
from src.gradients.gwbse.diagnostics import held_grid
from src.gradients.rpa.chain_settings import with_setting
from src.gradients.rpa.factor_chain import FrozenFactorization, PivotsShort
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.properties.optimize import (HAVE_GEOMETRIC, optimize,
                                     optimize_geometric)
from tests.isdf_test_grid import g1_numerics
from tests.molecules import WATER
from tests.pins import assert_same
from tests.test_geometric_step_failed_retry import DISPLACEMENT, distances

BASIS, AUXBASIS = 'cc-pvdz', 'cc-pvdz-ri'
#: The default count the tests make (a multiple of the three atoms), whose
#: factors miss a virtual density of water/cc-pVDZ on G1, and the count it
#: grows to, whose factors pass.
DEFAULT = 60
GROWN = ISDF_PIVOT_GROWTH * DEFAULT


@pytest.fixture
def small_default(monkeypatch):
    """The default pivot count made DEFAULT points on a three-atom molecule."""
    monkeypatch.setattr(ao_product_fit, 'ISDF_PIVOT_FRACTION', 0.0)
    monkeypatch.setattr(ao_product_fit, 'ISDF_PIVOT_POINTS_PER_ATOM',
                        DEFAULT // 3)


def rhf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis=AUXBASIS)
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.max_cycle = 200
    mf.kernel()
    return mf


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER, basis=BASIS, verbose=0)
    return mol, rhf(mol)


def numerics(mol, count=None):
    out = g1_numerics(mol, Numerics(isdf={'auxbasis': AUXBASIS}))
    return out if count is None else with_setting(out, 'isdf.pivot_points',
                                                  count)


def test_the_default_count_refuses_here(water, small_default):
    """The premise: DEFAULT points miss a density, GROWN points do not."""
    mol, mf = water
    with pytest.raises(UnrepresentedOrbitals):
        separable_factors(mf, mol, numerics=numerics(mol, DEFAULT))
    separable_factors(mf, mol, numerics=numerics(mol, GROWN))


def test_the_front_end_grows_a_default_count(water, small_default):
    """`separable_factors` on the default count pivots GROWN points, flags
    it, and hands out the factors of GROWN points asked for."""
    mol, mf = water
    timings, flags = {}, []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        grown = separable_factors(mf, mol, numerics=numerics(mol),
                                  timings=timings)
    assert timings['pivot_points'] == GROWN
    assert [f['flag'] for f in flags] == ['isdf_pivots_grown']
    asked = separable_factors(mf, mol, numerics=numerics(mol, GROWN))
    for a, b in zip(grown, asked):
        assert np.array_equal(a, b)


def test_an_explicit_count_is_refused(water, small_default):
    """An explicit count never grows, on the front end and on a chain."""
    mol, mf = water
    flags = []
    with collecting(flags), pytest.raises(UnrepresentedOrbitals):
        separable_factors(mf, mol, numerics=numerics(mol, DEFAULT))
    assert not flags
    chain = RPAGroundStateChain(mol, rhf, mf=mf,
                                numerics=numerics(mol, DEFAULT))
    with pytest.raises(UnrepresentedOrbitals) as refused:
        chain.factors_at(mol, mf)
    assert not isinstance(refused.value, PivotsShort)
    assert chain.factorization.M == DEFAULT


def test_the_chain_grows_at_its_reference(water, small_default):
    """The chain's factorization grows in place at the reference, records the
    grown count, and its energy and force are the explicit count's."""
    mol, mf = water
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        chain = RPAGroundStateChain(mol, rhf, mf=mf, numerics=numerics(mol))
        g, e, _ = chain.total_gradient(mol, mf)
    fac = chain.factorization
    assert (fac.M, fac.pivots_grown, fac.served) == (GROWN, GROWN, True)
    assert chain.M == GROWN and len(chain.owner) == GROWN
    record = fac.to_record()
    assert record['pivots_grown'] == GROWN and record['M'] == GROWN
    assert FrozenFactorization.from_record(record).pivots_grown == GROWN
    assert held_grid(chain)['pivots_grown'] == GROWN
    asked = RPAGroundStateChain(mol, rhf, mf=mf,
                                numerics=numerics(mol, GROWN))
    g_asked, e_asked, _ = asked.total_gradient(mol, mf)
    assert 'pivots_grown' not in asked.factorization.to_record()
    for a, b in zip(fac.pts_local, asked.factorization.pts_local):
        assert np.array_equal(a, b)
    assert_same(e, e_asked, unit='Ha', quantity='energy',
                label='grown default against the count asked for')
    assert_same(g, g_asked, unit='Ha', quantity='gradient',
                label='grown default against the count asked for')


def test_a_count_that_passes_is_not_grown(water):
    """At the real default the factors pass: nothing grows or is recorded."""
    mol, mf = water
    flags = []
    with collecting(flags):
        chain = RPAGroundStateChain(mol, rhf, mf=mf, numerics=numerics(mol))
        chain.factors_at(mol, mf)
    assert chain.factorization.pivots_grown is None
    assert 'pivots_grown' not in chain.factorization.to_record()
    assert 'pivots_grown' not in held_grid(chain)
    assert not [f for f in flags if f['flag'] == 'isdf_pivots_grown']


def displaced(mol, step):
    out = mol.copy()
    out.set_geom_(mol.atom_coords() + step, unit='Bohr')
    out.build(False, False)
    return out


def test_away_from_the_reference_only_a_refreeze_grows(water, small_default):
    """A refusal off the reference (or once factors were served) raises
    `PivotsShort`; the next rebuild pivots the grown count and every later
    one carries it; an explicit count asks for nothing."""
    mol, _ = water
    fac = FrozenFactorization(mol, numerics(mol))
    exc = UnrepresentedOrbitals('missed', [10], np.full(24, 0.5))
    other = displaced(mol, DISPLACEMENT)
    with pytest.raises(PivotsShort) as short:
        fac.refused(other, exc)
    assert short.value.factorization is fac and fac.M == DEFAULT
    assert fac.ask_more_points() and not fac.ask_more_points()
    rebuilt = fac.rebuilt_at(other)
    assert (rebuilt.M, rebuilt.pivots_grown) == (GROWN, GROWN)
    again = rebuilt.rebuilt_at(mol)
    assert (again.M, again.pivots_grown) == (GROWN, GROWN)
    fac.served = True
    with pytest.raises(PivotsShort):
        fac.refused(mol, exc)
    explicit = FrozenFactorization(mol, numerics(mol, DEFAULT))
    assert not explicit.ask_more_points()
    with pytest.raises(UnrepresentedOrbitals) as refused:
        explicit.refused(other, exc)
    assert refused.value is exc


class PivotSpring:
    """E = sum_ij (r_ij - r*_ij)^2 / 2 on a real frozen factorization that
    refuses (`PivotsShort`) at every geometry but its reference while it
    holds fewer than GROWN points: the walk's view of a count too small for a
    trial geometry."""

    def __init__(self, mol, target, factorization):
        self.mol0, self.target = mol, target
        self.factorization = factorization

    def identity(self):
        return None

    def total_gradient(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        fac = self.factorization
        if fac.M < GROWN and not fac.at_reference(mol):
            fac.refused(mol, UnrepresentedOrbitals('missed', [10],
                                                   np.full(24, 0.5)))
        coords = mol.atom_coords()
        r = distances(coords)
        i, j = np.triu_indices(len(coords), 1)
        pull = ((r - self.target) / r)[:, None] * (coords[i] - coords[j])
        grad = np.zeros_like(coords)
        np.add.at(grad, i, pull)
        np.add.at(grad, j, -pull)
        return grad, 0.5 * float(((r - self.target) ** 2).sum()), {}

    def total_energy(self, mol=None, mf=None):
        return self.total_gradient(mol)[1]

    def refreeze(self, mol, mf=None):
        return PivotSpring(mol, self.target,
                           self.factorization.rebuilt_at(mol))


def walk(engine, surface, start, tmp_path):
    if engine == 'internal':
        return optimize(surface, start, verbose=False, nudge=0)
    workdir = tmp_path / 'walk'
    workdir.mkdir(parents=True)
    return optimize_geometric(surface, start, verbose=False, nudge=0,
                              workdir=str(workdir))


ENGINES = ['internal', pytest.param('geometric', marks=pytest.mark.skipif(
    not HAVE_GEOMETRIC, reason='geomeTRIC is not installed'))]


@pytest.mark.parametrize('engine', ENGINES)
def test_a_walk_refreezes_on_the_grown_count(water, small_default, engine,
                                             tmp_path):
    """The walk takes `PivotsShort` at a trial geometry as a convention
    event: one refreeze at the last accepted geometry on the grown count,
    recorded with both counts, no new round (the energy does not move), and
    convergence."""
    mol, _ = water
    start = displaced(mol, DISPLACEMENT)
    surface = PivotSpring(start, distances(mol.atom_coords()),
                          FrozenFactorization(start, numerics(start)))
    m, info = walk(engine, surface, start, tmp_path)
    events = info['convention_refreezes']
    assert len(events) == 1 and events[0]['refrozen']
    assert events[0]['e_before'] is not None
    assert events[0]['pivot_points'] == {'refused': DEFAULT, 'asked': GROWN}
    assert events[0]['round'] is None
    assert info['converged']
    assert info['final_surface'].factorization.pivots_grown == GROWN
    assert np.abs(distances(m.atom_coords())
                  - distances(mol.atom_coords())).max() < 2e-3


@pytest.mark.parametrize('engine', ENGINES)
def test_a_walk_refreezes_at_its_start(water, small_default, engine,
                                       tmp_path):
    """A walk whose start is not its surface's reference (a nudged start)
    and refuses there refreezes at the start on the grown count before any
    step, records it, and converges."""
    mol, _ = water
    start = displaced(mol, DISPLACEMENT)
    surface = PivotSpring(mol, distances(mol.atom_coords()),
                          FrozenFactorization(mol, numerics(mol)))
    m, info = walk(engine, surface, start, tmp_path)
    events = info['convention_refreezes']
    assert len(events) == 1 and events[0]['refrozen']
    assert (events[0]['cycle'], events[0]['e_before']) == (0, None)
    assert events[0]['pivot_points'] == {'refused': DEFAULT, 'asked': GROWN}
    assert info['converged']
    fac = info['final_surface'].factorization
    assert (fac.M, fac.pivots_grown) == (GROWN, GROWN)
    assert np.array_equal(fac.body.reference, start.atom_coords())
