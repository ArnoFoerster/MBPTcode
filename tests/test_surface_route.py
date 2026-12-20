"""The ONE entry point: every dispatch row, every refusal, and the numbers unchanged.

`potential_energy_surface` exists because a constructor call leaves a
surface's physics implicit in it. Two relaxations of one molecule were 0.9
eV apart on an adiabatic energy because one E_0 was `mf.e_tot` and the other
`mf.e_tot + (E_x^HF - E_xc) + E_c^dRPA`; two incompatible quasiparticle windows
ran under one name; `solver` had three defaults; and an ISDF grid nobody
validated arrived at 148 points per atom whenever `counts` was omitted. So the
tests here are about what is DECLARED and what is REFUSED, and two of them
check that declaring it changed no number.

Water/cc-pVDZ throughout, RHF for the rpa rows and PBE0 for the dft one.

What breaks each equivalence gate, in `src/gradients/gwbse/surface_factory.py`:

  * test_every_dispatch_row_builds_its_class: the ('rpa', 'Excitation',
    'space-time', 'isdf') row given the charged row's class yields
    RPAQPSurface where RPABSESurface is declared.
  * test_the_dispatcher_adds_nothing_to_the_excited_state_energy:
    `build_excited_chain` handed `state=root` instead of `state=root - 1`
    yields -75.99627708 Ha against the chain's -76.06219971 Ha, the
    dispatched surface sitting one root above it.
  * test_the_default_grid_is_the_validated_level: `resolve_grid` falling back
    to the 148-point counts instead of `SURFACE_GRID_ACCURACY` gives A1 = 8
    against G2's 16.
  * test_the_default_quasiparticle_set_is_the_admitted_one: `resolve_states`
    resolving a half-width of 2 (the retired frontier set) instead of the
    spec it was given gives
    (3, 4, 5, 6) where the pole condition admits (2, 3, 4, 5, 6, 7, 8).
  * test_comparing_two_ground_states_is_refused: `comparable_with` replaced
    by agreement on the environment alone does not raise PhysicsMismatch, and
    E_HF is differenced against E_HF + E_c^dRPA.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto

from tests.pins import assert_same
from src.Base.utils.parallel import threads
from src.Base.numerics.numerics import Numerics, numerics_of
from src.Base.numerics.constants import BSE_DENSE_MAX_GB, ISDF_GRID_ACCURACY
from src.Base.declaration import (ChargedExcitation, Excitation, GroundState,
                                  PhysicsMismatch, QPStates)
from src.SingleReference.GW.qp_states import resolve_qp_states
from src.gradients.gwbse.dense_surfaces import (DenseBSESurface, DenseRPASurface,
                                                QuasiparticleSurface)
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.qp_set import QuasiparticleSet
from src.gradients.gwbse.rpa_bse_surface import (MeanFieldQPSurface, RPABSESurface,
                                                 RPAQPSurface)
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.mean_field_surface import MeanFieldSurface
from src.gradients.gwbse.surface_factory import compare_surfaces, potential_energy_surface
from tests.isdf_test_grid import g1_numerics
from tests.reference_scf import rhf_tight
from tests.molecules import WATER_ROUNDED_LOW

#: The G2 counts water/cc-pVDZ must resolve to, read off the validated table
#: rather than respelled here.
G2_COUNTS = dict(zip(('A1', 'A2', 'A3', 'B1'), ISDF_GRID_ACCURACY['cc-pvdz']['G2']))

RPA_HF = GroundState('rpa', 'hf')
DFT_HF = GroundState('dft', 'hf')
DFT_PBE0 = GroundState('dft', 'pbe0')


def water():
    """The one geometry every surface below is built at."""
    return gto.M(atom=WATER_ROUNDED_LOW,
                 basis='cc-pvdz', verbose=0)


def pbe0(mol):
    """The Kohn-Sham starting point of the dft row."""
    mf = dft.RKS(mol)
    mf.xc = 'pbe0'
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-11, 200
    mf.grids.level = 5
    mf.kernel()
    return mf


#: (name, class, the keywords that select the row) for every row of the table.
#: The charged rows name the water HOMO, orbital 4 of 5 occupied.
ROWS = [
    ('rpa/none/space-time/isdf', RPAGroundStateChain, rhf_tight,
     dict(ground_state=RPA_HF)),
    ('rpa/none/dense-qb/four-index', DenseRPASurface, rhf_tight,
     dict(ground_state=RPA_HF, chi0='dense-qb', factorization='four-index')),
    ('rpa/none/dense-qb/df', DenseRPASurface, rhf_tight,
     dict(ground_state=RPA_HF, chi0='dense-qb', factorization='df')),
    ('rpa/Excitation/space-time/isdf', RPABSESurface, rhf_tight,
     dict(ground_state=RPA_HF, excitation=Excitation('singlet'))),
    ('rpa/Excitation/dense-qb', DenseBSESurface, rhf_tight,
     dict(ground_state=RPA_HF, excitation=Excitation('singlet'),
          chi0='dense-qb', factorization='four-index')),
    ('rpa/ChargedExcitation/space-time/isdf', RPAQPSurface, rhf_tight,
     dict(ground_state=RPA_HF, excitation=ChargedExcitation(4, -1))),
    ('rpa/ChargedExcitation/dense-qb', QuasiparticleSurface, rhf_tight,
     dict(ground_state=RPA_HF, excitation=ChargedExcitation(4, -1),
          chi0='dense-qb', factorization='four-index')),
    ('dft/none', MeanFieldSurface, pbe0, dict(ground_state=DFT_PBE0)),
    ('dft/Excitation/space-time/isdf', ExcitedStateChain, pbe0,
     dict(ground_state=DFT_PBE0, excitation=Excitation('singlet'))),
    ('dft/ChargedExcitation/space-time/isdf', MeanFieldQPSurface, pbe0,
     dict(ground_state=DFT_PBE0, excitation=ChargedExcitation(4, -1))),
]


@pytest.fixture(scope='module')
def mol():
    return water()


@pytest.mark.parametrize('name,expected,factory,kw',
                         ROWS, ids=[row[0] for row in ROWS])
def test_every_dispatch_row_builds_its_class(mol, name, expected, factory, kw):
    """Each row of the table returns the realizing class's OWN instance.

    Not a proxy: every reach-through into a chain -- `surface.excited`,
    `_forward`, `refreeze` -- has to keep working, which is what makes this
    entry point additive rather than a second way to do everything.
    """
    surface = potential_energy_surface(mol, factory, **kw, numerics=Numerics())
    assert type(surface) is expected


def test_a_combination_with_no_class_lists_the_ones_that_have_one(mol):
    """A refusal that does not say what IS available sends the caller guessing.

    A charged state on the mean field's own energy is realized on the cubic
    route only (`MeanFieldQPSurface`); the dense quasi-boson route has none.
    """
    with pytest.raises(ValueError) as exc:
        potential_energy_surface(mol, rhf_tight, ground_state=DFT_HF,
                                 excitation=ChargedExcitation(4, -1),
                                 chi0='dense-qb', factorization='four-index', numerics=Numerics())
    assert 'RPAQPSurface' in str(exc.value)
    assert 'MeanFieldSurface' in str(exc.value)


def test_the_dense_bse_surface_stands_on_a_mean_field_ground_state(mol):
    """`GroundState('dft', xc)` has a dense realization: the quasi-boson BSE
    surface with the mean field's own energy under every excitation
    (`ground='dft'`), not E_HF + E_c^dRPA.
    """
    surface = potential_energy_surface(mol, rhf_tight, ground_state=DFT_HF,
                                       excitation=Excitation('singlet'),
                                       chi0='dense-qb', factorization='four-index',
                                       numerics=Numerics())
    assert isinstance(surface, DenseBSESurface)
    assert surface.ground == 'dft'


def test_the_physics_survives_a_change_of_realization(mol):
    """One `SurfacePhysics` computed two ways is still one physics.

    The cubic space-time/ISDF route and the dense quasi-boson oracle share
    nothing numerically; that they declare the same functional and the same
    state is what makes their difference a route error rather than two
    different answers.
    """
    cubic = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                     excitation=Excitation('singlet'), numerics=Numerics())
    dense = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                     excitation=Excitation('singlet'),
                                     chi0='dense-qb', factorization='four-index', numerics=Numerics())
    assert cubic.physics == dense.physics
    assert cubic.realization != dense.realization


def test_comparing_two_ground_states_is_refused(mol):
    """E_HF and E_HF + E_c^dRPA are not differenceable, whatever else agrees."""
    mean_field = potential_energy_surface(mol, rhf_tight, ground_state=DFT_HF, numerics=Numerics())
    drpa = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF, numerics=Numerics())
    with pytest.raises(PhysicsMismatch):
        compare_surfaces(mean_field, drpa)


def test_comparing_a_singlet_with_a_triplet_is_what_a_gap_is(mol):
    """A differing EXCITATION is allowed; the realization differences are reported.

    The list is exactly the six fields these two routes disagree on, and every
    one of them is a real difference of method rather than of physics:

      chi0             imaginary-time chi0 against the dense quasi-boson block
      residues         the space-time route takes real-axis residues; the dense
                       one inverts the screening and has no residue backend
      factorization    ISDF against the exact (pq|rs)
      grid             the ISDF interpolation grid, which the dense route has not
      outside_treatment  the cubic chain gives every orbital outside the
                       quasiparticle set a frozen scissor calibrated on the
                       explicit roots; the dense quasi-boson route leaves
                       them at their mean-field eigenvalue
      realizing_class  which class computed it

    `solver`, `qp_states` and `qp_explicit` do NOT differ: both routes resolve
    the same declaration on the same reference spectrum, which is the point of
    resolving it in one place.
    """
    singlet = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                       excitation=Excitation('singlet'), numerics=Numerics())
    triplet = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                       excitation=Excitation('triplet'),
                                       chi0='dense-qb', factorization='four-index', numerics=Numerics())
    report = compare_surfaces(singlet, triplet)
    assert report['realization_differs'] == [
        'chi0', 'residues', 'factorization', 'grid', 'outside_treatment',
        'realizing_class']
    assert report['realization']['qp_explicit'][0] == \
        report['realization']['qp_explicit'][1]
    assert report['excitation'] == (Excitation('singlet'), Excitation('triplet'))


def test_two_realizations_of_one_route_differ_in_nothing(mol):
    """Same physics, same realization: an empty difference list.

    The gate on the one above -- a list that is never empty reports noise.
    """
    singlet = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                       excitation=Excitation('singlet'), numerics=Numerics())
    triplet = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                       excitation=Excitation('triplet'), numerics=Numerics())
    assert compare_surfaces(singlet, triplet)['realization_differs'] == []


def test_a_numeric_keyword_the_realization_does_not_read_is_refused(mol):
    """`ntau_rpa` is the dRPA energy's tau count and `ntau_gw` the self-energy's.

    They integrate different integrands, so a route that reads one and is
    handed the other has been given a setting the caller believes is in force.
    The accepted one is passed in the same test, or the refusal could be of
    everything.
    """
    with pytest.raises(TypeError) as exc:
        potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                 excitation=Excitation('singlet'),
                                 numerics=numerics_of({'ntau_rpa': 12}))
    assert 'RPABSESurface' in str(exc.value)
    assert 'ntau_rpa' in str(exc.value)
    surface = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                       excitation=Excitation('singlet'),
                                       numerics=numerics_of({'ntau_gw': 20}))
    assert surface.numerics['ntau_gw'] == 20


def test_the_pole_model_refuses_a_core_state_by_its_reach(mol):
    """`residues='sop'` on the oxygen 1s is refused, not fallen back from.

    A fallback would make the surface's cost and its error a function of the
    geometry. The reach is the worst swept pole in units of the particle-hole
    gap, so the message says by how much the state misses.
    """
    with pytest.raises(ValueError) as exc:
        potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                 excitation=ChargedExcitation(0, -1),
                                 residues='sop', numerics=Numerics())
    assert 'orbital 0' in str(exc.value) and 'reach' in str(exc.value)
    # the HOMO is inside the wall, so the refusal is of the state and not of
    # the route
    potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                             excitation=ChargedExcitation(4, -1), residues='sop', numerics=Numerics())


def test_a_route_with_no_adjoint_refuses_rather_than_differencing(mol):
    """evGW and the imaginary-frequency chi0 have no reverse pass.

    Each is paired with the route that does have one, so the refusal is of the
    missing adjoint and not of the surface.
    """
    with pytest.raises(NotImplementedError, match='adjoint'):
        potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                 excitation=Excitation('singlet', qp='evgw'), numerics=Numerics())
    with pytest.raises(NotImplementedError, match='adjoint'):
        potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                 excitation=Excitation('singlet'),
                                 chi0='imagfrequency', numerics=Numerics())
    potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                             excitation=Excitation('singlet', qp='g0w0'),
                             chi0='space-time', numerics=Numerics())


def test_describe_prints_every_term_of_e_0(mol):
    """Three terms for the dRPA ground state, one for the mean field's own.

    The disease was two surfaces whose E_0 differed by E_c^dRPA with nothing
    printing either number, so `describe` evaluates the terms rather than
    naming them.
    """
    drpa = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF, numerics=Numerics()).describe()
    for term in ('E_ref', 'E_x^HF - E_xc', 'E_c^dRPA'):
        assert term in drpa
    mean_field = potential_energy_surface(mol, pbe0,
                                          ground_state=DFT_PBE0, numerics=Numerics()).describe()
    assert 'E_ref' in mean_field
    assert 'E_c^dRPA' not in mean_field


def test_the_default_grid_is_the_validated_level(mol):
    """The default is G2's counts, never the 148-point silent fallback."""
    surface = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF, numerics=Numerics())
    assert surface.counts == G2_COUNTS
    assert 'G2' in surface.realization.grid


def test_a_basis_with_no_validated_level_is_refused(mol):
    """aug-cc-pVQZ has no row at any accuracy, and nothing is substituted for it.

    A missing level was never measured, so the nearest one is a guess dressed
    as an answer; the refusal is `resolve_isdf_grid`'s own message. Paired with
    cc-pVDZ, which does have the row, so the refusal is of the basis.
    """
    qz = gto.M(atom=mol.atom, basis='aug-cc-pvqz', verbose=0)
    with pytest.raises(ValueError, match='grid does not exist'):
        potential_energy_surface(qz, rhf_tight, ground_state=RPA_HF, numerics=Numerics())
    potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF, numerics=Numerics())


def test_the_solver_is_resolved_and_recorded(mol):
    """Water's pair space fits the dense Casida pair, so 'auto' is 'dense'."""
    surface = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                       excitation=Excitation('singlet'), numerics=Numerics())
    assert surface.realization.solver == 'dense'
    n_ov = 5 * (mol.nao - 5)
    assert 2 * n_ov ** 2 * 8 / 1e9 <= BSE_DENSE_MAX_GB


def test_the_default_quasiparticle_set_is_the_admitted_one(mol):
    """The resolved set is `resolve_qp_states`' own answer, not a second window.

    Two incompatible windows under one name is half of what this entry point
    cures, so the set is compared against a direct call on the same spectrum.
    """
    surface = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF,
                                       excitation=Excitation('singlet'), numerics=Numerics())
    mf = rhf_tight(mol)
    direct = resolve_qp_states(QPStates(), mf.mo_energy, mol.nelectron // 2,
                               mol=mol,
                               degeneracy_tol=Numerics().qp.degeneracy_tol)
    assert surface.realization.qp_explicit == direct.explicit
    assert tuple(np.asarray(surface.excited.resolved.qp_set)) == direct.explicit


def test_the_qp_set_is_a_sequence_admitted_or_all(mol):
    """`resolve_qp_set`, the frozen convention every surface is built on: a
    sequence is taken as given (sorted), 'all' is every orbital, 'admitted'
    is the pole condition on this spectrum, and a half-width (the retired
    frontier set) is refused rather than read as anything else.
    """
    eps = np.asarray(rhf_tight(mol).mo_energy, float)
    by_sequence = QuasiparticleSet.resolve_qp_set(eps, 5, (6, 3, 5, 4), 1e-4)
    assert np.array_equal(by_sequence, np.arange(3, 7))
    assert np.array_equal(QuasiparticleSet.resolve_qp_set(eps, 5, 'all', 1e-4),
                          np.arange(len(eps)))
    admitted = resolve_qp_states(QPStates(), eps, 5, degeneracy_tol=1e-4)
    assert np.array_equal(
        QuasiparticleSet.resolve_qp_set(eps, 5, 'admitted', 1e-4),
        np.asarray(admitted.explicit, int))
    with pytest.raises(ValueError, match='frontier'):
        QuasiparticleSet.resolve_qp_set(eps, 5, 2, 1e-4)


@pytest.fixture
def one_thread():
    """The BLAS and OpenMP pools at one thread for one test: a library that
    splits a sum over threads adds the pieces in arrival order, and the pole
    fit turns a last-bit difference into a different pole count."""
    if threads.threadpool_limits is None:
        yield
        return
    with threads.threadpool_limits(limits=1):
        yield


def test_the_dispatcher_adds_nothing_to_the_excited_state_energy(mol, one_thread):
    """E_KS + Omega through the entry point is the chain's own to a few ulp.

    The entry point declares and records; it may not move a number. A few
    ulp, not a method tolerance: a dispatcher that resolved one grid point or
    one tau differently would pass a tolerance and still be a different
    functional. At one thread (`one_thread`): two SCFs on a threaded library
    differ in their last bits, which the pole fit can turn into a different
    pole count and a 1e-9 Ha move.
    """
    surface = potential_energy_surface(mol, pbe0, ground_state=DFT_PBE0,
                                       excitation=Excitation('singlet'), numerics=Numerics())
    direct = ExcitedStateChain(
        mol, pbe0, spin='singlet', state=0,
        numerics=g1_numerics(mol, Numerics(isdf={'counts': G2_COUNTS, 'n_start': 8},
                                           qp={'window': surface.realization.qp_explicit, 'scissor': 'calibrate', 'residue_route': 'sop'},
                                           bse={'solver': 'dense'})))
    # two independent SCF solves: a few ulp on the recording BLAS, energy class
    # bar on another
    assert_same(surface.total_energy(), direct.total_energy())


def test_the_dispatcher_adds_nothing_to_the_drpa_ground_state(mol):
    """E_HF + E_c^dRPA through the entry point is the chain's own to a few ulp."""
    surface = potential_energy_surface(mol, rhf_tight, ground_state=RPA_HF, numerics=Numerics())
    direct = RPAGroundStateChain(mol, rhf_tight, numerics=Numerics(isdf={'counts': G2_COUNTS, 'n_start': 8}))
    assert_same(surface.total_energy(), direct.total_energy())  # as above
