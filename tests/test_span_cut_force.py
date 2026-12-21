"""The force of a mean field whose span is cut at every geometry is the slope
of its energy.

A mean field solved in the canonical span of the n_kept largest overlap
eigenvectors at its own geometry (`span_confined` outside `frozen_span`: the
ground-state surface, `MeanFieldSurface`) stands on a span that turns with
the overlap. The plain W.dS force leaves that motion out; the force adds it
(`span_response_force`): the occupied-dropped Fock coupling times
dS_dk / (s_k - s_d). Water aug-cc-pVDZ cut at 1e-2 (two of 41 directions,
relative gap 0.87), where the plain force misses the finite difference by
3.3e-5 Ha/Bohr. Gated here:

  * on restricted and unrestricted Hartree-Fock, density-fitted
    Hartree-Fock and B3LYP the surface's force matches the Richardson finite
    difference to 1e-8 Ha/Bohr along a random direction;
  * the term is not there at all in the full basis, nor for a span frozen at
    another geometry, nor where the caller holds the span (a chain);
  * a cut inside a gap smaller than SPAN_RESPONSE_GAP_MIN is refused, and
    the span record carries the gap.
"""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.factorization.isdf_jk import (canonical_basis, frozen_span,
                                            span_confined)
from src.Base.numerics.numerics import Numerics
from src.gradients import mean_field_surface
from src.gradients.isdf_mean_field import mean_field_skeleton_force
from src.gradients.mean_field_surface import (MeanFieldSurface,
                                              SpanGapTooSmall,
                                              mean_field_force,
                                              span_response_force)
from tests.molecules import WATER

CUT = 1e-2
N_DROPPED = 2


def build(kind, n_kept=None):
    """A factory of `kind` solved in the canonical span of `n_kept`
    directions at each geometry (None: the full basis)."""
    def factory(mol):
        if kind == 'rhf':
            mf = scf.RHF(mol)
        elif kind == 'uhf':
            mf = scf.UHF(mol)
        elif kind == 'df':
            mf = scf.RHF(mol).density_fit(auxbasis='aug-cc-pvdz-jkfit')
        else:
            mf = dft.RKS(mol, xc='b3lyp')
            mf.grids.level = 3
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
        mf = span_confined(mf, n_kept, None if n_kept is None else CUT)
        mf.kernel()
        return mf
    return factory


@pytest.fixture(scope='module')
def water():
    return gto.M(atom=WATER, basis='aug-cc-pvdz', verbose=0)


def displaced(mol, u, h):
    return mol.set_geom_(mol.atom_coords() + h * u, unit='Bohr',
                         inplace=False)


@pytest.mark.parametrize('kind', ['rhf', 'uhf', 'df', 'b3lyp'])
def test_the_force_of_a_cut_span_is_its_slope(water, kind):
    n_kept = water.nao_nr() - N_DROPPED
    surface = MeanFieldSurface(water, build(kind, n_kept), numerics=Numerics())
    g = surface.total_gradient(water)[0]
    u = np.random.default_rng(3).standard_normal((water.natm, 3))
    u /= np.linalg.norm(u)
    d = {h: (surface.total_energy(displaced(water, u, h))
             - surface.total_energy(displaced(water, u, -h))) / (2 * h)
         for h in (5e-4, 1e-3)}
    rich = (4 * d[5e-4] - d[1e-3]) / 3
    mf = surface.mean_field(water)[1]
    plain = np.sum(mean_field_skeleton_force(mf) * u)
    assert abs(plain - rich) > 1e-5            # the motion of the span
    assert abs(np.sum(g * u) - rich) < 1e-8


def test_no_term_without_a_moving_span(water):
    full = build('rhf')(water)
    assert span_response_force(full) == (None, None)
    assert np.array_equal(mean_field_force(full),
                          mean_field_skeleton_force(full))
    n_kept = water.nao_nr() - N_DROPPED
    cut = build('rhf', n_kept)(water)
    assert span_response_force(cut)[0] is not None
    # a chain solves every geometry in its reference's span
    assert np.array_equal(mean_field_force(cut, held_span=True),
                          mean_field_skeleton_force(cut))
    # a span frozen at another geometry turns with the AO functions alone
    basis = canonical_basis(water.intor('int1e_ovlp'), CUT)
    with frozen_span(basis):
        frozen = build('rhf', n_kept)(displaced(water, np.ones((3, 3)), 0.01))
    assert frozen.span['frozen']
    assert span_response_force(frozen) == (None, None)


def test_a_cut_in_a_narrow_gap_is_refused(water, monkeypatch):
    mf = build('rhf', water.nao_nr() - N_DROPPED)(water)
    assert mf.span['gap'] == pytest.approx(
        mf.span['smallest_kept_eigenvalue']
        - mf.span['largest_dropped_eigenvalue'])
    assert 0.8 < mf.span['relative_gap'] < 0.9
    monkeypatch.setattr(mean_field_surface, 'SPAN_RESPONSE_GAP_MIN', 0.9)
    with pytest.raises(SpanGapTooSmall, match='relative gap'):
        mean_field_force(mf)
