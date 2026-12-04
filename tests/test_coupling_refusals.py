"""The derivative couplings refuse what they cannot define.

- d_0n couples the closed-shell ground state to a singlet: a triplet chain is
  refused on the chain branch as on the evaluation branch, and the chain
  branch refuses a non-differentiable environment as `analytic_coupling` does.
- The amplitude term divides by Omega_n - Omega_m: two roots closer than
  COUPLING_GAP_MIN are refused, off an evaluation and off a chain.
- The configuration term has no canonical rotation for a degenerate orbital
  pair: gamma on such a pair moves with the symmetric-gauge part A^sym alone,
  the term equal to the one without that density plus its A^sym contraction,
  for an exactly degenerate pair and for a pair split inside a coupling's
  COUPLING_DEGENERACY_TOL that `held` names. One that divides nowhere by
  zero (no RuntimeWarning, the diagonal and a degenerate pair without
  density included) gives the weights w_f and w_s bitwise as the masked
  division did.
- The configuration term's Z-vector is solved on the evaluation's own
  `Numerics`: one whose multiplier_max_iter stops it short warns
  CphfNotConverged and flags 'orbital_response_not_converged', and a
  coupling with no `Numerics` at all is refused.

Stub chains and evaluations for the first two (each refusal fires before any
electronic structure), water/cc-pVDZ DF-RHF for the last two.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.Base import numerical_flags
from src.Base.numerics.constants import (COUPLING_GAP_MIN,
                                         EXCITED_SPIN_FACTOR,
                                         ORBITAL_MULTIPLIER_DEGENERACY_TOL)
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.cphf import CphfNotConverged
from src.gradients import orbital_coupling
from src.gradients.orbital_coupling import coupling_degenerate_pairs
from src.gradients.gwbse.state_following import CasidaSolution
from src.gradients.gwbse.derivative_coupling import (analytic_coupling,
                                                     analytic_ground_coupling,
                                                     configuration_coupling,
                                                     evaluated_coupling)
from tests.reference_scf import rhf_df_jkfit
from tests.molecules import WATER

S0, S1 = ('singlet', 0), ('singlet', 1)


class Reached(Exception):
    """The stub's electronic structure was asked for: no refusal fired."""


class NotDifferentiable(Exception):
    pass


class StubChain:
    """A chain whose every step past the guards raises `Reached`."""

    def __init__(self, spin='singlet', differentiable=True, gap=None):
        self.spin, self.differentiable, self.gap = spin, differentiable, gap

    def require_differentiable_environment(self):
        if not self.differentiable:
            raise NotDifferentiable

    def mean_field(self, mol, mf):
        if self.gap is None:
            raise Reached
        return None, None

    def require_scf_quality(self, mf, where):
        return []

    def forward(self, mol, mf):
        return None, CasidaSolution(np.zeros(2), np.zeros((4, 2)),
                                    np.zeros((4, 2)), {})

    @property
    def follower(self):
        """The stub is its own follower (`ExcitedStateChain.follower`)."""
        return self

    @property
    def reverse(self):
        """The stub is its own reverse pass (`ExcitedStateChain.reverse`)."""
        return self

    def interstate_gradient_of(self, shared, solution, m, n):
        return np.zeros((3, 3)), {'gap': self.gap}


def test_a_triplet_chain_has_no_ground_state_coupling():
    with pytest.raises(ValueError, match='singlet'):
        analytic_ground_coupling(StubChain('triplet'), 0)


def test_the_ground_coupling_refuses_a_non_differentiable_environment():
    with pytest.raises(NotDifferentiable):
        analytic_ground_coupling(StubChain(differentiable=False), 0)


def test_degenerate_roots_are_refused_off_a_chain():
    with pytest.raises(RuntimeError, match='COUPLING_GAP_MIN'):
        analytic_coupling(StubChain(gap=0.1 * COUPLING_GAP_MIN), 0, 1)


class StubEvaluation:
    """Two singlet roots `gap` apart, and nothing else."""

    def __init__(self, gap):
        x = np.zeros((4, 2))
        self.interstate = {(S0, S1): (np.zeros((3, 3)), {})}
        self.root, self.target = {S0: 0, S1: 1}, {S0: S0, S1: S1}
        self.spectrum = {'singlet': (np.array([0.3, 0.3 + gap]), x, x)}
        self.mol = self.mf = None

    def require_scf_quality(self, where):
        return []


def test_degenerate_roots_are_refused_off_an_evaluation():
    with pytest.raises(RuntimeError, match='COUPLING_GAP_MIN'):
        evaluated_coupling(StubEvaluation(0.0), S0, S1)
    with pytest.raises(RuntimeError, match='COUPLING_GAP_MIN'):
        evaluated_coupling(StubEvaluation(-0.5 * COUPLING_GAP_MIN), S0, S1)


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER,
                basis='cc-pvdz', verbose=0)
    return mol, rhf_df_jkfit(mol)


@pytest.mark.parametrize('split, held', [(0.0, None), (1e-6, 'coupling')])
def test_density_on_a_degenerate_orbital_pair_moves_with_the_symmetric_gauge(
        water, split, held):
    mol, mf = water
    nocc = mol.nelectron // 2
    norb = len(mf.mo_energy)
    nvir = norb - nocc
    kept = mf.mo_energy.copy()
    try:
        # the first two virtuals made degenerate, or split inside the
        # coupling's tolerance
        mf.mo_energy = kept.copy()
        mf.mo_energy[nocc + 1] = mf.mo_energy[nocc] + split
        mask = (None if held is None
                else coupling_degenerate_pairs(mf.mo_energy))
        rng = np.random.default_rng(5)
        goo = rng.standard_normal((nocc, nocc))
        gvv = rng.standard_normal((nvir, nvir))
        without = gvv.copy()
        without[0, 1] = without[1, 0] = 0.0
        d = configuration_coupling(mol, mf, nocc, goo, gvv, Numerics(),
                                   held=mask)
        d0 = configuration_coupling(mol, mf, nocc, goo, without, Numerics(),
                                    held=mask)
        pair = np.zeros((norb, norb))
        pair[nocc, nocc + 1], pair[nocc + 1, nocc] = gvv[0, 1], gvv[1, 0]
        sym = orbital_coupling.sigma_contraction(
            mol, mf.mo_coeff, EXCITED_SPIN_FACTOR * pair, True)
        assert np.abs(sym).max() > 1e-3
        assert np.allclose(d, d0 + sym, rtol=0, atol=1e-10)
    finally:
        mf.mo_energy = kept


def test_the_configuration_term_divides_nowhere_by_zero(water, monkeypatch):
    mol, mf = water
    nocc = mol.nelectron // 2
    norb = len(mf.mo_energy)
    rng = np.random.default_rng(11)
    goo = rng.standard_normal((nocc, nocc))
    gvv = rng.standard_normal((norb - nocc, norb - nocc))
    gvv[0, 1] = gvv[1, 0] = 0.0     # no density on the degenerate pair
    weights = []

    def kept(mol, mf, nocc, w_f, w_s, numerics):
        weights.append((w_f, w_s))
        return real(mol, mf, nocc, w_f, w_s, numerics)
    real = orbital_coupling.z_vector_contraction
    monkeypatch.setattr(orbital_coupling, 'z_vector_contraction', kept)
    held = mf.mo_energy.copy()
    try:
        for eps in (held, np.r_[held[:nocc + 1], held[nocc], held[nocc + 2:]]):
            mf.mo_energy = eps
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                d = configuration_coupling(mol, mf, nocc, goo, gvv, Numerics())
            assert np.isfinite(d).all()
            # the masked division the term took before, warnings silenced
            gam = orbital_coupling._transition_weight(goo, gvv, nocc, norb)
            de = eps[None, :] - eps[:, None]
            block = np.zeros((norb, norb), bool)
            block[:nocc, :nocc] = block[nocc:, nocc:] = True
            np.fill_diagonal(block, False)
            degenerate = block & (np.abs(de)
                                  < ORBITAL_MULTIPLIER_DEGENERACY_TOL)
            with np.errstate(divide='ignore', invalid='ignore'):
                g = np.where(block, gam / np.where(degenerate, np.inf, de),
                             0.0)
            w_s = np.where(block, -g * eps[None, :] + 0.5 * gam, 0.0)
            w_f, w_s_new = weights.pop()
            assert np.array_equal(w_f, 0.5 * (g + g.T))
            assert np.array_equal(w_s_new, 0.5 * (w_s + w_s.T))
    finally:
        mf.mo_energy = held


class WaterEvaluation(StubEvaluation):
    """Two singlet roots of random amplitudes on water's mean field, held
    with `numerics`."""

    def __init__(self, mol, mf, numerics):
        nocc = mol.nelectron // 2
        n_ov = nocc * (len(mf.mo_energy) - nocc)
        rng = np.random.default_rng(7)
        x, y = rng.standard_normal((2, n_ov, 2))
        super().__init__(0.2)
        self.spectrum = {'singlet': (np.array([0.3, 0.5]), x, 0.1 * y)}
        self.interstate = {(S0, S1): (np.zeros((mol.natm, 3)), {})}
        self.mol, self.mf, self.numerics = mol, mf, numerics


def test_the_coupling_solves_its_z_vector_on_the_evaluations_numerics(water):
    mol, mf = water
    short = Numerics(scf={'multiplier_max_iter': 1})
    flags = []
    with pytest.warns(CphfNotConverged), numerical_flags.collecting(flags):
        d, _ = evaluated_coupling(WaterEvaluation(mol, mf, short), S0, S1)
    assert [f['flag'] for f in flags] == ['orbital_response_not_converged']
    assert np.isfinite(d).all()
    flags = []
    with numerical_flags.collecting(flags):
        evaluated_coupling(WaterEvaluation(mol, mf, Numerics()), S0, S1)
    assert flags == []


def test_a_coupling_without_numerics_is_refused(water):
    mol, mf = water
    with pytest.raises(TypeError, match="needs the run's Numerics"):
        evaluated_coupling(WaterEvaluation(mol, mf, None), S0, S1)
