"""An excited state below the ground state it stands on.

Past a crossing with the ground state (S1/S0) the followed excitation energy
Omega turns negative, and the single-reference ground state is no longer the
lowest: in the Tamm-Dancoff approximation, and in STEOM, nothing refuses
there. A single evaluation keeps its energy and is flagged
'reference_crossed' (`gradients.surface.evaluate`); a walk ends at the first
geometry where the followed Omega is below zero (`ReferenceCrossed`), its
status naming it and its record keeping the geometry and Omega there, and no
step below zero is accepted. A triplet walk below zero goes on to its
minimum instead (`TripletBelowReference`): a triplet below the closed-shell
ground state is a state of the molecule (a carbene, ozone); the walk is
flagged 'triplet_below_reference' and records the lowest Omega and its
geometry. A toy surface stands in for the excited state: a harmonic bond
whose Omega falls through zero before its minimum, its spin `spin`.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.numerics import Numerics
from src.gradients.surface import PotentialEnergySurface, evaluate
from src.properties.optimize import optimize, optimize_geometric

#: Bohr: the bond at the start and at the toy's minimum.
R_START, R_E = 1.2, 1.6
#: Bohr: where the toy's Omega crosses zero, between the start and the minimum.
R_CROSS = 1.4


class CrossingToy(PotentialEnergySurface):
    """E = k (r - r_e)^2 / 2 in the bond of a diatomic, with the excitation
    energy Omega = slope (r_cross - r) in its diagnostics and the lowest root
    `lowest` below it."""

    def __init__(self, mol, k=0.4, r_cross=R_CROSS, slope=0.1, lowest=0.0,
                 spin='singlet'):
        self.mol0, self.k, self.r_cross = mol, k, r_cross
        self.slope, self.lowest, self.spin = slope, lowest, spin

    def mean_field(self, mol=None, mf=None):
        return (self.mol0 if mol is None else mol), None

    def _bond(self, mol):
        mol = self.mol0 if mol is None else mol
        d = mol.atom_coords()[1] - mol.atom_coords()[0]
        r = float(np.linalg.norm(d))
        return r, d / r

    def total_energy(self, mol=None, mf=None):
        r, _ = self._bond(mol)
        return 0.5 * self.k * (r - R_E) ** 2

    def total_gradient(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        r, u = self._bond(mol)
        grad = np.zeros((mol.natm, 3))
        grad[1] = self.k * (r - R_E) * u
        grad[0] = -grad[1]
        omega = self.slope * (self.r_cross - r)
        return grad, self.total_energy(mol), {
            'omega': omega, 'omega_lowest': omega - self.lowest}

    def refreeze(self, mol, mf=None):
        return type(self)(mol, self.k, self.r_cross, self.slope, self.lowest,
                          self.spin)

    def label(self):
        return 'crossing toy'

    def identity(self):
        return None


def h2(r):
    return gto.M(atom=f'H 0 0 0; H 0 0 {r}', unit='Bohr', basis='sto-3g',
                 verbose=0)


def bond(mol):
    return float(np.linalg.norm(mol.atom_coords()[1] - mol.atom_coords()[0]))


def test_a_single_point_below_the_ground_state_is_flagged_and_kept():
    toy = CrossingToy(h2(R_START))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _, _, d = evaluate(toy, h2(R_START))        # Omega +0.02 Ha
    assert 'reference_crossed' not in d
    with pytest.warns(RuntimeWarning, match='below the ground state'):
        g, e, d = evaluate(toy, h2(1.5))            # Omega -0.01 Ha
    assert d['reference_crossed']['omega'] == pytest.approx(-0.01)
    assert e == pytest.approx(toy.total_energy(h2(1.5)))
    # the followed root above zero, the lowest of its spin below
    low = CrossingToy(h2(R_START), lowest=0.05)
    with pytest.warns(RuntimeWarning, match='lowest root'):
        _, _, d = evaluate(low, h2(R_START))
    assert d['reference_crossed']['omega_lowest'] == pytest.approx(-0.03)


def test_an_omega_that_is_no_number_is_not_read():
    class Pair(CrossingToy):
        def total_gradient(self, mol=None, mf=None):
            g, e, _ = super().total_gradient(mol)
            return g, e, {'omega': (-0.1, -0.2)}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _, _, d = evaluate(Pair(h2(R_START)), h2(R_START))
    assert 'reference_crossed' not in d


def check_walk_ended(mol_opt, info):
    assert info['converged'] is False
    assert info['status'].startswith('ReferenceCrossed: ')
    crossed = info['reference_crossed']
    assert crossed['omega'] < 0.0
    r = np.linalg.norm(np.subtract(*np.asarray(crossed['coords'])))
    assert r > R_CROSS
    # the walk stands where it last stood above zero
    assert bond(mol_opt) <= R_CROSS
    assert all(h['omega'] is None or h['omega'] >= 0.0
               for h in info['history'])


def test_the_walk_ends_where_omega_crosses_zero():
    warnings.simplefilter('ignore')
    toy = CrossingToy(h2(R_START))
    mol_opt, info = optimize(toy, verbose=False, numerics=Numerics(
        walk={'trust': 0.3, 'max_cycle': 40}))
    check_walk_ended(mol_opt, info)


def test_the_geometric_walk_ends_where_omega_crosses_zero():
    pytest.importorskip('geometric.optimize')
    warnings.simplefilter('ignore')
    toy = CrossingToy(h2(R_START))
    mol_opt, info = optimize_geometric(toy, h2(R_START), verbose=False)
    check_walk_ended(mol_opt, info)


def test_a_walk_that_starts_below_zero_does_not_start():
    warnings.simplefilter('ignore')
    toy = CrossingToy(h2(1.5))
    _, info = optimize(toy, verbose=False)
    assert info['cycles'] == 0
    assert info['status'].startswith('ReferenceCrossed: ')
    assert info['reference_crossed']['omega'] == pytest.approx(-0.01)


class Wrapped(PotentialEnergySurface):
    """A wrapper that holds a surface (`inner`) and declares no spin."""

    def __init__(self, inner):
        self.inner, self.mol0 = inner, inner.mol0

    def mean_field(self, mol=None, mf=None):
        return self.inner.mean_field(mol, mf)

    def total_energy(self, mol=None, mf=None):
        return self.inner.total_energy(mol, mf)

    def total_gradient(self, mol=None, mf=None):
        return self.inner.total_gradient(mol, mf)

    def refreeze(self, mol, mf=None):
        return type(self)(self.inner.refreeze(mol, mf))

    def label(self):
        return 'wrapped'

    def identity(self):
        return None


def test_followed_spin_reads_through_a_wrapper():
    from src.gradients.surface import followed_spin
    assert followed_spin(CrossingToy(h2(R_START))) == 'singlet'
    triplet = CrossingToy(h2(R_START), spin='triplet')
    assert followed_spin(triplet) == 'triplet'
    assert followed_spin(Wrapped(triplet)) == 'triplet'
    assert followed_spin(object()) is None


def check_triplet_walk_went_on(mol_opt, info):
    assert info['converged'] is True
    assert 'reference_crossed' not in info
    assert bond(mol_opt) == pytest.approx(R_E, abs=1e-3)
    below = info['triplet_below_reference']
    # the lowest Omega evaluated, at or below every one in the history and
    # at or below the minimum's own (-0.02 Ha at R_E)
    assert below['omega'] <= min(h['omega'] for h in info['history']) + 1e-12
    assert below['omega'] <= 0.1 * (R_CROSS - R_E) + 1e-6
    r = np.linalg.norm(np.subtract(*np.asarray(below['coords'])))
    assert below['omega'] == pytest.approx(0.1 * (R_CROSS - r))
    assert [f['flag'] for f in info['walk_flags']].count(
        'triplet_below_reference') == 1


def test_a_triplet_walk_below_zero_goes_on_and_is_flagged():
    toy = CrossingToy(h2(R_START), spin='triplet')
    with pytest.warns(RuntimeWarning, match='below the closed-shell'):
        mol_opt, info = optimize(toy, verbose=False, numerics=Numerics(
            walk={'trust': 0.3, 'max_cycle': 40}))
    check_triplet_walk_went_on(mol_opt, info)


def test_a_triplet_geometric_walk_below_zero_goes_on_and_is_flagged():
    pytest.importorskip('geometric.optimize')
    warnings.simplefilter('ignore')
    toy = CrossingToy(h2(R_START), spin='triplet')
    mol_opt, info = optimize_geometric(toy, h2(R_START), verbose=False)
    check_triplet_walk_went_on(mol_opt, info)


def test_a_wrapped_triplet_walk_goes_on_and_a_wrapped_singlet_ends():
    warnings.simplefilter('ignore')
    walk = Numerics(walk={'trust': 0.3, 'max_cycle': 40})
    _, info = optimize(Wrapped(CrossingToy(h2(R_START), spin='triplet')),
                       verbose=False, numerics=walk)
    assert info['converged'] is True
    assert info['triplet_below_reference']['omega'] < 0.0
    mol_opt, info = optimize(Wrapped(CrossingToy(h2(R_START))),
                             verbose=False, numerics=walk)
    check_walk_ended(mol_opt, info)
    assert 'triplet_below_reference' not in info


def test_a_singlet_walk_still_ends_and_records_no_triplet_flag():
    warnings.simplefilter('ignore')
    mol_opt, info = optimize(CrossingToy(h2(R_START), spin='singlet'),
                             verbose=False, numerics=Numerics(
                                 walk={'trust': 0.3, 'max_cycle': 40}))
    check_walk_ended(mol_opt, info)
    assert 'triplet_below_reference' not in info
    assert 'triplet_below_reference' not in [
        f['flag'] for f in info.get('walk_flags') or []]


def test_a_triplet_walk_that_starts_below_zero_starts():
    warnings.simplefilter('ignore')
    toy = CrossingToy(h2(1.5), spin='triplet')
    _, info = optimize(toy, verbose=False)
    assert info['cycles'] > 0
    assert info['converged'] is True
    assert info['triplet_below_reference']['omega'] <= -0.01 + 1e-12
