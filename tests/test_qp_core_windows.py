"""A core level's quasiparticle root is searched about its bare level too, eps
+ <Sigma_x - v_xc>; and evGW goes on where a level has no root.

With PBE the 1s level of chlorine moves by 108 eV, twice the widest window
about eps (2 Ha), while the bare level lies within 1.2 Ha of the root. The
root was not found: G0W0 gave a satellite of Z 0.03, and evGW, which puts every
level back into G and W, stopped on NaN in its second cycle.
"""
import numpy as np
import pytest
from pyscf import dft, gto, scf

import src.SingleReference.GW.self_energy as self_energy
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW import evGW, qp_energy
from src.SingleReference.GW.evGW import EvGWNotConverged, evgw_eigenvalues
from src.Solvers.qp_equation import (PoleSum, QPNoRoot, SampledEquation,
                                     _qp_search_windows, find_qp_root)


@pytest.fixture(scope='module')
def hcl():
    mol = gto.M(atom='H 0 0 0; Cl 0 0 1.275', basis='sto-3g', verbose=0)
    mf = dft.RKS(mol, xc='pbe').density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    return mf


def test_a_bare_level_near_eps_adds_no_window():
    for eps in (-0.4, -3.0, -10.0, 100.0):
        for shift in (0.0, 0.5, -0.5):
            source = SampledEquation(None, bare=eps + shift)
            assert source.windows(eps) == _qp_search_windows(eps)
    source = SampledEquation(None, bare=-105.0)
    assert source.windows(-101.0) == [(-103.0, -99.0), (-107.0, -103.0)]


def test_no_root_names_the_windows_about_both_levels():
    def message(bare):
        with pytest.warns(QPNoRoot) as told:
            find_qp_root(SampledEquation(lambda w: 1.0, bare=bare), 0.0)
        return str(told[0].message)
    assert 'the widest [-2.000000, 2.000000] Ha.' in message(None)
    assert ('the widest [-2.000000, 2.000000] Ha and [-7.000000, -3.000000] Ha.'
            in message(-5.0))


def test_a_followed_root_is_kept_near_the_edge_of_the_widest_window():
    """Roots at -0.95, -0.5 and 1.55 Ha about eps = 0, the last one followed
    from 1.8 Ha: farther off than the edge at 2 Ha, and in no window about the
    bare level."""
    root = np.array([-0.95, 1.55, -0.5])
    weight = np.array([0.45, 0.15, 0.40])

    def slope(w):
        near = np.abs(w - root)
        if near.min() < 1e-13:
            return 1.0 / weight[near.argmin()]
        return (weight / (w - root) ** 2).sum() / (
            weight / (w - root)).sum() ** 2
    for bare in (None, -0.695):
        got = find_qp_root(
            SampledEquation(lambda w: 1.0 / (weight / (w - root)).sum(),
                            slope, tol=1e-11, bare=bare),
            0.0, follow=(1.8, None))
        assert got.followed and abs(got.w - 1.55) < 1e-9
        assert abs(got.z - 0.15) < 1e-6


def test_the_core_levels_of_chlorine_are_the_strongest_roots_of_their_poles(
        hcl, monkeypatch):
    """1s and 2s; the 2s has no quasiparticle, and its strongest root lies
    beyond the window about eps as well."""
    kept = []
    make = self_energy.SelfEnergySolver.self_energy_evaluator

    def keep(self, *args, **kw):
        kept.append(make(self, *args, **kw))
        return kept[-1]
    monkeypatch.setattr(self_energy.SelfEnergySolver, 'self_energy_evaluator',
                        keep)
    static = qp_energy._static_correction(hcl, hcl.mol, None, None, 'alpha',
                                          False)
    for p in (0, 1):
        kept.clear()
        got = qp_energy.calc_qp_energy(hcl, state=[p], mode='casida',
                                       n_workers=1)[p]['GW']
        bare = hcl.mo_energy[p] + static[p]
        exact = find_qp_root(PoleSum(*kept[-1].poles(), bare), bare)
        assert abs(got - exact.w * HARTREE_TO_EV) < 0.05
        assert abs(static[p]) > 0.5


def test_evgw_converges_with_a_core_level_that_moves_far(hcl):
    eps, info = evgw_eigenvalues(hcl, mode='casida')
    assert info['converged'] and np.isfinite(eps).all()
    assert info['held'].size == 0


def planted(monkeypatch, mf, rootless, gain=0.5):
    """evGW's step replaced by a linear map with the fixed point eps0 - 0.1 Ha
    (every orbital) and the matrix `gain`, or that number times one;
    rootless(cycle): flat indices without a root. Returns eps0 and the list of
    the spectra the cycles came in with."""
    eps0 = np.asarray(mf.mo_energy, float)
    calls = []

    def build(mf, mol, screening, **kw):
        def step(eps):
            calls.append(np.array(eps).ravel())
            target = eps0 - 0.1
            off = np.asarray(eps).reshape(eps0.shape) - target
            out = target + (gain * off if np.ndim(gain) == 0 else gain @ off)
            out.ravel()[list(rootless(len(calls)))] = np.nan
            return out
        return step
    monkeypatch.setattr(qp_energy, 'casida_evgw_step', build)
    return eps0, calls


def test_a_level_without_a_root_stays_and_is_named(hcl, monkeypatch):
    """Its first cycle gives it a value, the later ones none: it stays at that
    value, and the others converge."""
    eps0, _ = planted(monkeypatch, hcl, lambda k: [0] if k > 1 else [])
    flags = []
    with collecting(flags), pytest.warns(evGW.EvGWLevelHeld,
                                         match='orbital 0 at'):
        eps, info = evgw_eigenvalues(hcl, mode='casida', numerics=Numerics(
            evgw={'diis_size': 0}))
    assert info['converged'] and info['held'].tolist() == [0]
    assert abs(eps[0] - (eps0[0] - 0.05)) < 1e-12
    assert np.abs(eps[1:] - (eps0[1:] - 0.1)).max() < 1e-4
    assert [f['flag'] for f in flags] == ['evgw_level_held']


def test_the_extrapolation_leaves_a_held_level_where_it_is(hcl, monkeypatch):
    """With evGW's DIIS and levels that move each other: held from the fifth
    cycle on, the level enters every later one with the same energy."""
    n = hcl.mo_energy.size
    gain = np.random.default_rng(0).uniform(-0.25, 0.25, (n, n))
    _, calls = planted(monkeypatch, hcl, lambda k: [0] if k > 4 else [], gain)
    with pytest.warns(evGW.EvGWLevelHeld):
        eps, info = evgw_eigenvalues(hcl, mode='casida')
    came = [c[0] for c in calls[4:]]
    assert len(came) > 2 and set(came) == {came[0]} and eps[0] == came[0]
    assert abs(calls[4][0] - calls[3][0]) > 1e-6, 'the level still moved'


def test_a_level_that_finds_its_root_again_is_not_named(hcl, monkeypatch):
    """Also the HOMO, which decides convergence: the loop goes on."""
    homo = hcl.mol.nelectron // 2 - 1
    eps0, calls = planted(monkeypatch, hcl,
                          lambda k: [0, homo, homo + 1] if k == 1 else [])
    eps, info = evgw_eigenvalues(hcl, mode='casida')
    assert info['converged'] and info['held'].size == 0 and len(calls) > 2
    assert np.abs(eps - (eps0 - 0.1)).max() < 1e-4


def test_a_homo_without_a_root_is_no_convergence(hcl, monkeypatch):
    homo = hcl.mol.nelectron // 2 - 1
    eps0, calls = planted(monkeypatch, hcl, lambda k: [homo])
    with pytest.warns(EvGWNotConverged, match='has no root'):
        eps, info = evgw_eigenvalues(hcl, mode='casida')
    assert not info['converged'] and info['held'].tolist() == [homo]
    others = np.arange(eps.size) != homo
    assert np.abs(eps[others] - (eps0[others] - 0.1)).max() < 1e-4


def test_a_held_level_is_reported_as_nan(monkeypatch):
    """On an unrestricted reference, by channel, a frozen level not among
    them."""
    mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol).density_fit().run()
    n = mol.nao
    planted(monkeypatch, mf, lambda k: [n + 1])
    with pytest.warns(evGW.EvGWLevelHeld, match=r'orbital 1 \(beta\)'):
        out = qp_energy.calc_qp_energy(mf, state=[0, 1], mode='casida',
                                       self_consistency='evGW',
                                       spin_channel='beta')
    assert np.isnan(out[1]['GW']) and np.isfinite(out[0]['GW'])
    with pytest.warns(evGW.EvGWLevelHeld):
        out = qp_energy.calc_qp_energy(mf, state=[0, 1], mode='casida',
                                       self_consistency='evGW')
    assert np.isfinite([out[p]['GW'] for p in (0, 1)]).all()
