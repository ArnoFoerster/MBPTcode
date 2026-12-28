"""A self-energy other than GWGammaInf in the scGW cycle: second-order exchange (SOX).

`SecondOrderExchange` is a complete example of a `SelfEnergyCorrection`: one method, G -> Delta.
Its self-energy is checked against the closed sum over orbitals at the mean field, and the cycle
by the equation its fixed point solves, Sigma = Sigma^GW[G] + Sigma^SOX[G]. `MoreGW`, a multiple
of Sigma^GW, has a fixed point that is as easy to check and shows what the cycle hands over.

Run: python tests/test_scgw_correction.py
"""
import os
import shutil
import sys

import numpy as np
import pytest
from pyscf import lib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.numerics import Numerics
from src.Base.utils.grids.ir_pair import IRPair
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.Base.utils.parallel.mpi_grid import is_root
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW import scgw_sigma
from src.SingleReference.GW.dyson import build_G_from_F, ir_grid_rule
from src.SingleReference.GW.scgw import _solve_qp_energy_scgw, solve_qp_energy_scgw
from src.SingleReference.GW.scgw_correction import (CorrectionBuild, ScGWVertexNotConverged,
                                                    SelfEnergyCorrection, solve_corrected_scgw)
from src.SingleReference.GW.scgw_sigma import calc_new_sigma
from src.SingleReference.GW.scgw_vertex import ScGWVertex
from src.SingleReference.GW.space_time import separable_factors
from tests.isdf_test_grid import TEST_GRID_LEVEL
from tests.scgw_vertex_systems import AUX, mean_field, mean_field_g, midgap, ri_tensor

GRID = {'beta': 100.0, 'omega_max': 14.0}
RI = {'method': 'RI', 'auxbasis': AUX, **GRID}
TIGHT = Numerics(scgw_vertex={'correction_tol': 1e-6})


class SecondOrderExchange(SelfEnergyCorrection):
    """scale times the exchange diagram of second order in v."""

    def __init__(self, scale=1.0):
        self.scale = scale

    def delta(self, G_tau, inputs):
        """sum G_mn(tau) G_kl(tau) G_ab(-tau) (pm|ak) (nb|lq), with G(-tau) = -G(beta - tau)."""
        eri = np.einsum('Ppq,Prs->pqrs', inputs.three_index, inputs.three_index, optimize=True)
        back = -inputs.ir.reflect(G_tau)
        sigma = np.empty_like(G_tau)
        for t, (g, b) in enumerate(zip(G_tau, back)):
            left = np.einsum('pmak,mn,kl,ab->pnbl', eri, g, g, b, optimize=True)
            sigma[t] = np.einsum('pnbl,nblq->pq', left, eri, optimize=True)
        return inputs.ir.to_matsubara(self.scale * sigma, 'fermion')


class MoreGW(SelfEnergyCorrection):
    """A tenth of Sigma^GW: the self-consistent solution of 1.1 Sigma^GW."""
    factor = 0.1

    def delta(self, G_tau, inputs):
        assert inputs.W0 is None and inputs.W_iw is None
        return self.factor * inputs.gw


class MoreGWWithW(MoreGW):
    needs = 'W'

    def delta(self, G_tau, inputs):
        W0 = inputs.W_iw[0] + np.eye(len(inputs.W0))
        assert np.abs(0.5 * (W0 + W0.T) - inputs.W0).max() < 1e-12
        return 0.1 * inputs.gw


class MoreGWHeld(MoreGW):
    """Held, and built on rank 0 alone."""
    rebuild = 'converged'

    def delta(self, G_tau, inputs):
        return self.factor * inputs.gw if is_root() else None


class HalfVertex(ScGWVertex):
    """Half of the static vertex, under the settings of the whole one."""

    def delta(self, G_tau, inputs):
        return 0.5 * super().delta(G_tau, inputs)


class Constant(SelfEnergyCorrection):
    """value times the unit matrix at every i.omega: a static matrix, which the cycle has no place
    for, unless it is zero."""

    def __init__(self, value=0.01):
        self.value = value

    def delta(self, G_tau, inputs):
        return np.broadcast_to(self.value * np.eye(G_tau.shape[-1]), inputs.gw.shape) + 0j


class OneFrequencyShort(SelfEnergyCorrection):
    def delta(self, G_tau, inputs):
        return np.zeros_like(inputs.gw[1:])


def orbital_sum(e, nocc, B, z):
    """Second-order exchange at orbital energies e and T = 0, on the complex energies z."""
    eri = np.einsum('Ppq,Prs->pqrs', B, B, optimize=True)
    o, v = slice(0, nocc), slice(nocc, None)
    sigma = np.zeros((len(z), len(e), len(e)), dtype=complex)
    for hole, pair in ((o, v), (v, o)):
        w = 1.0 / (z[:, None, None, None] + e[hole][None, :, None, None]
                   - e[pair][None, None, :, None] - e[pair][None, None, None, :])
        sigma -= np.einsum('paib,qbia,wiab->wpq', eri[:, pair, hole, pair],
                           eri[:, pair, hole, pair], w, optimize=True)
    return sigma


@pytest.fixture(scope='module')
def h2():
    return mean_field('h2')


@pytest.mark.parametrize('name', ['h2', 'water'])
def test_second_order_exchange_is_the_sum_over_orbitals(name):
    mf = mean_field(name)
    grids, ir, G, _ = mean_field_g(mf, 300.0)
    B = ri_tensor(mf)
    delta = CorrectionBuild(SecondOrderExchange(), grids, Numerics().scgw_vertex, 'RI', B=B)(G)[0]
    exact = orbital_sum(mf.mo_energy - midgap(mf), mf.mol.nelectron // 2, B,
                        1j * ir.iw['fermion'])
    assert np.abs(exact).max() > 1e-3
    assert np.abs(delta - exact).max() < 1e-8


def test_the_fixed_point_solves_its_equation(h2):
    """Started from Hartree-Fock, and the same energy from PBE0. The correction is 0.026 Ha."""
    out = {}
    sigma, F, mu, omega, energy = solve_corrected_scgw(
        _solve_qp_energy_scgw, h2, h2.mol, 1, SecondOrderExchange(), numerics=TIGHT, out=out, **RI)
    assert out['converged'] and abs(energy - out['e_scgw']) > 1e-2
    beta, omega_max, factor = ir_grid_rule(h2.mo_energy, 1, **GRID)
    grids = [TimeFrequencyGrid.ir(beta, omega_max, statistics=s, n_matsubara_factor=factor)
             for s in ('fermion', 'boson')]
    ir, B = IRPair(*grids), ri_tensor(h2)
    G = build_G_from_F(mu, omega, sigma, F)
    G_tau, back = ir.to_tau(G, 'fermion'), -ir.reflect(ir.to_tau(G, 'fermion'))
    eri = np.einsum('Ppq,Prs->pqrs', B, B)
    sox = np.array([np.einsum('pmak,mn,kl,ab,nblq->pq', eri, g, g, b, eri, optimize=True)
                    for g, b in zip(G_tau, back)])
    full = calc_new_sigma(G, *grids, B=B, method='RI') + ir.to_matsubara(sox, 'fermion')
    assert np.abs(full - sigma).max() < 1e-6
    assert np.abs(out['correction'] - ir.to_matsubara(sox, 'fermion')).max() < 1e-6
    pbe0 = mean_field('h2', xc='pbe0')
    other = solve_corrected_scgw(_solve_qp_energy_scgw, pbe0, pbe0.mol, 1, SecondOrderExchange(),
                                 numerics=TIGHT, **RI)
    assert abs(other[4] - energy) < 1e-6


@pytest.mark.parametrize('vertex, case', [
    (MoreGW(), {}), (MoreGWWithW(), {}), (MoreGWHeld(), {}), (MoreGW(), {'mix': 'G'}),
    (MoreGW(), {'method': 'ISDF'})], ids=['plain', 'with-w', 'held', 'mix-g', 'isdf'])
def test_the_cycle_hands_over_its_own_gw_part(h2, vertex, case):
    """Sigma = 1.1 Sigma^GW[G] at the G it defines, however the cycle runs."""
    kw, factors = {**RI, **case}, None
    if kw['method'] == 'ISDF':
        factors = separable_factors(h2, h2.mol, auxbasis=AUX, grid_accuracy=TEST_GRID_LEVEL)
    out = {}
    sigma, F, mu, omega, _ = solve_corrected_scgw(_solve_qp_energy_scgw, h2, h2.mol, 1, vertex,
                                                  numerics=TIGHT, out=out, factors=factors, **kw)
    beta, omega_max, factor = ir_grid_rule(h2.mo_energy, 1, **GRID)
    grids = [TimeFrequencyGrid.ir(beta, omega_max, statistics=s, n_matsubara_factor=factor)
             for s in ('fermion', 'boson')]
    given = dict(B=ri_tensor(h2)) if factors is None else dict(X_mo=factors[0], D=factors[1])
    gw = calc_new_sigma(build_G_from_F(mu, omega, sigma, F), *grids, method=kw['method'], **given)
    assert out['converged'] and np.abs(gw).max() > 1e-2
    assert np.abs(1.1 * gw - sigma).max() < 1e-5
    assert np.abs(out['correction'] - 0.1 * gw).max() < 1e-5


def test_the_front_door_and_the_checkpoint(h2, tmp_path):
    """The entry point takes the correction as it takes a ScGWVertex; a run from its checkpoint
    ends on the same energy, and one of another strength on its own."""
    path, out, again, half = str(tmp_path / 'sox.npz'), {}, {}, {}
    kw = dict(numerics=TIGHT, checkpoint=path, **RI)
    first = solve_qp_energy_scgw(h2, h2.mol, 1, vertex=SecondOrderExchange(), out=out,
                                 save_file=str(tmp_path / 'h2'), save_sigma=True, save_W0=True,
                                 **kw)
    saved = lib.chkfile.load(str(tmp_path / 'h2.h5'), 'scgw')
    assert saved['E_gm'] == first[3] == saved['vertex']['energies'][0]
    assert saved['sigma_mo'].shape == out['correction'].shape and 'W0_aux' in saved
    solve_qp_energy_scgw(h2, h2.mol, 1, vertex=SecondOrderExchange(), out=again, **kw)
    assert again['e_scgw'] == out['e_scgw'] and abs(again['energies'][0] - first[3]) < 1e-6
    solve_qp_energy_scgw(h2, h2.mol, 1, vertex=SecondOrderExchange(0.5), out=half, **kw)
    assert half['converged'] and abs(half['energies'][0] - first[3]) > 1e-3


def test_a_checkpoint_of_another_correction_only_starts_a_run(h2, tmp_path):
    """From the converged static vertex to half of it, a subclass with the same settings, to
    second-order exchange and back: each run ends on the energy it has without a checkpoint."""
    path, energies = str(tmp_path / 'vertex.npz'), []
    for vertex in (ScGWVertex(), HalfVertex(), SecondOrderExchange(), ScGWVertex()):
        runs = []
        for extra in ({}, {'checkpoint': path}):
            out = {}
            runs.append(solve_corrected_scgw(_solve_qp_energy_scgw, h2, h2.mol, 1, vertex,
                                             numerics=TIGHT, out=out, **RI, **extra)[4])
            assert out['converged']
        assert abs(runs[0] - runs[1]) < 1e-6
        energies.append(runs[0])
    assert abs(energies[1] - energies[0]) > 1e-5 < abs(energies[2] - energies[1])


def test_an_unnamed_correction_is_never_continued(h2, tmp_path):
    """The Delta of a held correction without a `scheme` is taken by no later run: not by one of
    the same class name with another parameter, nor by one that has got a `scheme` since."""
    def held(factor, **more):
        return type('Held', (MoreGWHeld,), {'factor': factor, **more})()

    def energy(vertex, **extra):
        out = {}
        result = solve_corrected_scgw(_solve_qp_energy_scgw, h2, h2.mol, 1, vertex, numerics=TIGHT,
                                      out=out, **RI, **extra)
        assert out['converged']
        return result[4]
    first, path = str(tmp_path / 'first.npz'), str(tmp_path / 'second.npz')
    larger, smaller = energy(held(0.1), checkpoint=first), energy(held(0.05))
    assert abs(larger - smaller) > 1e-5
    for vertex in (held(0.05), held(0.05, scheme=lambda self, settings: 'Held')):
        shutil.copy(first, path)
        assert abs(energy(vertex, checkpoint=path) - smaller) < 1e-6


def test_a_subclass_of_the_vertex_names_itself_with_the_settings():
    class Named(HalfVertex):
        def scheme(self, settings):
            return f'half {self.vertex_scheme(settings)}'
    whole, window = Numerics().scgw_vertex, Numerics(scgw_vertex={'window': 2}).scgw_vertex
    names = [ScGWVertex().scheme(whole), Named().scheme(whole), Named().scheme(window),
             Named(kernel='bare').scheme(whole)]
    assert len(set(names)) == 4 and HalfVertex().scheme(whole) is None


def test_a_correction_of_zero_is_plain_scgw(h2):
    """Rebuilt in every iteration or held: also the rounding that is left of a correction that
    vanishes by symmetry is no static part."""
    class Held(Constant):
        rebuild = 'converged'
    for vertex in (Constant(0.0), Constant(1e-13), Held(0.0)):
        out = {}
        energy = solve_corrected_scgw(_solve_qp_energy_scgw, h2, h2.mol, 1, vertex, numerics=TIGHT,
                                      out=out, **RI)[4]
        assert out['converged'] and abs(energy - out['e_scgw']) < 1e-6


def test_a_large_correction_does_not_settle_when_held(h2):
    """Why a correction is rebuilt in every iteration unless its class says otherwise: with
    second-order exchange held while scGW converges, mu swings between the band edges."""
    class Held(SecondOrderExchange):
        rebuild = 'converged'
    mus, out = [], {}

    def cycle(*args, **kw):
        result = _solve_qp_energy_scgw(*args, **kw)
        mus.append(result[2])
        return result
    with pytest.warns(ScGWVertexNotConverged):
        solve_corrected_scgw(cycle, h2, h2.mol, 1, Held(), out=out,
                             numerics=Numerics(scgw_vertex={'max_builds': 8}), **RI)
    assert not out['converged'] and len(out['energies']) == 8
    assert np.ptp(mus[-4:]) > 0.1


@pytest.mark.parametrize('needs, case', [
    (None, {}), ('W0', {}), ('W', {}), ('W', {'mix': 'G'}), ('W', {'method': 'ISDF'})],
    ids=['no-w', 'w0', 'w', 'w-mix-g', 'w-isdf'])
def test_an_iteration_builds_w_and_sigma_once(h2, tmp_path, monkeypatch, needs, case):
    """One W and one Sigma^GW per iteration, which the correction and the cycle share, also in the
    first iteration from a checkpoint. What the correction gets belongs to the G of its iteration,
    and the W0 of the .h5 to the last one."""
    kw = {**RI, **case}
    name = 'calc_new_sigma_' + kw['method'].lower()
    routine, invert = getattr(scgw_sigma, name), scgw_sigma.W_minus_I_inplace
    sigmas, screenings, given = [], [], []

    def counted_routine(G, *args, **options):
        result = routine(G, *args, **options)
        if options.get('return_all'):
            sigma, W0 = result[3], result[2][0]
        else:
            sigma, W0 = result if options.get('return_W0') else (result, None)
        sigmas.append((G.copy(), sigma.copy(), None if W0 is None else W0.copy()))
        return result

    def counted_invert(chi):
        screenings.append(len(chi))
        return invert(chi)
    monkeypatch.setattr(scgw_sigma, name, counted_routine)
    monkeypatch.setattr(scgw_sigma, 'W_minus_I_inplace', counted_invert)

    class Recorded(SelfEnergyCorrection):
        def delta(self, G_tau, inputs):
            given.append((G_tau, inputs.ir, inputs.gw.copy(), inputs.W0,
                          None if inputs.W_iw is None else inputs.W_iw[0].copy()))
            return 0.1 * inputs.gw
    Recorded.needs = needs

    def cycle(*args, **options):
        if options['held_sigma'] is not None:       # plain scGW, which comes first, is over
            for record in (sigmas, screenings, given):
                record.clear()
        return _solve_qp_energy_scgw(*args, **options)
    path, h5 = str(tmp_path / 'run.npz'), str(tmp_path / 'h2')
    factors = separable_factors(h2, h2.mol, auxbasis=AUX, grid_accuracy=TEST_GRID_LEVEL) \
        if kw['method'] == 'ISDF' else None
    for start in ('plain scGW', 'checkpoint'):
        solve_corrected_scgw(cycle, h2, h2.mol, 1, Recorded(), numerics=TIGHT, checkpoint=path,
                             save_file=h5, save_W0=True, factors=factors, **kw)
        assert len(given) == len(sigmas) == len(screenings) >= 1, start
        for (G_tau, ir, gw, W0, W_static), (G, sigma, W0_built) in zip(given, sigmas):
            at_tau = ir.to_tau(G, 'fermion')
            assert np.abs(G_tau - 0.5 * (at_tau + at_tau.transpose(0, 2, 1))).max() < 1e-12
            assert np.array_equal(gw, sigma)
            assert (W0 is None) == (needs is None) and (W_static is None) == (needs != 'W')
            if needs is not None:
                assert np.abs(W0 - W0_built).max() < 1e-10
            if needs == 'W':
                assert np.abs(W_static + np.eye(len(W0)) - W0).max() < 1e-10
        stored = lib.chkfile.load(h5 + '.h5', 'scgw')['W0_aux']
        assert np.abs(stored - sigmas[-1][2]).max() < 1e-10


def test_both_ways_to_rebuild_reach_one_fixed_point(h2):
    """The static vertex, small enough to be held, rebuilt in every iteration instead."""
    class EveryIteration(ScGWVertex):
        rebuild = 'iteration'
    energies = [solve_corrected_scgw(_solve_qp_energy_scgw, h2, h2.mol, 1, vertex,
                                     numerics=TIGHT, **RI)[4]
                for vertex in (ScGWVertex(), EveryIteration())]
    assert abs(energies[0] - energies[1]) < 1e-6


def test_what_the_cycle_cannot_take_is_refused(h2):
    def solve(vertex, **settings):
        solve_corrected_scgw(_solve_qp_energy_scgw, h2, h2.mol, 1, vertex,
                             numerics=Numerics(scgw_vertex=settings), **RI)
    with pytest.raises(ValueError, match='does not decay'):
        solve(Constant())
    with pytest.raises(ValueError, match='returned the shape'):
        solve(OneFrequencyShort())
    with pytest.raises(ValueError, match='not finite'):
        solve(Constant(np.nan))
    with pytest.raises(ValueError, match='truncates the GWGammaInf vertex'):
        solve(SecondOrderExchange(), window=2)
    with pytest.raises(TypeError, match='SelfEnergyCorrection'):
        solve('sox')


def test_ranks_give_the_serial_correction(h2):
    grids, _, G, _ = mean_field_g(h2, 50.0)
    B, settings = ri_tensor(h2), Numerics().scgw_vertex
    serial = CorrectionBuild(SecondOrderExchange(), grids, settings, 'RI', B=B)(G)[0]
    ranks = run_simulated(lambda comm: CorrectionBuild(
        SecondOrderExchange(), grids if comm.Get_rank() == 0 else None, settings, 'RI',
        B=B)(G)[0], 2)
    assert np.array_equal(ranks[0], ranks[1]) and np.abs(ranks[0] - serial).max() < 1e-12

    for vertex in (SecondOrderExchange(), MoreGWHeld()):
        def energy(comm=None):
            mf = mean_field('h2')
            out = {}
            solved = solve_corrected_scgw(_solve_qp_energy_scgw, mf, mf.mol, 1, vertex,
                                          numerics=TIGHT, out=out, **RI)
            return solved[4], out['correction']
        first, second = run_simulated(energy, 2)
        assert first[0] == second[0] and np.array_equal(first[1], second[1])
        assert abs(first[0] - energy()[0]) < 1e-8


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
