"""One screened interaction for the two spins of an unrestricted reference.

OH, UHF/cc-pVDZ on the G1 grid, unless named otherwise. What is gated:
  * the static W stands on the time grid of the transitions of both spins
    (`static_screening_grid` of the two spectra), and the W(0) a space-time GW
    stage hands to a BSE, open and closed shell, on the `ntau_w` and
    `tau_target` of the settings;
  * the energies of both spins from one call are the two single-channel
    calls' numbers, in the gas phase and in a continuum, serially and over
    simulated ranks, off one polarizability in place of two;
  * the BSE action on random factors is the one with W applied to every
    vector, for a W that is not symmetric too, and reads W once;
  * a root the open-shell Davidson returned unconverged is marked in the
    record, and a converged or a dense solve carries an empty mark.
"""
import copy

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.Base.orbital_spaces import transition_range
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.BSE import unrestricted
from src.SingleReference.BSE.unrestricted import (PairSpace,
                                                  UnrestrictedBlockAction,
                                                  qp_diagonal_unrestricted,
                                                  static_screening_unrestricted,
                                                  unrestricted_bse)
from src.SingleReference.GW import space_time as gw_space_time
from src.SingleReference.GW.space_time import (separable_factors,
                                               solve_qp_diagonal_space_time,
                                               solve_qp_energy_space_time)
from src.SingleReference.LinearResponse.space_time import (
    minimax_points_for_bse, static_screening_grid, static_screening_matrix,
    static_screening_matrix_unrestricted)
from src.environments.solvent_screening import (attach_solvent_screening,
                                                detach_solvent_screening)
from tests.isdf_test_grid import g1
from tests.molecules import WATER_ROUNDED_LOW
from tests.pins import assert_same

OH = 'O 0 0 0; H 0 0 0.97'
BASIS, AUX = 'cc-pvdz', 'cc-pvdz-ri'
#: a tabulated time grid no automatic count of this file asks for
GIVEN = 34


@pytest.fixture(scope='module')
def oh():
    mol = gto.M(atom=OH, basis=BASIS, spin=1, verbose=0)
    uhf = scf.UHF(mol).density_fit(auxbasis=AUX).run(conv_tol=1e-11)
    return mol, uhf, separable_factors(uhf, mol, auxbasis=AUX, counts=g1(mol))


def spectra_of(uhf):
    return tuple(np.asarray(e, float) for e in uhf.mo_energy), tuple(uhf.nelec)


def sized(**quadrature):
    return Numerics(quadrature=quadrature)


# ------------------------------------------------------ the time grid of W(0)
def test_the_grid_covers_the_transitions_of_both_spins():
    """One spin with the smallest gap and the other with the largest span:
    the joint range is wider than either, and so is the count it asks for."""
    spectra = (np.array([-1.0, -0.3, -0.05, 3.0]),
               np.array([-20.0, -0.9, 0.9, 80.0]))
    noccs = (2, 2)
    grid = static_screening_grid(spectra, noccs)
    assert grid.ntau > max(minimax_points_for_bse(e, n)[0]
                           for e, n in zip(spectra, noccs))
    e_min, e_max = transition_range(spectra, noccs)
    assert (grid.meta['e_min'], grid.meta['e_max']) == (e_min, e_max)


def test_the_open_shell_static_screening_takes_that_grid(monkeypatch):
    """Without a grid of the caller's the matrix is built on the shared one."""
    from src.SingleReference.LinearResponse import space_time
    spectra = (np.array([-1.0, -0.3, -0.05, 3.0]),
               np.array([-20.0, -0.9, 0.9, 80.0]))
    noccs, seen = (2, 2), []

    def spy(kernel, X_mos, D, spectra, noccs, grid):
        seen.append(grid)
        return np.zeros((1, 3, 3))
    monkeypatch.setattr(space_time, 'spin_summed', spy)
    w = static_screening_matrix_unrestricted(None, None, spectra, noccs)
    np.testing.assert_array_equal(w, np.eye(3))
    want = static_screening_grid(spectra, noccs)
    assert isinstance(seen[0], TimeFrequencyGrid)
    np.testing.assert_array_equal(seen[0].tau_points, want.tau_points)


@pytest.mark.parametrize('asked', [{}, {'ntau_w': GIVEN},
                                   {'tau_target': 1e-6}],
                         ids=['default', 'count', 'target'])
def test_the_gw_stage_hands_on_the_grid_asked_for(oh, asked):
    mol, uhf, factors = oh
    spectra, noccs = spectra_of(uhf)
    extras = {}
    solve_qp_diagonal_space_time(uhf, mol, noccs, factors=factors,
                                 extras=extras, numerics=sized(**asked))
    want = static_screening_grid(spectra, noccs, ntau=asked.get('ntau_w'),
                                 **{k: v for k, v in asked.items()
                                    if k == 'tau_target'})
    assert extras['w_static_ntau'] == want.ntau
    if asked:
        assert want.ntau != static_screening_grid(spectra, noccs).ntau
    # a BSE at the mean field builds the same matrix by itself
    alone = static_screening_unrestricted(uhf, 'isdf', None, noccs,
                                          factors=factors,
                                          numerics=sized(**asked))
    assert_same(extras['w_static'], alone, quantity='root', label=str(asked))


@pytest.mark.parametrize('route', [{}, {'freq_block': 4}],
                         ids=['in core', 'blocked'])
def test_the_closed_shell_stage_too(route):
    mol = gto.M(atom=WATER_ROUNDED_LOW, basis=BASIS, verbose=0)
    rhf = scf.RHF(mol).density_fit(auxbasis=AUX).run(conv_tol=1e-11)
    nocc, eps = mol.nelectron // 2, np.asarray(rhf.mo_energy, float)
    factors = separable_factors(rhf, mol, auxbasis=AUX, counts=g1(mol))
    extras = {}
    solve_qp_diagonal_space_time(rhf, mol, nocc, factors=factors,
                                 extras=extras, numerics=sized(ntau_w=GIVEN),
                                 **route)
    assert extras['w_static_ntau'] == GIVEN
    want = static_screening_matrix(factors[0], factors[1], eps, nocc,
                                   static_screening_grid(eps, nocc, GIVEN))
    assert_same(extras['w_static'], want, quantity='root', label='W(0)')


# ------------------------------------------------------ both spins, one W
def solve(uhf, factors, channel, comm=None, states=None, timings=None):
    """(energies, extras) on this rank's own copy of the mean field and the
    factors, which a distributed solve overwrites in place."""
    mf = copy.copy(uhf)
    mf.mo_energy, mf.mo_coeff, mf.mo_occ = (
        np.array(a, float) for a in (uhf.mo_energy, uhf.mo_coeff, uhf.mo_occ))
    extras = {}
    states = (np.arange(mf.mo_energy.shape[1]) if states is None else states)
    qp = solve_qp_energy_space_time(
        mf, mf.mol, mf.nelec, states, factors=tuple(np.array(a) for a in factors),
        spin_channel=channel, extras=extras, timings=timings,
        distribute=comm is not None, comm=comm)
    return qp, extras


@pytest.mark.parametrize('size', [1, 2])
@pytest.mark.parametrize('continuum', [False, True], ids=['gas', 'water'])
def test_both_spins_are_the_two_single_calls(oh, continuum, size):
    mol, uhf, factors = oh
    if continuum:
        uhf = copy.copy(uhf)
        attach_solvent_screening(uhf, solvent='water')
        factors = separable_factors(uhf, mol, auxbasis=AUX, counts=g1(mol))
    try:
        def run(channel):
            if size == 1:
                return [solve(uhf, factors, channel)]
            return run_simulated(
                lambda comm: solve(uhf, factors, channel, comm), size)
        single = [run(channel) for channel in ('alpha', 'beta')]
        for r, (qp, extras) in enumerate(run('both')):
            assert qp.shape == (2, len(uhf.mo_energy[0]))
            for s in range(2):
                want, held = single[s][r]
                assert_same(qp[s], want, quantity='continued',
                            label=(continuum, r, s))
                assert_same(extras['w_static'], held['w_static'],
                            quantity='root', label='W(0)')
        assert np.abs(qp[0] - qp[1]).max() > 1e-3    # a doublet's two spectra
    finally:
        if continuum:
            detach_solvent_screening(uhf)


def test_one_state_of_both_spins(oh):
    _, uhf, factors = oh
    homo = uhf.nelec[1] - 1
    both = solve(uhf, factors, 'both', states=homo)[0]
    assert both.shape == (2,)
    for s, channel in enumerate(('alpha', 'beta')):
        assert_same(both[s], solve(uhf, factors, channel, states=homo)[0],
                    quantity='continued', label=channel)


def test_the_seconds_are_those_of_both_channels(oh, monkeypatch):
    _, uhf, factors = oh
    real, took = gw_space_time.finish_qp, {'t_qp_static': 1.0,
                                           't_qp_states': 2.0, 't_qp': 4.0}

    def timed(*args, **kwargs):
        out = real(*args, **kwargs)
        next(a for a in args if a is clock).update(took)
        return out
    monkeypatch.setattr(gw_space_time, 'finish_qp', timed)
    for channel, calls in (('beta', 1), ('both', 2)):
        clock = {}
        solve(uhf, factors, channel, states=np.array([2, 3]), timings=clock)
        assert {k: clock[k] for k in took} == {k: calls * v
                                               for k, v in took.items()}


def test_the_bse_diagonal_builds_the_polarizability_once(oh, monkeypatch):
    mol, uhf, factors = oh
    real, built = gw_space_time.spin_summed, []

    def spy(*args, **kwargs):
        built.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(gw_space_time, 'spin_summed', spy)
    eps, eps_mf, extras = qp_diagonal_unrestricted(uhf, mol, 'isdf', 'G0W0',
                                                   factors=factors)
    assert len(built) == 1
    assert eps.shape == eps_mf.shape and 'w_static' in extras


# ------------------------------------------------------ the dressed action
NOCC, NORB, NAUX = (3, 2), 6, 7


def random_problem(screened):
    rng = np.random.default_rng(11)
    B = rng.normal(size=(2, NAUX, NORB, NORB))
    B = B + B.transpose(0, 1, 3, 2)
    eps = np.sort(rng.normal(size=(2, NORB)), axis=1)
    W = rng.normal(size=(NAUX, NAUX)) if screened else None
    return rng, tuple(B), eps, W


@pytest.mark.parametrize('screened', [True, False], ids=['W', 'bare'])
@pytest.mark.parametrize('spin', ['conserving', 'flip_up'])
def test_the_dressed_action_is_w_on_every_vector(spin, screened):
    rng, B, eps, W = random_problem(screened)
    space = PairSpace(spin, NOCC, NORB)
    action = UnrestrictedBlockAction(space, eps, B, W, NOCC)
    w = np.eye(NAUX) if W is None else W
    z = rng.normal(size=(3, space.size))
    parts = space.split(z)

    def cut(s, kind):
        o = NOCC[s]
        return {'oo': B[s][:, :o, :o], 'ov': B[s][:, :o, o:],
                'vv': B[s][:, o:, o:]}[kind]

    def direct(so, sv, x):
        return np.einsum('Kij,KL,Lab,kjb->kia', cut(so, 'oo'), w,
                         cut(sv, 'vv'), x, optimize=True)

    def swap(left, right, x):
        return np.einsum('Kib,KL,Lja,kjb->kia', cut(left, 'ov'), w,
                         cut(right, 'ov'), x, optimize=True)
    if spin == 'conserving':
        rho = sum(np.einsum('Kjb,kjb->kK', cut(s, 'ov'), x)
                  for s, x in enumerate(parts))
        hartree = [np.einsum('Kia,kK->kia', cut(s, 'ov'), rho)
                   for s in range(2)]
        a = [hartree[s] - direct(s, s, x) for s, x in enumerate(parts)]
        b = [hartree[s] - swap(s, s, x) for s, x in enumerate(parts)]
    else:
        a = [-direct(0, 1, parts[0]), -direct(1, 0, parts[1])]
        b = [-swap(0, 1, parts[1]), -swap(1, 0, parts[0])]
    want = [np.concatenate([p.reshape(3, -1) for p in half], axis=1)
            for half in (a, b)]
    want[0] = want[0] + z * action.d
    diagonal = action.d - np.concatenate([
        np.einsum('Kii,KL,Laa->ia', cut(so, 'oo'), w, cut(sv, 'vv'),
                  optimize=True).ravel() for so, sv, _, _ in space.blocks])
    first = action(z)
    np.testing.assert_allclose(first[0], want[0], rtol=0, atol=1e-11)
    np.testing.assert_allclose(first[1], want[1], rtol=0, atol=1e-11)
    np.testing.assert_allclose(action.screened_diagonal()[0], diagonal,
                               rtol=0, atol=1e-11)
    if screened:
        # W is on the factors: no later vector reads it
        action.W = np.full_like(W, np.nan)
        again = action(z)
        np.testing.assert_array_equal(again[0], first[0])
        np.testing.assert_array_equal(again[1], first[1])


# ------------------------------------------------------ the mark in the record
def test_an_unconverged_root_is_marked_in_the_record(oh, monkeypatch):
    mol, uhf, _ = oh
    real = unrestricted.run_davidson

    def bse(solver='davidson'):
        return unrestricted_bse(uhf, mol, solver=solver, integrals='df',
                                qp=False, tda=True,
                                numerics=Numerics(bse={'nroots': 3}))[3]

    def stuck(*args, timings=None, **kwargs):
        out = real(*args, timings=timings, **kwargs)
        timings['davidson_unconverged'] = [False, True, False]
        return out
    assert bse()['davidson_flags'] == {}
    assert bse('dense')['davidson_flags'] == {}
    monkeypatch.setattr(unrestricted, 'run_davidson', stuck)
    marked = bse()['davidson_flags']
    assert marked['davidson_not_converged']['roots'] == [1]
