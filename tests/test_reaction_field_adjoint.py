"""Eq. (18)'s adjoints on (eps, X, D), against finite differences.

The forward pass is checked against `GW.reaction_field`'s congruence form,
which reaches the bare screening from the dressed one instead of building it:
the two are the same function of the same chi0 and must agree, or one of the
gauges is wrong. The reverse pass is checked term by term, because the four
adjoints reach the nuclei through four different chains and a single lumped
check would let one hide inside another.
"""
import os
import sys

import numpy as np
import pytest
from pyscf import df, dft, gto

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.environment_seam import attach_environment
from src.Base.factorization.sliced_factors import SlicedFactors
from src.Base.numerics.constants import FIT_CHOLESKY_BLOCK
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.environments.solvent_screening import SolventScreening, detach_solvent_screening
from src.SingleReference.GW.reaction_field import (
    bare_gauge_transform, offdiagonal_reaction_field,
    offdiagonal_reaction_field_matrix, pair_densities,
    separable_quasiparticle_shift)
from src.SingleReference.GW.space_time import separable_factors
from src.gradients.gwbse.reaction_field_adjoint import (
    offdiagonal_reaction_field_backward, offdiagonal_reaction_field_seeds,
    reaction_field_backward, reaction_field_matrix_seeds,
    reaction_field_shift, static_screening)
from src.SingleReference.LinearResponse.space_time import static_screening_grid
from tests.isdf_test_grid import g1
from tests.molecules import WATER

BASIS, AUXBASIS = 'cc-pvdz', 'cc-pvdz-ri'
STEP = 1e-4


@pytest.fixture(scope='module')
def setup():
    """The two factorizations of one molecule: X is shared, D is not."""
    mol = gto.M(atom=WATER,
                basis=BASIS, verbose=0)
    nocc = mol.nelectron // 2
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis=AUXBASIS)
    mf.conv_tol = 1e-11
    mf.kernel()
    env = SolventScreening(mol, eps=1.78)

    detach_solvent_screening(mf)
    x_mo, d_bare, _, _ = separable_factors(mf, mol, auxbasis=AUXBASIS, counts=g1(mol))
    attach_environment(mf, env)
    x_dr, d_dressed, _, _ = separable_factors(mf, mol, auxbasis=AUXBASIS, counts=g1(mol))
    detach_solvent_screening(mf)
    assert np.abs(x_dr - x_mo).max() < 1e-12, 'the fit must not see the cavity'

    eps = np.asarray(mf.mo_energy, float)
    grid = static_screening_grid(eps, nocc)
    return dict(mol=mol, mf=mf, env=env, nocc=nocc, eps=eps, x_mo=x_mo,
                d_dressed=d_dressed, d_bare=d_bare, grid=grid)


def test_the_two_factorizations_reproduce_the_congruence(setup):
    """One chi0 screened twice, or two factorizations screened once each: the
    same Delta W, since chi0 is a property of the solute and not of its gauge."""
    s = setup
    two = reaction_field_shift(s['x_mo'], s['d_dressed'], s['d_bare'], s['eps'],
                               s['nocc'], grid=s['grid'])

    auxmol = df.addons.make_auxmol(s['mol'], auxbasis=AUXBASIS)
    t = bare_gauge_transform(auxmol, s['env'])
    from src.gradients.rpa.space_time_adjoint import chi0_frequency
    chi0 = chi0_frequency(s['x_mo'], s['d_dressed'], s['eps'], s['nocc'],
                          s['grid'])[0]
    w_dressed = np.linalg.inv(np.eye(chi0.shape[0]) - chi0)
    one = separable_quasiparticle_shift(s['x_mo'], s['d_dressed'], w_dressed,
                                        t, s['nocc'])
    rel = np.abs(two - one).max() / np.abs(one).max()
    assert rel < 1e-7, f'the two Delta W constructions differ by {rel:.2e}'


def test_the_gas_phase_is_a_no_op(setup):
    """Both factors bare: Delta W is identically zero, not small."""
    s = setup
    shift = reaction_field_shift(s['x_mo'], s['d_bare'], s['d_bare'], s['eps'],
                                 s['nocc'], grid=s['grid'])
    assert np.abs(shift).max() < 1e-12


def _weights(nmo, seed=0):
    return np.asarray(np.random.default_rng(seed).normal(size=nmo), float)


def _central(f, arr, idx, step=STEP):
    original = arr[idx]
    arr[idx] = original + step
    plus = f()
    arr[idx] = original - step
    minus = f()
    arr[idx] = original
    return (plus - minus) / (2.0 * step)


@pytest.mark.parametrize('target', ['eps', 'x_mo', 'd_dressed', 'd_bare'])
def test_each_adjoint_matches_a_finite_difference(setup, target):
    """Every input the shift depends on, differentiated on its own.

    The grid is FROZEN across the displacement: it is a numerical axis chosen
    from the reference spectrum, not a function of it, and letting it move with
    eps would compare two different quadratures rather than two values of one.
    """
    s = setup
    nocc, grid = s['nocc'], s['grid']
    arrays = {k: np.array(s[k], dtype=float, copy=True)
              for k in ('eps', 'x_mo', 'd_dressed', 'd_bare')}
    w = _weights(len(s['eps']))

    def energy():
        return float(w @ reaction_field_shift(
            arrays['x_mo'], arrays['d_dressed'], arrays['d_bare'],
            arrays['eps'], nocc, grid=grid))

    analytic = dict(zip(('eps', 'x_mo', 'd_dressed', 'd_bare'),
                        reaction_field_backward(
                            w, arrays['x_mo'], arrays['d_dressed'],
                            arrays['d_bare'], arrays['eps'], nocc,
                            grid=grid)))[target]

    arr = arrays[target]
    rng = np.random.default_rng(7)
    flat = rng.choice(arr.size, size=min(6, arr.size), replace=False)
    numeric, exact = [], []
    for k in flat:
        idx = np.unravel_index(k, arr.shape)
        numeric.append(_central(energy, arr, idx))
        exact.append(analytic[idx])
    numeric, exact = np.asarray(numeric), np.asarray(exact)
    scale = max(np.abs(numeric).max(), 1e-8)
    err = np.abs(numeric - exact).max() / scale
    assert err < 1e-6, (f'{target}: analytic {np.round(exact, 9)} vs finite '
                        f'difference {np.round(numeric, 9)}, rel {err:.2e}')


def test_a_dressed_chi0_seed_rides_the_same_sweep(setup):
    """`dressed_chi0_bar` (the BSE kernel's W adjoint in a continuum) swept
    with Eq. (18)'s own is the two swept apart and added: chi0's adjoint is
    linear in its seed, so only the association moves."""
    from src.gradients.rpa.space_time_adjoint import chi0_backward
    s = setup
    w = _weights(len(s['eps']))
    rng = np.random.default_rng(11)
    naux = s['d_dressed'].shape[1]
    seed = rng.normal(size=(naux, naux))
    seed = 1e-3 * (seed + seed.T)
    args = (w, s['x_mo'], s['d_dressed'], s['d_bare'], s['eps'], s['nocc'])
    merged = reaction_field_backward(*args, grid=s['grid'],
                                     dressed_chi0_bar=seed)
    alone = reaction_field_backward(*args, grid=s['grid'])
    extra = chi0_backward(seed[None], s['x_mo'], s['d_dressed'], s['eps'],
                          s['nocc'], s['grid'])
    apart = (alone[0] + extra[0], alone[1] + extra[1], alone[2] + extra[2],
             alone[3])
    for name, a, b in zip(('eps', 'x_mo', 'd_dressed', 'd_bare'), merged,
                          apart):
        rel = np.abs(a - b).max() / np.abs(b).max()
        assert rel < 1e-12, f'{name}: merged vs apart {rel:.2e}'
    assert np.array_equal(merged[3], alone[3]), 'the bare sweep took the seed'


def test_offdiagonal_seeds_ride_the_same_sweeps(setup):
    """The quasiparticle Hamiltonian's <p|Sigma^env|q> handed to Eq. (18)'s
    reverse pass as chi0 seeds (`offdiagonal_reaction_field_seeds`) is its
    own reverse pass (`offdiagonal_reaction_field_backward`) added to Eq.
    (18)'s: chi0's adjoint is linear in its seed, so only the association
    moves. Occupied and virtual pairs both."""
    s = setup
    w = _weights(len(s['eps']))
    nocc = s['nocc']
    pairs = [(nocc - 2, nocc - 1), (nocc, nocc + 1), (nocc, nocc + 2)]
    t = np.array([0.3, -0.7, 0.2])
    args = (s['x_mo'], s['d_dressed'], s['d_bare'], s['eps'], nocc)
    terms, (dressed, bare) = offdiagonal_reaction_field_seeds(
        t, pairs, *args, grid=s['grid'])
    merged = reaction_field_backward(w, *args, grid=s['grid'],
                                     dressed_chi0_bar=dressed,
                                     bare_chi0_bar=bare)
    merged = [m + e for m, e in zip(merged, terms)]
    alone = reaction_field_backward(w, *args, grid=s['grid'])
    off = offdiagonal_reaction_field_backward(t, pairs, *args, grid=s['grid'])
    for name, a, b, c in zip(('eps', 'x_mo', 'd_dressed', 'd_bare'), merged,
                             alone, off):
        rel = np.abs(a - (b + c)).max() / np.abs(b + c).max()
        assert np.abs(c).max() > 0.0, name
        assert rel < 1e-12, f'{name}: merged vs apart {rel:.2e}'


def _every_pair(nmo, nocc):
    return [(p, q) for p in range(nmo) for q in range(p + 1, nmo)
            if (p < nocc) == (q < nocc)]


def _screenings(s):
    return tuple(static_screening(s['x_mo'], s[d], s['eps'], s['nocc'],
                                  s['grid']) for d in ('d_dressed', 'd_bare'))


def test_the_matrix_of_every_pair_is_the_pairs_elements(setup):
    """`offdiagonal_reaction_field_matrix` against
    `offdiagonal_reaction_field` on every pair of one side; nothing on the
    diagonal and nothing between the sides."""
    s = setup
    nmo, nocc = len(s['eps']), s['nocc']
    factors = (s['d_dressed'], s['d_bare'])
    screening = _screenings(s)
    m = offdiagonal_reaction_field_matrix(screening, s['x_mo'], factors, nocc)
    pairs = _every_pair(nmo, nocc)
    want = offdiagonal_reaction_field(
        screening, [pair_densities(s['x_mo'], d, pairs) for d in factors],
        pairs, nocc)
    p, q = np.array(pairs).T
    assert np.abs(want).max() > 1e-6
    assert np.abs(m[p, q] - want).max() < 1e-12
    assert np.array_equal(m, m.T)
    assert not np.diag(m).any() and not m[:nocc, nocc:].any()


def test_the_seeds_of_the_matrix_are_the_seeds_of_its_pairs(setup):
    """`reaction_field_matrix_seeds` of a symmetric adjoint h against
    `offdiagonal_reaction_field_seeds` of every pair at 2 h_pq; the diagonal
    of h and its elements between the sides are not read."""
    s = setup
    nmo, nocc = len(s['eps']), s['nocc']
    h = np.random.default_rng(5).normal(size=(nmo, nmo))
    h = h + h.T
    args = (s['x_mo'], s['d_dressed'], s['d_bare'], s['eps'], nocc)
    screening = _screenings(s)
    pairs = _every_pair(nmo, nocc)
    want, want_chi = offdiagonal_reaction_field_seeds(
        [2.0 * h[p, q] for p, q in pairs], pairs, *args, grid=s['grid'],
        screening=screening)
    got, got_chi = reaction_field_matrix_seeds(h, *args, screening)
    assert not got[0].any() and not want[0].any()
    for name, a, b in zip(('x_mo', 'd_dressed', 'd_bare', 'chi0 dressed',
                           'chi0 bare'), got[1:] + got_chi,
                          want[1:] + want_chi):
        rel = np.abs(a - b).max() / np.abs(b).max()
        assert rel < 1e-11, f'{name}: {rel:.2e}'


@pytest.mark.parametrize('ranks', [2, 3])
def test_the_matrix_and_its_seeds_on_sliced_factors(setup, ranks):
    """Both on every rank's rows of the factors are the ones of the whole
    factors, on every rank."""
    s = setup
    nmo, nocc = len(s['eps']), s['nocc']
    h = np.random.default_rng(6).normal(size=(nmo, nmo))
    h = h + h.T
    screening = _screenings(s)
    whole = (s['x_mo'], s['d_dressed'], s['d_bare'])
    m = offdiagonal_reaction_field_matrix(screening, whole[0], whole[1:], nocc)
    bars, chi = reaction_field_matrix_seeds(h, *whole, s['eps'], nocc,
                                            screening)
    npts = len(s['x_mo'])

    def rank(comm):
        x_mo, dressed, bare = (SlicedFactors.from_whole(
            (s['x_mo'], d, s['x_mo'], np.zeros((npts, 3))), comm)
            for d in (s['d_dressed'], s['d_dressed'], s['d_bare']))
        got = offdiagonal_reaction_field_matrix(screening, x_mo,
                                                (dressed, bare), nocc)
        b, c = reaction_field_matrix_seeds(h, x_mo, dressed, bare, s['eps'],
                                           nocc, screening,
                                           block=FIT_CHOLESKY_BLOCK)
        return (got,) + tuple(a.gather() for a in b[1:]) + c
    for out in run_simulated(rank, ranks):
        for a, b in zip(out, (m,) + tuple(bars[1:]) + chi):
            assert np.abs(a - b).max() < 1e-11 * np.abs(b).max()
