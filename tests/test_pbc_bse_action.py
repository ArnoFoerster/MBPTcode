"""The Bethe-Salpeter matrices at total momentum zero acting on vectors, against the matrices of `pbc_casida.build_bse_matrices`.

  * With the same factors on the points the two are one number: for a gap and for partly filled levels, singlet and triplet, A and B,
    from the integrals and from the mean field alone, whose screening is compared with it. The cells have no inversion, or
    k-points that are not their own inverse, so A and B are complex.
  * Against the Gaussian fit, with the q -> 0 head of a crystal and of a slab, they agree to the error of the points.
  * A phase of every orbital at every k changes nothing, in B neither.
  * A mesh of three k-points against its threefold supercell, with a partly filled level.
  * The eigenvectors of a quasiparticle Hamiltonian give what the mean field's orbitals give with its elements beside the levels.
  * An unstable full problem is refused by name on both routes, also for a mode that no pair of small diagonal reaches; A alone runs.
  * The full problem without time reversal between k and -k is refused, and small misses change its roots by less than themselves.
  * The fragment partition and the spectral fold on top of it.
  * No array of the size of the pairs squared is made.
"""
import copy
import dataclasses
import functools
import os
import re
import sys
import tracemalloc
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from scipy.optimize import brentq
from pyscf.pbc import df, gto, scf
from pyscf.pbc.lib.kpts_helper import conj_mapping
from pyscf.pbc.scf import addons

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import HARTREE_TO_EV, PBC_QP_CONTINUATION_SPREAD
from src.Base.numerics.numerics import Numerics
from src.Base.utils.linear_algebra.orthogonalization import real_span
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.fragments.kpoint_pairs import KPointPairs
from src.fragments.partition import FragmentPartition
from src.fragments.spectral_fold import coupling_spectrum
from src.SingleReference.LinearResponse.casida import CasidaInstability
from src.SingleReference.Periodic.pbc_bse_action import (PairAction, against_time_reversal, quasiparticle_states,
                                                         static_interaction)
from src.SingleReference.Periodic import pbc_head
from src.SingleReference.Periodic.pbc_bse_operator import CanonicalPairs, KPointBSE
from src.SingleReference.Periodic.pbc_casida import (build_bse_matrices, build_static_W_all_Q,
                                                     exchange_factors)
from src.SingleReference.Periodic.pbc_exchange_grid import GridExchange, PointExchange
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals, get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts
from src.SingleReference.Periodic.pbc_occupations import transition_layout
from src.SingleReference.Periodic.pbc_qp_hamiltonian import HamiltonianUncertain, equal_levels
from src.SingleReference.Periodic.pbc_riccati import uniform_points
from src.SingleReference.Periodic.pbc_symmetry import minus_transfer
from tests.test_pbc_fractional_bse import aluminium as smeared_aluminium
from tests.test_pbc_fractional_bse import on_paired_orbitals
from tests.test_pbc_head_one_shot import solved as crystal
from tests.test_pbc_head_one_shot import too_coarse                                      # noqa: F401 -- a fixture
from tests.test_pbc_slab_head import solved as layer

pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')
MEV = 1e3 * HARTREE_TO_EV
SPINS = ('singlet', 'triplet')


def points(per_orbital):
    return Numerics(pbc_dlin={'per_orbital': 8, 'points_per_orbital': per_orbital})


def large_fit(*atoms):
    """pyscf's default density fit misses up to 70 meV of an element in these small bases."""
    return {atom: [[l, [0.12 * 1.8 ** i, 1.0]] for l in range(4) for i in range(11)] for atom in atoms}


@functools.lru_cache(maxsize=None)
def chain(gamma=True):
    """H2 above a He chain without inversion, a gap."""
    cell = gto.M(a=np.diag([5.0, 5.0, 3.0]), atom='H 0 0 0.2; H 0.2 0 0.9; He 2.0 0.1 0; He 2.1 0 1.5', basis='gth-szv',
                 pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([1, 1, 3] if gamma else [1, 1, 4], with_gamma_point=gamma),
                  exxdiv=None).density_fit(auxbasis=large_fit('H', 'He'))
    mf.conv_tol = 1e-11
    mf.kernel()
    return mf


def with_paired_orbitals(mf):
    """mf with C(-k) = C(k)^*, which the antiresonant block of the matrix route needs."""
    d = on_paired_orbitals(mf, lambda e: np.asarray(mf.mo_occ))
    out = copy.copy(mf)
    out.mo_coeff, out.mo_energy, out.mo_occ = d.mf.mo_coeff, d.mo_energy, d.mo_occ
    return out


@functools.lru_cache(maxsize=None)
def warm_chain():
    """The chain with its levels filled at 0.15 Ha: every one of them partly."""
    mf = addons.smearing_(with_paired_orbitals(chain()), sigma=0.15, method='fermi')
    mf.mo_occ = np.asarray(mf.get_occ(mf.mo_energy))
    return mf


@functools.lru_cache(maxsize=None)
def aluminium():
    """fcc Al on 5x1x1 at 0.02 Ha, with the Fermi function of its levels."""
    return with_paired_orbitals(smeared_aluminium()[0])


SYSTEMS = {'gap': lambda: with_paired_orbitals(chain()), 'gap, no Gamma': lambda: with_paired_orbitals(chain(False)),
           'warm chain': warm_chain, 'aluminium': aluminium}


#: the comparisons of two routes on the same points do not need a converged grid
GRID = {'gap': [35, 35, 21], 'gap, no Gamma': [35, 35, 21], 'warm chain': [35, 35, 21], 'aluminium': None}


@functools.lru_cache(maxsize=None)
def on_points(name):
    interaction = static_interaction(SYSTEMS[name](), alpha=8, mesh=GRID[name])
    return dataclasses.replace(interaction, w=paired(interaction.mf, interaction.w))


def paired(mf, V):
    """V^-Q = V^Q* exactly, as `factors_of` needs it; the fit has it to 1e-10 of the largest element."""
    minus = minus_transfer(mf.cell, mf.kpts)
    return tuple(V[q] if q <= m else V[m].conj() for q, m in enumerate(minus))


def factors_of(interaction, V):
    """Integrals whose factors are those of the interaction V[Q] between the points: L^Q_P,pq = sum_mu R^Q_P,mu phi_p^* phi_q with
    R^Q = (V^Q*)^(1/2), for which (p q|r s) = sum_P L^Q_P,pq L^-Q_P,rs."""
    mf, phi, kq = interaction.mf, interaction.phi, interaction.kconserv_pair
    L = []
    for Q, v in enumerate(V):
        w, u = np.linalg.eigh(v.conj())
        root = (u * np.sqrt(np.clip(w, 0.0, None))) @ u.conj().T
        L.append(np.array([np.einsum('Pm,mp,mq->Ppq', root, phi[k].conj(), phi[kq[Q, k]], optimize=True) for k in range(len(phi))]))
    return PBCDFIntegrals(L, kq, mf.mo_energy, mf.mo_occ, mf.kpts, cell=mf.cell, mf=mf)


def columns(action, sides='AB'):
    """The matrices that an action applies."""
    one = np.eye(action.npair, dtype=complex)
    return action.full(one, 0 * one) if sides == 'AB' else (action.tamm_dancoff(one),)


def assert_equal(got, want, bar=1e-10):
    """Relative to the largest element of all of them: B is made of the same integrals as A, and smaller."""
    largest = max(np.abs(x).max() for x in want)
    for a, b in zip(got, want):
        assert np.abs(a - b).max() < bar * largest


def matrices(d, W, energies, spin):
    A, B = build_bse_matrices(d, 0, W, mo_energy=energies)
    if spin == 'triplet':
        M = exchange_factors(d, 0)[0]
        V = 2.0 / d.nkpts * M.conj().T @ M
        A, B = A - V, B - V
    return A, B


# --- the same factors -------------------------------------------------------

@pytest.mark.parametrize('spin', SPINS)
@pytest.mark.parametrize('name', SYSTEMS)
def test_from_the_mean_field_it_is_the_matrix(name, spin):
    """W, the static response of the Fermi surface included, and both blocks. The random vectors take the two halves at once."""
    interaction = on_points(name)
    mf = interaction.mf
    d = factors_of(interaction, bare_interaction(name))
    W = build_static_W_all_Q(d)
    want = matrices(d, W, mf.mo_energy, spin)
    action = KPointBSE.from_points(interaction, energies=mf.mo_energy, spin=spin).action
    assert_equal(columns(action), want)
    assert max(np.abs(x.imag).max() for x in want) > 1e-4
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(2, action.npair, 3)) + 1j * rng.normal(size=(2, action.npair, 3))
    assert_equal(action.full(X, Y), (want[0] @ X + want[1] @ Y, want[1] @ X + want[0] @ Y))
    assert_equal([action.tamm_dancoff(X)], [want[0] @ X])


@functools.lru_cache(maxsize=None)
def bare_interaction(name):
    mf = SYSTEMS[name]()
    return paired(mf, build_isdf_kpts(mf.cell, mf.mo_coeff, mf.kpts, alpha=8, mesh=GRID[name])[1])


@pytest.mark.parametrize('spin', SPINS)
@pytest.mark.parametrize('name', ['gap', 'aluminium'])
def test_from_the_integrals_it_is_the_matrix_of_the_fitted_factors(name, spin):
    mf = SYSTEMS[name]()
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    W, numerics = build_static_W_all_Q(d), points(3)
    operator = KPointBSE.from_integrals(d, energies=mf.mo_energy, spin=spin, screening=W, matrix_free=True, numerics=numerics)
    grid = GridExchange(d, W, mf.mo_coeff, uniform_points(mf.cell, 0.4), numerics.pbc_dlin)
    assert max(grid.fit_error) > 1e-6                       # few points: the factors themselves differ
    fitted = PBCDFIntegrals(grid.fitted_factors(), d.kconserv_pair, d.mo_energy, d.mo_occ, d.kpts, cell=d.cell)
    assert_equal(columns(operator.action), matrices(fitted, W, mf.mo_energy, spin))


# --- against the Gaussian fit, and the head ---------------------------------

@pytest.mark.parametrize('system', ['aluminium', 'warm chain', 'crystal', 'slab'])
def test_against_the_fitted_integrals(system):
    """The crystal and the slab with the head of W. The slab has another kernel in the exchange than in W, and needs a finer
    grid here than for its integrals."""
    kernel, head, mesh = None, False, None
    if system in ('aluminium', 'warm chain'):
        mf = SYSTEMS[system]()
        d = PBCDFIntegrals.from_scf(mf.cell, mf)
    elif system == 'slab':
        mf, kernel, d = layer('normal')
        head, mesh = True, [31, 31, 121]
    else:
        mf, head = copy.copy(crystal('three in a row')[0]), True
        mf.with_df = df.GDF(mf.cell, mf.kpts)
        mf.with_df.auxbasis = large_fit('C')
        d = PBCDFIntegrals.from_scf(mf.cell, mf)
    interaction = static_interaction(mf, alpha=14, coulG_fn=kernel, head=head, mesh=mesh)
    for spin in SPINS:
        dense = KPointBSE.from_integrals(d, spin=spin, head=head)
        fit = KPointBSE.from_integrals(d, spin=spin, head=head, matrix_free=True, numerics=points(20))
        free = KPointBSE.from_points(interaction, spin=spin)
        np.testing.assert_allclose(free.eps, dense.eps, atol=1e-7)
        one = np.eye(dense.dim, dtype=complex)
        off = [np.abs(x.apply(one) - dense.dense).max() * MEV for x in (fit, free)]
        print(f'{system}, {spin}: {dense.dim} pairs, largest element off by {off[0]:.4f} meV (fit) and {off[1]:.3f} meV (points); '
              f'head {interaction.head or 0.0:.5f} Ha')
        assert off[0] < 1.0 and off[1] < 20.0


def test_a_mesh_too_coarse_for_the_head_is_refused(too_coarse):
    """As in the other routes: the constant would stand on the whole diagonal."""
    mf = crystal('three in a row')[0]
    static_interaction(mf, alpha=8, head=True)
    too_coarse(pbc_head)
    with pytest.raises(RuntimeError, match='too coarse'):
        static_interaction(mf, alpha=8, head=True)
    static_interaction(mf, alpha=8)


def test_the_zero_transfer_is_replaced_as_a_whole():
    interaction = on_points('aluminium')
    mf = interaction.mf
    flags = []
    with collecting(flags):
        KPointBSE.from_points(interaction)
    assert 'pbc_bse_no_head' in [entry['flag'] for entry in flags]
    rng = np.random.default_rng(0)
    w = rng.normal(size=interaction.w[0].shape)
    w, h = 1e-3 * (w + w.T), 0.013
    flags = []
    with collecting(flags):
        operator = KPointBSE.from_points(interaction.with_zero_transfer(w, h), energies=mf.mo_energy, spin='triplet')
    assert flags == []
    was = KPointBSE.from_points(interaction, energies=mf.mo_energy, spin='triplet')
    pairs = transition_layout(SimpleNamespace(nkpts=5, mo_energy=mf.mo_energy, mo_occ=mf.mo_occ), np.arange(5))[0]
    change, first = np.zeros((was.dim,) * 2, dtype=complex), 0
    for k, (i, a, weight, _) in enumerate(pairs):            # w^0 joins equal k alone
        s, phi, at = np.sqrt(weight / 2), interaction.phi[k], slice(first, first + len(i))
        electrons, holes = (np.einsum('mp,mq->pqm', phi[:, x].conj(), phi[:, x]) for x in (a, i))
        direct = np.einsum('xym,mn,yxn->xy', electrons, w - interaction.w[0], holes, optimize=True)
        change[at, at] = -s[:, None] * direct * s / len(pairs) - np.diag(h * s ** 2)
        first += len(i)
    one = np.eye(was.dim, dtype=complex)
    assert np.abs(operator.apply(one) - was.apply(one) - change).max() < 1e-12


# --- gauge, folding, orbitals -----------------------------------------------

@pytest.mark.parametrize('name', SYSTEMS)
def test_phases_of_the_orbitals_change_nothing(name):
    interaction = on_points(name)
    mf = interaction.mf
    phase = np.exp(2j * np.pi * np.random.default_rng(4).random(np.shape(mf.mo_energy)))
    turned = copy.copy(mf)
    turned.mo_coeff = np.asarray(mf.mo_coeff) * phase[:, None]
    got, want = (KPointBSE.from_points(interaction, states=x, energies=mf.mo_energy).action for x in (turned, mf))
    pairs = transition_layout(SimpleNamespace(nkpts=len(phase), mo_energy=mf.mo_energy, mo_occ=mf.mo_occ), np.arange(len(phase)))[0]
    p = np.concatenate([phase[k][i] * phase[k][a].conj() for k, (i, a, _, _) in enumerate(pairs)])
    assert_equal(columns(got), [p[:, None] * x * p.conj() for x in columns(want)], 1e-9)


def test_a_mesh_folds_onto_its_supercell():
    """Every excitation of the mesh at zero momentum is one of the supercell. Both blocks, by the positive roots of the pencil."""
    def cell(n):
        return gto.M(atom=[(x, (d, 0, 2.4 * i + z)) for i in range(n) for x, d, z in (('H', 0, 0), ('H', 0.3, 1.0))],
                     a=np.diag([3.0, 3.0, 2.4 * n]), basis='gth-szv', pseudo='gth-pade', verbose=0)

    def roots(n, mesh):
        c = cell(n)
        mf = scf.KRHF(c, c.make_kpts(mesh), exxdiv=None).density_fit()
        mf.conv_tol = 1e-11
        mf.kernel()
        mf = addons.smearing_(mf, sigma=0.2, method='fermi')
        mf.mo_occ = np.asarray(mf.get_occ(mf.mo_energy))
        assert ((np.asarray(mf.mo_occ) > 0.05) & (np.asarray(mf.mo_occ) < 1.95)).all()
        action = KPointBSE.from_points(static_interaction(mf, alpha=16 if n == 1 else 8), energies=mf.mo_energy).action
        A, B = columns(action)
        return np.sort_complex(np.linalg.eigvals(np.block([[A, B], [-B, -A]]))), np.linalg.eigvalsh(A)

    for small, large in zip(roots(1, [1, 1, 3]), roots(3, [1, 1, 1])):
        off = max(np.abs(large - x).min() for x in small) * MEV
        print(f'folding: {len(small)} of {len(large)} roots, off by at most {off:.4f} meV')
        assert len(small) < len(large) and off < 0.5


def fake_hamiltonian(mf, size, mix):
    """A quasiparticle Hamiltonian: the levels of mf plus a Hermitian matrix that time reversal leaves unchanged."""
    e = np.asarray(mf.mo_energy)
    nk, n = e.shape
    rng, minus = np.random.default_rng(2), conj_mapping(mf.cell, mf.kpts)
    x = rng.normal(size=(nk, n, n)) + 1j * rng.normal(size=(nk, n, n))
    x = size * (x + x.conj().swapaxes(1, 2))
    x = 0.5 * (x + x[minus].conj())
    if not mix:
        filled = np.asarray(mf.mo_occ) > 1.0
        x = x * (filled[:, :, None] == filled[:, None, :])
    mu = 0.1
    return SimpleNamespace(matrix=x + np.array([np.diag(y - mu) for y in e]), mu=mu, mo_coeff=np.asarray(mf.mo_coeff),
                           continuation=np.zeros(e.shape))


def test_the_orbitals_of_the_quasiparticle_hamiltonian():
    """H without elements between filled and empty levels: the eigenvalues are those of the mean field's pairs with
    delta_ij H_ab - delta_ab H_ij in the place of the level differences."""
    interaction = on_points('gap')
    mf = interaction.mf
    h = fake_hamiltonian(mf, 0.01, mix=False)
    states = quasiparticle_states(mf, h)
    assert np.array_equal(states.mo_occ, mf.mo_occ)
    in_its_own = KPointBSE.from_points(interaction, states=states)
    one = np.eye(in_its_own.dim, dtype=complex)
    plain = KPointBSE.from_points(interaction, energies=mf.mo_energy).apply(one)
    pairs = transition_layout(SimpleNamespace(nkpts=3, mo_energy=mf.mo_energy, mo_occ=mf.mo_occ), np.arange(3))[0]
    first = 0
    for k, (i, a, _, gap) in enumerate(pairs):
        H, at = h.matrix[k], slice(first, first + len(i))
        plain[at, at] += (i[:, None] == i) * H[np.ix_(a, a)] - (a[:, None] == a) * H[np.ix_(i, i)].T - np.diag(gap)
        first += len(i)
    got, want = np.linalg.eigvalsh(in_its_own.apply(one)), np.linalg.eigvalsh(plain)
    assert np.abs(got - want).max() < 1e-10
    without = np.linalg.eigvalsh(KPointBSE.from_points(interaction, energies=mf.mo_energy).apply(one))
    assert np.abs(without - want).max() > 1e-3


def test_the_occupations_of_the_quasiparticles():
    mf = aluminium()
    states = quasiparticle_states(mf, fake_hamiltonian(mf, 0.02, mix=True))
    f = np.asarray(states.mo_occ)
    assert abs(f.sum() - np.asarray(mf.mo_occ).sum()) < 1e-9 and np.abs(f - mf.mo_occ).max() > 1e-2
    x = np.log(2.0 / f - 1.0) * 0.02 - states.mo_energy
    assert np.ptp(x[(f > 1e-6) & (f < 2 - 1e-6)]) < 1e-8
    minus = conj_mapping(mf.cell, mf.kpts)
    assert np.array_equal(states.mo_coeff[minus[1]], states.mo_coeff[1].conj())
    operator = KPointBSE.from_points(on_points('aluminium'), states=states)
    A = operator.apply(np.eye(operator.dim, dtype=complex))
    assert np.abs(A - A.conj().T).max() < 1e-12
    gapped = chain()
    h = fake_hamiltonian(gapped, 0.01, mix=True)
    h.matrix[0] += 5.0 * np.eye(len(h.matrix[0]))
    with pytest.raises(ValueError, match='no gap'):
        quasiparticle_states(gapped, h)
    foreign = copy.copy(mf)
    foreign.mo_coeff = 1.1 * np.asarray(mf.mo_coeff)
    with pytest.raises(ValueError, match='orthonormal combinations'):
        KPointBSE.from_points(on_points('aluminium'), states=foreign)


# --- stability ----------------------------------------------------------------

@pytest.mark.parametrize('name, factor, which', [('gap', 3.0, 'A + B'), ('aluminium', 40.0, 'A + B'), ('aluminium', None, 'A - B')])
def test_an_unstable_full_problem_is_refused_and_tamm_dancoff_runs(name, factor, which):
    """W several times too strong, or with the wrong sign, which leaves A + B positive and A - B not. The factor for the latter lies midway
    between those at which the two lose their lowest eigenvalue, and these depend on W."""
    interaction = on_points(name)
    mf = interaction.mf
    if factor is None:
        def halves(x):
            w = tuple(x * v for v in interaction.w)
            A, B = columns(KPointBSE.from_points(dataclasses.replace(interaction, w=w), energies=mf.mo_energy, spin='triplet').action)
            return A + B, A - B

        ends = []
        for one, two in zip(halves(-1.0), halves(-2.0)):                          # A and B are linear in W
            ends.append(brentq(lambda x: np.linalg.eigvalsh(one - (x + 1.0) * (two - one))[0], -60.0, 0.0))
        factor = 0.5 * sum(ends)
        print(f'A + B is positive down to {ends[0]:.3f} times W, A - B down to {ends[1]:.3f}')
        assert ends[0] < ends[1]
    strong = dataclasses.replace(interaction, w=tuple(factor * w for w in interaction.w))
    action = KPointBSE.from_points(strong, energies=mf.mo_energy, spin='triplet').action
    A, B = columns(action)
    plus, minus = (np.linalg.eigvalsh(A + s * B)[0] for s in (1, -1))
    assert (plus if which == 'A + B' else minus) < 0.0 and (which == 'A + B' or plus > 0.0)
    with pytest.raises(CasidaInstability, match=f'{re.escape(which)} is not positive definite'):
        KPointBSE.from_points(strong, energies=mf.mo_energy, spin='triplet', tda=False)
    A, B = columns(KPointBSE.from_points(interaction, energies=mf.mo_energy).action)
    stable = min(np.linalg.eigvalsh(A + s * B)[0] for s in (1, -1)) > 0.0
    assert stable or name == 'aluminium'
    if stable:
        assert KPointBSE.from_points(interaction, energies=mf.mo_energy, tda=False).dim == 2 * len(A)


@pytest.mark.parametrize('matrix_free', [False, True])
def test_the_integrals_refuse_it_too(matrix_free):
    mf = with_paired_orbitals(chain())
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    W = [3.0 * w for w in build_static_W_all_Q(d)]
    options = dict(screening=W, spin='triplet', matrix_free=matrix_free, numerics=points(8))
    with pytest.raises(CasidaInstability, match='not positive definite'):
        KPointBSE.from_integrals(d, tda=False, **options)
    KPointBSE.from_integrals(d, **options)


def test_an_unstable_mode_that_no_low_pair_reaches_is_found():
    """Two blocks without an element between them, as pairs of two symmetries. The lowest pairs, and all of the smallest diagonal, are
    in the stable one; the other has one collective mode below zero."""
    n, dark = 400, 150
    diagonal = np.concatenate([np.linspace(0.2, 0.6, n - dark), np.linspace(1.0, 1.5, dark)])
    mode = np.random.default_rng(1).normal(size=dark)
    K = np.diag(diagonal).astype(complex)
    K[-dark:, -dark:] -= 1.6 * np.outer(mode, mode) / (mode @ mode)
    assert np.sum(np.linalg.eigvalsh(K) < 0.0) == 1 and np.linalg.eigvalsh(K[:-dark, :-dark])[0] > 0.1
    action = PairAction.__new__(PairAction)
    action.npair, action.diagonal = n, diagonal
    for unstable, name in ((1.0, 'A + B'), (-1.0, 'A - B')):
        action._act = lambda X, Y, sign: [(K if sign == unstable else np.diag(diagonal)) @ X]
        with pytest.raises(CasidaInstability, match=f'{re.escape(name)} is not positive definite'):
            action.refuse_unstable()
    action._act = lambda X, Y, sign: [diagonal[:, None] * X]
    action.refuse_unstable()


# --- time reversal --------------------------------------------------------------

def test_the_full_problem_needs_time_reversal():
    interaction = on_points('gap')
    mf, n = interaction.mf, 2
    e = np.asarray(mf.mo_energy)
    full = functools.partial(KPointBSE.from_points, interaction, tda=False)
    small, large = np.array(e), np.array(e)
    small[1, n] += 0.5 * PBC_QP_CONTINUATION_SPREAD
    large[1, n] += 2.0 * PBC_QP_CONTINUATION_SPREAD
    full(energies=small)
    with pytest.raises(ValueError, match='energies at k and -k differ'):
        full(energies=large)
    assert np.array_equal(KPointBSE.from_points(interaction, energies=large).eps, large)
    broken = copy.copy(mf)
    broken.mo_energy = small
    with pytest.raises(ValueError, match='mean field miss it'):
        full(states=broken)
    KPointBSE.from_points(interaction, states=broken)
    w = [np.array(x) for x in interaction.w]
    w[1] = w[1] * (1.0 + 1e-4)
    with pytest.raises(ValueError, match='at -Q is not'):
        KPointBSE.from_points(dataclasses.replace(interaction, w=tuple(w)), energies=e, tda=False)
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    for matrix_free in (False, True):
        with pytest.raises(ValueError, match='energies at k and -k differ'):
            KPointBSE.from_integrals(d, energies=large, tda=False, matrix_free=matrix_free, numerics=points(8))


def test_a_check_of_time_reversal_makes_the_overlaps_once():
    """One call gives those of all k-points."""
    mf, calls = copy.copy(on_points('gap').mf), []
    whole = mf.get_ovlp

    def counted(*args, **kw):
        calls.append(1)
        return whole(*args, **kw)

    mf.get_ovlp = counted
    levels = [np.diag(e).astype(complex) for e in np.asarray(mf.mo_energy)]
    missed = against_time_reversal(mf, mf.mo_coeff, levels)
    assert len(mf.kpts) > 1 and len(calls) == 1 and np.abs(missed).max() < 1e-6


def test_all_pairs_take_the_mean_of_levels_at_k_and_minus_k():
    """On all three routes, as localized pairs do; the levels as given would move the roots of the full problem."""
    interaction = on_points('gap')
    e = np.asarray(interaction.mf.mo_energy)
    minus, noise = conj_mapping(interaction.mf.cell, interaction.mf.kpts), 3e-4 * np.random.default_rng(3).normal(size=e.shape)

    mean, d = 0.5 * (e + noise + (e + noise)[minus]), PBCDFIntegrals.from_scf(interaction.mf.cell, interaction.mf)
    for tda in (True, False):
        routes = [functools.partial(KPointBSE.from_integrals, d, tda=tda, matrix_free=x, numerics=points(8)) for x in (False, True)]
        for make in (*routes, functools.partial(KPointBSE.from_points, interaction, tda=tda)):
            if tda or make is not routes[0]:                 # the matrix of the full problem needs paired orbitals
                assert np.abs(make(energies=e + noise).eps - mean).max() < 1e-13 and make(energies=e + noise).time_reversal
                assert np.array_equal(make(energies=e).eps, e)

    def roots(energies):
        action = KPointBSE.from_points(interaction, energies=e, tda=False).action
        action.diagonal = np.concatenate([energies[k][a] - energies[k][i] for k, (i, a, _) in enumerate(pairs)])
        A, B = columns(action)
        half = np.linalg.cholesky(A - B)
        return np.sqrt(np.linalg.eigvalsh(half.conj().T @ (A + B) @ half))

    pairs = KPointBSE.from_points(interaction).pairs.transitions
    moved = np.abs(roots(e + noise) - roots(mean)).max()
    differ = np.abs(noise - noise[minus]).max()
    print(f'roots move by {moved * MEV:.2f} meV, levels at k and -k differ by up to {differ * MEV:.2f} meV')
    assert 0.0 < moved < differ


@pytest.mark.parametrize('tda', [True, False])
def test_localized_pairs_take_the_mean_of_levels_at_k_and_minus_k(tda):
    """Levels a few meV apart, as their continuation leaves them, on all three routes; the first k-point is its own inverse."""
    interaction = on_points('gap')
    mf = interaction.mf
    d, minus = PBCDFIntegrals.from_scf(mf.cell, mf), conj_mapping(mf.cell, mf.kpts)
    pairs = KPointPairs.from_mf(mf, [[0, 1], [2, 3]], floor=0.3)
    e = np.asarray(mf.mo_energy)
    levels = e + 1e-4 * np.random.default_rng(3).normal(size=e.shape)
    assert np.abs(levels - levels[minus]).max() * MEV > 3.0
    routes = [functools.partial(KPointBSE.from_integrals, d, pairs, tda=tda, matrix_free=x, numerics=points(8)) for x in (False, True)]
    for make in (*routes, functools.partial(KPointBSE.from_points, interaction, pairs, tda=tda)):
        got, want = (make(energies=x) for x in (levels, 0.5 * (levels + levels[minus])))
        one = np.eye(got.dim)
        assert np.abs(got.apply(one) - want.apply(one)).max() < 1e-12 and np.abs(got.eps - want.eps).max() < 1e-13
        assert np.array_equal(make(energies=e).eps, e)
        far = np.array(e)
        far[1, 2] += 2.0 * PBC_QP_CONTINUATION_SPREAD
        with pytest.raises(ValueError, match='energies at k and -k differ'):
            make(energies=far)


def pairs_of_a_gap(mf):
    """`KPointPairs` of a mean field that has no two fragments: the orbitals of the first k-point of (k, -k), half of each space to
    either fragment."""
    minus, S, C = conj_mapping(mf.cell, mf.kpts), mf.get_ovlp(), np.asarray(mf.mo_coeff)
    no, n = int(np.sum(np.asarray(mf.mo_occ)[0]) / 2), C.shape[2]
    turns = []
    for space in (slice(0, no), slice(no, n)):
        u = [None] * len(minus)
        for k, m in enumerate(minus):
            c = C[k][:, space]
            if m == k:
                u[k] = c.conj().T @ S[k] @ real_span(c, S[k])
            elif k < m:
                u[k], u[m] = np.eye(c.shape[1], dtype=complex), C[m][:, space].conj().T @ S[m] @ c.conj()
        turns.append(tuple(u))
    labels = [tuple(np.arange(size) % 2 for _ in minus) for size in (no, n - no)]
    return KPointPairs(tuple(C), minus, *turns, *labels)


def test_localized_pairs_in_a_set_of_equal_levels():
    """Diamond has them, with other combinations at k and -k: the mean over k and -k alone would not do."""
    mf = copy.copy(crystal('three in a row')[0])
    e = np.asarray(mf.mo_energy)
    sets = equal_levels(e)
    assert sets
    rng, C = np.random.default_rng(3), np.array(mf.mo_coeff)
    for k, at in sets:
        C[k][:, at] = C[k][:, at] @ np.linalg.qr(rng.normal(size=(len(at),) * 2) + 1j * rng.normal(size=(len(at),) * 2))[0]
    mf.mo_coeff = C
    pairs, levels = pairs_of_a_gap(mf), e + 1e-4 * rng.normal(size=e.shape)
    minus = conj_mapping(mf.cell, mf.kpts)
    assert np.abs(pairs.against_time_reversal(0.5 * (levels + levels[minus]))).max() > 1e-5
    interaction = static_interaction(mf, alpha=8)
    operator = KPointBSE.from_points(interaction, pairs, energies=levels)
    assert np.abs(pairs.against_time_reversal(operator.eps)).max() < 1e-6
    assert np.abs(operator.eps - levels).max() < 1e-3
    K = operator.apply(np.eye(operator.dim))
    assert np.abs(K - K.T).max() < 1e-9


def test_the_matrix_of_the_full_problem_needs_paired_orbitals():
    """Another phase of every orbital at every k: the matrix route refuses, the action gives the roots of paired orbitals."""
    mf = SYSTEMS['gap']()
    phase = np.exp(2j * np.pi * np.random.default_rng(4).random(np.shape(mf.mo_energy)))
    turned = copy.copy(mf)
    turned.mo_coeff = np.asarray(mf.mo_coeff) * phase[:, None]
    own, other = (PBCDFIntegrals.from_scf(x.cell, x) for x in (mf, turned))
    settings = dict(tda=False, numerics=points(20))
    with pytest.raises(ValueError, match='matrix_free=True'):
        KPointBSE.from_integrals(other, tda=False)
    without = copy.copy(own)
    without.mf = None
    with pytest.raises(ValueError, match='matrix_free=True'):
        KPointBSE.from_integrals(without, energies=mf.mo_energy, tda=False)
    KPointBSE.from_integrals(other)

    def roots(operator):
        K = operator.apply(np.eye(operator.dim, dtype=complex))
        return np.sort(np.linalg.eigvals(operator.metric[:, None] * K).real)

    want = roots(KPointBSE.from_integrals(own, tda=False))
    got = roots(KPointBSE.from_integrals(other, matrix_free=True, **settings))
    print(f'roots off by {np.abs(got - want).max() * MEV:.4f} meV')
    assert np.abs(got - want).max() * MEV < 1.0


def test_a_matrix_that_is_not_hermitian_is_refused():
    mf = SYSTEMS['gap']()
    for pairs in (CanonicalPairs(None, mf.mo_energy, mf.mo_occ), KPointPairs.from_mf(mf, [[0, 1], [2, 3]], floor=0.3)):
        a = np.diag(np.arange(1.0, pairs.n_ov + 1.0)).astype(complex)
        a[0, 1] = a[1, 0] = 0.1j
        with pytest.raises(ValueError, match='not Hermitian'):
            pairs.real_matrix(a)


# --- several ranks ----------------------------------------------------------------

def over_ranks(comm, interaction, x, tda):
    """(K x, what a failure in the action and what a refusal of the levels says) on one rank; only rank 0 has the interaction."""
    e, heard = interaction.mf.mo_energy, []
    operator = KPointBSE.from_points(interaction if comm.Get_rank() == 0 else None, energies=e, tda=tda)
    y = operator.apply(x)
    if operator.action is not None:
        def fails(*args):
            raise FloatingPointError('no such vector')
        operator.action.tamm_dancoff = operator.action.full = fails
    for call in (lambda: operator.apply(x), lambda: KPointBSE.from_points(interaction, energies=e, spin='singlet', tda=False,
                                                                       pairs='none')):
        try:
            call()
            heard.append('nothing')
        except Exception as error:                      # whatever a rank hears
            heard.append(f'{type(error).__name__}: {error}')
    return y, heard, operator.action is not None


@pytest.mark.parametrize('tda', [True, False])
def test_every_rank_gets_the_action_and_its_errors(tda):
    interaction = on_points('gap')
    alone = KPointBSE.from_points(interaction, energies=interaction.mf.mo_energy, tda=tda)
    rng = np.random.default_rng(5)
    x = rng.normal(size=(alone.dim, 2)) + 1j * rng.normal(size=(alone.dim, 2))
    ranks = run_simulated(over_ranks, 2, interaction, x, tda)
    assert [acts for *_, acts in ranks] == [True, False]
    for y, heard, _ in ranks:
        assert np.array_equal(y, ranks[0][0]) and np.abs(y - alone.apply(x)).max() < 1e-12
        assert 'no such vector' in heard[0] and heard[1] != 'nothing'


def test_a_quasiparticle_hamiltonian_that_misses_time_reversal():
    """The mean of H(k) and H(-k)^* is taken; a difference that the continuation does not explain is refused."""
    mf = on_points('gap').mf
    h = fake_hamiltonian(mf, 0.01, mix=True)
    want = quasiparticle_states(mf, h)
    rng, minus = np.random.default_rng(4), conj_mapping(mf.cell, mf.kpts)
    x = rng.normal(size=h.matrix.shape) + 1j * rng.normal(size=h.matrix.shape)
    x = 2e-4 * (x + x.conj().swapaxes(1, 2))
    odd = 0.5 * (x - x[minus].conj())                   # what time reversal turns around
    moved = SimpleNamespace(**{**vars(h), 'matrix': h.matrix + odd})
    # k = 0 is its own inverse and has an odd part of its own
    assert np.abs(odd[0]).max() > 1e-5
    got = quasiparticle_states(mf, moved)
    assert np.abs(got.mo_energy - want.mo_energy).max() < 1e-12 < np.abs(np.linalg.eigvalsh(moved.matrix) + h.mu - want.mo_energy).max()
    KPointBSE.from_points(on_points('gap'), states=got, tda=False)
    far = SimpleNamespace(**{**vars(h), 'matrix': h.matrix + 10.0 * odd})
    with pytest.raises(ValueError, match='not the complex conjugate'):
        quasiparticle_states(mf, far)
    far.continuation = np.full(np.shape(mf.mo_energy), 0.02)
    quasiparticle_states(mf, far)

    # a level without an estimate of its error explains nothing: said for its own elements, and the others are compared as before
    far.continuation[1, 0] = np.inf
    flags = []
    with collecting(flags), pytest.warns(HamiltonianUncertain, match='level 0 at k-point 1, .* The mean of the two is taken'):
        states = quasiparticle_states(mf, far)
    assert [entry['flag'] for entry in flags] == ['pbc_qp_hamiltonian'] and 'level 1 at' not in flags[0]['message']
    assert np.abs(states.mo_energy - want.mo_energy).max() < 1e-11
    # the difference holds the errors at k and -k: an estimate that is missing at one of them explains nothing at the other
    one = np.zeros(h.matrix.shape, complex)
    one[1, 0, 0], one[2, 0, 0] = 0.005, -0.005
    level = SimpleNamespace(**{**vars(h), 'matrix': h.matrix + one, 'continuation': np.zeros(np.shape(mf.mo_energy))})
    with pytest.raises(ValueError, match='not the complex conjugate'):
        quasiparticle_states(mf, level)
    level.continuation[1, 0] = np.inf
    with pytest.warns(HamiltonianUncertain, match='level 0 at k-point 1, 0.27 eV; level 0 at k-point 2, 0.27 eV'):
        quasiparticle_states(mf, level)
    far.continuation = np.zeros(np.shape(mf.mo_energy))
    far.continuation[1, 0] = np.inf
    with pytest.raises(ValueError, match='not the complex conjugate'):
        quasiparticle_states(mf, far)
    moved.continuation = np.full(np.shape(mf.mo_energy), np.inf)
    flags = []
    with collecting(flags):
        quasiparticle_states(mf, moved)
    assert flags == []                                  # a difference below the bar needs no explanation


# --- the folds ------------------------------------------------------------------

@pytest.mark.parametrize('tda', [True, False])
def test_the_partition_takes_it(tda):
    """Localized pairs, real vectors: diabats, couplings and the fold are those of the matrix that the action applies, and of the
    matrix of the integrals to the error of the points."""
    mf = chain()
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    pairs = KPointPairs.from_mf(mf, [[0, 1], [2, 3]], floor=0.3)
    dense, free = (KPointBSE.from_integrals(d, pairs, tda=tda, matrix_free=x, numerics=points(20)) for x in (False, True))
    assert dense.dense is not None and free.dense is None and free.dim == dense.dim
    omega = np.linalg.eigvalsh(dense.dense[:pairs.n_ov, :pairs.n_ov])[0] - 0.1
    applied = KPointBSE(pairs, free.eps, free.apply(np.eye(free.dim)), tda=tda)
    a, b, c = (FragmentPartition.build(x, pairs, sites={0: 1}, ct={(1, 0): 1}, omega0=omega) for x in (dense, free, applied))
    assert np.abs(b.a_eff - c.a_eff).max() < 1e-9
    off = np.abs(a.a_eff - b.a_eff).max() * MEV
    print(f'effective Hamiltonian against the matrix of the integrals: {off:.3f} meV')
    assert off < 1.0
    assert np.abs(a.sigma).max() * MEV > 1.0


@pytest.mark.parametrize('tda', [True, False])
@pytest.mark.parametrize('name', ['warm chain', 'aluminium'])
def test_the_spectral_fold_takes_partly_filled_levels(name, tda):
    """Complex vectors: A(z) of the fold against the resolvent of the matrix. The attraction is weakened where the full problem
    would not be stable."""
    interaction = on_points(name)
    if not tda:
        interaction = dataclasses.replace(interaction, w=tuple(0.2 * w for w in interaction.w))
    operator = KPointBSE.from_points(interaction, energies=interaction.mf.mo_energy, tda=tda)
    n, dim, S = operator.n_ov, operator.dim, operator.metric
    K = operator.apply(np.eye(dim, dtype=complex))
    if not tda:
        A, B = columns(operator.action)
        assert_equal([K], [np.block([[A, B], [B, A]])])
    p = np.zeros((dim, 2), dtype=complex)
    p[:n] = np.linalg.eigh(K[:n, :n] + 0.3 * np.diag(np.arange(n) % 2))[1][:, :2]
    z = np.array([0.1, 0.3]) + 0.02j
    spectrum = coupling_spectrum(operator, p, z.real, z.imag[0])
    rest = np.linalg.svd(np.eye(dim) - p @ p.conj().T * S)[0][:, :dim - 2]
    rest = rest - p @ (p.conj().T @ (S[:, None] * rest))
    for x in z:
        q = np.linalg.solve(rest.conj().T @ (K - x * np.diag(S)) @ rest, rest.conj().T @ K @ p)
        want = p.conj().T @ K @ p - p.conj().T @ K @ rest @ q
        got = spectrum.k_pp + spectrum.coupling.transform(np.array([x]))[0]
        assert np.abs(got - want).max() < 1e-7


# --- memory ---------------------------------------------------------------------

def test_no_array_of_the_pairs_squared():
    """4320 pairs on 24 points: a matrix over them would take 0.3 GB."""
    cell = gto.M(a=4.0 * np.eye(3), atom='He 0 0 0', basis='gth-szv', pseudo='gth-pade', verbose=0)
    kpts = cell.make_kpts([4, 4, 1])
    nk, no, nv, M = 16, 9, 30, 24
    rng = np.random.default_rng(0)
    phi = [rng.normal(size=(M, no + nv)) + 1j * rng.normal(size=(M, no + nv)) for _ in range(nk)]
    w = [x + x.T for x in rng.normal(size=(nk, M, M))]
    points = PointExchange(cell, kpts, get_momentum_transfer_map(cell, kpts), phi, w, 0.01)
    e = np.tile(np.arange(no + nv, dtype=float), (nk, 1))
    action = PairAction(points, w[0], e, np.where(e < no, 2.0, 0.0))
    X = rng.normal(size=(action.npair, 4)) + 0j
    tracemalloc.start()
    action.full(X, X)
    action.tamm_dancoff(X)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert action.npair == 4320
    print(f'peak {peak / 1e6:.1f} MB, a matrix {16e-6 * action.npair ** 2:.0f} MB')
    assert peak < 0.1 * 16 * action.npair ** 2


if __name__ == '__main__':
    raise SystemExit(pytest.main([os.path.abspath(__file__), '-q', '-s']))
