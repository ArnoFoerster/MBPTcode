"""The quasiparticle Hamiltonian from the self-energy at zero imaginary
frequency (`gradients.gwbse.qp_zero_frequency`, residue routes 'static' and
'linearized') and its reverse pass.

Water and formaldehyde, cc-pVDZ, PBE0 on a density-fitted mean field, the
density-fitted factor and the G1 separable factors.

  * Sigma_c(0) and M = 1 - dSigma_c/d(i.omega) are the ones of the exact sum
    over the poles of the dense RPA on the same factor, and M has no
    eigenvalue below 1;
  * the time quadrature represents 1/x and 1/x^2 on its range;
  * the levels of both Hamiltonian blocks do not change when a degenerate
    pair of orbitals is rotated into itself (N2);
  * the adjoints of the whole construction (orbital energies and factors) are
    its directional finite differences, on both factorizations;
  * 2 and 3 simulated ranks give the same energies as each other, and the
    energies and adjoints of one rank to rounding; each tau point's
    self-energy is built once;
  * on grid tiles of unequal size the self-energy built from half of the
    tile pairs is the one of all of them and of the untiled formula, and its
    reverse pass the derivative of that formula, on 1, 2 and 3 ranks;
  * the sums over the tau points are the serial ones to the bit at 1 to 8
    ranks, and no rank is sent another rank's matrices whole;
  * the total gradient of S1 and T1 is the central difference of the total
    energy, Tamm-Dancoff and full BSE, on both factorizations;
  * several states off one forward have the energies and forces of the
    chains that carry one state each, and a second reverse pass at a geometry
    gives what a first one gives;
  * a level is named by the orbital that carries it, whatever the order of
    the diagonal elements;
  * a photophysics run walks S1 to a converged minimum and its refreeze;
  * what the route cannot carry is refused by name.
"""
import json
import pickle
from dataclasses import replace

import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.constants import BOHR_TO_ANGSTROM
from src.Base.numerics.numerics import (QP_SCHEME_LINEARIZED, QP_SCHEME_STATIC,
                                        Numerics, qp_scheme_name)
from src.Base.utils.parallel.mpi_grid import contiguous_block, distributed
from src.Base.utils.parallel.simulated_comm import SimulatedComm, run_simulated
from src.SingleReference.GW import imaginary_time as it
from src.SingleReference.GW.space_time import separable_factors
from src.SingleReference.LinearResponse.space_time import (ProjRows,
                                                           grid_factor_tiles)
from src.gradients.gwbse.qp_factors import DensityFittedFactors
from src.gradients.gwbse.qp_window import mid_gap
from src.gradients.gwbse.qp_zero_frequency import (ZeroFrequencyGrid,
                                                   ZeroFrequencyHamiltonian,
                                                   zero_frequency_hamiltonian)
from src.gradients.gwbse.state_manifold import StateManifold
from src.gradients.gwbse.static_correction import qp_xc_correction_matrix
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.gradients.rpa.space_time_adjoint import self_energy_backward_tiles
from src.photophysics import cli
from tests.isdf_test_grid import g1
from tests.molecules import WATER
from tests.test_df_excited_state import factory
from tests.test_df_factorization import FORMALDEHYDE, STEP, molecule
from tests.test_df_space_time import factors_at

SCHEMES = {'static': QP_SCHEME_STATIC, 'linearized': QP_SCHEME_LINEARIZED}
RULE = Numerics(qp=QP_SCHEME_LINEARIZED).qp.ks_block
#: Ha and dimensionless: the imaginary-time and frequency quadratures against
#: the exact pole sum, elements among the orbitals within 2 Ha of mid-gap
QUADRATURE_BAR = 5e-5
#: Ha/Bohr, as the density-fitted surface's own gate
GRADIENT_BAR = 2e-6


def case(atom, kind):
    """(x_mo, d, eps, nocc, static) on one factorization."""
    mol, mf, f = factors_at(atom)
    eps = np.asarray(mf.mo_energy, float)
    static = qp_xc_correction_matrix(mf, range(len(eps)))
    if kind == 'df':
        handle, d = DensityFittedFactors(f, direct=False), None
    else:
        with distributed(None):
            handle, d, _, _ = separable_factors(
                mf, mol, auxbasis='cc-pvdz-ri', counts=g1(mol))
    return handle, d, eps, mol.nelectron // 2, static


def on_factor(handle, B):
    """The density-fitted handle with the factor B in place of its own."""
    return DensityFittedFactors(replace(handle.f, B=B), direct=False)


def grid_of(eps, nocc):
    return ZeroFrequencyGrid.build(eps, nocc, Numerics().quadrature)


def exact_pole_sum(B, eps, nocc, mu):
    """(Sigma_c(0), M) from every pole of the dense RPA on the factor B."""
    d = (eps[None, nocc:] - eps[:nocc, None]).ravel()
    root = B[:, :nocc, nocc:].reshape(len(B), -1) * np.sqrt(d)
    omega2, z = np.linalg.eigh(np.diag(d ** 2) + 4.0 * root.T @ root)
    omega = np.sqrt(omega2)
    amplitudes = np.tensordot(B, 2.0 * (root @ z) / np.sqrt(2.0 * omega),
                              axes=(0, 0))                      # (p, m, S)
    x = np.abs(eps - mu)[:, None] + omega
    sign = np.where(np.arange(len(eps)) < nocc, 1.0, -1.0)[:, None]
    sigma0 = np.einsum('pmS,mS,qmS->pq', amplitudes, sign / x, amplitudes,
                       optimize=True)
    slope = np.einsum('pmS,mS,qmS->pq', amplitudes, x ** -2.0, amplitudes,
                      optimize=True)
    return sigma0, np.eye(len(eps)) + slope


@pytest.mark.parametrize('atom', [WATER, FORMALDEHYDE],
                         ids=['water', 'formaldehyde'])
def test_the_matrices_are_the_exact_pole_sum(atom):
    handle, _, eps, nocc, static = case(atom, 'df')
    _, _, tape = zero_frequency_hamiltonian(handle, None, eps, nocc, static,
                                            'linearized', grid_of(eps, nocc),
                                            RULE)
    sigma0, m = exact_pole_sum(handle.B, eps, nocc, tape.mu)
    got0 = tape.f - np.diag(eps - tape.mu) - static
    y = tape.root[0]
    got_m = np.linalg.inv(y @ y)
    near = np.flatnonzero(np.abs(eps - tape.mu) < 2.0)
    block = np.ix_(near, near)
    e0 = np.abs(got0 - sigma0)[block].max()
    em = np.abs(got_m - m)[block].max()
    print(f'\nSigma_c(0) {e0:.2e} Ha, M {em:.2e} near the gap; all orbitals '
          f'{np.abs(got0 - sigma0).max():.2e}, {np.abs(got_m - m).max():.2e}; '
          f'lowest eigenvalue of M {np.linalg.eigvalsh(got_m)[0]:.6f}')
    assert e0 < QUADRATURE_BAR and em < QUADRATURE_BAR
    assert np.linalg.eigvalsh(got_m)[0] > 1.0 - 1e-4


def test_the_time_quadrature_represents_both_powers():
    _, _, eps, nocc, _ = case(WATER, 'df')
    first, second = grid_of(eps, nocc).laplace_errors()
    print(f'\n1/x {first:.2e}, 1/x^2 {second:.2e} (relative)')
    assert first < 1e-4 and second < 1e-3


def side_levels(eps_qp, qp_h, nocc):
    h = np.diag(eps_qp) + qp_h.h
    return np.concatenate([np.linalg.eigvalsh(h[:nocc, :nocc]),
                           np.linalg.eigvalsh(h[nocc:, nocc:])])


@pytest.mark.parametrize('scheme', SCHEMES)
def test_a_rotated_degenerate_pair_leaves_the_levels(scheme):
    handle, _, eps, nocc, static = case('N 0 0 0; N 0 0 1.1', 'df')
    p = int(np.flatnonzero(np.diff(eps[nocc:]) < 1e-7)[0]) + nocc
    eps = eps.copy()
    eps[p + 1] = eps[p]
    u = np.eye(len(eps))
    c, s = np.cos(0.6), np.sin(0.6)
    u[np.ix_([p, p + 1], [p, p + 1])] = [[c, -s], [s, c]]
    grid = grid_of(eps, nocc)
    want = side_levels(*zero_frequency_hamiltonian(
        handle, None, eps, nocc, static, scheme, grid, RULE)[:2], nocc)
    turned = on_factor(handle, np.einsum('pr,Ppq,qs->Prs', u, handle.B, u,
                                         optimize=True))
    got = side_levels(*zero_frequency_hamiltonian(
        turned, None, eps, nocc, u.T @ static @ u, scheme, grid,
        RULE)[:2], nocc)
    assert np.abs(got - want).max() < 1e-10


def functional(result, seed):
    eps_qp, qp_h = result[:2]
    return float(np.sum(seed * (np.diag(eps_qp) + qp_h.h)))


def side_seed(norb, nocc, rng):
    """A symmetric adjoint on H, zero between occupied and virtual."""
    seed = rng.normal(size=(norb, norb))
    seed = seed + seed.T
    seed[:nocc, nocc:] = 0.0
    seed[nocc:, :nocc] = 0.0
    return seed


def four_point(f, h):
    return (f(-2 * h) - 8 * f(-h) + 8 * f(h) - f(2 * h)) / (12 * h)


@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.parametrize('kind', ['df', 'isdf'])
def test_the_adjoints_are_directional_differences(kind, scheme):
    handle, d, eps, nocc, static = case(WATER, kind)
    grid = grid_of(eps, nocc)
    rng = np.random.default_rng(3)
    seed = side_seed(len(eps), nocc, rng)

    def value(x, dd, e):
        return functional(zero_frequency_hamiltonian(
            x, dd, e, nocc, static, scheme, grid, RULE), seed)
    tape = zero_frequency_hamiltonian(handle, d, eps, nocc, static, scheme,
                                      grid, RULE)[2]
    (eps_bar, x_bar, d_bar), _ = tape.backward(seed)
    de = rng.normal(size=len(eps)) * 0.1
    checks = {'eps': (four_point(lambda t: value(handle, d, eps + t * de),
                                 1e-3), eps_bar @ de)}
    if kind == 'df':
        db = rng.normal(size=handle.B.shape) * np.abs(handle.B)
        db = db + db.transpose(0, 2, 1)

        def moved(t):
            return value(on_factor(handle, handle.B + t * db), None, eps)
        checks['B'] = (four_point(moved, 1e-3), np.sum(x_bar * db))
    else:
        dx = rng.normal(size=handle.shape) * np.abs(handle)
        dd = rng.normal(size=d.shape) * np.abs(d)
        checks['X'] = (four_point(lambda t: value(handle + t * dx, d, eps),
                                  1e-3), np.sum(x_bar * dx))
        checks['D'] = (four_point(lambda t: value(handle, d + t * dd, eps),
                                  1e-3), np.sum(d_bar * dd))
    for name, (fd, analytic) in checks.items():
        print(f'\n{kind} {scheme} {name}: {analytic:.10f} against {fd:.10f}')
        assert abs(fd - analytic) < 1e-6 * max(1.0, abs(fd)), name


def untiled_self_energy(x, d, w, eps, nocc, tau):
    """(Sigma^<, Sigma^>) of one time point, X^T ((D W D^T) * G) X on the
    whole grid; analytic in every argument."""
    zt = d @ w @ d.T
    xo, xv = x[:, :nocc], x[:, nocc:]
    lesser = (xo * np.exp(eps[:nocc] * tau)) @ xo.T
    greater = (xv * np.exp(-eps[nocc:] * tau)) @ xv.T
    return x.T @ (zt * lesser) @ x, -(x.T @ (zt * greater) @ x)


@pytest.mark.parametrize('size', [1, 2, 3])
def test_half_of_the_tile_pairs_give_the_whole_self_energy(size):
    npts, nmo, nocc, naux, block = 23, 7, 3, 6, 5       # tiles 5 5 5 5 3
    tau = np.array([0.1, 0.4, 1.1, 2.5])
    rng = np.random.default_rng(11)
    x, d = rng.normal(size=(npts, nmo)), rng.normal(size=(npts, naux))
    eps = np.concatenate([-0.3 - rng.random(nocc),
                          0.3 + rng.random(nmo - nocc)])

    def symmetric(n):
        a = rng.normal(size=(len(tau), n, n))
        return a + a.transpose(0, 2, 1)
    w, a_l, a_g = symmetric(naux), symmetric(nmo), symmetric(nmo)
    dx, dd = rng.normal(size=x.shape), rng.normal(size=d.shape)
    de, dw = rng.normal(size=nmo), symmetric(naux)

    def run(comm):
        rank, n = (0, 1) if comm is None else (comm.Get_rank(), size)
        r0, r1 = contiguous_block(naux, rank, n)
        rows = ProjRows(w[:, r0:r1].copy(), naux, comm)
        tiled = grid_factor_tiles(x, d, eps, nocc, mu=0.0, comm=comm,
                                  block=block)
        sizes = [b - a for a, b in tiled.tiles.bounds]
        whole, half = ({k: (s_l, s_g) for k, s_l, s_g in
                        it.self_energy_tau_points(tiled, rows, tau, half=h)}
                       for h in (False, True))
        e_bar, x_bar, d_bar, w_bar = self_energy_backward_tiles(
            tiled, rows, tau, lambda k: (a_l[k], a_g[k]), comm)
        w_bar = np.stack([a.copy() for _, a in
                          w_bar.gather_slices(range(len(tau)))])
        return (sizes, whole, half,
                (x_bar.gather(), d_bar.gather(), e_bar, w_bar))
    if size == 1:
        with distributed(None):
            out = [run(None)]
    else:
        out = run_simulated(run, size)
    assert all(got[0] == [5, 5, 5, 5, 3] for got in out)
    seen = []
    for _, whole, half, _ in out:
        assert sorted(whole) == sorted(half)
        for k in half:
            seen.append(k)
            exact = untiled_self_energy(x, d, w[k], eps, nocc, tau[k])
            for a, b, c in zip(half[k], whole[k], exact):
                bar = 1e-12 * np.abs(c).max()
                assert np.abs(a - c).max() < bar
                assert np.abs(a - b).max() < bar
                assert np.array_equal(a, a.T)
    assert sorted(seen) == list(range(len(tau)))

    # the derivative along one direction in each argument, by a complex step
    h = 1e-30

    def slope(tx=0.0, td=0.0, te=0.0, tw=0.0):
        total = 0.0
        for k, t in enumerate(tau):
            s_l, s_g = untiled_self_energy(
                x + 1j * h * tx * dx, d + 1j * h * td * dd,
                w[k] + 1j * h * tw * dw[k], eps + 1j * h * te * de, nocc, t)
            total += np.sum(a_l[k] * s_l) + np.sum(a_g[k] * s_g)
        return total.imag / h
    exact = [slope(tx=1.0), slope(td=1.0), slope(te=1.0), slope(tw=1.0)]
    for *_, bars in out:
        for bar, step, value in zip(bars, (dx, dd, de, dw), exact):
            assert abs(np.sum(bar * step) - value) < 1e-10 * abs(value)


@pytest.mark.parametrize('scheme', SCHEMES)
def test_ranks_agree_and_build_each_self_energy_once(scheme):
    x, d, eps, nocc, static = case(WATER, 'isdf')
    grid = grid_of(eps, nocc)
    seed = side_seed(len(eps), nocc, np.random.default_rng(3))

    def run(comm, block):
        eps_qp, qp_h, tape = zero_frequency_hamiltonian(
            x, d, eps, nocc, static, scheme, grid, RULE, comm=comm)
        (e, xb, db), _ = tape.backward(seed, block)
        if block is not None:
            xb, db = xb.gather(), db.gather()
        return [eps_qp, qp_h.h, e, xb, db]
    with distributed(None):
        one = run(None, None)
    forward = {}
    for size in (2, 3):
        log = it.counting_sigma_builds()
        out = run_simulated(run, size, 40)
        builds = sorted(k for _, k in log)
        it.stop_counting_sigma_builds()
        assert builds == list(range(len(grid.tau)))
        for got in out:
            for a, b in zip(got[:2], out[0][:2]):
                assert np.array_equal(a, b)
            for a, b in zip(got, one):
                assert np.abs(a - b).max() < 1e-9 * max(1.0, np.abs(b).max())
        forward[size] = out[0][:2]
    for a, b in zip(forward[2], forward[3]):
        assert np.array_equal(a, b)


@pytest.mark.parametrize('ntau', [3, 7, 8])
def test_the_tau_points_are_summed_round_by_round(ntau, monkeypatch):
    """One round of terms at a time, asked for by every rank together, and
    nothing larger than a few counts through the object `allgather`, whose
    message passes 2^31 bytes at a few thousand orbitals."""
    rng, nmo = np.random.default_rng(11), 9
    weights, tau = rng.uniform(0.1, 1.0, ntau), rng.uniform(0.1, 5.0, ntau)
    sigma = rng.normal(size=(ntau, 2, nmo, nmo))
    sigma += sigma.transpose(0, 1, 3, 2)
    sums = np.zeros((2, nmo, nmo))
    for w, t, (s_l, s_g) in zip(weights, tau, sigma):
        sums += np.stack([-w * (s_g + s_l), w * t * (s_g - s_l)])
    want = [0.5 * (a + a.T) for a in sums]
    want[1][np.diag_indices(nmo)] += 1.0

    gathered, plain = [], SimulatedComm.allgather
    exchange = SimulatedComm.alltoall_blocks

    def allgather(comm, obj):
        gathered.append(len(pickle.dumps(obj)))
        return plain(comm, obj)

    def alltoall_blocks(comm, blocks):
        comm.exchanges = getattr(comm, 'exchanges', 0) + 1
        return exchange(comm, blocks)
    monkeypatch.setattr(SimulatedComm, 'allgather', allgather)
    monkeypatch.setattr(SimulatedComm, 'alltoall_blocks', alltoall_blocks)

    def run(comm):
        size, rank = ((1, 0) if comm is None
                      else (comm.Get_size(), comm.Get_rank()))
        met = []

        def points():
            for k0 in range(0, ntau, size):
                # every earlier round is added before this one is built
                assert getattr(comm, 'exchanges', 0) == (
                    0 if comm is None else k0 // size)
                # stands for the round's sweep, a collective of every rank
                met.append(k0 if comm is None else comm.bcast(k0, root=0))
                if k0 + rank < ntau:
                    yield (k0 + rank, *sigma[k0 + rank])
        got = it.self_energy_at_zero(points(), weights, tau, nmo, comm)
        assert met == list(range(0, ntau, size))
        return got
    for size in (1, 2, 3, 5, 8):
        for got in ([run(None)] if size == 1 else run_simulated(run, size)):
            for a, b in zip(got, want):
                assert np.array_equal(a, b)
    assert max(gathered) < 8 * nmo * nmo


def surface(atom, scheme, factorization='isdf', spin='singlet',
            kernel='bse-tda', **qp):
    mol = molecule(atom)
    settings = {'qp': dict(SCHEMES[scheme], **qp)}
    if factorization == 'isdf':
        settings['isdf'] = {'counts': g1(mol)}
    return mol, potential_energy_surface(
        mol, factory, mf=factory(mol), ground_state=GroundState('dft', 'pbe0'),
        excitation=Excitation(spin, kernel=kernel), chi0='space-time',
        factorization=factorization, residues=SCHEMES[scheme]['residue_route'],
        numerics=Numerics(**settings))


CASES = [(WATER, 'linearized', 'isdf', 'singlet', 'bse-tda'),
         (WATER, 'linearized', 'isdf', 'triplet', 'bse-tda'),
         (WATER, 'linearized', 'isdf', 'singlet', 'bse'),
         (WATER, 'static', 'isdf', 'singlet', 'bse-tda'),
         (WATER, 'linearized', 'df', 'singlet', 'bse-tda'),
         (WATER, 'static', 'df', 'triplet', 'bse-tda'),
         (FORMALDEHYDE, 'linearized', 'df', 'singlet', 'bse'),
         (FORMALDEHYDE, 'linearized', 'isdf', 'singlet', 'bse-tda')]


@pytest.mark.parametrize(
    'atom,scheme,factorization,spin,kernel', CASES,
    ids=[('water' if c[0] == WATER else 'formaldehyde') + '-' + '-'.join(c[1:])
         for c in CASES])
def test_total_gradient_is_its_central_difference(atom, scheme, factorization,
                                                  spin, kernel):
    mol, s = surface(atom, scheme, factorization, spin, kernel)
    grad, energy, _ = s.total_gradient(mol)
    worst = 0.0
    for ia in range(mol.natm):
        for x in range(3):
            plus = s.total_energy(molecule(atom, (ia, x, STEP)))
            minus = s.total_energy(molecule(atom, (ia, x, -STEP)))
            fd = (plus - minus) / (2.0 * STEP / BOHR_TO_ANGSTROM)
            worst = max(worst, abs(grad[ia, x] - fd))
    print(f'\nE {energy:.10f}; max |analytic - FD| {worst:.2e}, '
          f'max |force| {np.abs(grad).max():.2e}')
    assert worst <= GRADIENT_BAR
    assert np.abs(grad.sum(axis=0)).max() <= 1e-6


@pytest.mark.parametrize('scheme', SCHEMES)
def test_the_two_factorizations_give_one_excitation_energy(scheme):
    mol, isdf = surface(WATER, scheme)
    _, df = surface(WATER, scheme, 'df')
    a, b = isdf.excitation(mol), df.excitation(mol)
    print(f'\n{scheme}: ISDF {a:.8f}, DF {b:.8f}, {a - b:+.2e} Ha')
    assert abs(a - b) < 2e-5


def test_the_surface_reads_back_from_its_record():
    mol, s = surface(WATER, 'linearized')
    e0 = s.total_energy(mol)
    back = type(s).from_record(s.to_record(), mol, factory)
    assert np.array_equal(back.conventions.zero_frequency.tau,
                          s.conventions.zero_frequency.tau)
    assert abs(back.total_energy(mol) - e0) < 1e-10


def test_the_schemes_are_named_and_refuse_what_they_cannot_carry():
    for name, scheme in SCHEMES.items():
        assert name in qp_scheme_name(Numerics(qp=scheme).qp)
        assert Numerics(qp=scheme).qp.ks_block is not None
    assert (Numerics(qp=QP_SCHEME_STATIC).identity()
            != Numerics(qp=QP_SCHEME_LINEARIZED).identity())
    with pytest.raises(ValueError, match='switch|hamiltonian'):
        surface(WATER, 'linearized', hamiltonian=True)


def walk_arguments(tmp_path, scheme):
    """The command line of a formaldehyde S1 walk on `scheme`."""
    mol = molecule(FORMALDEHYDE)
    xyz = tmp_path / 'formaldehyde.xyz'
    xyz.write_text(f'{mol.natm}\n\n' + ''.join(
        f'{mol.atom_symbol(i)} {x:.8f} {y:.8f} {z:.8f}\n'
        for i, (x, y, z) in enumerate(mol.atom_coords(unit='Angstrom'))))
    return ['--system', 'formaldehyde', '--xyz', str(xyz),
            '--basis', 'cc-pvdz', '--environment', 'gas', '--ground', 'dft',
            '--reference', 'pbe0', '--recipe', 'none', '--residues', scheme,
            '--no-qp-hamiltonian', '--qp-states', 'admitted',
            '--refreeze', '1', '--r0', 'input', '--scf', 'df',
            '--grid-accuracy', 'G3', '--tda', '--stages', 's0,vert,s1',
            '--properties', 'energies', '--temperature', '300',
            '--lambda-env', '0.05', '--nudge', '0.02', '--saddle-check', '0',
            '--df-check', '0', '--hessian', 'analytic-df',
            '--relaxed-solvation', 'equilibrium', '--span', 'full',
            '--manifold-gaps', 'stacked', '--no-far-start',
            '--max-memory', '8000', '--out', str(tmp_path / scheme)]


@pytest.mark.parametrize('scheme', SCHEMES)
def test_a_walk_can_be_declared_on_either_scheme(tmp_path, scheme):
    d = cli.declaration_of(cli.parser().parse_args(
        walk_arguments(tmp_path, scheme)))
    assert d.numerics.qp.residue_route == scheme
    assert scheme in qp_scheme_name(d.numerics.qp)


def test_a_photophysics_run_walks_to_a_converged_minimum(tmp_path):
    cli.main(walk_arguments(tmp_path, 'linearized'))
    path, = (tmp_path / 'linearized').glob('*/gas/s1.json')
    record = json.loads(path.read_text())
    while 'refreeze_converged' not in record:
        record = record['record']
    assert record['converged'] is True
    assert record['refreeze_converged'] is True


@pytest.mark.parametrize('factorization', ['isdf', 'df'])
def test_states_off_one_forward_are_the_ones_of_their_own_chains(
        factorization):
    keys = (('singlet', 0), ('triplet', 0))
    mol, s = surface(WATER, 'linearized', factorization)
    ev = StateManifold(s, states=keys).evaluate(mol, gradients=keys)
    for key in keys:
        _, own = surface(WATER, 'linearized', factorization, key[0])
        grad, energy, _ = own.total_gradient(mol)
        assert abs(ev.energy[key] - energy) < 1e-9
        assert np.abs(ev.gradient[key] - grad).max() < 1e-7


@pytest.mark.parametrize('factorization', ['isdf', 'df'])
def test_a_second_reverse_pass_gives_what_a_first_one_gives(factorization):
    mol, once = surface(WATER, 'linearized', factorization)
    want, _ = once.interstate_gradient(0, 1, mol)
    _, s = surface(WATER, 'linearized', factorization)
    s.total_gradient(mol)
    for _ in range(2):
        got, _ = s.interstate_gradient(0, 1, mol)
        # two solves leave the sign of each state free
        got = got * np.sign(np.sum(got * want))
        assert np.abs(got - want).max() < 1e-7


def test_a_level_is_the_one_its_orbital_carries():
    """Three occupied orbitals, the first uncoupled: the coupling of the
    other two pushes the upper one past it."""
    eps = np.array([-0.50, -0.52, -0.60, 0.1])
    h = np.zeros((4, 4))
    h[1, 2] = h[2, 1] = 0.10
    qp_h = ZeroFrequencyHamiltonian(h, [], [], nocc=3)
    upper = -0.56 + np.hypot(0.04, 0.10)
    assert upper > eps[0]
    members, value, v = qp_h.level(0, eps, 3)
    assert list(members) == [0, 1, 2]
    assert abs(value - eps[0]) < 1e-12 and abs(v[0] - 1.0) < 1e-12
    _, value, v = qp_h.level(1, eps, 3)
    assert abs(value - upper) < 1e-12 and v[1] > 0.0


def test_the_mid_gap_energy_is_the_mean_field_s():
    _, _, eps, nocc, _ = case(WATER, 'df')
    assert eps[nocc - 1] < mid_gap(eps, nocc, RULE) < eps[nocc]


def test_the_hessian_is_refused_by_name():
    mol, s = surface(WATER, 'linearized')
    with pytest.raises(NotImplementedError, match='linearized'):
        s.hessian(mol)
