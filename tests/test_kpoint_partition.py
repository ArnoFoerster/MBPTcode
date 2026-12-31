"""The fragment partition of the periodic Tamm-Dancoff BSE
(`src.fragments.kpoint_pairs`,
`src.SingleReference.Periodic.pbc_bse_operator`).

* One k-point is the molecule: the same integrals and the same screened
  interaction, taken through the molecular BSE matrix, the molecular orbital
  class and the partition's molecular branch, give the same diabats, couplings,
  self-energy, slope and pole guard, signs included.
* A 1x1x3 mesh is the Gamma point of the threefold supercell. At q = 0 the real
  pair vectors give what an elimination written here gives with complex
  matrices; that elimination at q = 0 and the two other transfers gives the
  supercell's effective Hamiltonian. Three points, since on a mesh where every
  k equals -k a rotation with U in the place of its conjugate can go unseen.
* The blocks are complete: together they have the eigenvalues of the
  canonical matrix, and with Omega_0 at an eigenvalue the effective
  Hamiltonian has that eigenvalue, with the weight of the exact vector.
* With the default energies the excitations are those of pyscf's periodic
  Tamm-Dancoff matrix, whose levels hold no exxdiv constant, and they stay where
  they are when the integrals take the constant up.
* The sign of a diabat is that of the transition density of all k-points.
* Refused: Omega_0 at a pole, a matrix without time-reversal symmetry,
  integrals of other orbitals, default energies for integrals whose constant at
  zero transfer is not known.

The cell is three-dimensional, so no slab head enters.

Run: python tests/test_kpoint_partition.py, or under pytest.
"""
import dataclasses
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import dft as pbcdft
from pyscf.pbc import gto as pbcgto
from pyscf.pbc import scf as pbcscf
from pyscf.pbc import tools
from pyscf.pbc.lib.kpts_helper import conj_mapping
from pyscf.pbc.scf import addons as pbc_addons
from pyscf.pbc.tdscf import krhf as tdscf_krhf

from src.Base.numerics.constants import FRAGMENT_PHASE_SEED
from src.fragments import partition as partition_module
from src.fragments.checkpoint import PartitionCheckpoint
from src.fragments.kpoint_localization import KPointFragmentOrbitals
from src.fragments.kpoint_pairs import KPointPairs
from src.fragments.localization import FragmentOrbitals
from src.fragments.partition import FragmentPartition, diabat_phase
from src.SingleReference.LinearResponse.casida import CasidaSolver
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver
from src.SingleReference.Periodic import pbc_casida
from src.SingleReference.Periodic.pbc_bse_operator import (KPointBSE, _without_exxdiv,
                                                           mean_field_levels,
                                                           zero_transfer)
from src.SingleReference.Periodic.pbc_gdf_build import DistributedGDF
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from src.SingleReference.Periodic.pbc_occupations import stacked_Lw

NK = 3
FRAGMENTS = [[0, 1], [2, 3]]


def _run(cell, kpts, fragments):
    """The mean field and everything the tests build from it."""
    mf = pbcscf.KRHF(cell, kpts).density_fit()
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-7
    mf.kernel()
    assert mf.converged
    dfints = PBCDFIntegrals.from_scf(cell, mf)
    localized = KPointFragmentOrbitals.from_mf(mf, fragments, floor=0.5)
    return SimpleNamespace(
        mf=mf, dfints=dfints, localized=localized, matrices={},
        screening=pbc_casida.build_static_W_all_Q(dfints),
        pairs=KPointPairs.from_localized(localized, mf.get_ovlp(),
                                         conj_mapping(cell, mf.kpts)))


@pytest.fixture(scope='module')
def cell():
    """H2 above a He chain along z. The H2 is tilted and off the He, so the
    cell has no inversion."""
    return pbcgto.M(a=np.diag([5.0, 5.0, 3.0]), unit='A',
                    atom='H 0 0 0.2; H 0.2 0 0.9; He 2.0 0.1 0; He 2.1 0 1.5',
                    basis='gth-dzvp', pseudo='gth-pade', precision=1e-9,
                    verbose=0)


@pytest.fixture(scope='module')
def gamma(cell):
    return _run(cell, np.zeros((1, 3)), FRAGMENTS)


@pytest.fixture(scope='module')
def mesh(cell):
    return _run(cell, cell.make_kpts([1, 1, NK]), FRAGMENTS)


@pytest.fixture(scope='module')
def supercell(cell):
    big = tools.super_cell(cell, [1, 1, NK])
    fragments = [[a + cell.natm * r for r in range(NK) for a in atoms]
                 for atoms in FRAGMENTS]
    return _run(big, np.zeros((1, 3)), fragments)


def _operator(run, spin='singlet'):
    """With the energies of `_canonical`, whatever constant they hold."""
    return KPointBSE.from_integrals(run.dfints, run.pairs, spin=spin,
                                    energies=run.dfints.mo_energy,
                                    screening=run.screening)


@pytest.fixture(scope='module')
def singlet(mesh):
    return _operator(mesh)


def _canonical(run, q):
    """The complex matrix over the mean field's pairs at transfer q."""
    if q not in run.matrices:
        run.matrices[q] = pbc_casida.build_bse_matrices(run.dfints, q,
                                                        run.screening)[0]
    return run.matrices[q]


def _eliminate(run, q, n, omega, hole=np.conj):
    """(A_eff eigenvalues, block energies of (A, A), lowest on Q) at transfer
    q by complex dense algebra on the localized orbitals as the localization
    returned them: no gauge, no real form, nothing of
    `src.fragments.partition`. `hole`: what the hole index rotates with."""
    a, to = _canonical(run, q), run.dfints.kconserv_pair[q]
    loc, rows, on_a = run.localized, [], []
    for k in range(run.dfints.nkpts):
        occ, vir = loc.spaces[k][0], loc.spaces[to[k]][1]
        rows.append(np.kron(hole(occ.rotation), vir.rotation))
        on_a.append(np.kron(np.arange(len(occ.rotation)) < occ.n_a,
                            np.arange(len(vir.rotation)) < vir.n_a))
    size = np.cumsum([0] + [len(r) for r in rows])
    t = np.zeros((size[-1], size[-1]), complex)
    for r, i, j in zip(rows, size[:-1], size[1:]):
        t[i:j, i:j] = r
    k_loc, block = t.conj().T @ a @ t, np.flatnonzero(np.concatenate(on_a))
    w, v = np.linalg.eigh(k_loc[np.ix_(block, block)])
    basis = np.eye(len(k_loc), dtype=complex)
    basis[np.ix_(block, block)] = v
    p = basis[:, block[:n]]
    rest = np.delete(basis, block[:n], axis=1)
    k_qq = rest.conj().T @ k_loc @ rest
    k_pq = p.conj().T @ k_loc @ rest
    a_eff = (p.conj().T @ k_loc @ p + k_pq @ np.linalg.solve(
        omega * np.eye(len(k_qq)) - k_qq, k_pq.conj().T))
    return np.linalg.eigvalsh(a_eff), w, float(np.linalg.eigvalsh(k_qq)[0])


def _below_everything(*runs):
    """An Omega_0 with no pole below it for any choice of P: the lowest state
    of Q lies above the lowest of the whole matrix."""
    lowest = min(np.linalg.eigvalsh(_canonical(run, q))[0]
                 for run in runs for q in range(run.dfints.nkpts))
    return float(lowest) - 0.05


# --- one k-point ------------------------------------------------------------

@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_one_kpoint_is_the_molecule(gamma, spin):
    dfints, pairs = gamma.dfints, gamma.pairs
    nocc, eps = int(dfints.nocc[0]), dfints.mo_energy[0].real
    factors = dfints.L[0][0]
    assert np.abs(factors.imag).max() < 1e-9
    response = LinearResponseSolver(eps, coeff_df=factors.real,
                                    spin_mode='restricted', eta=1e-3)
    om, x, y = CasidaSolver(*response.build_casida_matrices(nocc, lBSE=False)).solve()
    w = response.solve_rpa_spectral_df([0.0], nocc, om, x + y, is_imaginary=True)[0]
    k = response.build_casida_matrices(nocc, lBSE=True, W_aux=w)[0]
    if spin == 'triplet':
        ov = factors.real[:, :nocc, nocc:].reshape(len(factors), -1)
        k = k - 2.0 * ov.T @ ov
    k = 0.5 * (k + k.T)
    c = np.asarray(gamma.mf.mo_coeff[0])
    assert max(np.abs(u.imag).max() for u in (c, pairs.u_occ[0], pairs.u_vir[0])) < 1e-9
    orbitals = FragmentOrbitals(
        mol=None, fragments=FRAGMENTS, scheme='lowdin', mo_coeff=c.real, nocc=nocc,
        u_occ=pairs.u_occ[0].real, u_vir=pairs.u_vir[0].real,
        occ_labels=pairs.occ_labels, vir_labels=pairs.vir_labels,
        occ_weights=None, vir_weights=None)
    n_ov = len(k)
    molecule = SimpleNamespace(
        nocc=nocc, nvir=n_ov // nocc, n_ov=n_ov, dim=n_ov, tda=True, spin=spin,
        metric=np.ones(n_ov), eps=eps, dense=k, omega=None, apply=lambda z: k @ z)
    options = dict(sites={0: 2, 1: 1}, ct={(0, 1): 1, (1, 0): 1},
                   omega0=_below_everything(gamma) - 0.2)
    want = FragmentPartition.build(molecule, orbitals, **options)
    got = FragmentPartition.build(_operator(gamma, spin), pairs, **options)
    assert got.labels == want.labels
    for name in ('a_pp', 'sigma', 'dsigma', 'gaps', 'q_lowest'):
        np.testing.assert_allclose(getattr(got, name), getattr(want, name),
                                   atol=1e-8, err_msg=name)


# --- the mesh ---------------------------------------------------------------

def test_the_real_form_at_zero_transfer_is_the_complex_elimination(mesh, singlet):
    omega = _below_everything(mesh)
    got = FragmentPartition.build(singlet, mesh.pairs, {0: 2}, omega0=omega)
    a_eff, block, q_lowest = _eliminate(mesh, zero_transfer(mesh.dfints), 2, omega)
    np.testing.assert_allclose(np.linalg.eigvalsh(got.a_eff), a_eff, atol=1e-8)
    np.testing.assert_allclose(got.block_energies[0][1], block[:2], atol=1e-8)
    assert got.q_lowest == pytest.approx(q_lowest, abs=1e-8)


def test_the_transfers_together_are_the_supercell(mesh, supercell):
    """P is the n lowest (A, A) states of every transfer, with the smallest n
    that is also the 3n lowest of the supercell's block."""
    omega = _below_everything(mesh, supercell)
    blocks = np.array([_eliminate(mesh, q, 1, omega)[1] for q in range(NK)])
    n = next((n for n in range(1, blocks.shape[1])
              if blocks[:, n - 1].max() < blocks[:, n].min() - 1e-3),
             blocks.shape[1])
    folded = _eliminate(supercell, 0, NK * n, omega)
    np.testing.assert_allclose(np.sort(blocks.ravel()), folded[1], atol=1e-7)
    union = np.sort(np.concatenate([_eliminate(mesh, q, n, omega)[0]
                                    for q in range(NK)]))
    np.testing.assert_allclose(union, folded[0], atol=1e-7)
    operator = KPointBSE(supercell.pairs, supercell.dfints.mo_energy,
                         supercell.pairs.real_matrix(_canonical(supercell, 0)))
    whole = FragmentPartition.build(operator, supercell.pairs, {0: NK * n},
                                    omega0=omega)
    np.testing.assert_allclose(np.linalg.eigvalsh(whole.a_eff), folded[0], atol=1e-8)
    # the hole index rotated with U in the place of its conjugate
    wrong = np.sort(np.concatenate([_eliminate(mesh, q, n, omega, hole=np.array)[1]
                                    for q in range(NK)]))
    assert np.abs(wrong - folded[1]).max() > 1e-4


# --- completeness -----------------------------------------------------------

@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_the_blocks_have_the_eigenvalues_of_the_canonical_matrix(mesh, spin):
    dfints, q = mesh.dfints, zero_transfer(mesh.dfints)
    a = _canonical(mesh, q)
    if spin == 'triplet':
        m = stacked_Lw(dfints, dfints.kconserv_pair[q], weight_unit=2.0)[0]
        a = a - (2.0 / NK) * m.conj().T @ m
    np.testing.assert_allclose(np.linalg.eigvalsh(_operator(mesh, spin).dense),
                               np.linalg.eigvalsh(a), atol=1e-9)
    hole, electron = mesh.pairs.pair_labels()
    counts = mesh.localized.counts()
    for h in (0, 1):
        for e in (0, 1):
            assert (np.sum((hole == h) & (electron == e))
                    == np.sum(counts[:, 0, h] * counts[:, 1, e]))


def test_an_eigenvalue_is_a_root_of_the_effective_hamiltonian(mesh, singlet):
    energies, vectors = np.linalg.eigh(singlet.dense)
    root, x = energies[0], vectors[:, 0]
    part = FragmentPartition.build(singlet, mesh.pairs, {0: 2}, omega0=root,
                                   margin=1e-5)
    w, c = np.linalg.eigh(part.a_eff)
    at = int(np.abs(w - root).argmin())
    assert w[at] == pytest.approx(root, abs=1e-9)
    weight = 1.0 / (1.0 - c[:, at] @ part.dsigma @ c[:, at])
    assert weight == pytest.approx(np.sum((part.p_local.T @ x) ** 2), abs=1e-8)


# --- the constant of the levels ---------------------------------------------

def test_the_default_levels_give_the_excitations_of_pyscf(mesh):
    dfints, bare = mesh.dfints, [np.eye(block.shape[1]) for block in mesh.dfints.L]
    assert mesh.mf.exxdiv == 'ewald'
    a = tdscf_krhf.get_ab(mesh.mf)[0]
    want = np.linalg.eigvalsh(a.reshape(len(a) * a.shape[1] * a.shape[2], -1))
    got = KPointBSE.from_integrals(dfints, mesh.pairs, screening=bare)
    np.testing.assert_allclose(np.linalg.eigvalsh(got.dense), want, atol=1e-6)
    # a caller's own energies are not touched: these are off by the constant
    own = KPointBSE.from_integrals(dfints, mesh.pairs, screening=bare,
                                   energies=dfints.mo_energy)
    np.testing.assert_array_equal(own.eps, dfints.mo_energy)
    constant = tools.madelung(mesh.mf.cell, mesh.mf.kpts)
    assert constant > 0.1
    np.testing.assert_allclose(np.linalg.eigvalsh(own.dense), want + constant,
                               atol=1e-6)


def _with_kernel(dfints, constant, kernel):
    """The integrals with `constant` (Ha) added to the interaction of every
    orbital with every orbital at zero transfer, and the kernel that says so."""
    factors, zero = list(dfints.L), zero_transfer(dfints)
    row = np.sqrt(dfints.nkpts * constant) * np.eye(dfints.nmo)
    factors[zero] = np.stack([np.concatenate([block, row[None]])
                              for block in factors[zero]])
    out = PBCDFIntegrals(factors, dfints.kconserv_pair, dfints.mo_energy,
                         dfints.mo_occ, dfints.kpts, cell=dfints.cell, mf=dfints.mf)
    out.coulG_fn = kernel
    return out


def test_the_excitations_do_not_see_which_constant_the_integrals_hold(mesh):
    dfints, cell = mesh.dfints, mesh.mf.cell
    constant = tools.madelung(cell, mesh.mf.kpts)

    def kernel(cell_, q, g):
        v = np.array(tools.get_coulG(cell_, k=q, mesh=cell_.mesh, Gv=g), float)
        v[np.linalg.norm(g + q, axis=1) < 1e-9] += NK * cell_.vol * constant
        return v
    holding = _with_kernel(dfints, constant, kernel)
    # exchange and attraction hold the same constant: the levels stay
    np.testing.assert_allclose(mean_field_levels(holding), dfints.mo_energy,
                               atol=1e-7)
    np.testing.assert_allclose(
        KPointBSE.from_integrals(holding, mesh.pairs).dense,
        KPointBSE.from_integrals(dfints, mesh.pairs).dense, atol=1e-9)


@pytest.mark.parametrize('wrap', [
    lambda mf: mf.newton(),
    lambda mf: pbc_addons.smearing_(mf, sigma=1e-3, method='fermi'),
], ids=['newton', 'smearing'])
def test_a_wrapped_mean_field_has_the_same_default_levels(gamma, wrap):
    """pyscf's routine for levels without exxdiv takes four exact classes."""
    cell = gamma.mf.cell
    mf = wrap(pbcscf.KRHF(cell, np.zeros((1, 3))).density_fit())
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-7
    mf.kernel()
    assert mf.converged and mf.exxdiv == 'ewald'
    levels = mean_field_levels(PBCDFIntegrals.from_scf(cell, mf))
    np.testing.assert_allclose(levels, mean_field_levels(gamma.dfints), atol=1e-6)
    assert np.abs(levels - mf.mo_energy).max() > 0.1


@pytest.mark.parametrize('xc', [None, 'pbe', 'pbe0', 'hse06'])
def test_the_levels_without_exxdiv_are_those_of_pyscf(mesh, xc):
    """Any orbitals do, with the diagonal of their Fock matrix as levels."""
    cell, kpts = mesh.mf.cell, mesh.mf.kpts
    mf = pbcscf.KRHF(cell, kpts) if xc is None else pbcdft.KRKS(cell, kpts, xc=xc)
    mf = mf.density_fit()
    mf.with_df = mesh.mf.with_df
    mf.mo_coeff, mf.mo_occ = mesh.mf.mo_coeff, mesh.mf.mo_occ
    dm = mf.make_rdm1()
    fock = mf.get_fock(vhf=mf.get_veff(cell, dm), dm=dm)
    mf.mo_energy = [np.einsum('pi,pq,qi->i', c.conj(), f, c).real
                    for c, f in zip(mf.mo_coeff, fock)]
    want = np.array(pbc_addons.mo_energy_with_exxdiv_none(mf)) - np.array(mf.mo_energy)
    np.testing.assert_allclose(_without_exxdiv(mf), want, atol=1e-7)
    if xc != 'hse06':
        assert (np.abs(want).max() > 0.01) == (xc != 'pbe')


# --- the basis --------------------------------------------------------------

def test_the_localized_orbitals_are_conjugates_at_minus_k(mesh):
    pairs = mesh.pairs
    assert sorted(pairs.half_mesh()) != list(range(NK))
    for k in range(NK):
        for here, there in zip(pairs.orbitals(k), pairs.orbitals(pairs.minus[k])):
            np.testing.assert_allclose(there, here.conj(), atol=1e-7)
    x = np.random.default_rng(4).standard_normal((pairs.n_ov, 3))
    np.testing.assert_allclose(pairs.real_vectors(pairs.complex_blocks(x)), x,
                               atol=1e-13)
    work = partition_module.working_basis(pairs, mesh.dfints.mo_energy)
    np.testing.assert_allclose(work.from_local(work.to_local(x)), x, atol=1e-12)


def test_the_partition_ignores_the_phases_of_the_mean_field(mesh, singlet):
    """Another phase of every mean-field orbital, and another rotation of the
    localized ones inside each fragment."""
    rng = np.random.default_rng(5)
    omega = _below_everything(mesh)
    first = FragmentPartition.build(singlet, mesh.pairs, {0: 2, 1: 1},
                                    omega0=omega)
    phases = np.exp(2j * np.pi * rng.uniform(size=mesh.dfints.mo_energy.shape))
    turned = [np.stack([block * phases[k].conj()[None, :, None]
                        * phases[to[k]][None, None, :]
                        for k, block in enumerate(blocks)])
              for blocks, to in zip(mesh.dfints.L, mesh.dfints.kconserv_pair)]
    dfints = PBCDFIntegrals(turned, mesh.dfints.kconserv_pair,
                            mesh.dfints.mo_energy, mesh.dfints.mo_occ,
                            mesh.dfints.kpts, cell=mesh.dfints.cell)
    s = mesh.mf.get_ovlp()
    localized = KPointFragmentOrbitals.from_orbitals(
        s, [c * p for c, p in zip(mesh.mf.mo_coeff, phases)],
        _adsorbate_orbitals(mesh), nocc=int(mesh.dfints.nocc[0]), floor=0.5)
    pairs = KPointPairs.from_localized(localized, s, mesh.pairs.minus)
    second = FragmentPartition.build(
        KPointBSE.from_integrals(dfints, pairs, energies=dfints.mo_energy),
        pairs, {0: 2, 1: 1}, omega0=omega)
    for name in ('a_pp', 'sigma', 'dsigma'):
        np.testing.assert_allclose(getattr(second, name), getattr(first, name),
                                   atol=1e-7, err_msg=name)


def _adsorbate_orbitals(run):
    slices = run.mf.cell.aoslice_by_atom()
    return np.concatenate([np.arange(slices[a][2], slices[a][3])
                           for a in FRAGMENTS[0]])


def test_the_phase_is_that_of_the_whole_transition_density():
    """One occupied and one virtual orbital at Gamma, k and -k. The parts of
    Gamma and of the pair have opposite signs and nearly the same size, so their
    relative weight decides."""
    rng = np.random.default_rng(3)
    c0 = rng.standard_normal((2, 2)).astype(complex)
    c1 = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    one, label = np.eye(1, dtype=complex), np.zeros(1, int)
    pairs = KPointPairs(mo_coeff=(c0, c1, c1.conj()), minus=np.array([0, 2, 1]),
                        u_occ=(one,) * 3, u_vir=(one,) * 3,
                        occ_fragments=(label,) * 3, vir_fragments=(label,) * 3)
    a, b = np.random.default_rng(FRAGMENT_PHASE_SEED).standard_normal((2, 2))

    def overlap(x):
        """a^T [sum_k C_occ(k)^* z(k) C_vir(k)^T] b over all three points."""
        z = pairs.amplitudes(x)[:, 0]
        total = sum((c[:, 0].conj() @ a) * z[k] * (c[:, 1] @ b)
                    for k, c in enumerate(pairs.mo_coeff))
        assert abs(total.imag) < 1e-12
        return total.real

    own, pair = overlap(np.array([1.0, 0, 0])), overlap(np.array([0, 1.0, 0]))
    assert min(abs(own), abs(pair)) > 1e-3
    x = np.array([1.0 / own, -1.2 / pair, 0.0])
    assert overlap(x) == pytest.approx(-0.2, abs=1e-10)
    assert diabat_phase(pairs, x) == -1.0
    assert diabat_phase(pairs, -x) == 1.0


def test_a_checkpoint_restores_the_partition(mesh, singlet, tmp_path,
                                             monkeypatch):
    omega = _below_everything(mesh)

    def build():
        return FragmentPartition.build(singlet, mesh.pairs, {0: 1}, omega0=omega,
                                       checkpoint=PartitionCheckpoint(tmp_path, 't'))
    first = build()
    monkeypatch.setattr(partition_module, '_lowest', None)      # no solve is left
    monkeypatch.setattr(partition_module, '_guard_lowest', None)
    np.testing.assert_allclose(build().a_eff, first.a_eff, atol=1e-13)


# --- refusals ---------------------------------------------------------------

def test_an_energy_at_a_pole_is_refused(mesh, singlet):
    omega = _below_everything(mesh)
    lowest = FragmentPartition.build(singlet, mesh.pairs, {0: 1},
                                     omega0=omega).q_lowest
    with pytest.raises(ValueError, match='Sigma has a pole'):
        FragmentPartition.build(singlet, mesh.pairs, {0: 1}, omega0=lowest + 1e-3)


def test_what_breaks_time_reversal_is_refused(mesh):
    a = _canonical(mesh, zero_transfer(mesh.dfints)).copy()
    k = next(k for k in mesh.pairs.half_mesh() if mesh.pairs.minus[k] != k)
    at = mesh.pairs.slices[k].start
    a[at, at] += 1e-2                           # at k and not at -k
    with pytest.raises(ValueError, match='not real in the time-reversal basis'):
        mesh.pairs.real_matrix(a)
    # the orbitals of k in the place of those of -k
    c = list(mesh.localized.mo_coeff)
    c[mesh.pairs.minus[k]] = c[k]
    moved = dataclasses.replace(mesh.localized, mo_coeff=tuple(c))
    with pytest.raises(ValueError, match='not the complex conjugates'):
        KPointPairs.from_localized(moved, mesh.mf.get_ovlp(), mesh.pairs.minus)


def test_unsuitable_input_is_refused(mesh, gamma):
    bands = KPointFragmentOrbitals.from_mf(mesh.mf, FRAGMENTS, 'all', floor=0.0)
    with pytest.raises(ValueError, match='localized separately'):
        KPointPairs.from_localized(bands, mesh.mf.get_ovlp(), mesh.pairs.minus)
    with pytest.raises(ValueError, match='different orbitals'):
        KPointBSE.from_integrals(gamma.dfints, mesh.pairs)
    with pytest.raises(ValueError, match='spin must be'):
        KPointBSE.from_integrals(mesh.dfints, mesh.pairs, spin='quintet')


def test_levels_of_unknown_constant_are_refused(mesh):
    dfints = mesh.dfints
    bare = PBCDFIntegrals(dfints.L, dfints.kconserv_pair, dfints.mo_energy,
                          dfints.mo_occ, dfints.kpts, cell=dfints.cell)
    with pytest.raises(ValueError, match='without their mean field'):
        KPointBSE.from_integrals(bare, mesh.pairs)


def _coulomb(cell, q, g):
    return tools.get_coulG(cell, k=q, mesh=cell.mesh, Gv=g)


@pytest.mark.parametrize('kernel, message', [
    (lambda cell, q, g: 0.9 * _coulomb(cell, q, g), 'beyond q'),
    # the bare one at zero transfer, another one at every other
    (lambda cell, q, g: _coulomb(cell, q, g) * (1.0 if np.allclose(q, 0) else 0.9),
     'beyond q'),
    (None, 'more than one Coulomb kernel'),
], ids=['damped', 'at-other-transfers', 'none'])
def test_a_kernel_no_constant_describes_is_refused(mesh, kernel, message):
    with pytest.raises(ValueError, match=message):
        KPointBSE.from_integrals(_with_kernel(mesh.dfints, 0.0, kernel), mesh.pairs)


def test_integrals_that_do_not_say_what_they_hold_are_compared_with_the_fit(mesh):
    """Without a kernel they pass only as the Gaussian fit of their mean field."""
    dfints = mesh.dfints
    assert not hasattr(dfints, 'coulG_fn')
    silent = _with_kernel(dfints, 1e-3, None)
    del silent.coulG_fn
    with pytest.raises(ValueError, match='not the Gaussian fit'):
        mean_field_levels(silent)
    # the same fit in other auxiliary functions is the same fit
    turned = _with_kernel(dfints, 0.0, None)
    del turned.coulG_fn
    zero = zero_transfer(turned)
    n = turned.L[zero].shape[1]
    q = np.linalg.qr(np.random.default_rng(8).standard_normal((n, n)))[0]
    turned.L[zero] = np.einsum('PQ,kQij->kPij', q, turned.L[zero], optimize=True)
    np.testing.assert_allclose(mean_field_levels(turned), mean_field_levels(dfints),
                               atol=1e-10)


def test_a_fit_without_its_file_is_still_the_fit(mesh):
    """Orbitals from a checkpoint and factors built without a file: the fit is
    built for one k-point, and the mean field's own stays unbuilt."""
    cell = mesh.mf.cell
    mf = pbcscf.KRHF(cell, mesh.mf.kpts).density_fit()
    for name in ('mo_coeff', 'mo_occ', 'mo_energy', 'converged'):
        setattr(mf, name, getattr(mesh.mf, name))
    dfints = PBCDFIntegrals.from_scf(cell, mf, factors=DistributedGDF(mf.with_df))
    assert mf.with_df._cderi is None
    np.testing.assert_allclose(mean_field_levels(dfints),
                               mean_field_levels(mesh.dfints), atol=1e-10)
    holding = _with_kernel(dfints, 1e-3, None)
    del holding.coulG_fn
    with pytest.raises(ValueError, match='not the Gaussian fit'):
        mean_field_levels(holding)
    assert mf.with_df._cderi is None and len(mf.with_df.kpts) == NK


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
