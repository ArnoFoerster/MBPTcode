"""Molecular excitations on a metal as vectors over the pairs of all bands (`src.fragments.metal_diabats`), and their fold.

  * A tight-binding model, without two-electron terms: the density of the coupling against the hopping into empty and out of filled
    metal levels, whose deviation falls as the fourth power of the hopping; the norm against the mean of n_h (1 - n_e), filled and
    smeared; phases and mixtures of the bands at every k, with two equal empty levels of the molecule.
  * A molecule far from another one, both with a gap: the diabats of today (`FragmentPartition`), alone and in the full problem.
  * H2 beside a ladder of hydrogen atoms, a metal at a temperature: phases change nothing with the two-electron terms; with the
    distance the hopping falls exponentially, the energy transfer as the field of a row of dipoles; a fold from end to end.
  * Water beside a row of hydrogen atoms: its atoms written in one image or in several, along one and along two directions; levels a
    few meV apart at k and -k.
  * Every rank gets rank 0's; what is refused and what is flagged.
"""
import copy
import functools
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import dft, gto, scf
from pyscf.pbc.lib.kpts_helper import conj_mapping
from pyscf.pbc.scf import addons
from scipy.linalg import eigh

from src.Base.numerics.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV, PBC_QP_CONTINUATION_SPREAD
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.fragments.kpoint_localization import KPointFragmentOrbitals
from src.fragments.kpoint_pairs import KPointPairs
from src.fragments.metal_diabats import (MOLECULAR_PAIR_NORM_BAR, MolecularOrbitals, metal_diabats,
                                         molecular_pairs, whole_molecule)
from src.fragments.partition import FragmentPartition
from src.fragments.spectral_fold import coupling_spectrum, spectral_fold
from src.SingleReference.Periodic.pbc_bse_action import static_interaction
from src.SingleReference.Periodic.pbc_bse_operator import CanonicalPairs, KPointBSE
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals

pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')
MEV = 1e3 * HARTREE_TO_EV
NK = 5
HOLE, ELECTRONS = -0.35, 0.40              # Ha, flat levels of the model's molecule; its Fermi level is zero


# --- a tight-binding model ------------------------------------------------------

def model(hopping, empty=1, width=0.0, nonorthogonal=0.0, seed=1):
    """(H, S, E, C, f) of a molecule with one filled and `empty` equal empty levels beside six bands of a metal, on NK k-points.
    The hopping, and the overlap if asked for, reach the neighbouring cells, so both are complex; levels at -k are those at k."""
    rng, n, metal = np.random.default_rng(seed), 1 + empty, 6
    reach = np.exp(2j * np.pi * np.outer(np.arange(NK), [-1, 0, 1]) / NK)
    v = np.einsum('kr,rij->kij', reach, rng.normal(size=(3, n, metal)))
    s = np.broadcast_to(np.eye(n + metal), (NK, n + metal, n + metal)).astype(complex)
    h = s * np.concatenate([[HOLE], np.full(empty, ELECTRONS), np.zeros(metal)])
    at = np.arange(n, n + metal)
    h[:, at, at] = np.linspace(-0.9, 0.9, metal) + 0.08 * np.cos(2 * np.pi * np.arange(NK) / NK)[:, None]
    h[:, :n, n:] = hopping * v
    h[:, n:, :n] = hopping * v.conj().swapaxes(1, 2)
    if nonorthogonal:
        s[:, :n, n:] = nonorthogonal * v
        s[:, n:, :n] = nonorthogonal * v.conj().swapaxes(1, 2)
    e, c = map(np.array, zip(*(eigh(a, b) for a, b in zip(h, s))))
    f = 2.0 * (e < 0.0) if not width else 2.0 / (1.0 + np.exp(e / width))
    return h, s, e, c, f


def of_model(s, e, c, f, molecule, order='symmetric', **options):
    """(orbitals, molecular pairs, operator of the level differences) of a model."""
    localized = KPointFragmentOrbitals.from_orbitals(s, c, np.arange(molecule), order=order)
    orbitals = MolecularOrbitals.from_localized(localized, s, np.arange(molecule), e, f)
    pairs = CanonicalPairs(None, e, f)
    return orbitals, molecular_pairs(orbitals, pairs.transitions, progress=None, **options), level_differences(pairs.transitions, e)


def level_differences(transitions, e):
    """The operator E_n - E_m, without two-electron terms."""
    gap = np.concatenate([e[k][n] - e[k][m] for k, (m, n, _) in enumerate(transitions)])
    return SimpleNamespace(apply=lambda x: gap[:, None] * x, metric=np.ones(len(gap)), tda=True, dim=len(gap), n_ov=len(gap),
                           omega=None)


def test_the_coupling_is_the_hopping_into_empty_and_out_of_filled_levels():
    """J(w) = (1/pi) [Delta^empty_ee(e_h + w) + Delta^filled_hh(e_e - w)] as its transform at complex energies."""
    z, off = np.linspace(0.3, 1.3, 11) + 0.05j, []
    for hopping in (0.02, 0.01, 0.005, 0.0025):
        h, s, e, c, f = model(hopping)
        orbitals, pairs, operator = of_model(s, e, c, f, 2)
        diabats = metal_diabats(operator, orbitals, pairs, 1)
        got = coupling_spectrum(operator, diabats.p, z.real, z.imag[0]).coupling.transform(z)[:, 0, 0]
        band, hole, electron = np.einsum('kii->ki', h).real[:, 2:], np.abs(h[:, 0, 2:]) ** 2, np.abs(h[:, 1, 2:]) ** 2
        want = np.array([np.sum(electron * (band > 0) / (x - (band - HOLE))) + np.sum(hole * (band < 0) / (x - (ELECTRONS - band)))
                         for x in z]) / NK
        off.append(np.abs(got - want).max())
        assert off[-1] < 0.3 * np.abs(want).max()
    ratios = np.array(off[:-1]) / off[1:]
    print('deviation (Ha)', off, 'falls by', ratios, 'when the hopping is halved')
    assert abs(ratios[-1] - 16.0) < 0.5 and np.all(np.diff(np.abs(ratios - 16.0)) < 0.0)


def test_the_norm_is_what_the_pauli_principle_leaves():
    h, s, e, c, f = model(0.08, empty=2)
    orbitals, pairs, _ = of_model(s, e, c, f, 3)
    assert np.abs(pairs.norms ** 2 - pairs.blocking).max() < 1e-12
    assert pairs.pairs == [(0, 1), (0, 2)] and pairs.norms.max() < 0.99
    # partly filled levels: what n -> m takes from m -> n is missing as well
    f = 2.0 / (1.0 + np.exp(e / 0.1))
    orbitals, pairs, _ = of_model(s, e, c, f, 3)
    w, reverse = orbitals.coefficients, np.zeros(2)
    for j, (hole, electron) in enumerate(pairs.pairs):
        weight = 0.5 * f[:, :, None] * (1.0 - 0.5 * f[:, None, :])
        lost = np.minimum(weight, weight.swapaxes(1, 2))
        reverse[j] = np.einsum('kmn,km,kn->', lost, np.abs(w[:, :, hole]) ** 2, np.abs(w[:, :, electron]) ** 2) / NK
    assert np.abs(pairs.norms ** 2 - (pairs.blocking - reverse)).max() < 1e-3 * reverse.max() + 1e-4 and reverse.min() > 1e-3


@pytest.mark.parametrize('order', ['symmetric', 'adsorbate_first', 'surface_first'])
def test_the_orbitals_do_not_depend_on_phases_or_mixtures(order):
    """Two equal empty levels, overlap between molecule and metal: the space of the two follows the bands, and the diabats are the
    same. In the order 'adsorbate_first' the levels are equal to the last bit, and either may be any combination, the same at every k."""
    h, s, e, c, f = model(0.05, empty=2, nonorthogonal=0.03)
    rng = np.random.default_rng(3)
    phase = np.exp(2j * np.pi * rng.random(e.shape))
    first, other = (of_model(s, e, x, f, 3, order) for x in (c, c * phase[:, None]))
    ao = [np.einsum('kpm,kmj->kpj', x, y[0].coefficients) for x, y in ((c, first), (c * phase[:, None], other))]
    for level in ([0], [1, 2]):
        both = [np.einsum('kpi,lqi->klpq', x[:, :, level], x[:, :, level].conj()) for x in ao]     # between k-points as well
        assert np.abs(both[0] - both[1]).max() < 1e-10
    minus = -np.arange(NK) % NK
    assert np.abs(ao[0][minus] - ao[0].conj()).max() < 1e-10
    assert np.abs(np.einsum('kpi,kpq,kqj->kij', ao[0].conj(), s, ao[0]) - np.eye(3)).max() < 1e-10
    assert np.ptp(first[0].levels[1:]) < 0.1 and first[0].combinations.dtype == float
    mean = np.einsum('kpi,kpq,kqj->ij', ao[0].conj(), h, ao[0]) / NK
    assert np.abs(mean - np.diag(first[0].levels)).max() < 1e-10
    assert (first[0].dispersion.max() > 1e-4) == (order != 'adsorbate_first')
    if order == 'symmetric':                                 # the Loewdin orbitals
        for k in range(NK):
            w, v = np.linalg.eigh(s[k])
            assert np.abs((v / np.sqrt(w)) @ v.conj().T[:, :3] @ first[0].combinations - ao[0][k]).max() < 1e-10
    z = np.array([0.7 + 0.05j, 0.9 + 0.05j])
    a = [coupling_spectrum(op, metal_diabats(op, o, p, 2).p, z.real, 0.05).effective(z) for o, p, op in (first, other)]
    assert np.abs(a[0] - a[1]).max() < 1e-9 and np.abs(a[0][:, 0, 1]).max() > 1e-5


def test_a_blocked_pair_is_flagged():
    h, s, e, c, f = model(0.01)
    assert of_model(s, e, c, f, 2)[1].flags == {}
    h, s, e, c, f = model(0.12)
    told = []
    orbitals = of_model(s, e, c, f, 2)[0]
    with pytest.warns(RuntimeWarning, match='Pauli'):
        pairs = molecular_pairs(orbitals, CanonicalPairs(None, e, f).transitions, [0], [1], progress=told.append)
    assert pairs.norms[0] < MOLECULAR_PAIR_NORM_BAR and pairs.flags['molecular_pair_blocked']['pairs'] == [(0, 1)]
    assert f'norm {pairs.norms[0]:.4f}' in told[0]


def test_what_is_refused():
    h, s, e, c, f = model(0.02, empty=2)
    orbitals, pairs, operator = of_model(s, e, c, f, 3)
    separate = KPointFragmentOrbitals.from_orbitals(s, c, np.arange(3), nocc=4)
    with pytest.raises(ValueError, match="spaces='all'"):
        MolecularOrbitals.from_localized(separate, s, np.arange(3), e, f)
    together = KPointFragmentOrbitals.from_orbitals(s, c, np.arange(3))
    levels = e.copy()
    levels[1] += 0.01 * np.arange(len(e[1]))
    turned = c * np.exp(1j * np.arange(NK))[:, None, None]
    MolecularOrbitals.from_localized(KPointFragmentOrbitals.from_orbitals(s, turned, np.arange(3)), s, np.arange(3), e, f)
    with pytest.raises(ValueError, match='without time reversal'):
        MolecularOrbitals.from_localized(together, s, np.arange(3), levels, f)
    with pytest.raises(ValueError, match='without a hole'):
        molecular_pairs(orbitals, CanonicalPairs(None, e, f).transitions, holes=[], progress=None)
    with pytest.raises(ValueError, match='linearly dependent'):
        metal_diabats(operator, orbitals, molecular_pairs(orbitals, CanonicalPairs(None, e, f).transitions, [0], [1, 1],
                                                          progress=None), 1)
    with pytest.raises(ValueError, match='3 diabats from 2'):
        metal_diabats(operator, orbitals, pairs, 3)
    foreign = copy.copy(operator)
    phase = np.exp(1j * np.arange(operator.dim))
    foreign.apply = lambda x: phase[:, None] * operator.apply(np.roll(x, 1, axis=0))
    with pytest.raises(ValueError, match='not real and symmetric'):
        metal_diabats(foreign, orbitals, pairs, 1)


def test_a_blocked_pair_is_no_diabat():
    """The filled orbital given as an electron: the vector is rounding, and so would be its direction."""
    h, s, e, c, f = model(1e-5)
    orbitals, pairs, operator = of_model(s, e, c, f, 2, holes=[0], electrons=[0, 1])
    assert pairs.norms[0] < 1e-4 and pairs.norms[1] > 0.999
    with pytest.raises(ValueError, match=r'pairs \[\(0, 0\)\] are blocked'):
        metal_diabats(operator, orbitals, pairs, 1)


def over_ranks(comm, case):
    h, s, e, c, f = case
    if comm.Get_rank():                                      # another rounding of the same calculation
        c = c * np.exp(2j * np.pi * np.random.default_rng(comm.Get_rank()).random(e.shape))[:, None]
    orbitals, pairs, operator = of_model(s, e, c, f, 3)
    diabats = metal_diabats(operator, orbitals, pairs, 2)
    return diabats.energies, pairs.vectors, diabats.p


def test_every_rank_gets_the_diabats_of_rank_0():
    case = model(0.05, empty=2)
    alone = over_ranks(SimpleNamespace(Get_rank=lambda: 0), case)
    for got in run_simulated(over_ranks, 2, case):
        assert np.abs(got[0] - alone[0]).max() < 1e-12 and np.abs(got[2] - alone[2]).max() < 1e-9
        assert np.array_equal(got[1], alone[1])


# --- a gap: the diabats of today ------------------------------------------------

@functools.lru_cache(maxsize=None)
def two_molecules(length, distance):
    """H2 beside a pair of helium atoms, one of each in a cell of this length (A) on 3x1x1."""
    cell = gto.M(a=np.diag([length, 14.0, 14.0]), atom=f'H 0 0 0; H 0.75 0 0; He 0 {distance} 0; He 1.6 {distance} 0',
                 basis='gth-szv', pseudo='gth-pade', precision=1e-9, verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([3, 1, 1]), exxdiv=None).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.parametrize('tda', [True, False])
def test_far_from_everything_these_are_the_diabats_of_today(tda):
    fragments, off, folded = [[0, 1], [2, 3]], [], []
    for size in ((4.5, 3.5), (6.0, 4.5)):
        mf = two_molecules(*size)
        d = PBCDFIntegrals.from_scf(mf.cell, mf)
        pairs = KPointPairs.from_mf(mf, fragments, floor=0.3)
        today = FragmentPartition.build(KPointBSE.from_integrals(d, pairs), pairs, {0: 1})
        interaction = static_interaction(mf, alpha=12) if not tda else None
        operator = KPointBSE.from_integrals(d) if tda else KPointBSE.from_points(interaction, tda=False)
        if not tda:
            today = FragmentPartition.build(KPointBSE.from_points(interaction, pairs, tda=False), pairs, {0: 1})
        orbitals = MolecularOrbitals.from_mf(mf, fragments)
        molecular = molecular_pairs(orbitals, operator.pairs.transitions, progress=None)
        diabats = metal_diabats(operator, orbitals, molecular, 1)
        S = operator.metric
        assert abs(np.vdot(diabats.p, S[:, None] * diabats.p) - 1.0) < 1e-10
        omega = today.omega0
        a = coupling_spectrum(operator, diabats.p, [omega], 1e-3).effective(np.array([omega + 0j]))[0, 0, 0]
        off.append(abs(diabats.energies[0] - today.a_pp[0, 0]) * MEV)
        folded.append(abs(a - today.a_eff[0, 0]) * MEV)
    print(f'energy off by {off} meV, folded by {folded} meV')
    assert off[1] < 0.03 * off[0] and off[1] < 0.05
    assert folded[1] < 1e-3 and folded[0] < 0.05


# --- the images of a molecule -----------------------------------------------------

SKEWED = np.array([[8.5, 0.0, 0.0], [3.0, 8.0, 0.0], [0.7, -0.4, 12.0]])          # A
BENZENE = [(x, (r * np.cos(a), r * np.sin(a), 0.0)) for x, r in (('C', 1.39), ('H', 2.48)) for a in np.arange(6) * np.pi / 3]


def cell_with(atoms, lattice=SKEWED):
    return gto.M(a=lattice, atom=atoms, basis='gth-szv', pseudo='gth-pade', verbose=0, spin=None)


@pytest.mark.parametrize('seed', range(4))
def test_a_molecule_is_put_together_however_it_is_written(seed):
    """Every atom of benzene in an image of its own, some of them two cells away, in a skewed cell."""
    moved = np.random.default_rng(seed).integers(-2, 3, size=(12, 3))
    cell = cell_with([(x, np.array(r) + t @ SKEWED) for (x, r), t in zip(BENZENE, moved)])
    order = np.random.default_rng(seed).permutation(12)
    back = whole_molecule(cell, order)
    assert np.array_equal(back, moved[order[0]] - moved[order])


def test_atoms_in_a_tuple_are_those_in_a_list():
    mf = two_molecules(4.5, 3.5)
    assert np.array_equal(whole_molecule(mf.cell, (2, 3)), whole_molecule(mf.cell, [2, 3]))
    got, want = (MolecularOrbitals.from_mf(mf, fragments) for fragments in (((0, 1), (2, 3)), [[0, 1], [2, 3]]))
    for name in ('coefficients', 'combinations', 'levels', 'dispersion', 'filling'):
        assert np.array_equal(getattr(got, name), getattr(want, name)), name


def test_a_molecule_without_one_image_is_refused():
    chain = np.diag([2.5, 12.0, 12.0])
    zigzag = [('C', (0, 0, 0)), ('C', (1.2, 0.6, 0))]
    with pytest.raises(ValueError, match='bond of .* in another image'):
        whole_molecule(cell_with(zigzag, chain), [0, 1])
    with pytest.raises(ValueError, match='bond of .* in another image'):              # one atom and its own images
        whole_molecule(cell_with([('H', (0, 0, 0))], np.diag([0.7, 12.0, 12.0])), [0])
    apart = np.diag([6.0, 12.0, 12.0])
    with pytest.raises(ValueError, match='equally near'):
        whole_molecule(cell_with([('He', (0, 0, 0)), ('He', (3.0, 0, 0))], apart), [0, 1])
    assert np.array_equal(whole_molecule(cell_with([('He', (0, 0, 0)), ('He', (3.1, 0, 0))], apart), [0, 1]), [[0, 0, 0], [-1, 0, 0]])


WATER = np.array([[0.0, 0.0, 0.0], [0.76, 0.35, 0.47], [-0.70, 0.52, 0.39]])       # A, no symmetry


@functools.lru_cache(maxsize=None)
def water_on_a_row(images=((0, 0, 0),) * 3):
    """Water 2.4 A above a row of hydrogen atoms, a metal at 0.03 Ha, on 3x2x1 k-points in LDA, its atoms moved by lattice vectors."""
    lattice = np.diag([4.4, 4.6, 12.0])
    atoms = [(x, r + np.array([0.3, 0.4, 2.4]) + t @ lattice) for x, r, t in zip('OHH', WATER, np.array(images))]
    cell = gto.M(a=lattice, atom=atoms + [('H', (1.1 * i, 0, 0)) for i in range(4)], basis='gth-szv', pseudo='gth-pade',
                 precision=1e-9, verbose=0)
    mf = addons.smearing_(dft.KRKS(cell, cell.make_kpts([3, 2, 1]), xc='lda,vwn').density_fit(), sigma=0.03, method='fermi')
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.kernel()
    assert mf.converged
    mf.mo_occ = np.asarray(mf.get_occ(mf.mo_energy))
    return mf, static_interaction(mf, alpha=12, ke_cutoff=30)


def of_water(mf, interaction, energies=None, tda=True, n=2):
    operator = KPointBSE.from_points(interaction, energies=mf.mo_energy if energies is None else energies, tda=tda)
    orbitals = MolecularOrbitals.from_mf(mf, [[0, 1, 2], [3, 4, 5, 6]])
    molecular = molecular_pairs(orbitals, operator.pairs.transitions, progress=None)
    return operator, orbitals, metal_diabats(operator, orbitals, molecular, n)


@pytest.mark.parametrize('images', [((0, 0, 0), (-1, 0, 0), (0, 0, 0)), ((0, 0, 0), (0, -1, 0), (1, 0, 0))])
def test_a_wrapped_molecule_is_the_same_molecule(images):
    """One hydrogen atom of water, or either in another direction, in the next cell."""
    z, found = np.array([0.4, 0.6, 0.8]) + 0.02j, []
    for case in (((0, 0, 0),) * 3, images):
        operator, orbitals, diabats = of_water(*water_on_a_row(case))
        a = coupling_spectrum(operator, diabats.p, z.real, 0.02).effective(z)
        found.append((orbitals.levels, orbitals.filling, diabats.molecular.norms, diabats.energies, a))
    print('levels', found[0][0], 'norms', found[0][2], 'diabats', found[0][3])
    assert len(found[0][2]) == 8 and found[0][2].min() > 0.9
    for whole, wrapped in zip(*found):
        assert np.abs(whole - wrapped).max() < 1e-6


@pytest.mark.parametrize('tda', [True, False])
def test_levels_a_few_mev_apart_at_k_and_minus_k(tda):
    """As the continuation from imaginary frequencies leaves them: the operator holds their mean; the diabats are refused beyond
    the error of a continuation; levels with time reversal stay as they are."""
    mf, interaction = water_on_a_row()
    if not tda:
        # As many points as there are independent products of the orbitals make the interpolating vectors, and V with them, less
        # symmetric. W at -Q misses the complex conjugate of W at Q by 1.0e-6 of its largest element with the 105 points of alpha 12,
        # 1.9e-7 with 100, 5e-9 with 80 and 6e-13 with 40; the full problem refuses 1e-6.
        interaction = static_interaction(mf, alpha=8, ke_cutoff=30)
    minus, e = conj_mapping(mf.cell, mf.kpts), np.asarray(mf.mo_energy)
    noise = 1e-4 * np.random.default_rng(3).normal(size=e.shape)
    levels = e + noise - noise[minus]                        # the mean keeps the order of levels and occupations
    assert np.abs(levels - levels[minus]).max() * MEV > 3.0
    got, want = (of_water(mf, interaction, x, tda) for x in (levels, e))
    assert np.abs(got[0].eps - want[0].eps).max() < 1e-13 and got[0].time_reversal
    assert np.abs(got[2].energies - want[2].energies).max() < 1e-9
    assert np.array_equal(KPointBSE.from_points(interaction, energies=e, tda=tda).eps, e)
    far = np.array(e)
    far[np.flatnonzero(minus != np.arange(len(minus)))[0], -1] += 2.0 * PBC_QP_CONTINUATION_SPREAD
    if tda:
        with pytest.raises(ValueError, match='more than the error of their continuation'):
            of_water(mf, interaction, far, n=1)
    else:
        with pytest.raises(ValueError, match='energies at k and -k differ'):
            of_water(mf, interaction, far, tda)


# --- a metal ----------------------------------------------------------------------

PITCH, RUNG, BOND, BOX = 1.1, 1.3, 0.75, (26.0, 16.0)        # A
FRAGMENTS = [[0, 1], list(range(2, 8))]


@functools.lru_cache(maxsize=None)
def ladder(distance):
    """H2 at a distance (A) from a ladder of hydrogen atoms, three rungs in the cell, on four k-points at 0.03 Ha, in LDA: two bands
    are partly filled at half of the k-points. Molecule and rungs point along y, across the ladder."""
    atoms = [('H', (0, distance, 0)), ('H', (0, distance + BOND, 0))] + [('H', (i * PITCH, y, 0)) for y in (0, -RUNG) for i in range(3)]
    cell = gto.M(a=np.diag([3 * PITCH, *BOX]), atom=atoms, basis='gth-szv', pseudo='gth-pade', precision=1e-8, verbose=0)
    mf = addons.smearing_(dft.KRKS(cell, cell.make_kpts([4, 1, 1]), xc='lda,vwn').density_fit(), sigma=0.03, method='fermi')
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    mf.mo_occ = np.asarray(mf.get_occ(mf.mo_energy))
    f = mf.mo_occ
    assert ((f > 0.1) & (f < 1.9)).sum() >= 4
    return mf, static_interaction(mf, alpha=12, ke_cutoff=30)


def on_the_ladder(distance, spin='singlet', states=None, tda=True):
    mf, interaction = ladder(distance)
    operator = KPointBSE.from_points(interaction, states=states, spin=spin, energies=mf.mo_energy, tda=tda)
    orbitals = MolecularOrbitals.from_mf(states or mf, FRAGMENTS)
    molecular = molecular_pairs(orbitals, operator.pairs.transitions, progress=None)
    return operator, orbitals, metal_diabats(operator, orbitals, molecular, 1)


def coupling_by_place(operator, orbitals, diabats, apply):
    """|K_QP p|^2 of the pairs with (both on the metal, one of them on the molecule)."""
    v = apply(diabats.p)
    v = (v - diabats.p @ (diabats.p.conj().T @ v))[:, 0]
    both, one, at = 0.0, 0.0, 0
    for w, (m, n, weight) in zip(orbitals.coefficients, operator.pairs.transitions):
        x = np.zeros((len(w), len(w)), complex)
        x[m, n] = v[at:at + len(m)] * np.sqrt(0.5 * weight)
        at += len(m)
        on = w @ w.conj().T
        off = np.eye(len(w)) - on
        both += np.linalg.norm(off.conj() @ x @ off) ** 2
        one += np.linalg.norm(on.conj() @ x @ off) ** 2 + np.linalg.norm(off.conj() @ x @ on) ** 2
    return both, one


def field_of_dipoles(y, *lengths):
    """Along y at a distance y (A) from a row of dipoles along x that point along y, repeated in the box, without its mean, which the
    exchange leaves out; 2/y^2 for one row (atomic units, for a unit density).

    lengths (A): of the two dipoles, for two that are not points. A minimal basis makes the transition density of H2 the difference
    of two spherical charges, (a^2 - b^2)/(2 sqrt(1 - S^2)), and that of a rung, summed along the ladder, the same with its own
    length: outside the charges two pairs of opposite line charges. Their energy is that of point dipoles averaged over both
    lengths, a factor sin(g l/2)/(g l/2) for each. To first order it is larger than at the centres by (b^2 + r^2)/24 f''/f, for
    one row (b^2 + r^2)/(4 y^2)."""
    gy, gz = (2.0 * np.pi * np.fft.fftfreq(200, 1.0 / 200) * BOHR_TO_ANGSTROM / x for x in BOX)
    square = gy[:, None] ** 2 + gz ** 2
    square[0, 0] = np.inf
    terms = gy[:, None] ** 2 / square * np.exp(-0.36 * square) * np.cos(gy[:, None] * y / BOHR_TO_ANGSTROM)
    for length in lengths:
        terms = terms * np.sinc(gy[:, None] * length / (2.0 * np.pi * BOHR_TO_ANGSTROM))
    return 4.0 * np.pi * BOHR_TO_ANGSTROM ** 2 / np.prod(BOX) * terms.sum()


def test_phases_at_every_k_change_nothing_with_the_two_electron_terms():
    """A(z) of the whole operator: the gauge of |h> and |e>, which the model without two-electron terms cannot see."""
    mf, _ = ladder(1.5)
    turned = copy.copy(mf)
    turned.mo_coeff = np.asarray(mf.mo_coeff) * np.exp(2j * np.pi * np.random.default_rng(7).random(np.shape(mf.mo_energy)))[:, None]
    z = np.array([0.4, 0.6, 0.8]) + 0.02j
    a = []
    for states in (mf, turned):
        operator, _, diabats = on_the_ladder(1.5, states=states)
        a.append(coupling_spectrum(operator, diabats.p, z.real, 0.02).effective(z))
    assert np.abs(a[0] - a[1]).max() < 1e-9
    assert np.abs(a[0].imag).max() > 1e-4


def test_hopping_and_energy_transfer_with_the_distance():
    """The hopping, from the levels alone, falls by the same factor on every step; the energy transfer is that of two dipoles with the
    lengths of the bond and of the rung (`field_of_dipoles`); a triplet, which has no exchange term, has none.

    THE BAR of the transfer. The law needs charges that do not overlap. The most diffuse Gaussian of the basis, 0.166 per square Bohr,
    changes the logarithm between two line charges at d by at most E1(0.166 d^2)/2. For the two nearest that is 0.6 % of the transfer
    at 3.0 A, 3 % at 2.5 A and nothing from 4.5 A on. So the ratio is asked to be constant to 1 % from 3.0 A on."""
    distances, hopping, transfer = (2.0, 2.5, 3.0, 4.5, 6.0, 7.5), [], []
    for distance in distances:
        operator, orbitals, diabats = on_the_ladder(distance)
        levels = level_differences(operator.pairs.transitions, operator.eps)
        hopping.append(coupling_by_place(operator, orbitals, diabats, levels.apply)[1])
        both, _ = coupling_by_place(operator, orbitals, diabats, operator.apply)
        centres = distance + 0.5 * (BOND + RUNG)
        transfer.append(np.sqrt(both) / abs(field_of_dipoles(centres, BOND, RUNG)))
    print('hopping (Ha^2)', hopping, '\ntransfer over the field of dipoles of the two lengths', transfer)
    steps = np.array(hopping[:2]) / hopping[1:3]
    assert np.all(steps > 4.0) and abs(steps[1] / steps[0] - 1.0) < 0.4
    assert hopping[3] < 1e-3 * hopping[0]
    assert np.ptp(transfer[2:]) < 0.01 * np.mean(transfer[2:])
    operator, orbitals, diabats = on_the_ladder(4.5, 'triplet')
    assert np.sqrt(coupling_by_place(operator, orbitals, diabats, operator.apply)[0]) < 1e-3 * transfer[3] * abs(
        field_of_dipoles(4.5 + 0.5 * (BOND + RUNG), BOND, RUNG))


def test_a_fold_from_end_to_end():
    """The poles of the diabat's propagator against the resolvent of the whole matrix, and the sum rule of J."""
    operator, _, diabats = on_the_ladder(1.5)
    assert 0.9 < diabats.molecular.norms[0] < 0.99 and not diabats.molecular.flags
    omega, eta = diabats.energies[0], 0.03
    fold = spectral_fold(operator, diabats.p, omega, omega + 0.5, 0.2, [omega], eta, progress=None)
    K = operator.apply(np.eye(operator.dim, dtype=complex))
    z = np.linspace(omega - 0.1, omega + 0.1, 5) + 1j * eta
    want = np.array([np.vdot(diabats.p[:, 0], np.linalg.solve(x * np.eye(len(K)) - K, diabats.p[:, 0])) for x in z])
    assert np.abs(1.0 / (z - fold.spectrum.effective(z)[:, 0, 0]) - want).max() < 1e-6 * np.abs(want).max()
    assert np.abs(fold.propagator(z)[:, 0, 0] - want).max() < 0.01 * np.abs(want).max()
    v = K @ diabats.p
    assert abs(fold.spectrum.coupling.moment(0)[0, 0] - (np.vdot(v, v) - fold.spectrum.k_pp[0, 0] ** 2)) < 1e-9
    rate = 2.0 * np.pi * fold.model.density(fold.levels, eta)[0, 0, 0].real
    print(f'level {fold.levels[0]:.4f} Ha, width {rate * MEV:.0f} meV at eta = {eta} Ha')
    assert rate > 0.0


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
