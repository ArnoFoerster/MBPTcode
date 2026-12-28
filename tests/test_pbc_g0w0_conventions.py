"""What the exchange, the levels and the correlation of one-shot G0W0 with k-points agree on.

  * the exchange comes from the integrals of the mean field, which stay as they are, whatever these made before;
  * a Coulomb kernel other than pyscf's acts on the exchange as on the correlation;
  * Sigma_c is read at the distance from its poles that the levels of the mean field have, whatever constant the exchange
    of the two holds;
  * a run without the q -> 0 term of the screened interaction says so, once, and only where it matters;
  * a Gaussian fit of the mean field without functions that its orbital products need is flagged, once, on every route that
    reads it, and nothing else changes.
"""
import copy
import functools
import hashlib
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import df, dft, gto, scf, tools
from pyscf.pbc.tools import madelung

from src.Base.numerical_flags import collecting, gathered
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.Periodic import pbc_integrals, pbc_isdf_gw, pbc_self_energy
from src.SingleReference.Periodic.pbc_bse_operator import _without_exxdiv
from src.SingleReference.Periodic.pbc_casida import build_static_W_all_Q
from src.SingleReference.Periodic.pbc_gdf_build import DistributedGDF, FileGDF
from src.SingleReference.Periodic.pbc_head import refuse_head
from src.SingleReference.Periodic.pbc_head_limit import PeriodicHeadMissing
from src.SingleReference.Periodic.pbc_integrals import FitLacksFunctions, PBCDFIntegrals, get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_rpa import even_tempered_fitting_basis
from src.SingleReference.Periodic.pbc_rpa_damping import make_coulG_damped, nyquist_params
from src.SingleReference.Periodic.pbc_scgw import scgw_k
from src.SingleReference.Periodic.pbc_scgw_sigma import KPointDFScreening
from src.SingleReference.Periodic.pbc_self_energy import (ExchangeCorrection, as_exchange_correction,
                                                          get_exchange_minus_vxc, qp_energy_g0w0,
                                                          solve_bse_all_q, solve_rpa_all_q)


def hydrogen(dimension=3, height=3.0):
    """H2 with its axis along the chain or, as a slab, along the vacuum."""
    if dimension == 2:
        atom, a = 'H 0 0 -0.37; H 0 0 0.37', np.diag([3.0, 3.0, height])
    else:
        atom, a = 'H 0 0 0; H 0 0 0.8', np.diag([3.0, 3.0, 2.4])
    return gto.M(atom=atom, a=a, basis='gth-szv', pseudo='gth-pade', dimension=dimension, verbose=0)


@functools.lru_cache(maxsize=None)
def chain(exxdiv):
    """(cell, mean field, integrals) of an H2 chain on 1x1x3, density-fitted Hartree-Fock."""
    cell = hydrogen()
    mf = scf.KRHF(cell, cell.make_kpts([1, 1, 3]), exxdiv=exxdiv).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return cell, mf, PBCDFIntegrals.from_scf(cell, mf)


def names(call):
    """The flags that `call()` raises."""
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        call()
    return [entry['flag'] for entry in flags]


# --- the exchange -----------------------------------------------------------

def test_a_hartree_fock_start_has_no_exchange_correction():
    """The potential of the mean field is the exchange of the same integrals."""
    for exxdiv in (None, 'ewald'):
        _, mf, _ = chain(exxdiv)
        off = np.abs(get_exchange_minus_vxc(mf, exxdiv=exxdiv).value).max()
        print(f'exxdiv {exxdiv}: {off:.1e} Ha')
        assert off < 1e-9


def test_the_exchange_leaves_the_integrals_of_the_mean_field_alone():
    """A functional without exact exchange has a file with the pairs k = k' only."""
    cell = hydrogen()
    mf = dft.KRKS(cell, cell.make_kpts([1, 1, 3]), xc='pbe').density_fit()
    mf.kernel()
    assert mf.converged

    def state():
        with open(mf.with_df._cderi, 'rb') as f:
            return mf.with_df, mf.with_df._j_only, mf.with_df._cderi, hashlib.sha256(f.read()).hexdigest()

    before = state()
    assert before[1]
    first = get_exchange_minus_vxc(mf).value
    assert state() == before

    full = dft.KRKS(cell, mf.kpts, xc='pbe').density_fit()
    full.with_df.build(j_only=False)
    full.mo_coeff, full.mo_energy, full.mo_occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    assert np.abs(first - get_exchange_minus_vxc(full).value).max() < 1e-9


def bare(cell, q, Gv):
    return tools.get_coulG(cell, k=q, mesh=cell.mesh, Gv=Gv)


def test_the_kernel_scales_the_exchange():
    """On a mean field whose own exchange is from the FFT grid: with no interaction nothing is left of Sigma_x, with
    half of it one half, at a k-point that is not its own inverse as well."""
    cell = hydrogen()
    mf = scf.KRHF(cell, cell.make_kpts([1, 1, 3]), exxdiv=None)
    mf.kernel()
    assert mf.converged
    v = np.asarray(mf.get_veff()) - np.asarray(mf.get_j())
    exchange = np.array([np.einsum('pi,pq,qi->i', c.conj(), x, c).real for c, x in zip(mf.mo_coeff, v)])
    for share in (0.0, 0.5, 1.0):
        got = get_exchange_minus_vxc(mf, coulG_fn=lambda cell, q, Gv: share * bare(cell, q, Gv)).value
        assert np.abs(got - (share - 1.0) * exchange).max() < 1e-8
    one = get_exchange_minus_vxc(mf, coulG_fn=lambda *args: 0.5 * bare(*args), kn=1, states=[0]).value
    assert abs(one[1, 0] + 0.5 * exchange[1, 0]) < 1e-8 and np.isnan(one).sum() == one.size - 1


def test_the_exchange_of_a_slab_does_not_feel_the_vacuum():
    """Neither with pyscf's truncated kernel nor with a damped one. The value -pi L^2/2 of the first at q + G = 0 belongs to it:
    a kernel without it moves an occupied level by -pi L/(2 N A)."""
    def without_zero(cell, q, Gv):
        return np.where(np.linalg.norm(q + Gv, axis=1) < 1e-9, 0.0, bare(cell, q, Gv))

    levels = []
    for height in (14.0, 18.0):
        cell = hydrogen(2, height)
        kpts = cell.make_kpts([2, 2, 1])
        mf = dft.KRKS(cell, kpts, xc='pbe').density_fit()
        mf.kernel()
        assert mf.converged
        damped = make_coulG_damped(*nyquist_params(cell, [2, 2, 1])[:2])
        own, same, *others = [get_exchange_minus_vxc(mf, coulG_fn=kernel).value[0, 0]
                              for kernel in (None, bare, damped, without_zero)]
        assert abs(same - own) < 1e-12
        levels.append([own] + others)
    truncated, damped, lost = np.diff(levels, axis=0)[0]
    expected = -np.pi * 4.0 / 0.529177 / (2 * len(kpts) * np.linalg.norm(np.cross(*cell.lattice_vectors()[:2])))
    print(f'4 A more vacuum: truncated {truncated:.1e} Ha, damped {damped:.1e} Ha, without q + G = 0 {lost:.5f} Ha '
          f'(expected {expected:.5f}); the damped kernel moves the level by {levels[-1][1] - levels[-1][0]:.4f} Ha')
    assert abs(truncated) < 1e-3 and abs(damped) < 1e-3
    assert abs(lost - expected) < 1e-3


def test_the_driver_hands_its_kernel_to_the_exchange(monkeypatch):
    cell, mf, _ = chain(None)
    seen = {}

    def record(*args, **kw):
        seen.update(kw)
        return get_exchange_minus_vxc(*args, **kw)

    def kernel(cell, q, Gv):
        return 0.5 * bare(cell, q, Gv)

    monkeypatch.setattr(pbc_isdf_gw, 'get_exchange_minus_vxc', record)
    assert np.isfinite(pbc_isdf_gw.qp_energy_thc(cell, mf, alpha=8, states=[0], coulG_fn=kernel)).all()
    assert seen['coulG_fn'] is kernel and seen['states'] == [0]


def test_a_kernel_and_exxdiv_are_refused_together():
    cell, mf, _ = chain('ewald')
    for call in (lambda: get_exchange_minus_vxc(mf, exxdiv='ewald', coulG_fn=bare),
                 lambda: pbc_isdf_gw.qp_energy_thc(cell, mf, alpha=8, exxdiv='ewald', coulG_fn=bare)):
        with pytest.raises(ValueError, match='twice'):
            call()


# --- the levels ---------------------------------------------------------------

@pytest.mark.parametrize('start', [None, 'ewald'])
def test_the_constant_of_the_exchange_moves_the_occupied_level_alone(start):
    """By the Madelung constant, whichever convention the mean field has: the correlation does not see it."""
    cell, mf, d = chain(start)
    xi, eig = madelung(cell, mf.kpts), solve_rpa_all_q(d)
    levels = {}
    for exxdiv in (None, 'ewald'):
        x = get_exchange_minus_vxc(mf, exxdiv=exxdiv)
        levels[exxdiv] = np.array([
            [qp_energy_g0w0(d, eig, 1, n, exchange_minus_vxc=x[1, n])['qp'] for n in (0, 1)],
            pbc_isdf_gw.qp_energy_thc(cell, mf, alpha=8, states=[0, 1], kn=1, exxdiv=exxdiv)])
        handed = pbc_isdf_gw.qp_energy_thc(cell, mf, alpha=8, states=[0, 1], kn=1, exchange_minus_vxc=x[1, [0, 1]])
        assert np.abs(handed - levels[exxdiv][1]).max() < 1e-9
    assert np.isfinite(levels[None]).all()
    assert np.abs(levels[None] - levels['ewald'] - [xi, 0.0]).max() < 1e-8
    # without a correction it is the start's own convention
    assert abs(qp_energy_g0w0(d, eig, 1, 0)['qp'] - levels[start][0, 0]) < 1e-8


def test_the_value_of_a_kernel_at_zero_moves_the_level_alone():
    """pyscf's kernel with xi N V at q + G = 0 is the exchange with exxdiv='ewald'. A start that has it already keeps its
    level, whatever the integrals say of their kernel."""
    cell, mf, d = chain('ewald')
    xi, eig = madelung(cell, mf.kpts), solve_rpa_all_q(d)

    def lattice(cell, q, Gv):
        v = np.array(bare(cell, q, Gv))
        v[np.linalg.norm(q + Gv, axis=1) < 1e-9] = xi * len(mf.kpts) * cell.vol
        return v

    x, own = get_exchange_minus_vxc(mf, coulG_fn=lattice), qp_energy_g0w0(d, eig, 1, 0)['qp']
    assert np.abs(x.value).max() < 1e-5 and np.abs(x.shift).max() < 1e-5
    for says in (lattice, None):                    # None: more than one kernel, as with a reaction field
        other = PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy, d.mo_occ, d.kpts, cell=cell, mf=mf)
        other.coulG_fn = says
        assert abs(qp_energy_g0w0(other, eig, 1, 0, exchange_minus_vxc=x[1, 0])['qp'] - own) < 1e-5
        none = get_exchange_minus_vxc(mf)[1, 0]
        assert abs(qp_energy_g0w0(other, eig, 1, 0, exchange_minus_vxc=none)['qp'] - own - xi) < 1e-7


def test_the_shift_counts_the_exact_exchange_of_the_start():
    """All of it in Hartree-Fock, a quarter in PBE0, none in PBE, for every treatment of q + G = 0."""
    cell = hydrogen()
    kpts = cell.make_kpts([1, 1, 3])
    xi = madelung(cell, kpts)
    for xc, share in ((None, 1.0), ('hf', 1.0), ('pbe0', 0.25), ('pbe', 0.0)):
        mf = (scf.KRHF(cell, kpts) if xc is None else dft.KRKS(cell, kpts, xc=xc)).density_fit()
        mf.kernel()
        assert mf.converged and mf.exxdiv == 'ewald'
        mf.mo_occ = np.array([[1.5, 0.5]] * 3)
        without, own = get_exchange_minus_vxc(mf), get_exchange_minus_vxc(mf, exxdiv='ewald')
        assert np.abs(without.shift - share * xi * np.array([0.75, 0.25])).max() < 1e-9
        assert np.abs(own.shift).max() < 1e-9
        half = get_exchange_minus_vxc(mf, coulG_fn=lambda *a: 0.5 * bare(*a))
        assert np.abs((half.shift - own.shift) - share * (half.value - own.value)).max() < 1e-9
        if xc is None:
            assert np.array_equal(without.shift, without.value)


def test_another_cutoff_of_the_exchange_is_not_the_madelung_constant():
    """The sphere of exxdiv='vcut_sph' on the FFT grid: the level of the start moves by the change of its exchange."""
    cell = hydrogen()
    mf = scf.KRHF(cell, cell.make_kpts([2, 2, 2]))
    mf.kernel()
    assert mf.converged
    x = get_exchange_minus_vxc(mf, exxdiv='vcut_sph')
    assert np.array_equal(x.shift, x.value) and 1e-4 < np.abs(x.value).max() < 0.5 * madelung(cell, mf.kpts)


def test_a_static_term_is_no_shift():
    x = ExchangeCorrection(np.array([0.3, 0.1]), np.array([0.2, 0.0]))
    for y in (x + np.array([0.05, -0.05]), np.array([0.05, -0.05]) + x):
        assert np.allclose(y.value, [0.35, 0.05]) and np.array_equal(y.shift, x.shift)
    one = np.float64(0.05) + x[0]
    assert (one.value, one.shift) == (0.35, 0.2)
    listed = as_exchange_correction([x[0], x[1]], None)
    assert np.array_equal(listed.value, x.value) and np.array_equal(listed.shift, x.shift)


def test_the_exchange_says_how_it_treats_the_zero_transfer():
    """From a Kohn-Sham start the shift is zero with and without the Madelung constant, so the convention is told apart."""
    _, mf, _ = chain('ewald')
    x = get_exchange_minus_vxc(mf, exxdiv='ewald')
    assert x.exxdiv == x[0, 1].exxdiv == (x[0] + 0.1).exxdiv == (0.1 + x[0]).exxdiv == 'ewald'
    assert as_exchange_correction([x[0, 0], x[0, 1]], mf).exxdiv == 'ewald'
    other = get_exchange_minus_vxc(mf)
    assert other.exxdiv is None and as_exchange_correction([x[0, 0], other[0, 1]], mf).exxdiv is None


def test_what_the_head_does_not_go_with():
    """The Madelung constant missing in Sigma_x, or in the levels of a start with exact exchange; a kernel of the caller's."""
    cell, mf, _ = chain('ewald')
    none, pbe = chain(None)[1], dft.KRKS(cell, mf.kpts, xc='pbe', exxdiv=None)
    hybrid = dft.KRKS(cell, mf.kpts, xc='pbe0', exxdiv=None)
    for start in (mf, pbe):
        refuse_head(start, 'ewald')
    for start, exxdiv, kernel, text in ((mf, None, False, 'screens the exchange head'), (none, 'ewald', False, 'needs one made'),
                                        (hybrid, 'ewald', False, 'needs one made'), (pbe, 'ewald', True, 'kernel of your own'),
                                        (None, 'ewald', False, 'needs the mean field')):
        with pytest.raises(ValueError, match=text):
            refuse_head(start, exxdiv, kernel)


def test_a_plain_number_needs_a_start_without_exact_exchange():
    cell, mf, d = chain('ewald')
    eig = solve_rpa_all_q(d)
    for call in (lambda: qp_energy_g0w0(d, eig, 0, 0, exchange_minus_vxc=0.1),
                 lambda: pbc_isdf_gw.qp_energy_thc(cell, mf, alpha=8, states=[0], exchange_minus_vxc=[0.1])):
        with pytest.raises(ValueError, match='hold exact exchange'):
            call()
    with pytest.raises(ValueError, match='has its own'):
        pbc_isdf_gw.qp_energy_thc(cell, mf, alpha=8, states=[0], exxdiv='ewald',
                                  exchange_minus_vxc=ExchangeCorrection(np.zeros(1), np.zeros(1)))
    # integrals that do not know their mean field, and one without exact exchange
    alone = PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy, d.mo_occ, d.kpts, cell=cell)
    kohn_sham = PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy, d.mo_occ, d.kpts, cell=cell,
                               mf=dft.KRKS(cell, mf.kpts, xc='pbe'))
    a, b = (qp_energy_g0w0(x, eig, 0, 0, exchange_minus_vxc=0.01)['qp'] for x in (alone, kohn_sham))
    assert a == b


class Reached(Exception):
    """The driver got past the checks."""


def test_the_driver_checks_its_reference_and_its_grid(monkeypatch):
    """Two levels filled at every k-point hold twice the electrons of the chain; one frequency integrates no transition."""
    def stop(*args, **kwargs):
        raise Reached

    cell, mf, _ = chain(None)
    full = copy.copy(mf)
    full.mo_occ = 2.0 * np.ones(np.shape(mf.mo_occ))
    for start, settings, where, name in ((full, {}, 'chemical_potential_from_mf', 'electron_count_differs'),
                                         (mf, dict(nw_screening=1), 'sigma_c_minimax_levels', 'frequency_grid_too_narrow')):
        flags = []
        with monkeypatch.context() as patch, collecting(flags), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            patch.setattr(pbc_isdf_gw, where, stop)
            with pytest.raises(Reached):
                pbc_isdf_gw.qp_energy_thc(cell, start, alpha=8, states=[0], **settings)
        assert name in [entry['flag'] for entry in flags]


# --- the missing q -> 0 term ------------------------------------------------

def test_the_missing_head_is_flagged_once_per_run():
    cell, mf, d = chain(None)
    rpa, W_all = solve_rpa_all_q(d), build_static_W_all_Q(d)
    assert names(lambda: qp_energy_g0w0(d, rpa, 0, 0)).count('pbc_gw_no_head') == 1
    assert names(lambda: solve_bse_all_q(d, W_all)).count('pbc_bse_no_head') == 1
    assert names(lambda: pbc_isdf_gw.qp_energy_thc(cell, mf, alpha=8, states=[0, 1])
                 ).count('pbc_gw_no_head') == 1
    with pytest.warns(PeriodicHeadMissing, match=f'xi = {madelung(cell, mf.kpts):.4g} Ha'):
        solve_bse_all_q(d, W_all)


def test_a_kernel_with_a_value_at_zero_and_a_slab_are_not_flagged():
    _, mf, d = chain(None)
    W_all = build_static_W_all_Q(d)
    own = PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy, d.mo_occ, d.kpts, cell=d.cell, mf=mf)
    own.coulG_fn = lambda cell, q, Gv: 1.0 / (1.0 + np.linalg.norm(q + Gv, axis=1) ** 2)
    flat = d.cell.copy()                    # the same lattice, so that the k-points stay a mesh of it
    flat.dimension = 2
    slab = PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy, d.mo_occ, d.kpts, cell=flat, mf=mf)
    for integrals in (own, slab):
        assert 'pbc_bse_no_head' not in names(lambda: solve_bse_all_q(integrals, W_all))


# --- a fit that lacks functions ---------------------------------------------

SMALL_FIT = 'pbc_fit_lacks_functions'


def crystal(atoms, a, basis):
    one, two = atoms.split()
    return gto.M(a=a / 2 * (np.ones((3, 3)) - np.eye(3)), atom=[(one, (0, 0, 0)), (two, (a / 2,) * 3)], basis=basis,
                 pseudo='gth-pbe', verbose=0)


def said_of(cell, auxbasis):
    """What the message names as missing in the fit `auxbasis`, '' without the flag."""
    fit, flags = df.GDF(cell, cell.make_kpts([1, 1, 1])), []
    fit.auxbasis = auxbasis
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pbc_integrals.warn_of_small_fit(fit)
    assert [entry['flag'] for entry in flags] in ([], [SMALL_FIT])
    return flags[0]['message'].split('lacks functions: ')[1].split('. ')[0] if flags else ''


def test_which_fits_lack_functions():
    """Highest shell plus the highest occupied one, p at least: f for Li with a d shell (2 + 1), h for Cu with an f shell and
    occupied d (3 + 2)."""
    salt = crystal('Li F', 4.026, 'gth-dzvp')
    whole = even_tempered_fitting_basis(salt)
    without = lambda basis, *gone: {x: [s for s in shells if (x, s[0]) not in gone] for x, shells in basis.items()}
    assert said_of(salt, None) == said_of(salt, 'def2-tzvp-ri') == 'f on Li'
    assert said_of(salt, whole) == said_of(salt, 'weigend') == said_of(salt, 'def2-universal-jkfit') == ''
    assert said_of(salt, without(whole, ('Li', 4), ('F', 4))) == ''
    assert said_of(salt, without(whole, ('Li', 2), ('Li', 3), ('F', 3))) == 'f on F, d and f on Li'
    copper = crystal('Cu Cu', 5.1, 'gth-dzvp-molopt-sr')
    whole = even_tempered_fitting_basis(copper)
    assert said_of(copper, without(whole, ('Cu', 6))) == '' and said_of(copper, without(whole, ('Cu', 5))) == 'h on Cu'


def mended(mf):
    """`mf` after the two lines of the message about its fit."""
    flags = []
    with collecting(flags), pytest.warns(FitLacksFunctions):
        pbc_integrals.warn_of_small_fit(mf.with_df)
    lines = [line.strip() for line in flags[0]['message'].split('\n') if line.startswith('    ')]
    assert len(lines) == 2
    space = {'mf': mf}
    exec('\n'.join(lines), space)
    return space['mf']


@pytest.mark.parametrize('atoms, missing', [('H1 0 0 0; H2 0 0 0.8', 'f on H1, f on H2'),
                                            ('H 0 0 0; H 0 0 0.8; ghost-H 0 0 1.6', 'f on GHOST-H, f on H')])
def test_atoms_under_another_name_than_their_basis(atoms, missing):
    """Labels and ghosts take the basis given for the element; the lines of the message serve them too."""
    cell = gto.M(atom=atoms, a=np.diag([3.0, 3.0, 2.4]), pseudo='gth-pade', verbose=0,
                 basis={'H': gto.basis.load('gth-szv', 'H') + [[1, [0.8, 1.0]], [2, [1.0, 1.0]]]})
    whole = even_tempered_fitting_basis(cell)
    cut = {'H': [shell for shell in whole['H'] if shell[0] < 3]}
    assert said_of(cell, whole) == '' and said_of(cell, cut) == missing
    mf = scf.KRHF(cell, cell.make_kpts([1, 1, 1])).density_fit(auxbasis=cut)
    assert said_of(cell, mended(mf).with_df.auxbasis) == ''
    # a fit of its own for one of the two: the other one is named alone
    symbols = [cell.atom_symbol(i) for i in range(cell.natm)]
    assert said_of(cell, {symbols[0]: whole['H'], symbols[-1]: cut['H']}) == f'f on {symbols[-1]}'


@functools.lru_cache(maxsize=None)
def small_fit():
    """A PBE mean field of the H2 chain with p and d shells, on pyscf's own fit, which stops at d for H."""
    cell = hydrogen()
    cell.basis = {'H': gto.basis.load('gth-szv', 'H') + [[1, [0.8, 1.0]], [2, [1.0, 1.0]]]}
    cell.build()
    mf = dft.KRKS(cell, cell.make_kpts([1, 1, 2]), xc='pbe').density_fit()
    mf.kernel()
    assert mf.converged
    return mf


def fresh(mf):
    """`mf`, whose fit nothing has looked at yet."""
    vars(mf.with_df).pop('_lacks_functions', None)
    return mf


def one_shot(mf):
    """One G0W0 level over the poles of the density-fitted integrals."""
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    x = get_exchange_minus_vxc(mf)
    return qp_energy_g0w0(d, solve_rpa_all_q(d), 0, 0, exchange_minus_vxc=x[0, 0], npts=5)


def thc(mf):
    return pbc_isdf_gw.qp_energy_thc(mf.cell, mf, npoints=60, states=[0], nw_screening=16, nw_sigma=16)


def test_a_small_fit_is_warned_of_once_and_reaches_every_record():
    """One G0W0 calculation reads the fit through `from_scf` and twice through the exchange; a second one needs the entry too."""
    mf, records = fresh(small_fit()), []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for run in (one_shot, one_shot, thc):
            flags = []
            with collecting(flags):
                run(mf)
            records.append(gathered(flags))
    assert sum(issubclass(w.category, FitLacksFunctions) for w in caught) == 1
    assert [[entry['flag'] for entry in record].count(SMALL_FIT) for record in records] == [1, 1, 1]


def test_interpolation_points_do_not_hide_the_fit_behind_the_exchange():
    """Nothing but the exchange reads the fit there."""
    assert SMALL_FIT in names(lambda: thc(fresh(small_fit())))


def test_every_source_of_the_factors_says_it():
    """A file that holds every pair already as well, and factors built over the ranks, once in the record of all ranks."""
    mf = fresh(small_fit())
    kpts, every = np.asarray(mf.kpts), np.arange(2)
    kplus = get_momentum_transfer_map(mf.cell, kpts)
    PBCDFIntegrals.from_scf(mf.cell, mf)
    file = fresh(mf).with_df._cderi
    assert names(lambda: FileGDF(mf.with_df)(kpts, kplus, every)).count(SMALL_FIT) == 1
    assert mf.with_df._cderi == file
    fresh(mf)

    def rank(comm):
        flags = []
        with collecting(flags):
            DistributedGDF(mf.with_df)(kpts, kplus, every[comm.Get_rank()::2])
        return gathered(flags)

    with pytest.warns(FitLacksFunctions):
        records = run_simulated(rank, 2)
    assert [[entry['flag'] for entry in record] for record in records] == [[SMALL_FIT]] * 2


def test_the_message_gives_lines_that_mend_the_fit():
    mf = fresh(small_fit())
    better = mended(mf)
    assert better.with_df is not mf.with_df
    better.kernel()
    assert better.converged
    assert SMALL_FIT not in names(lambda: one_shot(better)) + names(lambda: thc(better))


def on_the_levels_of(mf, xc, exxdiv, range_separated):
    """A mean field with the levels of `mf`, J and K from pyscf's range-separated builder or from plane waves."""
    out = scf.KRHF(mf.cell, mf.kpts) if xc is None else dft.KRKS(mf.cell, mf.kpts, xc=xc)
    out.exxdiv = exxdiv
    out = out.density_fit()                      # the same atom-centred grid for both
    if range_separated:
        out = out.jk_method('RS')
    else:
        out.with_df = df.FFTDF(mf.cell, mf.kpts)
    out.mo_coeff, out.mo_energy, out.mo_occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    return out


@functools.lru_cache(maxsize=None)
def exchange_from_plane_waves(xc):
    return get_exchange_minus_vxc(on_the_levels_of(small_fit(), xc, 'ewald', False), exxdiv='ewald').value


@pytest.mark.parametrize('before', ['get_veff', 'get_j'])
@pytest.mark.parametrize('xc', ['pbe', 'pbe0', None])
def test_the_range_separated_builder_starts_anew(xc, before):
    """That of the mean field has made J, or J and K, and adds them to what it makes next."""
    want = exchange_from_plane_waves(xc)
    other = on_the_levels_of(small_fit(), xc, 'ewald', True)
    getattr(other, before)()
    builder, held = other.rsjk, other.rsjk._last_vs
    for _ in range(2):
        off = np.abs(get_exchange_minus_vxc(other, exxdiv='ewald').value - want).max()
        print(f'{xc} after {before}: {off:.1e} Ha')
        assert off < 1e-7
    assert other.rsjk is builder and builder._last_vs is held


def test_the_levels_without_their_exxdiv_start_anew_too():
    """For a truncated exchange they come from a Fock matrix."""
    mf = small_fit()
    want = _without_exxdiv(on_the_levels_of(mf, None, 'vcut_sph', False))
    other = on_the_levels_of(mf, None, 'vcut_sph', True)
    other.get_j()
    builder, held = other.rsjk, other.rsjk._last_vs
    assert np.abs(_without_exxdiv(other) - want).max() < 1e-7
    assert other.rsjk is builder and builder._last_vs is held


def test_an_exchange_without_the_fit_is_not_flagged():
    """pyscf's range-separated exchange builder: the Gaussian fit makes the nuclear attraction alone. The integrals of
    `from_scf` still come from it."""
    mf = small_fit()
    other = on_the_levels_of(mf, 'pbe', 'ewald', True)
    assert isinstance(other.with_df, df.GDF)
    assert SMALL_FIT not in names(lambda: get_exchange_minus_vxc(other))
    assert SMALL_FIT in names(lambda: PBCDFIntegrals.from_scf(other.cell, other))


def test_a_screening_made_before_hands_its_flag_to_every_run():
    mf = small_fit()
    settings = Numerics(pbc_scgw={'beta': 100.0, 'max_cycle': 1})
    said = []

    def run():
        said.append([entry['flag'] for entry in scgw_k(mf, numerics=settings, screening=screening).numerical_flags])

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        screening = KPointDFScreening(fresh(mf), numerics=settings)
    outside = [names(run), names(run)]
    assert [flags.count(SMALL_FIT) for flags in said + outside] == [1, 1, 1, 1]


def test_the_flag_changes_no_number(monkeypatch):
    """The numbers without the check come first: a check that touched the fit would leave it changed. Two runs of pyscf with several threads
    differ in their last digits, another fit by far more than the bar."""
    small_fit().with_df.build(j_only=False)

    def numbers():
        mf = fresh(small_fit())
        return [*PBCDFIntegrals.from_scf(mf.cell, mf).L, get_exchange_minus_vxc(mf).value]

    with monkeypatch.context() as patch:
        for module in (pbc_integrals, pbc_self_energy):
            patch.setattr(module, 'warn_of_small_fit', lambda fit: None)
        without = numbers()
    with pytest.warns(FitLacksFunctions):
        checked = numbers()
    off = max(np.abs(a - b).max() for a, b in zip(checked, without, strict=True))
    print(f'with and without the check: {off:.1e}')
    assert off < 1e-10


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
