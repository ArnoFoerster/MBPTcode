"""A fitted pole model keeps the quasiparticle it was fitted for.

The vector fit (`sum_over_poles.fit_poles`) relocates its poles where the
imaginary-axis data cannot pin them, and merges the ones it piles onto each
other. Left short, the set can miss the region a valence orbital's
quasiparticle needs: Sigma^c_pp is then a comb of poles whose every root is a
satellite. The case kept here is acetaldehyde/cc-pVDZ on PBE0 at a geometry of
its S1 walk, orbital 9 (an occupied valence orbital, eps -0.396 Ha): its
merged set of 9 poles has no root above Z = 0.008, while every set that is not
short puts the quasiparticle at -0.489 Ha with Z 0.87.

The data file holds what the quasiparticle solve read for that orbital: its
contraction wc on the Gauss-Legendre frequencies, the orbital energies, the
occupied count, the static term <Sigma_x - v_xc> and the merged set the fit
returns.

What breaks each test:
  * the reference keeping a fitted set with no quasiparticle
    (`_refit_lost_quasiparticles` returning nothing): no start poles are
    frozen for the orbital and no 'sop_qp_root_refit' flag is raised.
  * the freeze not taking the refit in (`freeze_qp_branch`): the orbital's
    fitted poles and satellite root are frozen, or the merge of the refit
    into the solve's poles fails on the orbital's integer key.
  * a quasiparticle-Hamiltonian group fitted to its trace: group [7, 8] of
    the same walk (second data file: its diagonal and off-diagonal
    contractions, static block and diagonal roots at the refreeze that fits
    its common poles). Its common poles are one vector fit of both members'
    contractions (`group_poles`); on the 8 poles fitted to the trace orbital
    8 has no root above Z = 0.044, and H = e0 + Sigma^c[H] has several
    self-consistent roots, one ulp of any input or another thread count
    moving Newton between them (z [0.045, 0.839], [0.015, 0.831], ...). On
    the group's fit Newton converges to one quasiparticle per member, the
    same root after one ulp of every input, with no group flagged weak or
    failed.
  * a group's poles kept as the bare union of its members' fits: 21 poles
    with a pole basis of condition number 4.6e17, on which the amplitudes'
    pseudoinverse truncates by rounding; the group's fit is no worse
    conditioned than its log-spaced start.
  * a group's fit to every eighth column of its members' contractions, or to
    their trace: s-triazine's group [13, 14, 15] at the reference geometry
    (PBE0/def2-TZVPP, ISDF, third data file: its contractions, e0 and seed)
    has no converged H on them (Newton stops at its step limit, a member at
    Z near 0); on the fit to every element it converges, every member a
    quasiparticle.
  * a group's fit that depends on the basis of its orbitals: to the members'
    diagonal elements alone, or started from or bounded by each member's
    own fit. Both data files' groups, rotated (W -> U W U^T), then get poles
    up to 5e-2 apart; the fit to every element from the log-spaced start
    moves them by less than 1e-7.
"""
import pathlib
import warnings

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import (QP_WINDOW_Z_MIN, SOP_N_POLES,
                                         SOP_QP_REFIT_Z_MIN)
from src.Base.numerics.numerics import Numerics
from src.Base.orbital_spaces import ov_energies
from src.SingleReference.GW.sum_over_poles import (group_poles,
                                                   initial_poles,
                                                   merge_poles,
                                                   pole_amplitudes,
                                                   pole_basis_condition,
                                                   pole_denominators,
                                                   qp_energy_sop, sop_from_wc,
                                                   subspace_hamiltonian,
                                                   subspace_pole_strengths,
                                                   subspace_residues)
from src.gradients.gwbse.qp_set import QuasiparticleSet

DATA = pathlib.Path(__file__).resolve().parent / 'data' / 'acetaldehyde_sop_orbital9.npz'
TRIAZINE = pathlib.Path(__file__).resolve().parent / 'data' / 'triazine_qp_group_13_15.npz'
ORBITAL = 9


def _case():
    with np.load(DATA) as z:
        return {k: z[k] for k in z.files}


def _root(case, poles):
    amp = pole_amplitudes(case['wc'], poles, case['nu'])
    return qp_energy_sop(ORBITAL, amp, poles, case['eps'], int(case['nocc']),
                         xc_correction=float(case['xc_correction']))


def test_the_merged_set_had_lost_the_quasiparticle():
    """The case exercises the defect: the set a fit to every eighth column
    merged short (recorded), and on it the root of largest weight is a
    satellite far below the orbital energy, below the refit's bound."""
    case = _case()
    p = case['merged_poles']
    w, z = _root(case, p)
    assert p.size < SOP_N_POLES
    assert z < SOP_QP_REFIT_Z_MIN
    assert w < -0.8


def test_the_production_fit_keeps_the_quasiparticle():
    """Placed on every column, summed over each degenerate block
    (`degenerate_column_sums`), the production fit keeps every pole and the
    quasiparticle the start poles carry."""
    case = _case()
    poles, _ = sop_from_wc(case['wc'], case['nu'], case['eps'],
                           int(case['nocc']))
    w, z = _root(case, poles)
    assert poles.size == SOP_N_POLES
    assert z > QP_WINDOW_Z_MIN
    assert abs(w - (-0.489)) < 1e-3


def test_the_start_poles_keep_the_quasiparticle():
    """The refit's poles, the fit's start without relocation, carry the same
    quasiparticle."""
    case = _case()
    d = ov_energies(case['eps'], int(case['nocc']))
    w, z = _root(case, initial_poles(SOP_N_POLES, d.min(), d.max()))
    assert z > QP_WINDOW_Z_MIN
    assert abs(w - (-0.489)) < 1e-3


class _View:
    @staticmethod
    def slot(p):
        return int(p)


class _Conventions:
    sop_poles = {}


class _Chain:
    sop_refit_z_min = SOP_QP_REFIT_Z_MIN
    n_poles = SOP_N_POLES
    conventions = _Conventions()

    def __init__(self, nocc):
        self.nocc = nocc
        self.qp_refit_orbitals = set()


def test_the_reference_refits_a_lost_quasiparticle():
    """At the reference, an orbital whose fitted poles leave no root above
    qp.sop_refit_z_min is given the start poles, flagged; one whose poles are
    already frozen, or whose root is a quasiparticle, is left alone."""
    case = _case()
    eps, nocc = case['eps'], int(case['nocc'])
    qp = QuasiparticleSet(_Chain(nocc))
    route_out = {'sop_poles': {ORBITAL: case['merged_poles'], 8: np.ones(3)},
                 'routes': {ORBITAL: 'sop', 8: 'sop'},
                 'weights': {ORBITAL: 0.0083, 8: 0.86},
                 'roots': {ORBITAL: -0.852, 8: -0.52}}
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = qp._refit_lost_quasiparticles(_View(), route_out, eps)
    d = ov_energies(eps, nocc)
    assert list(out) == [ORBITAL]
    assert np.array_equal(out[ORBITAL], initial_poles(SOP_N_POLES, d.min(), d.max()))
    assert [f['flag'] for f in flags] == ['sop_qp_root_refit']
    _Conventions.sop_poles = {ORBITAL: case['merged_poles']}
    try:
        assert qp._refit_lost_quasiparticles(_View(), route_out, eps) == {}
    finally:
        _Conventions.sop_poles = {}


class _FreezingConventions:
    sop_poles = {}
    qp_carried = None      # no solvation loop carried a root (FrozenConventions)

    def __init__(self):
        self.frozen = None

    def freeze_qp_branch(self, view, weights, roots, sop_poles, labels):
        self.frozen = {'weights': weights, 'roots': roots,
                       'sop_poles': sop_poles, 'labels': labels}
        return False

    def hold_qp_branch(self, view, roots, labels):
        pass


class _FreezingChain(_Chain):
    resolved = _View()
    scissor = 'none'

    def __init__(self, nocc):
        super().__init__(nocc)
        self.conventions = _FreezingConventions()


def test_the_freeze_takes_the_refit_in():
    """The reference's freeze of a solve where one orbital lost its
    quasiparticle: that orbital's poles are the start poles, its satellite
    root, weight and labels are not frozen, every other orbital is frozen as
    solved, and the freeze reports a change so the solve repeats."""
    case = _case()
    eps, nocc = case['eps'], int(case['nocc'])
    chain = _FreezingChain(nocc)
    other = np.array([0.4, 1.1, 3.0])
    route_out = {'sop_poles': {ORBITAL: case['merged_poles'], 8: other},
                 'routes': {ORBITAL: 'sop', 8: 'sop'},
                 'weights': {ORBITAL: 0.0083, 8: 0.86},
                 'roots': {ORBITAL: -0.852, 8: -0.52},
                 'labels': {ORBITAL: (3, 4), 8: (1, 2)}}
    with collecting([]), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        froze = QuasiparticleSet(chain).freeze_qp_branch(route_out, eps, 0.0,
                                                           [ORBITAL, 8])
    d = ov_energies(eps, nocc)
    got = chain.conventions.frozen
    assert froze
    assert np.array_equal(got['sop_poles'][ORBITAL],
                          initial_poles(SOP_N_POLES, d.min(), d.max()))
    assert got['sop_poles'][8] is other
    for name in ('weights', 'roots', 'labels'):
        assert list(got[name]) == [8], name


GROUP_DATA = pathlib.Path(__file__).resolve().parent / 'data' / 'acetaldehyde_qp_group_7_8.npz'


def _numerics(case):
    """The run's `Numerics` with the pole count the case was captured at."""
    n = int(case['n_poles'])
    return (Numerics() if n == Numerics().qp.n_poles else
            Numerics().derive('the captured case', qp={'n_poles': n}))
GROUP = (7, 8)


class _GroupView:
    geometry = 'reference'

    def __init__(self, qp_set, conventions):
        self.qp_set = qp_set
        self.qp_coupled = [GROUP]
        self._c = conventions

    def group_poles(self, group):
        return self._c.poles.get(tuple(group))

    def group_seed(self, group):
        return self._c.seeds.get(tuple(group))

    @staticmethod
    def group_slots(group):
        return tuple(int(p) for p in group)


class _GroupConventions:
    gw_grid = None

    def __init__(self, nu):
        self.nu = nu
        self.poles, self.seeds = {}, {}

    def freeze_group_poles(self, view, group, poles):
        self.poles[tuple(group)] = poles

    def freeze_group_seed(self, view, group, h):
        self.seeds[tuple(group)] = h

    def drop_group_seed(self, view, group):
        self.seeds.pop(tuple(group), None)

    def record_groups(self, view, entries):
        pass


class _GroupChain:
    is_ks = True
    #: every coupled group is solved
    qp_groups = True
    tile_gb = None
    sop_stride = None
    sop_refit_z_min = SOP_QP_REFIT_Z_MIN

    def __init__(self, case):
        self.nocc = int(case['nocc'])
        self.n_poles = int(case['n_poles'])
        self.settings = _numerics(case)
        self.conventions = _GroupConventions(case['nu'])
        self.resolved = _GroupView([int(p) for p in case['qp_set']],
                                   self.conventions)


class _Tape:
    def __init__(self, case):
        pos = {int(p): i for i, p in enumerate(case['qp_set'])}
        self.wcs = [None] * len(case['qp_set'])
        for k, p in enumerate(GROUP):
            self.wcs[pos[p]] = case['wc_diag'][k]


class _Mol:
    @staticmethod
    def atom_coords():
        return np.zeros((1, 3))


class _MeanField:
    mol = _Mol()


#: z of group [7, 8] on its common fit (workstation, any thread count; 1e-6
#: holds the spread over threads and one-ulp inputs)
GROUP_Z = (0.844198, 0.827647)
#: the flags of a group that is weak or failed where its seed is frozen
GROUP_FAILURES = {'qp_group_weak_demoted', 'qp_group_unconverged_demoted',
                  'qp_group_failed_kept'}


def _grouped(case, monkeypatch):
    """(out, flags, Newton verdicts) of `grouped_hamiltonian` on `case`."""
    from src.gradients.gwbse import qp_set as qp_set_module
    chain = _GroupChain(case)
    qp = QuasiparticleSet(chain)
    monkeypatch.setattr(qp, '_frozen_qp_subspaces', lambda eps, routes: None)
    monkeypatch.setattr(qp_set_module, 'pair_contractions',
                        lambda tape, grid, pairs, tile: [case['wc_off']])
    monkeypatch.setattr(qp_set_module, 'qp_xc_correction_matrix',
                        lambda mf, members: case['static'])
    real = qp_set_module._group_solve
    verdicts = []

    def solve(*args, **kw):
        out = real(*args, **kw)
        verdicts.append(bool(out[2]))
        return out

    monkeypatch.setattr(qp_set_module, '_group_solve', solve)
    route_out = {'routes': {p: 'sop' for p in case['qp_set']},
                 'tape': _Tape(case), 'xc_correction': case['xc_correction']}
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = qp.grouped_hamiltonian(_MeanField(), case['eps'], case['ws'],
                                     route_out)
    return out, [f['flag'] for f in flags], verdicts, chain


def _own_fits(case):
    return [sop_from_wc(case['wc_diag'][k], case['nu'], case['eps'],
                        int(case['nocc']), n_poles=int(case['n_poles']))[0]
            for k in range(2)]


def _elements(case):
    """{(a, b): wc_ab} of group [7, 8], a <= b."""
    return {(0, 0): case['wc_diag'][0], (1, 1): case['wc_diag'][1],
            (0, 1): case['wc_off']}


def _triazine_elements(case):
    return {(a, b): case[f'wc_{a}{b}'] for a in range(3) for b in range(a, 3)}


def _start_condition(case):
    d = ov_energies(case['eps'], int(case['nocc']))
    return pole_basis_condition(case['nu'], initial_poles(
        int(case['n_poles']), float(d.min()), float(d.max())))


def _rotated(wc, n, i, j, theta):
    """wc of the group rotated by theta in its (i, j) plane, W -> U W U^T."""
    u = np.eye(n)
    u[i, i] = u[j, j] = np.cos(theta)
    u[i, j], u[j, i] = np.sin(theta), -np.sin(theta)
    w = np.zeros((n, n) + np.shape(wc[(0, 0)]))
    for (a, b), v in wc.items():
        w[a, b] = w[b, a] = v
    w = np.einsum('ia,jb,ab...->ij...', u, u, w)
    return {(a, b): w[a, b] for a in range(n) for b in range(a, n)}


def test_a_groups_poles_are_no_worse_conditioned_than_its_members():
    """The members' own fits merged into one set keep poles the frequency
    grid does not resolve; the group's fit is no worse conditioned than its
    log-spaced start."""
    with np.load(GROUP_DATA) as z:
        case = {k: z[k] for k in z.files}
    nu = case['nu']
    own = _own_fits(case)
    bar = max(pole_basis_condition(nu, p) for p in own)
    assert pole_basis_condition(nu, merge_poles(np.concatenate(own))) > 1e6 * bar
    poles = group_poles(_elements(case), nu, case['eps'],
                        int(case['nocc']), numerics=_numerics(case))
    assert pole_basis_condition(nu, poles) <= _start_condition(case)
    assert poles.size <= int(case['n_poles'])


def test_a_three_member_group_converges_on_its_fit():
    """s-triazine's group [13, 14, 15]: on its fit, no worse conditioned than
    its members' own, Newton converges and every member is a
    quasiparticle."""
    with np.load(TRIAZINE) as z:
        case = {k: z[k] for k in z.files}
    nu, eps, nocc = case['nu'], case['eps'], int(case['nocc'])
    wc = {(a, b): case[f'wc_{a}{b}'] for a in range(3) for b in range(a, 3)}
    poles = group_poles(wc, nu, eps, nocc, numerics=_numerics(case))
    assert pole_basis_condition(nu, poles) <= _start_condition(case)
    amp = subspace_residues(wc, poles, nu)
    d = pole_denominators(poles, eps, nocc).ravel()
    h, _, ok = subspace_hamiltonian(case['e0'], amp, d, case['seed'])
    assert ok
    z = subspace_pole_strengths(h, amp, d)
    assert z.min() > SOP_QP_REFIT_Z_MIN and z.max() <= 1.0, z


def test_a_group_takes_the_common_fit_of_its_members(monkeypatch):
    """Group [7, 8] at the refreeze where its common poles are fitted: the
    poles are one fit of both members' contractions (`group_poles`); its
    Newton converges on them to one quasiparticle per member, and nothing is
    refit or refused."""
    with np.load(GROUP_DATA) as z:
        case = {k: z[k] for k in z.files}
    out, names, verdicts, chain = _grouped(case, monkeypatch)
    fit = group_poles(_elements(case), case['nu'], case['eps'],
                      int(case['nocc']), numerics=_numerics(case))
    (group,) = out.groups
    assert np.array_equal(chain.conventions.poles[GROUP], fit)
    assert np.array_equal(group.poles, fit)
    assert verdicts and all(verdicts)
    assert np.allclose(group.z, GROUP_Z, rtol=0, atol=1e-6)
    assert group.z.min() > SOP_QP_REFIT_Z_MIN
    assert 'sop_qp_root_refit' not in names
    assert not set(names) & GROUP_FAILURES


def test_the_group_root_does_not_move_with_one_ulp(monkeypatch):
    """One ulp of every input moves nothing past 1e-6: the group's H has one
    self-consistent root near its seed on the group's poles, where on the
    trace's it had several and round-off picked."""
    with np.load(GROUP_DATA) as z:
        case = {k: z[k] for k in z.files}
    for key in ('ws', 'wc_diag', 'wc_off', 'eps', 'static', 'xc_correction'):
        for way in (np.inf, -np.inf):
            moved = dict(case)
            moved[key] = np.nextafter(case[key], way)
            out, names, verdicts, _ = _grouped(moved, monkeypatch)
            (group,) = out.groups
            assert all(verdicts), (key, way)
            assert np.allclose(group.z, GROUP_Z, rtol=0, atol=1e-6), (
                key, way, group.z)
            assert not set(names) & GROUP_FAILURES


@pytest.mark.parametrize('data, plane', [
    ('acetaldehyde', (0, 1)), ('triazine', (1, 2)), ('triazine', (0, 1))])
def test_a_groups_poles_do_not_depend_on_its_basis(data, plane):
    """Every rotation of a group's orbitals is as canonical as any other
    where they are (near-)degenerate: the group's poles are the same in each,
    so its H's eigenvalues are too. What breaks: a fit to the members'
    diagonal elements alone, or a start or bound from each member's own fit
    (the poles move by up to 5e-2)."""
    if data == 'acetaldehyde':
        with np.load(GROUP_DATA) as z:
            case = {k: z[k] for k in z.files}
        wc = _elements(case)
    else:
        with np.load(TRIAZINE) as z:
            case = {k: z[k] for k in z.files}
        wc = _triazine_elements(case)
    n = 2 if data == 'acetaldehyde' else 3
    args = (case['nu'], case['eps'], int(case['nocc']))
    poles = group_poles(wc, *args, numerics=_numerics(case))
    for theta in (1e-3, np.arcsin(np.sqrt(0.3)), np.pi / 4):
        turned = group_poles(_rotated(wc, n, *plane, theta), *args,
                             numerics=_numerics(case))
        assert turned.shape == poles.shape, theta
        assert np.max(np.abs(turned / poles - 1.0)) < 1e-7, theta
