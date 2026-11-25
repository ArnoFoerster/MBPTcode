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
  * a quasiparticle-Hamiltonian group refit like a lone orbital: group
    [7, 8] of the same walk (second data file: its diagonal and off-diagonal
    contractions, static block and diagonal roots at the refreeze that fits
    its common poles) has an eigenvector of pole strength 0.045, and its
    poles become the start poles instead of the ones fitted to its trace.
"""
import pathlib
import warnings

import numpy as np

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import (QP_WINDOW_Z_MIN, SOP_N_POLES,
                                         SOP_QP_REFIT_Z_MIN)
from src.Base.orbital_spaces import ov_energies
from src.SingleReference.GW.sum_over_poles import (initial_poles,
                                                   pole_amplitudes,
                                                   qp_energy_sop, sop_from_wc)
from src.gradients.gwbse.qp_set import QuasiparticleSet

DATA = pathlib.Path(__file__).resolve().parent / 'data' / 'acetaldehyde_sop_orbital9.npz'
ORBITAL = 9


def _case():
    with np.load(DATA) as z:
        return {k: z[k] for k in z.files}


def _root(case, poles):
    amp = pole_amplitudes(case['wc'], poles, case['nu'])
    return qp_energy_sop(ORBITAL, amp, poles, case['eps'], int(case['nocc']),
                         xc_correction=float(case['xc_correction']))


def test_the_merged_set_had_lost_the_quasiparticle():
    """The case exercises the defect: the production fit merges the set
    short, and on it the root of largest weight is a satellite far below the
    orbital energy, below the refit's bound."""
    case = _case()
    poles, _ = sop_from_wc(case['wc'], case['nu'], case['eps'],
                           int(case['nocc']))
    for p in (case['merged_poles'], poles):
        w, z = _root(case, p)
        assert p.size < SOP_N_POLES
        assert z < SOP_QP_REFIT_Z_MIN
        assert w < -0.8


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
    tile_gb = None
    sop_stride = None
    sop_refit_z_min = SOP_QP_REFIT_Z_MIN

    def __init__(self, case):
        self.nocc = int(case['nocc'])
        self.n_poles = int(case['n_poles'])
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


def test_a_group_keeps_its_fitted_poles(monkeypatch):
    """Group [7, 8] of the same walk, at the refreeze where its common poles
    are fitted: one eigenvector of its H has pole strength 0.045, below
    qp.sop_refit_z_min. Orbital 7 is a weak quasiparticle along the whole
    walk (Z 0.41-0.46), and on the start poles the group's Newton finds no
    self-consistent H, so a group is never refit: it keeps the poles fitted
    to its trace, with no 'sop_qp_root_refit' flag, and holds no
    quasiparticle there ('qp_subspace_refused'). Its H is not pinned: on
    these poles H = e0 + Sigma^c[H] has several self-consistent roots, and
    one ulp of any input, or another thread count, moves Newton from one to
    another (z [0.045, 0.839] here, [0.015, 0.831] on one thread)."""
    from src.gradients.gwbse import qp_set as qp_set_module
    with np.load(GROUP_DATA) as z:
        case = {k: z[k] for k in z.files}
    chain = _GroupChain(case)
    qp = QuasiparticleSet(chain)
    monkeypatch.setattr(qp, '_frozen_qp_subspaces', lambda eps, routes: None)
    monkeypatch.setattr(qp_set_module, 'pair_contractions',
                        lambda tape, grid, pairs, tile: [case['wc_off']])
    monkeypatch.setattr(qp_set_module, 'qp_xc_correction_matrix',
                        lambda mf, members: case['static'])
    route_out = {'routes': {p: 'sop' for p in case['qp_set']},
                 'tape': _Tape(case), 'xc_correction': case['xc_correction']}
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = qp.grouped_hamiltonian(_MeanField(), case['eps'], case['ws'],
                                     route_out)
    fitted, _ = sop_from_wc(case['wc_diag'][0] + case['wc_diag'][1],
                            case['nu'], case['eps'], int(case['nocc']),
                            n_poles=int(case['n_poles']))
    (group,) = out.groups
    assert np.array_equal(chain.conventions.poles[GROUP], fitted)
    assert np.array_equal(group.poles, fitted)
    names = [f['flag'] for f in flags]
    assert 'sop_qp_root_refit' not in names
    assert 'qp_subspace_refused' in names
