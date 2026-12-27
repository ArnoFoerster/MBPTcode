"""A quasiparticle-Hamiltonian group that fails leaves the explicit set; it is
not carried on as it ended.

A group FAILS where its Newton ends short of self-consistency (at the
geometry its seed is frozen at: after the re-solve from that seed), or where
an eigenvalue of its H leaves its side of the gap. Benzaldehyde's occupied
group [18, 19, 20] (PBE0/def2-TZVPP, R0) on a basis-dependent group fit
ended 200 Newton steps short with one eigenvalue at +5.3 Ha, which reached
the BSE as an occupied level among the virtuals and was refused there as an
unstable mean field (min eig(A - B) = -5.8 Ha).

Planted groups, the chain stubbed around `grouped_hamiltonian`:
  - where the seed is frozen, a group short of self-consistency, or one with
    an eigenvalue across the gap, raises `QPGroupsDemoted` naming every
    member and why; `demote_failed_groups` records them with the reference's
    low-weight orbitals, reopens the set without them and flags
    'qp_group_unconverged_demoted'; on the set left, the solve passes;
  - at a geometry away from the seed (a walk's trial), the members are logged
    `lost` and flagged, and a walk refuses the trial and refreezes
    (`QPBranchLost`);
  - a group holding the HOMO or the LUMO keeps its solve, flagged
    'qp_group_failed_kept', and raises nothing; so does a group of a set that
    is no admitted one;
  - a group that converged on its side of the gap is untouched.
What breaks: dropping the gap check (the crossed group is kept), the
frontier exception (a frontier group is demoted), the walk's flag (the trial
is walked on), or the record (`qp_low_weight` without the members).
"""
import warnings

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.SingleReference.GW.qp_states import curve_sides
from src.gradients.gwbse.conventions import FrozenConventions
import src.gradients.gwbse.qp_set as qp_set
from src.gradients.gwbse.qp_set import QPGroupsDemoted, QuasiparticleSet
from src.properties import optimize
from src.properties.optimize import QPBranchLost, walk_evaluate

#: orbital energies, Ha; nocc 2: orbitals 0, 1 occupied, 2 the LUMO
EPS = np.linspace(-1.0, 1.0, 6)
#: the flags of a failed or weak group, each named at the start of its line
NAMED = ('qp_group_unconverged_demoted', 'qp_group_weak_demoted',
         'qp_group_failed_kept')


class _View:
    """The view of a set [2, 3, 4] holding the frozen group (3, 4)."""
    geometry = 'geometry-a'
    qp_set = [2, 3, 4]
    qp_coupled = ((3, 4),)

    def __init__(self, seeded=False):
        self.seeded = seeded

    def group_seed(self, group):
        return np.diag([0.3, 0.6]) if self.seeded else None

    def slot(self, p):
        return int(p)


class _Conventions:
    gw_grid, nu = None, None

    def record_groups(self, view, groups):
        self.groups = groups


class _Chain(QuasiparticleSet):
    """A chain and its quasiparticle set in one; its group (3, 4) solves to
    `h` with Newton verdict `converged`."""
    is_ks, tile_gb, qp_offdiagonal, qp_switch = False, None, None, None
    qp_select, sop_refit_z_min = None, 0.1
    #: every coupled group is solved
    qp_groups = True

    def __init__(self, h, converged, nocc=2, seeded=False, admitted=True):
        self.h, self.converged, self.nocc = np.asarray(h, float), converged, nocc
        self.qp_low_weight_outside = admitted
        self.resolved, self.conventions = _View(seeded), _Conventions()

    @property
    def chain(self):
        return self

    @property
    def quasiparticles(self):
        return self

    def _routes_taken(self, route_out):
        return {p: 'sop' for p in self.resolved.qp_set}

    def _frozen_qp_subspaces(self, eps, routes):
        return list(self.resolved.qp_coupled)

    def _group_poles(self, group, wc, eps, of=None):
        return np.array([1.0])

    def _group_newton(self, group, e0, amp, d, roots, of=None):
        self._group_converged = self.converged
        return self.h, 3 if self.converged else 200


def _solve(chain, monkeypatch, ws=(0.2, 0.3, 0.6), eps=EPS, z=(0.84, 0.74)):
    """(QPHamiltonian or None, flags) of `grouped_hamiltonian`; ws: the set's
    diagonal roots, orbital 2 (the LUMO) at 0.2 Ha; z: the group's pole
    strengths."""
    monkeypatch.setattr(qp_set, 'pair_contractions', lambda *a: [np.zeros(2)])
    monkeypatch.setattr(qp_set, 'static_term', lambda xc, i: 0.0)
    monkeypatch.setattr(qp_set, 'subspace_residues', lambda *a: np.zeros(1))
    monkeypatch.setattr(qp_set, 'pole_denominators',
                        lambda *a: np.zeros((1, 1)))
    monkeypatch.setattr(qp_set, 'subspace_pole_strengths',
                        lambda *a: np.array(z))

    class Tape:
        wcs = [np.zeros(2)] * len(ws)

    class MeanField:
        class mol:
            @staticmethod
            def atom_coords():
                return np.zeros((1, 3))
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = chain.grouped_hamiltonian(MeanField(), eps, list(ws),
                                        {'tape': Tape(), 'xc_correction': None})
    # a log-based scorer reads the flag by name off the warning's line
    for f in flags:
        if f['flag'] in NAMED:
            assert f['message'].startswith(f['flag'] + ': '), f['message']
    return out, [f['flag'] for f in flags]


@pytest.mark.parametrize('h, converged, why', [
    (np.diag([0.3, 0.6]), False, 'no self-consistency after 200'),
    (np.diag([-0.8, 0.6]), True, 'below the highest occupied')])
def test_a_failed_group_at_its_freeze_is_demoted(monkeypatch, h, converged,
                                                 why):
    chain = _Chain(h, converged)
    with pytest.raises(QPGroupsDemoted) as got:
        _solve(chain, monkeypatch)
    assert sorted(got.value.failed) == [3, 4]
    for record in got.value.failed.values():
        assert why in record['reason'] and 'group [3, 4]' in record['reason']


def test_the_demoted_members_leave_and_the_set_left_passes(monkeypatch):
    chain = _Chain(np.diag([0.3, 0.6]), False)
    with pytest.raises(QPGroupsDemoted) as got:
        _solve(chain, monkeypatch)
    c = FrozenConventions(qp_set=np.asarray([2, 3, 4]), nocc=2)
    c.qp_low_weight = {}
    holder = _Chain(np.diag([0.3, 0.6]), False)
    holder.conventions, holder.resolved = c, c.live()
    raised = []
    with collecting(raised), pytest.warns(RuntimeWarning):
        holder.demote_failed_groups(got.value.failed)
    assert [int(p) for p in c.qp_set] == [2]
    assert sorted(c.qp_low_weight) == [3, 4]
    assert 'failed where its seed is frozen' in c.qp_low_weight[3]['reason']
    assert [f['flag'] for f in raised] == ['qp_group_unconverged_demoted']
    assert raised[0]['message'].startswith('qp_group_unconverged_demoted: ')
    # on the set left there is no group to fail
    chain.resolved.qp_set, chain.resolved.qp_coupled = [2], ()
    out, names = _solve(chain, monkeypatch, ws=(0.2,))
    assert out is None and names == []


def test_a_failed_group_on_a_walk_is_lost(monkeypatch):
    chain = _Chain(np.diag([0.3, 0.6]), False, seeded=True)
    out, names = _solve(chain, monkeypatch)
    assert out is not None
    assert names.count('qp_group_unconverged_demoted') == 1
    lost = [e for e in chain.qp_branch_log if e.get('lost')]
    assert [e['orbital'] for e in lost] == [3, 4]
    assert all(e['group'] and not e['quasiparticle'] for e in lost)


class _Surface:
    """Flags a failed group at every evaluation; records it when asked."""

    def evaluate(self, mol):
        optimize.flag('qp_group_unconverged_demoted', 'failed here',
                      RuntimeWarning)
        return np.zeros((1, 3)), -1.0, {}

    def lose_qp_branches(self, mol):
        return [{'orbital': 3, 'root': 0.3, 'z': 0.84}]


def test_a_walk_refreezes_at_a_failed_group(monkeypatch):
    monkeypatch.setattr(optimize, 'evaluate', lambda s, m: s.evaluate(m))
    with pytest.warns(RuntimeWarning), pytest.raises(QPBranchLost):
        walk_evaluate(_Surface(), 'trial')


@pytest.mark.parametrize('nocc, admitted, kept', [
    (3, True, 'frontier orbital'), (2, False, 'no admitted set')])
def test_a_failed_group_that_must_stay_keeps_its_solve(monkeypatch, nocc,
                                                       admitted, kept):
    """nocc 3 puts the group's orbital 3 at the LUMO; a set that is not an
    admitted one moves nothing out."""
    chain = _Chain(np.diag([0.3, 0.6]), False, nocc=nocc, admitted=admitted)
    out, names = _solve(chain, monkeypatch)
    assert out is not None and names.count('qp_group_failed_kept') == 1
    entry, = [e for e in chain.qp_hamiltonian_log
              if e['kind'] == 'failed_kept']
    assert entry['orbitals'] == [3, 4] and kept in entry['kept']
    assert 'qp_group_unconverged_demoted' not in names


def test_a_group_on_its_side_of_the_gap_is_untouched(monkeypatch):
    chain = _Chain(np.diag([0.3, 0.6]), True)
    out, names = _solve(chain, monkeypatch)
    assert out is not None and names == []
    assert getattr(chain, 'qp_branch_log', []) == []


@pytest.mark.parametrize('z', [(0.84, 0.0066), (0.84, -0.2), (0.84, np.nan)])
def test_a_group_without_a_quasiparticle_is_demoted(monkeypatch, z):
    """An eigenvector of pole strength at or below qp.sop_refit_z_min (0.1),
    negative or not finite: the group has no quasiparticle and leaves the set,
    flagged 'qp_group_weak_demoted'."""
    chain = _Chain(np.diag([0.3, 0.6]), True)
    with pytest.raises(QPGroupsDemoted) as got:
        _solve(chain, monkeypatch, z=z)
    assert sorted(got.value.failed) == [3, 4]
    assert {r['flag'] for r in got.value.failed.values()} == {
        'qp_group_weak_demoted'}
    assert 'qp.sop_refit_z_min = 0.1' in got.value.failed[3]['reason']


@pytest.mark.parametrize('z', [(0.84, 0.49), (0.84, 0.12)])
def test_a_weak_quasiparticle_group_stays(monkeypatch, z):
    """Between qp.sop_refit_z_min and QP_WINDOW_Z_MIN a group is a weak
    quasiparticle (benzaldehyde [18, 19, 20]: 0.486) and stays, unflagged."""
    chain = _Chain(np.diag([0.3, 0.6]), True)
    out, names = _solve(chain, monkeypatch, z=z)
    assert out is not None and names == []


def test_a_weak_edge_group_does_not_set_the_window_edge(monkeypatch):
    """p-diethynylbenzene's occupied window edge was orbital 24, in a group
    [24, 25] with an eigenvector of Z 0.0066: its eigenvalue, a satellite
    5.7 eV below its KS level, anchored the outside curve, and the curve put
    the outside orbitals above the edge (CurveCrossesGap). Here the edge group
    (3, 4) of the set [3, 4, 5, 6] (nocc 6) has no quasiparticle: it leaves
    the set before the curve is placed, and the occupied curve's edge is the
    next member, 5, with 3 and 4 among the orbitals it continues."""
    eps = np.linspace(-1.0, 1.0, 10)
    chain = _Chain(np.diag([-0.40, -0.12]), True, nocc=6)
    chain.resolved.qp_set, chain.resolved.qp_coupled = [3, 4, 5, 6], ((3, 4),)
    with pytest.raises(QPGroupsDemoted) as got:
        _solve(chain, monkeypatch, ws=(-0.4, -0.12, 0.05, 0.4), eps=eps,
               z=(0.84, 0.0066))
    assert curve_sides(eps, 6, [3, 4, 5, 6], [0, 1, 2])['occupied'][0] == 3
    c = FrozenConventions(qp_set=np.asarray([3, 4, 5, 6]), nocc=6)
    c.qp_low_weight = {}
    holder = _Chain(np.diag([0.3, 0.6]), True, nocc=6)
    holder.conventions, holder.resolved = c, c.live()
    raised = []
    with collecting(raised), pytest.warns(RuntimeWarning):
        holder.demote_failed_groups(got.value.failed)
    assert [f['flag'] for f in raised] == ['qp_group_weak_demoted']
    assert [int(p) for p in c.qp_set] == [5, 6]
    outside = [p for p in range(6) if p not in (5,)]
    edge, members = curve_sides(eps, 6, [int(p) for p in c.qp_set],
                                outside)['occupied']
    assert edge == 5 and {3, 4} <= set(members)
