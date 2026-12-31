"""A quasiparticle surface keeps its level where two coupled roots cross.

The one-body operator the BSE reads couples some orbitals, and the surface of
one of them is an eigenvalue of its block. Taken by its place among the
block's roots, that eigenvalue changes character where two roots cross at a
finite coupling, and the surface steps by up to twice the coupling. The
surface continues the level of the last accepted geometry instead, by overlap
(`ExcitedStateChain._coupled_level`).

  * synthetic blocks: the continued level passes a crossing without a step,
    follows its character onto another block, and its weight is that of the
    reference vector;
  * the reference vector is carried by the orbitals' overlap: flipped signs
    and another order of the orbitals give the same level;
  * an overlap that singles out no level is flagged; two levels of one
    energy are not;
  * a pinned quasiparticle switch drops the reference of the levels it enters;
  * ammonia/aug-cc-pVDZ and HCN/cc-pVDZ, walked through a crossing: no step
    where the level taken by place steps by hundreds of meV, and the gradient
    is the finite difference across the crossing; one level of ammonia sits in
    a block of three orbitals or more;
  * where nothing is coupled the level stays on the orbital of its character;
  * the answer does not depend on which geometry is asked for first, nor on
    the phases of the mean field the reference geometry was asked on;
  * an orbital outside the explicit set whose level moved to another one
    outside takes that one's own solve, not its scissor energy;
  * a chain that is to follow a BSE state but was asked for levels alone still
    moves its reference with an accepted step;
  * a switch logged before its orbital was pinned decides nothing afterwards;
  * a walk read back from its record, and a surface rebuilt past the crossing,
    stay on the level;
  * a walk on one level across a root switch, stopped and resumed, goes on as
    the uninterrupted one.
"""
import copy
import types
import warnings
from dataclasses import replace

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerical_flags import flag
from src.Base.utils.parallel import threads
from src.Base.utils.record_io import read_record, write_record
from src.gradients.evaluation import geometry_hash
from src.gradients.gwbse.conventions import (FrozenConventions,
                                             ResolvedConventions, level_entry)
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.qp_set import QPHamiltonian
from src.gradients.gwbse.rpa_bse_surface import RPAQPSurface
from src.properties.optimize import relax
from tests.isdf_test_grid import g1_numerics
from tests.molecules import WATER_ROUNDED

EV = 27.211386245988
ANGSTROM = 1.0 / 0.529177210903


# --- synthetic blocks ------------------------------------------------------

def coupled(value, n=5, p=2, q=3):
    h = np.zeros((n, n))
    h[p, q] = h[q, p] = value
    return QPHamiltonian(h, [(0, 1, p, q)], [])


def test_the_continued_level_passes_a_crossing_without_a_step():
    ham = coupled(0.185 / EV)
    deltas = np.linspace(-1e-3, 1e-3, 21)
    eps = [np.array([-0.5, -0.4, 0.1 + x, 0.1, 0.4]) for x in deltas]
    by_place = np.array([ham.level(2, e, 2)[1] for e in eps])
    assert np.abs(np.diff(by_place)).max() > 0.3 / EV
    reference, levels = np.zeros(5), []
    members, value, v = ham.level(2, eps[0], 2)
    reference[members] = v
    for e in eps:
        (members, value, v), spectrum = ham.level_like(2, e, 2, reference)
        assert spectrum[0][0] > 0.99
        reference = np.zeros(5)
        reference[members] = v
        levels.append(value)
    assert np.abs(np.diff(levels)).max() <= 1.01 * np.diff(deltas).max()


def test_the_character_is_followed_onto_another_block():
    ham = coupled(0.0)
    eps = np.array([-0.5, -0.4, 0.1, 0.12, 0.4])
    reference = np.array([0.0, 0.0, 0.1, np.sqrt(0.99), 0.0])
    (members, value, v), spectrum = ham.level_like(2, eps, 2, reference)
    assert list(members) == [3] and value == eps[3] and v[0] == 1.0
    assert spectrum[0] == (pytest.approx(0.99), eps[3])
    assert spectrum[1] == (pytest.approx(0.01), eps[2])


# --- the reference vector and its flags ------------------------------------

@pytest.fixture(scope='module')
def keyed():
    mol = gto.M(atom=WATER_ROUNDED, basis='sto-3g', verbose=0)
    mo = scf.RHF(mol).run().mo_coeff
    c = FrozenConventions(key_mol=mol, key_mo=mo.copy(), nocc=5)
    vector = np.zeros(mo.shape[1])
    vector[[5, 6]] = 0.6, 0.8
    c.level_reference = {5: {'vector': vector,
                             'chosen_at': geometry_hash(mol)}}
    return mol, mo, c, vector


def test_signs_and_order_of_the_orbitals_do_not_matter(keyed):
    mol, mo, c, vector = keyed
    order = np.array([0, 1, 2, 3, 4, 6, 5])
    sign = np.array([1, -1, 1, 1, -1, -1, 1.0])
    got = c.level_vector(5, mol, (mo * sign)[:, order])
    assert np.abs(got - (vector * sign)[order]).max() < 1e-12


def test_another_mean_field_at_the_keys_gives_the_same_reference():
    """Orbitals of random signs with the degenerate pairs turned: the level
    held on them is the same orbital, at the keys' geometry and committed."""
    mol = gto.M(atom='N 0 0 -0.55; N 0 0 0.55', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run()
    mo, eps = mf.mo_coeff, mf.mo_energy
    pairs = [(k, k + 1) for k in range(len(eps) - 1)
             if abs(eps[k + 1] - eps[k]) < 1e-6]
    assert len(pairs) >= 2
    rng = np.random.default_rng(3)
    turned = mo * rng.choice([-1.0, 1.0], size=mo.shape[1])
    for k, pair in enumerate(pairs):
        a = 0.7 + k
        turned[:, pair] = turned[:, pair] @ np.array(
            [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = FrozenConventions(key_mol=mol, key_mo=mo.copy(), nocc=7)
    view = ResolvedConventions(c, None, {})
    view.mol = mol
    p, q = pairs[-1]
    members, v = np.array([p, q, q + 1]), np.array([0.48, 0.6, 0.64])
    entry = level_entry(view, members, v, 'x')
    orbital = turned[:, members] @ v
    c.hold_level(view, p, entry, turned)
    assert np.abs(mo @ c.level_reference[p]['vector'] - orbital).max() < 1e-10
    assert np.abs(turned @ c.level_vector(p, mol, turned)
                  - orbital).max() < 1e-10
    # a step accepted on yet another mean field there
    third = types.SimpleNamespace(
        mo_coeff=mo * rng.choice([-1.0, 1.0], size=mo.shape[1]))
    c._commit_levels(view, mol, third)
    assert np.abs(third.mo_coeff @ c.level_reference[p]['vector']
                  - orbital).max() < 1e-10


def test_an_entry_is_kept_in_slot_order(keyed):
    _, mo, c, _ = keyed
    perm = np.array([0, 1, 2, 3, 4, 6, 5])
    view = ResolvedConventions(c, perm, {})
    entry = level_entry(view, np.array([5, 6]), np.array([0.6, 0.8]), 'x')
    assert entry['vector'][5] == 0.8 and entry['vector'][6] == 0.6


def flags_of(*spectrum):
    logged = []
    chain = types.SimpleNamespace(
        follower=types.SimpleNamespace(_log_flags=logged.extend))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ExcitedStateChain._flag_unclear_level(
            chain, 5, spectrum[0][1], list(spectrum), 'geometry')
    return [f['flag'] for f in logged]


def test_an_unclear_overlap_is_flagged():
    assert flags_of((0.95, 0.1), (0.04, 0.2)) == []
    assert flags_of((0.51, 0.1), (0.48, 0.2)) == ['qp_level_ambiguous']
    assert flags_of((0.45, 0.1), (0.10, 0.2)) == ['qp_level_ambiguous']
    # two levels of one energy: either is the surface
    assert flags_of((0.49, 0.1), (0.48, 0.1)) == []


def test_a_pinned_switch_keeps_the_level(keyed):
    mol, _, c, _ = keyed
    c = c.keyed_copy()
    c._held_branch = {'there': {6: (0.3, None), 2: (-0.4, None)}}
    held = c.level_reference
    c.pin_qp_branch('there', [2, 6])
    assert c.qp_pinned >= {2, 6} and c.level_reference is held


# --- molecules walked through a crossing -----------------------------------

ATOMS = {'ammonia': 'N 0 0 .116; H 0 .938 -.271; H .812 -.469 -.271; '
                    'H -.812 -.469 -.271',
         'hcn': 'H 0 0 -1.064; C 0 0 0; N 0 0 1.156'}
# molecule, basis, seed of the direction, orbital, its partner, crossing,
# least size of the block
CROSSINGS = {'ammonia_10_12': ('ammonia', 'aug-cc-pvdz', 0, 10, 12, -0.46728, 2),
             'ammonia_11_12': ('ammonia', 'aug-cc-pvdz', 0, 11, 12, -0.88994, 3),
             'hcn_lumo': ('hcn', 'cc-pvdz', 2, 7, 9, 0.17227, 2)}
STEP = 0.05


def scf_factory(basis):
    def run(mol):
        mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis=basis + '-ri')
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-11, 1e-7, 200
        mf.kernel()
        assert mf.converged
        return mf
    return run


class Path:
    """One chain on R0 + t d, d of largest atomic move 0.25 Angstrom."""

    def __init__(self, case, slot=None):
        (name, basis, seed, self.slot, self.partner, self.crossing,
         self.block) = CROSSINGS[case]
        self.slot = self.slot if slot is None else slot
        self.switches = []
        self.mol = gto.M(atom=ATOMS[name], basis=basis, verbose=0)
        self.r0 = self.mol.atom_coords()
        d = np.random.default_rng(100 + seed).normal(size=self.r0.shape)
        d -= d.mean(0)
        self.d = d * 0.25 * ANGSTROM / np.linalg.norm(d, axis=1).max()
        self.factory = scf_factory(basis)
        self.chain = ExcitedStateChain(
            self.mol, self.factory, spin='singlet', bse_tda=True,
            mf=self.factory(self.mol), numerics=g1_numerics(self.mol))

    def at(self, t):
        m = self.mol.copy()
        m.set_geom_(self.r0 + t * self.d, unit='Bohr')
        m.build(False, False)
        return m

    def offset(self, chain, m, mf):
        return chain.resolve_at(m, mf).index(self.slot) - (chain.nocc - 1)

    def level(self, t, chain=None):
        """(the surface's level, the one taken by place, root difference to
        the partner, the size of the block) at t."""
        chain = self.chain if chain is None else chain
        m, mf = chain.mean_field(self.at(t))
        value = chain.quasiparticle(self.offset(chain, m, mf), m, mf)
        shared = chain.shared_forward(m, mf)
        view = chain.resolve_at(m, mf)
        p, q = view.index(self.slot), view.index(self.partner)
        eps = np.asarray(shared.eps_qp, float)
        block = shared.qp_h.level(p, eps, chain.nocc)
        shared.release()
        return (value, eps[p] if block is None else block[1],
                eps[p] - eps[q], 1 if block is None else len(block[0]), m)

    def walk_to(self, t, until=None):
        """Accepted steps from the reference to `t`, or to the first where
        the orbital `until` switches its root; `switches` keeps what every
        switch on the way did to the level (`across_the_switch`)."""
        n = int(np.ceil(abs(t) / STEP))
        for s in np.linspace(0.0, t, n + 1):
            value, *_, m = self.level(s)
            for e in self.chain.qp_switches_at(m):
                self.switches.append(self.across_the_switch(e, value, m))
            if until in [e['orbital'] for e in self.chain.qp_switches_at(m)]:
                return
            self.chain.commit(m)

    def across_the_switch(self, entry, value, m):
        """The level at `m`, where the orbital of `entry` changed its root,
        with the root it left put back into the operator, beside the level on
        the operator as it is; both continue the last accepted one."""
        chain = self.chain
        m, mf = chain.mean_field(m)
        shared = chain.shared_forward(m, mf)
        view = chain.resolve_at(m, mf)
        reference = chain.conventions.level_vector(self.slot, m, mf.mo_coeff)
        eps = np.asarray(shared.eps_qp, float).copy()
        k, p = view.index(entry['orbital']), view.index(self.slot)
        out = dict(orbital=entry['orbital'], value=value,
                   root=entry['root'] - entry['left_root'])
        for name in ('here', 'left'):
            (members, level, v), _ = shared.qp_h.level_like(
                p, eps, chain.nocc, reference)
            out[name] = level
            out[name + '_weight'] = float(sum(v[members == k] ** 2))
            eps[k] = entry['left_root']
        out['linked'] = k in shared.qp_h._linked_to(p, chain.nocc)
        shared.release()
        return out


@pytest.fixture(scope='module', params=sorted(CROSSINGS))
def path(request):
    p = Path(request.param)
    p.walk_to(p.crossing - np.sign(p.crossing) * 0.01)
    return p


def test_the_walk_moved_the_reference(path):
    c = path.chain.conventions
    assert c.commits > 1
    entry = c.level_reference[path.slot]
    assert entry['chosen_at'] == geometry_hash(path.mol)


def test_no_step_across_the_crossing(path):
    a, b = (path.level(path.crossing + x) for x in (-2e-3, 2e-3))
    assert a[2] * b[2] < 0.0, 'the two roots cross here'
    assert min(a[3], b[3]) >= path.block
    by_place = abs(b[1] - a[1]) * EV
    followed = abs(b[0] - a[0]) * EV
    print(f'by place {1e3 * by_place:.1f} meV, followed '
          f'{1e3 * followed:.3f} meV')
    assert by_place > 0.1
    assert followed < 0.02


def test_the_gradient_is_the_finite_difference_across_the_crossing(path):
    m, mf = path.chain.mean_field(path.at(path.crossing))
    g, _ = path.chain.quasiparticle_gradient(
        path.offset(path.chain, m, mf), m, mf)
    slope = float(np.sum(np.asarray(g) * path.d))
    h = 2e-3
    v = [path.level(path.crossing + k * h)[0] for k in (-2, -1, 1, 2)]
    fd = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * h)
    print(f'slope {slope:.8f} finite difference {fd:.8f}')
    assert abs(slope - fd) < 1e-5 + 1e-4 * abs(slope)


def test_the_level_stays_where_nothing_is_coupled(path, monkeypatch):
    """Past the crossing the pair's coupling switched off whole: the level
    is the orbital that holds the reference's character, whichever orbital
    the surface is asked for, and its gradient is that level's."""
    chain = path.chain
    m, mf = chain.mean_field(path.at(path.crossing))
    shared = chain.shared_forward(m, mf)
    view = chain.resolve_at(m, mf)
    p, q = view.index(path.slot), view.index(path.partner)
    eps = np.asarray(shared.eps_qp, float)
    kept = chain.conventions
    chain.conventions = kept.keyed_copy()
    vector = np.zeros(len(eps))
    vector[path.partner] = 1.0
    chain.conventions.level_reference = {path.slot: dict(
        kept.level_reference[path.slot], vector=vector)}
    whole = chain.follower.shared_forward

    def uncoupled(*at):
        out = whole(*at)
        out.qp_h = None
        return out

    monkeypatch.setattr(chain, 'shared_forward', uncoupled)
    try:
        offset = p - (chain.nocc - 1)
        value = chain.quasiparticle(offset, m, mf)
        assert value == pytest.approx(eps[q], abs=1e-9)
        g, d = chain.quasiparticle_gradient(offset, m, mf)
        assert d['qp_level_members'] == [q] and np.isfinite(g).all()
        assert d['qp_energy'] == pytest.approx(value, abs=1e-9)
        # the partner asked for itself: its own solve, another route
        chain.conventions.level_reference = None
        own, d = chain.quasiparticle_gradient(q - (chain.nocc - 1), m, mf)
        assert d['qp_route'] != 'coupled_level'
        print(f'gradient off by {np.abs(g - own).max():.1e} Ha/Bohr')
        assert np.abs(g - own).max() < 1e-4
    finally:
        chain.conventions = kept


def test_a_displaced_first_call_continues_the_reference(path):
    """A fresh chain asked first at a displaced geometry, and one that lost
    its reference after accepted steps, answer as the walked one."""
    near = path.crossing - np.sign(path.crossing) * 0.004
    value = path.level(near)[0]
    lost = copy.copy(path.chain)
    lost.conventions = path.chain.conventions.keyed_copy()
    lost.conventions.level_reference = None
    # the last accepted geometry lies before the crossing, where the level
    # chosen by place and the one followed may differ by an earlier crossing
    keys = path.level(path.crossing - np.sign(path.crossing) * 0.01)
    again = path.level(near, lost)[0]
    assert path.slot in lost.conventions.level_reference
    if abs(keys[0] - keys[1]) < 1e-8:
        assert abs(again - value) < 1e-8
    m = path.at(np.sign(path.crossing) * 0.02)
    fresh, ordered = (ExcitedStateChain(
        path.mol, path.factory, spin='singlet', bse_tda=True,
        mf=path.chain.mf0, numerics=g1_numerics(path.mol)) for _ in range(2))
    offset = path.slot - (fresh.nocc - 1)
    ordered.quasiparticle(offset)
    a, b = (c.quasiparticle(offset, m) for c in (fresh, ordered))
    assert abs(a - b) < 1e-8
    assert path.slot in fresh.conventions.level_reference


def fresh_chain(mol, factory, **settings):
    numerics = g1_numerics(mol)
    if settings:
        numerics = replace(numerics, bse=replace(numerics.bse, **settings))
    return ExcitedStateChain(mol, factory, spin='singlet', bse_tda=True,
                             mf=factory(mol), numerics=numerics)


def test_the_phases_of_the_reference_mean_field_do_not_matter(path):
    """The reference geometry asked again on a mean field whose partner
    orbital has the other sign: the level across the crossing is the same."""
    side = np.sign(path.crossing)
    start = path.at(path.crossing - side * 0.004)
    view = path.chain.resolve_at(*path.chain.mean_field(start))
    slot, partner = view.index(path.slot), view.index(path.partner)
    chain = fresh_chain(start, path.factory)
    home = chain.nocc - 1
    chain.quasiparticle(slot - home)
    m, mf = chain.mean_field(path.at(path.crossing + side * 0.004))
    offset = chain.resolve_at(m, mf).index(slot) - home
    expected = chain.quasiparticle(offset, m, mf)
    flipped = copy.copy(chain.mf0)
    flipped.mo_coeff = np.array(chain.mf0.mo_coeff)
    flipped.mo_coeff[:, partner] *= -1.0
    chain.quasiparticle(slot - home, chain.mol0, flipped)
    c = chain.conventions
    kept = c.level_reference[slot]['vector']
    shared = chain.shared_forward(chain.mol0, chain.mf0)
    members, _, v = shared.qp_h.level(slot, shared.eps_qp, chain.nocc)
    shared.release()
    there = np.zeros(len(kept))
    there[members] = v
    assert np.array_equal(c.key_mo, chain.mf0.mo_coeff)
    assert abs(abs(there @ kept) - 1.0) < 1e-8
    assert abs(chain.quasiparticle(offset, m, mf) - expected) < 1e-8


def test_an_orbital_outside_the_set_takes_its_own_solve(path):
    chain = path.chain
    m, mf = chain.mean_field(path.at(path.crossing))
    view = chain.resolve_at(m, mf)
    norb = len(mf.mo_energy)
    p, q = [k for k in range(chain.nocc, norb) if k not in view.qp_set][:2]
    kept = chain.conventions
    chain.conventions = kept.keyed_copy()
    try:
        chain.conventions.level_reference = None
        own = chain.quasiparticle(q - (chain.nocc - 1), m, mf)
        vector = np.zeros(norb)
        vector[view.slot(q)] = 1.0
        chain.conventions.level_reference = {view.slot(p): {
            'vector': vector, 'chosen_at': geometry_hash(path.mol)}}
        assert chain.quasiparticle(p - (chain.nocc - 1), m, mf) == (
            pytest.approx(own, abs=1e-9))
    finally:
        chain.conventions = kept


def test_levels_alone_move_the_reference_of_a_following_chain(path):
    chain = fresh_chain(path.mol, path.factory, track='overlap')
    offset = path.slot - (chain.nocc - 1)
    chain.quasiparticle(offset)
    m = path.at(np.sign(path.crossing) * 0.02)
    chain.quasiparticle(offset, m)
    chain.commit(m)
    assert chain.conventions.commits == 1


def test_a_switch_elsewhere_in_the_block_keeps_the_level(path):
    """Orbital 15 of ammonia changes its root on the way, in the block of the
    orbital followed: the level goes on by overlap, and its energy moves by
    what the changed root does to the operator, a small part of the root's
    own move."""
    met = [s for s in path.switches
           if s['linked'] and s['orbital'] != path.slot]
    if path.mol.natm == 4:
        assert 15 in [s['orbital'] for s in met]
    for s in met:
        moved = s['here'] - s['left']
        print(f"orbital {s['orbital']} moved by {1e3 * EV * s['root']:.1f} "
              f"meV, the level by {1e3 * EV * moved:.3f} meV, weights "
              f"{s['here_weight']:.4f} and {s['left_weight']:.4f}")
        assert s['value'] == pytest.approx(s['here'], abs=1e-9)
        assert abs(moved) < 0.1 * abs(s['root'])


def test_a_switch_of_the_followed_orbital_moves_the_energy():
    """The surface of ammonia's orbital 15 itself: where its root switches,
    flagged, the energy goes with the new root."""
    p = Path('ammonia_10_12', slot=15)
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter('always')
        p.walk_to(p.crossing, until=15)
    own = [s for s in p.switches if s['orbital'] == 15]
    assert len(own) == 1
    moved = own[0]['here'] - own[0]['left']
    print(f"root moved by {1e3 * EV * own[0]['root']:.1f} meV, the level by "
          f"{1e3 * EV * moved:.1f} meV, weights {own[0]['here_weight']:.4f} "
          f"and {own[0]['left_weight']:.4f}")
    assert own[0]['value'] == pytest.approx(own[0]['here'], abs=1e-9)
    assert moved * own[0]['root'] > 0.0
    assert abs(moved) > 0.3 * abs(own[0]['root'])
    assert any('the quasiparticle has passed to' in str(w.message)
               for w in raised)


def test_a_restored_walk_and_a_rebuilt_surface_stay_on_the_level(
        path, tmp_path):
    past = path.crossing + np.sign(path.crossing) * 0.01
    value, by_place, *_ = path.level(past)
    assert abs(value - by_place) * EV > 0.1
    chain = path.chain
    write_record(tmp_path / 'walk', chain.to_record())
    again = ExcitedStateChain.from_record(
        read_record(tmp_path / 'walk'), path.mol, path.factory)
    assert abs(path.level(past, again)[0] - value) < 1e-8
    there = path.at(past)
    m, mf = chain.mean_field(there)
    rebuilt = chain.refreeze(m, mf=mf)
    offset = path.offset(chain, m, mf)
    assert rebuilt.conventions.level_reference[path.slot]['carried']
    rebuilt.quasiparticle(offset, path.at(past + 0.002))
    # asked away from its own geometry first, it has settled the level there
    assert 'carried' not in rebuilt.conventions.level_reference[path.slot]
    got = rebuilt.quasiparticle(offset)
    print(f'rebuilt surface off by {1e3 * EV * (got - value):.3f} meV')
    assert abs(got - value) < 0.5 * abs(value - by_place)


# --- a walk on one level across a root switch ------------------------------

#: Bohr: the largest atomic move from the start past which the surface
#: reports a switch of the LUMO's root until its new branch is pinned
SEAM = 0.06


def switching(monkeypatch, start):
    """Every chain's level gradient reports a quasiparticle switch of the
    LUMO past `SEAM`, as `QuasiparticleSet` logs and flags one, until the
    walk has pinned it. The root itself is the one the solve keeps, so the
    walk's answer is under test: the pin, the level held and what the
    checkpoint holds of both."""
    whole = ExcitedStateChain.quasiparticle_gradient

    def gradient(self, offset=0, mol=None, mf=None, **kw):
        moved = np.abs(mol.atom_coords() - start).max()
        slot = self.nocc
        switched = moved > SEAM and slot not in self.conventions.qp_pinned
        if switched:
            self.qp_branch_log.append({
                'orbital': slot, 'index': slot, 'switched': True,
                'geometry': geometry_hash(mol), 'pinned': False,
                'root': 0.1, 'z': 0.9, 'left_root': 0.1, 'left_z': 0.4,
                'quasiparticle': True, 'followed': True, 'jump_meV': 0.0,
                'surface': {'spin': None, 'state': None, 'tda': None},
                'largest_root': 0.1, 'largest_z': 0.9})
        out = whole(self, offset, mol, mf, **kw)
        if switched:
            flag('qp_root_switched', 'the LUMO changed its root',
                 RuntimeWarning)
        return out

    monkeypatch.setattr(ExcitedStateChain, 'quasiparticle_gradient', gradient)


def test_a_switched_walk_on_one_level_resumes_as_it_went_on(monkeypatch,
                                                            tmp_path):
    """The electron attachment to bent acetylene, whose LUMO is coupled:
    stopped before and after the switch and resumed from the state on disk,
    the walk takes the uninterrupted one's steps on the same level. The
    switch is reported here, not solved for: the root's value does not jump,
    so this tests the pin, the level held and the checkpoint, and not
    a walk across a real jump of the root."""
    mol = gto.M(atom='C 0 0 0.6015; C 0 0 -0.6015; H 0 0.05 1.6655; '
                     'H 0 0.05 -1.6655', basis='cc-pvdz', verbose=0)
    switching(monkeypatch, mol.atom_coords())
    run = scf_factory('cc-pvdz')
    numerics = g1_numerics(mol)
    numerics = replace(numerics, walk=replace(numerics.walk, max_cycle=6))

    def fresh():
        return RPAQPSurface(mol, run, state=1, mf=run(mol),
                            numerics=numerics)

    def walk(surface, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return relax(surface, mol, engine='cartesian', refreeze=0,
                         nudge=0, verbose=False, **kw)

    states = []

    def keep(state):
        states.append(tmp_path / f'{len(states)}.json')
        write_record(states[-1], state)

    def conventions(state):
        return state['surface']['excited']['conventions']

    with threads.threadpool_limits(limits=1):
        end, info = walk(fresh(), checkpoint=keep)
        events = [e['status'] for e in info['convention_refreezes']]
        print('\n'.join(events))
        # one switch; an orbital whose root loses its weight further on may
        # leave the set, which is an event of its own
        assert sum('QPRootSwitched' in e for e in events) == 1
        assert all('QPRootSwitched' in e or 'QPBranchLost' in e
                   for e in events)
        held = [conventions(read_record(p)) for p in states]
        lumo = mol.nelectron // 2
        pinned = [lumo in c['qp_pinned'] for c in held]
        # a refreeze takes its reference anew and holds no pin
        assert not pinned[0] and any(pinned)
        assert all(lumo in c['level_reference'] for c in held)
        for k in (0, pinned.index(True)):
            again, resumed = walk(fresh(), resume=read_record(states[k]))
            moved = np.abs(again.atom_coords() - end.atom_coords()).max()
            de = abs(resumed['energy'] - info['energy'])
            print(f'resumed from state {k} of {len(states)}: {moved:.1e} '
                  f'Bohr, {de:.1e} Ha from the uninterrupted walk')
            assert moved < 1e-9 and de < 1e-9
