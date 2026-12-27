"""A third orbital that comes close to a pair absorbed at a tie, in mode B
(`qp_ks_block.KSGroupPair`, `KSCluster`).

The tied pair is one group, solved on common poles. The Kohn-Sham pair rule
takes orbitals that are near-degenerate in the mean field at one energy, so
that the surface does not follow how they turn into each other. Between a
member of the group and an orbital outside it the rule holds as well: the
group joins the outside orbital's cluster whole.

Formaldehyde/cc-pVDZ, Hartree-Fock, SOP, A_sw (`test_qp_switch.chain`), the
pair PAIR (HOMO-1 and HOMO) absorbed as tied, THIRD (HOMO-2) outside it:

  * with the three degenerate in the mean field, turning THIRD into either
    member leaves the excitation energy where it is, as it does where nothing
    is tied (without the rule it moves by 19 to 20 meV), also with a further
    orbital on the switch's ramp;
  * with one member alone in the rule's range of THIRD, and of the orbital
    below it, the force is still the derivative;
  * with the rule widened so that THIRD and the orbital below it lie on its
    ramp, the force is the derivative of the energy: with the switched pairs,
    with the off-diagonal window, in a solvent, and with a second tied pair
    near the first;
  * where THIRD's gap reaches the end of the ramp the group is, continuously,
    the one that was solved, and beyond it the rule reads no group.

On synthetic pole models the block's adjoint is the derivative of its H on
every input, on the ramps of the rule, the switch and the pole gate, and its
levels do not move as the pair turns into itself at a partial weight.

Run: python -m pytest -q tests/test_qp_tied_pair_third_orbital.py
"""
import copy
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import QP_KS_BLOCK_SWITCH
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.qp_ks_block import (DiagonalModel, GroupElement,
                                              KSBlock, KSBlockPair,
                                              KSGroupPair, OffModel,
                                              ks_gap_weight)
from src.gradients.gwbse.qp_space_time import WindowColumns
from src.gradients.gwbse.qp_switch import (SwitchedCoupling, ks_energy_blend,
                                           unit_links)
from src.gradients.gwbse.qp_window import WindowUnit, attach_amplitudes
from src.gradients.gwbse.reverse_fold import ReversePass
from src.gradients.gwbse.sum_over_poles_adjoint import (
    subspace_hamiltonian_backward, subspace_residues_backward)
from src.gradients.rpa.chain_settings import with_setting
from src.SingleReference.GW.sum_over_poles import (PoleSupport,
                                                   pole_denominators,
                                                   subspace_hamiltonian,
                                                   subspace_residues)
from tests.test_qp_hamiltonian import (COORDINATES, FD_STEP, FD_TOL,
                                       displaced, rhf)
from tests.test_qp_switch import chain, coupling

#: the occupied pair absorbed at a tie, and the orbital outside it
PAIR = (6, 7)
THIRD = 5
#: a second pair, absorbed as well in one arm
SECOND = (4, 5)
#: radians: how far THIRD is turned into a member of the pair
PHIS = (0.0, 0.4, np.pi / 4)
#: Ha: the excitation energy moves by less than this as THIRD turns (each
#: orbital keeps its own fitted poles: 5e-8 here with and without the tie)
TURN_TOL = 2e-7
#: Ha: a rule wide enough to take THIRD and the orbital below it on its ramp
WIDE = (0.002, 0.2)
#: Ha: a switch with the orbital below the three on its ramp
RAMP = (0.1, 0.3)
#: Ha: the off-diagonal window
WINDOW = 1.0


def degenerate(mol, gap=0.0):
    """The Hartree-Fock mean field with PAIR at its mean energy and THIRD
    `gap` below it."""
    mf = rhf(mol)
    e = np.array(mf.mo_energy, float).copy()
    e[list(PAIR)] = e[list(PAIR)].mean()
    e[THIRD] = e[PAIR[0]] - gap
    mf.mo_energy = e
    return mf


def tied(ch, pairs=(PAIR,), **settings):
    """`ch` with the given settings and `pairs` absorbed at a tie each."""
    numerics = ch.settings
    for name, value in settings.items():
        numerics = with_setting(numerics, f'qp.{name}', value)
    out = ExcitedStateChain(ch.mol0, ch.scf_factory, mf=ch.mf0,
                            numerics=numerics, environment=ch.environment)
    out.absorb_groups(pairs, tied=pairs)
    return out


def turned(mf, p, q, phi):
    out = copy.copy(mf)
    c = np.array(mf.mo_coeff, float).copy()
    a, b = c[:, p].copy(), c[:, q].copy()
    c[:, p] = np.cos(phi) * a + np.sin(phi) * b
    c[:, q] = -np.sin(phi) * a + np.cos(phi) * b
    out.mo_coeff = c
    return out


def group_pairs(qp_h):
    block = qp_h.ks_block
    return [(pr.p, pr.q) for pr in (() if block is None else block.pairs)
            if isinstance(pr, KSGroupPair)]


@pytest.mark.parametrize('member,switch', [
    (PAIR[0], None), (PAIR[1], None), (PAIR[1], RAMP)])
def test_the_surface_does_not_follow_a_third_orbital_into_the_pair(member,
                                                                   switch):
    ch = tied(chain(factory=degenerate),
              **({} if switch is None else {'switch': switch}))
    ch.excitation()
    assert [tuple(g.orbitals) for g in coupling(ch).groups] == [PAIR]
    if switch is not None:
        assert any(0.0 < s < 1.0 for u, v, s, *_ in coupling(ch).switch.links
                   if u == 0 or v == 0)
    energies = []
    for phi in PHIS:
        ch.evaluations.clear()
        energies.append(ch.excitation(ch.mol0,
                                      turned(ch.mf0, THIRD, member, phi)))
    assert np.ptp(energies) < TURN_TOL, energies


# WIDE draws each orbital's shown energy towards its neighbours', by which
# THIRD and PAIR[0] stand 0.10 Ha apart: at the end of the default switch,
# where the pair has no weight. RAMP is as wide as the rule.
ARMS = {'switched': {'switch': RAMP},
        'window': {'offdiagonal': WINDOW, 'switch': None},
        'solvent': {'switch': RAMP},
        'two groups': {'pairs': (SECOND, PAIR), 'switch': RAMP}}


@pytest.mark.parametrize('arm', list(ARMS))
def test_the_force_with_a_third_orbital_near_is_the_derivative(arm):
    warnings.simplefilter('ignore')
    ch = tied(chain(environment=arm == 'solvent'), **ARMS[arm], ks_block=WIDE)
    qp_h = coupling(ch)
    assert ([tuple(g.orbitals) for g in qp_h.groups]
            == list(ARMS[arm].get('pairs', (PAIR,))))
    weights = [(pr.p, pr.q, pr.beta) for pr in qp_h.ks_block.pairs]
    assert group_pairs(qp_h) and qp_h.ks_block.clusters, weights
    outside = group_pairs(qp_h)
    assert any(1e-2 < b < 1.0 for p, q, b in weights if (p, q) in outside), \
        weights
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES:
        fd = (ch.excitation(displaced(ch.mol0, atom, axis, FD_STEP))
              - ch.excitation(displaced(ch.mol0, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


def test_the_force_with_one_member_in_range_is_the_derivative():
    """The edge of the rule's range lies between THIRD's distances to the two
    members: PAIR[0] is inside, PAIR[1] outside, for THIRD and for the
    orbital below it.

    The switch has to be as wide as the rule. With the default one no pair is
    left, with the two members joined or alone: each orbital shows the switch
    its own energy, and those of THIRD and PAIR[0] are 0.11 Ha apart, beyond
    its end at 0.1 Ha.
    """
    warnings.simplefilter('ignore')
    ch = chain()
    e = ch.mf0.mo_energy
    # the edge between THIRD's distances to the two members
    near, far = e[PAIR[0]] - e[THIRD], e[PAIR[1]] - e[THIRD]
    ch = tied(ch, ks_block=(WIDE[0], 0.5 * (near + far)), switch=RAMP)
    qp_h = coupling(ch)
    assert group_pairs(qp_h) == [(THIRD - 1, PAIR[0]), (THIRD, PAIR[0])]
    assert THIRD in qp_h.ks_block.clusters[0].members
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES:
        fd = (ch.excitation(displaced(ch.mol0, atom, axis, FD_STEP))
              - ch.excitation(displaced(ch.mol0, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


def test_the_group_goes_over_to_its_own_hamiltonian_as_the_third_leaves():
    end = QP_KS_BLOCK_SWITCH[1]

    def solved(gap):
        ch = tied(chain(factory=lambda mol: degenerate(mol, gap)))
        return coupling(ch)
    inside, outside = solved(end - 1e-5), solved(end + 1e-5)
    assert group_pairs(inside) and not group_pairs(outside)
    assert np.max(np.abs(inside.h - outside.h)) < 1e-6


# one group (A, B) and two orbitals C, D outside it, on synthetic pole models
NOCC, NORB = 3, 7
NU = np.linspace(0.05, 3.0, 12)
POLES = np.array([0.6, 1.1, 1.9])
A, B, C, D = 3, 4, 5, 6
CROSS = ((A, C), (B, C), (A, D), (B, D), (C, D))
#: Ha: the switch's (Delta1, Delta2) of the synthetic units
SWITCH = (0.03, 0.1)


#: mean-field energies of A to D: all pairs in the rule's range or on its
#: ramp; one link alone, between B and C; A and B degenerate, C on the ramp
LEVELS = {'all': (0.21, 0.2105, 0.2135, 0.2160),
          'one link': (0.21, 0.213, 0.2175, 0.30),
          'degenerate': (0.21, 0.21, 0.2141, 0.30)}


def synthetic(near_pole, levels='all'):
    rng = np.random.default_rng(5)
    shape = 1.0 / (1.0 + NU[:, None] ** 2)
    size = -0.13 if near_pole else 0.02
    x = {'eps': np.array([-0.9, -0.6, -0.35, *LEVELS[levels]]),
         'e0': np.array([[0.03, -0.011], [-0.011, 0.08]]),
         'roots': np.array([0.13, 0.19]),
         'full': np.array([-0.012, 0.006, 0.008, 0.004, -0.007])}
    for p, q in ((A, A), (A, B), (B, B), (C, C), (D, D), *CROSS):
        r = (-size * rng.uniform(0.5, 1.5, NORB) if p == q
             else 0.01 * rng.uniform(-1.0, 1.0, NORB))
        x[f'wc{p}{q}'] = shape * r
    return x


def synthetic_block(x):
    """(KSBlock, H, group, switched coupling) of the synthetic pairs, with
    the switch on the orbitals' shared energies as the chain has it."""
    eps, cols = x['eps'], WindowColumns(NORB)
    amp = subspace_residues({(i, j): x[f'wc{p}{q}'] for i, p in ((0, A), (1, B))
                             for j, q in ((0, A), (1, B)) if i <= j}, POLES, NU)
    d = pole_denominators(POLES, eps, NOCC).ravel()
    h, _, converged = subspace_hamiltonian(x['e0'], amp, d, x['e0'])
    assert converged
    group = SimpleNamespace(orbitals=(A, B), positions=(0, 1), h=h, amp=amp,
                            d=d, poles=POLES, pairs=[(0, 0), (0, 1), (1, 1)])
    partners = {(A, B): (C, D), (C,): (A, B, D), (D,): (A, B, C)}
    units = [WindowUnit(orbitals=o, h=np.zeros((len(o),) * 2), poles=POLES, d=d,
                        support=PoleSupport(POLES), nu=NU, partners=(),
                        amp=None, cols=cols, group=0 if len(o) > 1 else None)
             for o in partners]
    attach_amplitudes(units, {pq: x[f'wc{pq[0]}{pq[1]}'] for pq in CROSS},
                      NOCC, partners)
    unit_of = {p: (u, i) for u in units for i, p in enumerate(u.orbitals)}
    own = dict(zip((A, B, C, D), (*np.diag(h), *x['roots'])))
    blend = ks_energy_blend(own, eps, NOCC, QP_KS_BLOCK_SWITCH)
    tilde = blend.apply(own)
    shown = [((p,), np.array([tilde.get(p, w)])) for p, w in own.items()]
    links = [l for l in unit_links(shown, NOCC, *SWITCH) if l[:2] != (0, 1)]
    full = dict(zip(CROSS, x['full']))
    switched = SwitchedCoupling(shown, [np.ones((1, 1))] * 4, links, full,
                                energy_blend=blend, roots=own)
    slopes = {(A + i, A + j): (s, float(gi[0]), float(gj[0]))
              for i, j, s, gi, gj in links}
    mu = 0.5 * (eps[NOCC - 1] + eps[NOCC])
    hmat = np.zeros((NORB, NORB))
    hmat[A, B] = hmat[B, A] = h[0, 1]
    pairs = []
    for p, q in CROSS:
        if (p, q) not in slopes:
            continue
        s, gp, gq = slopes[(p, q)]
        hmat[p, q] = hmat[q, p] = s * full[(p, q)]
        gap = float(eps[q] - eps[p])
        b, db = ks_gap_weight(gap, *QP_KS_BLOCK_SWITCH)
        if b <= 0.0:
            continue
        diag, roots, sides = [], [], []
        for o, partner in ((p, q), (q, p)):
            u, i = unit_of[o]
            sides.append((u, i, u.partners.index(partner)))
            diag.append(GroupElement(group, 0, i, i) if o in (A, B) else
                        DiagonalModel.build(POLES, x[f'wc{o}{o}'], NU, eps, NOCC))
            roots.append(h[i, i] if o in (A, B) else x['roots'][o - C])
        kind, extra = ((KSBlockPair, {}) if p == C else
                       (KSGroupPair, {'groups': ((0, group), None)}))
        pair = kind(p, q, p - A, q - A, np.array(roots, float), s, (gp, gq), b,
                    db, gap, full[(p, q)], mu, tuple(diag), OffModel(sides),
                    True, **extra)
        pair.forward()
        pairs.append(pair)
    block = KSBlock(pairs, NOCC, NORB)
    block.apply(hmat)
    # the diagonal the BSE reads: each root, the group's H, and the rule
    hmat[np.diag_indices(NORB)] += np.r_[np.zeros(A), np.diag(h), x['roots']]
    return block, hmat, group, switched


def synthetic_adjoint(x, g):
    """The gradient of <g, H> on every input, by the chain's own steps."""
    block, _, group, switched = synthetic_block(x)
    eqp_bar = np.diag(g).copy()
    h_bar, w_seed, out = block.backward(g)
    eqp_bar += w_seed
    before = h_bar.copy()
    h_bar, m = switched.seeds(h_bar)
    eqp_bar += np.diag(m)
    ReversePass._energy_blend_backward(switched, m, w_seed, eqp_bar, out, NORB)
    grad = {'full': np.array([h_bar[p, q] + h_bar[q, p] for p, q in CROSS]),
            'eps': out.eps + out.eps_cols,
            'roots': eqp_bar[[C, D]] + [out.roots.get(C, 0.0),
                                        out.roots.get(D, 0.0)]}
    seed = before[np.ix_([A, B], [A, B])]
    np.fill_diagonal(seed, eqp_bar[[A, B]])
    of = out.of_group(0, group)
    e0_bar, amp_bar, d_bar = subspace_hamiltonian_backward(
        group.h, group.amp, group.d, seed + of.h)
    grad['e0'] = e0_bar + of.e0
    grad['eps'] = grad['eps'] + (d_bar + of.d).reshape(NORB, -1).sum(axis=1)
    for (a, b), w in subspace_residues_backward(
            amp_bar + of.amp, POLES, NU, group.pairs).items():
        grad[f'wc{A + a}{A + b}'] = w
    for o in (C, D):
        grad[f'wc{o}{o}'] = sum(w for i, _, w in out.diag if i == o - A)
    for p, q in CROSS:
        wc = np.zeros((len(NU), NORB))
        held = out.wc.get((p, q))
        for blk, w in ({} if held is None else held.blocks).items():
            q0, q1 = WindowColumns(NORB).blocks[blk]
            wc[:, q0:q1] += w
        grad[f'wc{p}{q}'] = wc
    return block, grad


@pytest.mark.parametrize('near_pole,levels', [
    (False, 'all'), (True, 'all'), (False, 'one link')])
def test_the_adjoint_of_a_group_in_a_cluster(near_pole, levels):
    """Along random directions of every input, with the pairs on the rule's
    ramp, the units on the switch's or, for `near_pole`, on the pole gate's."""
    warnings.simplefilter('ignore')
    x = synthetic(near_pole, levels)
    rng = np.random.default_rng(3)
    g = np.zeros((NORB, NORB))
    g[A:, A:] = rng.normal(size=(4, 4))
    g = g + g.T
    block, grad = synthetic_adjoint(x, g)
    # the switch's own backward has to zero the elements it holds at s = 0
    off = set(CROSS) - set(synthetic_block(x)[3].scale())
    assert levels != 'one link' or {(A, D), (B, D)} <= off, off
    assert [c.members for c in block.clusters] == [
        [A, B, C, D] if levels == 'all' else [A, B, C]]
    assert len(block.pairs) == (4 if levels == 'all' else 1)
    betas = [(pr.b, pr.s, pr.g) for pr in block.pairs]
    assert any(0.0 < b < 1.0 for b, _, _ in betas), betas
    assert near_pole or any(0.0 < s < 1.0 for _, s, _ in betas), betas
    assert any(0.0 < p < 1.0 for _, _, p in betas) == near_pole, betas
    for name in grad:
        way = rng.normal(size=np.shape(x[name]))
        if name == 'e0':
            way = way + way.T
        fd = []
        for step in (2e-6, 1e-6):
            up, down = (synthetic_block(dict(x, **{name: x[name] + t * way}))[1]
                        for t in (step, -step))
            fd.append(float(np.sum(g * (up - down))) / (2 * step))
        got = float(np.sum(grad[name] * way))
        want = (4.0 * fd[1] - fd[0]) / 3.0
        assert abs(got - want) < 1e-6 * max(1.0, abs(want)), (name, got, want)


def test_the_levels_do_not_follow_the_pair_turning_into_itself():
    """The two members degenerate in the mean field, an outside orbital at a
    partial weight: every input turned as an operator, the levels stay."""
    x = synthetic(False, 'degenerate')
    levels = []
    for phi in PHIS:
        u = np.array([[np.cos(phi), -np.sin(phi)],
                      [np.sin(phi), np.cos(phi)]])
        y = dict(x, e0=u.T @ x['e0'] @ u)
        wc = np.array([[x[f'wc{A}{A}'], x[f'wc{A}{B}']],
                       [x[f'wc{A}{B}'], x[f'wc{B}{B}']]])
        wc = np.einsum('ai,abfn,bj->ijfn', u, wc, u)
        y[f'wc{A}{A}'], y[f'wc{A}{B}'], y[f'wc{B}{B}'] = (wc[0, 0], wc[0, 1],
                                                         wc[1, 1])
        full = dict(zip(CROSS, x['full']))
        for q in (C, D):
            a, b = u.T @ np.array([x[f'wc{A}{q}'], x[f'wc{B}{q}']]
                                  ).reshape(2, -1)
            shape = x[f'wc{A}{q}'].shape
            y[f'wc{A}{q}'], y[f'wc{B}{q}'] = a.reshape(shape), b.reshape(shape)
            full[(A, q)], full[(B, q)] = u.T @ [full[(A, q)], full[(B, q)]]
        y['full'] = np.array([full[pq] for pq in CROSS])
        block, h, *_ = synthetic_block(y)
        assert any(0.0 < pr.beta < 1.0 for pr in block.pairs)
        levels.append(np.linalg.eigvalsh(h[A:, A:]))
    assert np.max(np.ptp(levels, axis=0)) < 1e-10, levels


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
