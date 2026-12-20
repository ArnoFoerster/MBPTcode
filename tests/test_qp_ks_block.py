"""The Kohn-Sham near-degenerate pair of mode B (`qp_ks_block`) on synthetic
pole models: the blend's limits, and its adjoint against central finite
differences on every input it reads (roots, eigenvalues, the orbitals'
diagonal contractions, the pair's contraction, the mode B element and, in
the switched scheme, the units' energies through s)."""
import numpy as np
import pytest

from src.gradients.gwbse.qp_ks_block import (DiagonalModel, KSBlock,
                                              KSBlockPair, OffModel,
                                              flag_diagonal_near_degenerate,
                                              ks_gap_weight, pole_gate)
from src.gradients.gwbse.qp_space_time import WindowColumns
from src.gradients.gwbse.qp_switch import switch
from src.gradients.gwbse.qp_window import WindowUnit
from src.SingleReference.GW.sum_over_poles import (PoleSupport,
                                                   pole_denominators,
                                                   pole_pseudoinverse)

NOCC, NORB, P, Q = 3, 7, 4, 5
NU = np.linspace(0.05, 3.0, 12)
POLES = np.array([0.6, 1.1, 1.9])
D1, D2 = 0.002, 0.006
SW = (0.03, 0.1)


def inputs(seed=0):
    rng = np.random.default_rng(seed)
    eps = np.array([-0.9, -0.6, -0.35, 0.05, 0.21, 0.214, 0.6])
    # smooth contractions, so the fitted amplitudes stay moderate
    shape = 1.0 / (1.0 + NU[:, None] ** 2)
    wcp = -0.02 * shape * rng.uniform(0.5, 1.5, NORB)
    wcq = -0.02 * shape * rng.uniform(0.5, 1.5, NORB)
    wcpq = 0.01 * shape * rng.uniform(-1.0, 1.0, NORB)
    roots = np.array([0.026, 0.040])
    return dict(eps=eps, wcp=wcp, wcq=wcq, wcpq=wcpq, roots=roots,
                full=-0.012, w=np.array([0.026, 0.052]))


def unit(p, partner, wc, eps, cols):
    pinv = pole_pseudoinverse(NU, POLES)
    amp = (pinv @ wc).T.reshape(-1)[:, None, None]
    return WindowUnit(orbitals=(p,), h=np.zeros((1, 1)), poles=POLES,
                      d=pole_denominators(POLES, eps, NOCC).ravel(),
                      support=PoleSupport(POLES), nu=NU, partners=(partner,),
                      amp=amp, cols=cols,
                      partner_supports=(PoleSupport(POLES),))


def build(x, switched):
    eps = x['eps']
    cols = WindowColumns(NORB)
    off = OffModel([(unit(P, Q, x['wcpq'], eps, cols), 0, 0),
                    (unit(Q, P, x['wcpq'], eps, cols), 0, 0)])
    diag = (DiagonalModel.build(POLES, x['wcp'], NU, eps, NOCC),
            DiagonalModel.build(POLES, x['wcq'], NU, eps, NOCC))
    gap = float(eps[Q] - eps[P])
    b, db = ks_gap_weight(gap, D1, D2)
    if switched:
        s, ds = switch(abs(x['w'][1] - x['w'][0]), *SW)
        sg = np.sign(x['w'][0] - x['w'][1])
        dsdw = (ds * sg, -ds * sg)
    else:
        s, dsdw = 1.0, (0.0, 0.0)
    mu = 0.5 * (eps[NOCC - 1] + eps[NOCC])
    pr = KSBlockPair(P, Q, 0, 1, np.array(x['roots'], float), float(s), dsdw,
                     b, db, gap, float(x['full']), mu, diag, off, switched)
    pr.forward()
    h = np.zeros((NORB, NORB))
    h[P, Q] = h[Q, P] = s * x['full']
    block = KSBlock([pr], NOCC, NORB)
    block.apply(h)
    return block, h, s, dsdw


def objective(x, g, switched):
    return float(np.sum(g * build(x, switched)[1]))


def analytic(x, g, switched):
    """Every input's adjoint, the downstream switch and window included as
    `fold_to_integrals` and the window's backward take them."""
    block, _, s, dsdw = build(x, switched)
    h_bar, w_seed, out = block.backward(g)
    pass_on = h_bar[P, Q] + h_bar[Q, P]
    grad = {'full': pass_on * s,
            'eps': out.eps + out.eps_cols,
            'roots': np.array([out.roots.get(P, 0.0), out.roots.get(Q, 0.0)])}
    # a pair the pole gate takes out (g = 0) leaves no seeds of its own
    zero = np.zeros((len(NU), NORB))
    grad['wcp'] = out.diag[0][2] if out.diag else zero
    grad['wcq'] = out.diag[1][2] if out.diag else zero
    wc = np.zeros((len(NU), NORB))
    cols = WindowColumns(NORB)
    held = out.wc.get((P, Q))
    for blk, w in ({} if held is None else held.blocks).items():
        q0, q1 = cols.blocks[blk]
        wc[:, q0:q1] += w
    grad['wcpq'] = wc
    if switched:
        # the switch's own backward: s times the element, read on s
        c = pass_on * x['full']
        grad['w'] = w_seed[[P, Q]] + c * np.array(dsdw)
    return grad


def check_adjoint(x, switched):
    """The block's adjoint on every input against central differences,
    Richardson-extrapolated from h and h/2 (near a pole the curvature is
    large)."""
    rng = np.random.default_rng(3)
    g = rng.normal(size=(NORB, NORB))
    g = g + g.T
    keep = np.zeros((NORB, NORB), bool)
    keep[P, Q] = keep[Q, P] = keep[P, P] = keep[Q, Q] = True
    g = np.where(keep, g, 0.0)
    grad = analytic(x, g, switched)
    h = 1e-6
    names = ['full', 'eps', 'roots', 'wcp', 'wcq', 'wcpq'] + (
        ['w'] if switched else [])
    for name in names:
        base = np.atleast_1d(np.array(x[name], float))
        fd = np.zeros((2,) + base.shape)
        for idx in np.ndindex(base.shape):
            for k, step in enumerate((h, 0.5 * h)):
                for sign in (1.0, -1.0):
                    y = dict(x)
                    v = base.copy()
                    v[idx] += sign * step
                    y[name] = v if np.ndim(x[name]) else float(v[0])
                    fd[(k,) + idx] += (sign * objective(y, g, switched)
                                       / (2 * step))
        fd = (4.0 * fd[1] - fd[0]) / 3.0
        an = np.atleast_1d(np.asarray(grad[name], float))
        assert np.allclose(an, fd, rtol=1e-5, atol=1e-8), (name, an, fd)


@pytest.mark.parametrize('switched', [False, True])
def test_adjoint_matches_finite_differences(switched):
    check_adjoint(inputs(), switched)


def near_pole(offset, coupling):
    """The pair with the mean of its roots `offset` below the pole at 0.65
    Ha and its coupling's contraction scaled by `coupling`: away from 1
    the coupling's fitted amplitudes and the diagonals' share no residue
    structure, as the orbitals' own pole models and the window's need not."""
    x = inputs()
    return dict(x, roots=np.array([0.643, 0.657]) - offset,
                wcpq=coupling * x['wcpq'])


# (offset, coupling) where 1 - Sigma'(ebar) has an eigenvalue in the gate's
# upper ramp (a pole close to ebar), in its lower ramp, and indefinite
NEAR_POLE = {'upper': (0.015, 1.0), 'lower': (0.03, 70.0),
             'indefinite': (0.025, 80.0)}


@pytest.mark.parametrize('switched', [False, True])
@pytest.mark.parametrize('case', ['upper', 'lower'])
def test_pole_gate_ramps_keep_the_adjoint(case, switched):
    x = near_pole(*NEAR_POLE[case])
    with pytest.warns(RuntimeWarning, match='a pole of its self-energy'):
        pr = build(x, switched)[0].pairs[0]
    assert 0.0 < pr.g < 1.0
    with pytest.warns(RuntimeWarning):
        check_adjoint(x, switched)


@pytest.mark.parametrize('switched', [False, True])
def test_an_indefinite_pair_falls_back_to_mode_b(switched):
    """Z of the pair not positive (a pole at the mean of its roots, the
    pair's models not sharing a residue structure): the pair is its mode B
    elements, flagged, never an error, and its adjoint holds."""
    x = near_pole(*NEAR_POLE['indefinite'])
    with pytest.warns(RuntimeWarning, match='qp_ks_block|a pole of its'):
        block, h, s, _ = build(x, switched)
    pr = block.pairs[0]
    assert min(pr.m_eig) < 0.0 and pr.g == 0.0 and pr.k is None
    assert h[P, P] == 0.0 and h[Q, Q] == 0.0 and h[P, Q] == s * x['full']
    assert pr.record()['levels_eV'] is None
    with pytest.warns(RuntimeWarning):
        check_adjoint(x, switched)


def test_pole_gate_is_one_away_from_poles_and_its_slope_holds():
    assert pole_gate(np.diag([1.05, 1.2]))[:1] == (1.0,)
    assert pole_gate(np.diag([-0.5, 1.2]))[0] == 0.0
    assert pole_gate(np.diag([1.1, 7.0]))[0] == 0.0
    rng = np.random.default_rng(5)
    for m in (np.array([[0.62, 0.05], [0.05, 4.1]]),
              np.array([[4.4, 0.0], [0.0, 4.4]]),
              np.array([[1.9, 1.2], [1.2, 2.1]])):
        g, dg, _ = pole_gate(m)
        assert 0.0 < g < 1.0
        for _ in range(3):
            t = rng.normal(size=(2, 2))
            t = t + t.T
            fd = (pole_gate(m + 1e-6 * t)[0]
                  - pole_gate(m - 1e-6 * t)[0]) / 2e-6
            assert abs(fd - np.sum(dg * t)) < 1e-7, (m, fd, np.sum(dg * t))


def test_blend_limits():
    x = inputs()
    # beyond Delta2 the pair is mode B as it was
    far = dict(x, eps=x['eps'].copy())
    far['eps'][Q] = far['eps'][P] + 2 * D2
    block, h, s, _ = build(far, False)
    assert block.pairs[0].b == 0.0
    assert h[P, P] == 0.0 and h[Q, Q] == 0.0 and h[P, Q] == x['full']
    # uncoupled, K is each root to first order in ebar - eps_p
    none = dict(x, full=0.0, wcpq=np.zeros_like(x['wcpq']),
                eps=x['eps'].copy())
    none['eps'][Q] = none['eps'][P] + 0.5 * D1
    block, h, _, _ = build(none, False)
    pr = block.pairs[0]
    assert pr.b == 1.0
    lever = abs(pr.ebar - pr.e[0])
    assert abs(h[P, P]) < 10 * lever ** 2 and abs(h[Q, Q]) < 10 * lever ** 2
    assert abs(h[P, Q]) < 1e-12


def test_gap_weight_is_c2_smoothstep():
    assert ks_gap_weight(0.001, D1, D2)[0] == 1.0
    assert ks_gap_weight(-0.001, D1, D2)[0] == 1.0
    assert ks_gap_weight(0.007, D1, D2)[0] == 0.0
    assert 0.0 < ks_gap_weight(0.004, D1, D2)[0] < 1.0


def test_diagonal_flag_names_pairs_on_one_side():
    eps = np.array([-0.5, -0.4990, -0.3, 0.1, 0.1030, 0.5])
    with pytest.warns(RuntimeWarning, match='diagonal quasiparticles'):
        out = flag_diagonal_near_degenerate(eps, range(6), 3, D2)
    assert [(p, q) for p, q, _ in out] == [(0, 1), (3, 4)]
    assert out[1][2] == pytest.approx(0.0030)
    # across the gap is no pair
    assert flag_diagonal_near_degenerate(
        np.array([-0.1, -0.098, 0.5]), [1, 2], 2, D2) == []


# a chain: A near B and B near C inside the rule, A and C apart; one cluster
# (`KSCluster`, tests/test_qp_ks_cluster.py)
A, BB, CC = 4, 5, 6


def chain_inputs():
    rng = np.random.default_rng(7)
    eps = np.array([-0.9, -0.6, -0.35, 0.05, 0.21, 0.2142, 0.2186])
    shape = 1.0 / (1.0 + NU[:, None] ** 2)
    x = {'eps': eps, 'roots': np.array([0.026, 0.040, 0.047]),
         'full': np.array([-0.012, 0.008])}
    for o in (A, BB, CC):
        x[f'wc{o}'] = -0.02 * shape * rng.uniform(0.5, 1.5, NORB)
    for o in ('ab', 'bc'):
        x[f'wc{o}'] = 0.01 * shape * rng.uniform(-1.0, 1.0, NORB)
    return x


def build_chain(x):
    eps = x['eps']
    cols = WindowColumns(NORB)
    pinv = pole_pseudoinverse(NU, POLES)
    links = {(A, BB): x['wcab'], (BB, CC): x['wcbc']}
    partners = {A: (BB,), BB: (A, CC), CC: (BB,)}
    units = {}
    for o, ps in partners.items():
        amp = np.zeros((NORB * len(POLES), 1, len(ps)))
        for j, q in enumerate(ps):
            wc = links[(min(o, q), max(o, q))]
            amp[:, 0, j] = (pinv @ wc).T.reshape(-1)
        units[o] = WindowUnit(orbitals=(o,), h=np.zeros((1, 1)), poles=POLES,
                              d=pole_denominators(POLES, eps, NOCC).ravel(),
                              support=PoleSupport(POLES), nu=NU, partners=ps,
                              amp=amp, cols=cols,
                              partner_supports=(PoleSupport(POLES),) * len(ps))
    pos = {A: 0, BB: 1, CC: 2}
    mu = 0.5 * (eps[NOCC - 1] + eps[NOCC])
    pairs = []
    for n, (p, q) in enumerate(((A, BB), (BB, CC))):
        gap = float(eps[q] - eps[p])
        b, db = ks_gap_weight(gap, D1, D2)
        if b <= 0.0:
            continue
        off = OffModel([(units[p], 0, units[p].partners.index(q)),
                        (units[q], 0, units[q].partners.index(p))])
        diag = tuple(DiagonalModel.build(POLES, x[f'wc{o}'], NU, eps, NOCC)
                     for o in (p, q))
        pr = KSBlockPair(p, q, pos[p], pos[q],
                         np.array([x['roots'][pos[p]], x['roots'][pos[q]]]),
                         1.0, (0.0, 0.0), b, db, gap, float(x['full'][n]),
                         mu, diag, off, False)
        pr.forward()
        pairs.append(pr)
    h = np.zeros((NORB, NORB))
    h[A, BB] = h[BB, A] = x['full'][0]
    h[BB, CC] = h[CC, BB] = x['full'][1]
    block = KSBlock(pairs, NOCC, NORB)
    block.apply(h)
    return block, h


def test_a_chain_is_one_cluster_and_its_adjoint_holds():
    x = chain_inputs()
    block, _ = build_chain(x)
    assert [(pr.p, pr.q) for pr in block.pairs] == [(A, BB), (BB, CC)]
    assert [c.members for c in block.clusters] == [[A, BB, CC]]
    assert all(0.0 < pr.b < 1.0 for pr in block.pairs)
    rng = np.random.default_rng(11)
    g = rng.normal(size=(NORB, NORB))
    g = g + g.T
    keep = np.zeros((NORB, NORB), bool)
    for p, q in ((A, BB), (BB, CC)):
        keep[p, q] = keep[q, p] = True
    for o in (A, BB, CC):
        keep[o, o] = True
    g = np.where(keep, g, 0.0)
    h_bar, _, out = block.backward(g)
    cols = WindowColumns(NORB)
    grad = {'eps': out.eps + out.eps_cols,
            'roots': np.array([out.roots[o] for o in (A, BB, CC)]),
            'full': np.array([h_bar[A, BB] + h_bar[BB, A],
                              h_bar[BB, CC] + h_bar[CC, BB]])}
    diag = {}
    for i, _, w in out.diag:
        diag[i] = diag.get(i, 0.0) + w
    for o, i in ((A, 0), (BB, 1), (CC, 2)):
        grad[f'wc{o}'] = diag[i]
    for name, key in (('wcab', (A, BB)), ('wcbc', (BB, CC))):
        wc = np.zeros((len(NU), NORB))
        for blk, w in out.wc[key].blocks.items():
            q0, q1 = cols.blocks[blk]
            wc[:, q0:q1] += w
        grad[name] = wc
    step = 1e-6
    for name in grad:
        base = np.array(x[name], float)
        fd = np.zeros(base.shape)
        for idx in np.ndindex(base.shape):
            for sign in (1.0, -1.0):
                v = base.copy()
                v[idx] += sign * step
                fd[idx] += sign * float(np.sum(g * build_chain(dict(x, **{name: v}))[1])) / (2 * step)
        assert np.allclose(grad[name], fd, rtol=1e-5, atol=1e-8), (name, grad[name], fd)


def test_a_chain_link_switches_on_smoothly():
    """Across Delta2 of the B-C link, H and its slope in the link's gap are
    continuous (C1; the weight is C2): the cluster splits into its pair
    with no step."""
    x = chain_inputs()

    def h_at(gap):
        y = dict(x, eps=x['eps'].copy())
        y['eps'][CC] = y['eps'][BB] + gap
        return build_chain(y)[1]
    t = 1e-5
    below, at, above = h_at(D2 - t), h_at(D2), h_at(D2 + t)
    # the step of 2t moves the A-B pair's models with eps_C too: first order
    assert np.max(np.abs(below - above)) < 1e-7
    slope_in = (at - below) / t
    slope_out = (above - at) / t
    assert np.max(np.abs(slope_in - slope_out)) < 1e-4
    # the A-B pair alone beyond the link: B's diagonal is its one correction
    block, h = build_chain(dict(x, eps=np.r_[x['eps'][:CC], x['eps'][BB] + 2 * D2]))
    assert [(pr.p, pr.q) for pr in block.pairs] == [(A, BB)]
    assert h[BB, BB] == pytest.approx(block.pairs[0].corrections()[1])
