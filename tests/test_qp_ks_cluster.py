"""Kohn-Sham pairs that chain three orbitals, taken as one block
(`qp_ks_block.KSCluster`) on synthetic pole models: the block's levels do
not move as the orbitals rotate into each other (where the pairwise rule's
do), it splits continuously as a link switches off, and its adjoint holds
against central finite differences on every input it reads."""
import numpy as np
import pytest

from src.gradients.gwbse.qp_ks_block import (DiagonalModel, KSBlock,
                                              KSBlockPair, OffModel,
                                              ks_gap_weight)
from src.gradients.gwbse.qp_space_time import WindowColumns
from src.gradients.gwbse.qp_switch import switch
from src.gradients.gwbse.qp_window import WindowUnit
from src.SingleReference.GW.sum_over_poles import (PoleSupport,
                                                   pole_denominators,
                                                   pole_pseudoinverse)

NOCC, NORB = 3, 7
NU = np.linspace(0.05, 3.0, 12)
POLES = np.array([0.6, 1.1, 1.9])
D1, D2 = 0.002, 0.006
SW = (0.03, 0.1)
A, B, C = 4, 5, 6
LINKS = ((A, B), (A, C), (B, C))


def inputs(gap_ac=0.0021):
    """Three virtuals, A-B inside the rule, B-C and (by `gap_ac`) A-C at
    partial weight."""
    rng = np.random.default_rng(13)
    eps = np.array([-0.9, -0.6, -0.35, 0.05, 0.21, 0.2105, 0.21 + gap_ac])
    shape = 1.0 / (1.0 + NU[:, None] ** 2)
    x = {'eps': eps, 'roots': np.array([0.026, 0.034, 0.041]),
         'full': np.array([-0.012, 0.006, 0.008]),
         'w': np.array([0.026, 0.061, 0.072])}
    for o in (A, B, C):
        x[f'wc{o}'] = -0.02 * shape * rng.uniform(0.5, 1.5, NORB)
    for p, q in LINKS:
        x[f'wc{p}{q}'] = 0.01 * shape * rng.uniform(-1.0, 1.0, NORB)
    return x


def build(x, switched):
    eps = x['eps']
    cols = WindowColumns(NORB)
    pinv = pole_pseudoinverse(NU, POLES)
    partners = {o: tuple(q for l in LINKS for q in l if o in l and q != o)
                for o in (A, B, C)}
    units = {}
    for o, ps in partners.items():
        amp = np.zeros((NORB * len(POLES), 1, len(ps)))
        for j, q in enumerate(ps):
            amp[:, 0, j] = (pinv @ x[f'wc{min(o, q)}{max(o, q)}']).T.reshape(-1)
        units[o] = WindowUnit(orbitals=(o,), h=np.zeros((1, 1)), poles=POLES,
                              d=pole_denominators(POLES, eps, NOCC).ravel(),
                              support=PoleSupport(POLES), nu=NU, partners=ps,
                              amp=amp, cols=cols,
                              partner_supports=(PoleSupport(POLES),) * len(ps))
    pos = {A: 0, B: 1, C: 2}
    mu = 0.5 * (eps[NOCC - 1] + eps[NOCC])
    h = np.zeros((NORB, NORB))
    pairs, scales = [], {}
    for n, (p, q) in enumerate(LINKS):
        if switched:
            wp, wq = x['w'][pos[p]], x['w'][pos[q]]
            s, ds = switch(abs(wq - wp), *SW)
            sg = np.sign(wp - wq)
            dsdw = (ds * sg, -ds * sg)
        else:
            s, dsdw = 1.0, (0.0, 0.0)
        scales[(p, q)] = (s, dsdw)
        h[p, q] = h[q, p] = s * x['full'][n]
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
                         float(s), dsdw, b, db, gap, float(x['full'][n]), mu,
                         diag, off, switched)
        pr.forward()
        pairs.append(pr)
    block = KSBlock(pairs, NOCC, NORB)
    block.apply(h)
    return block, h, scales


def analytic(x, g, switched):
    block, _, scales = build(x, switched)
    h_bar, w_seed, out = block.backward(g)
    cols = WindowColumns(NORB)
    pos = {A: 0, B: 1, C: 2}
    grad = {'eps': out.eps + out.eps_cols,
            'roots': np.array([out.roots.get(o, 0.0) for o in (A, B, C)]),
            'full': np.zeros(len(LINKS)), 'w': w_seed[[A, B, C]].copy()}
    for n, (p, q) in enumerate(LINKS):
        s, dsdw = scales[(p, q)]
        pass_on = h_bar[p, q] + h_bar[q, p]
        grad['full'][n] = pass_on * s
        # the switch's own backward: s times the element, read on s
        c = pass_on * x['full'][n]
        grad['w'][pos[p]] += c * dsdw[0]
        grad['w'][pos[q]] += c * dsdw[1]
    diag = {}
    for i, _, w in out.diag:
        diag[i] = diag.get(i, 0.0) + w
    for o in (A, B, C):
        grad[f'wc{o}'] = diag.get(pos[o], np.zeros((len(NU), NORB)))
    for p, q in LINKS:
        wc = np.zeros((len(NU), NORB))
        held = out.wc.get((p, q))
        for blk, w in ({} if held is None else held.blocks).items():
            q0, q1 = cols.blocks[blk]
            wc[:, q0:q1] += w
        grad[f'wc{p}{q}'] = wc
    return block, grad


@pytest.mark.parametrize('switched', [False, True])
@pytest.mark.parametrize('gap_ac', [0.0021, 0.0045])
def test_cluster_adjoint_matches_finite_differences(switched, gap_ac):
    """A triangle (A-C at full weight or on the gap's ramp), with and
    without the switch's s on every link."""
    x = inputs(gap_ac)
    rng = np.random.default_rng(3)
    g = rng.normal(size=(NORB, NORB))
    g = g + g.T
    keep = np.zeros((NORB, NORB), bool)
    keep[np.ix_([A, B, C], [A, B, C])] = True
    g = np.where(keep, g, 0.0)
    block, grad = analytic(x, g, switched)
    assert len(block.clusters) == 1 and block.clusters[0].members == [A, B, C]
    names = [n for n in grad if switched or n != 'w']
    step = 1e-6
    for name in names:
        base = np.array(x[name], float)
        fd = np.zeros((2,) + base.shape)
        for idx in np.ndindex(base.shape):
            for k, h in enumerate((step, 0.5 * step)):
                for sign in (1.0, -1.0):
                    v = base.copy()
                    v[idx] += sign * h
                    hm = build(dict(x, **{name: v}), switched)[1]
                    fd[(k,) + idx] += sign * float(np.sum(g * hm)) / (2 * h)
        fd = (4.0 * fd[1] - fd[0]) / 3.0
        assert np.allclose(grad[name], fd, rtol=1e-5, atol=1e-8), (
            name, grad[name], fd)


def test_a_link_switching_off_splits_the_cluster_smoothly():
    """Across Delta2 of the A-C link the cluster becomes a chain: H and its
    slope in the link's gap continuous."""
    x = inputs()

    def h_at(gap):
        y = dict(x, eps=x['eps'].copy())
        y['eps'][C] = y['eps'][A] + gap
        return build(y, False)[1]
    # one-sided slopes to second order (a first-order pair differs by t H'')
    t = 1e-5
    hm = {k: h_at(D2 + k * t) for k in (-2, -1, 0, 1, 2)}
    assert np.max(np.abs(hm[-1] - hm[1])) < 1e-7
    left = (3.0 * hm[0] - 4.0 * hm[-1] + hm[-2]) / (2.0 * t)
    right = (-3.0 * hm[0] + 4.0 * hm[1] - hm[2]) / (2.0 * t)
    assert np.max(np.abs(left - right)) < 1e-6


def test_a_link_of_vanishing_weight_leaves_the_pair():
    """The third orbital near the edges of the rule and of the switch at once:
    its weight is below the rounding of 1, and the block is the pair's with
    it just outside."""
    g = np.zeros((NORB, NORB))
    g[np.ix_([A, B, C], [A, B, C])] = 1.0
    hm, grads = [], []
    for edge in (-2e-6, 2e-6):
        # B-C at the rule's edge and near the switch's, A-C beyond the rule
        x = inputs(0.0005 + D2 + edge)
        x['w'][2] = x['w'][1] + SW[1] - 5e-5
        block, grad = analytic(x, g, True)
        hm.append(build(x, True)[1])
        grads.append(grad)
        if edge < 0.0:
            assert [c.members for c in block.clusters] == [[A, B, C]]
            weight = min(pr.beta for pr in block.pairs)
            assert 0.0 < weight and 1.0 - weight == 1.0
    assert np.max(np.abs(hm[0] - hm[1])) < 1e-6
    for name, v in grads[0].items():
        assert np.max(np.abs(v - grads[1][name])) < 1e-3, name


# a common operator: Sigma(w) = sum_k A_k / (w - d_k) and a static part V on
# three orbitals, every element of every route read off the same matrices
class _Diag:
    def __init__(self, a, d):
        self.a, self.d = a, d

    def value(self, w):
        return float(np.sum(self.a / (w - self.d)))

    def slope(self, w):
        return float(-np.sum(self.a / (w - self.d) ** 2))


class _Off:
    def __init__(self, a, d):
        self.a, self.d = a, d

    def value(self, w):
        return float(np.sum(self.a / (w - self.d)))

    def slope(self, w):
        return float(-np.sum(self.a / (w - self.d) ** 2))


def rotated_levels(theta, cluster):
    """Levels of the three orbitals' block (roots plus the rule) after a
    rotation by theta in the (0, 1) plane and 0.7 theta in (1, 2); with
    `cluster` False the pairs are assembled one by one."""
    rng = np.random.default_rng(3)
    d = np.linspace(-2.0, -1.2, 6)
    amps = [(lambda m: m @ m.T)(0.02 * rng.normal(size=(3, 3))) for _ in d]
    v = 0.004 * (lambda m: m + m.T)(rng.normal(size=(3, 3)))
    np.fill_diagonal(v, -0.40 + 0.0005 * np.arange(3))
    mu = -0.1

    def givens(i, j, t):
        g = np.eye(3)
        g[i, i] = g[j, j] = np.cos(t)
        g[i, j], g[j, i] = -np.sin(t), np.sin(t)
        return g
    u = givens(0, 1, theta) @ givens(1, 2, 0.7 * theta)
    vr, ar = u.T @ v @ u, [u.T @ a @ u for a in amps]
    model = {(x, y): np.array([a[x, y] for a in ar])
             for x in range(3) for y in range(3)}
    roots = []
    for x in range(3):
        m, e = _Diag(model[(x, x)], d), -0.45
        for _ in range(100):
            e -= (e - vr[x, x] - m.value(e)) / (1.0 - m.slope(e))
        roots.append(e)
    h = np.diag(roots)
    pairs = []
    for x, y in ((0, 1), (0, 2), (1, 2)):
        full = float(vr[x, y] + _Off(model[(x, y)], d).value(mu))
        h[x, y] = h[y, x] = full
        pr = KSBlockPair(x, y, x, y, np.array([roots[x], roots[y]]), 1.0,
                         (0.0, 0.0), 1.0, 0.0, 0.0, full, mu,
                         (_Diag(model[(x, x)], d), _Diag(model[(y, y)], d)),
                         _Off(model[(x, y)], d), False)
        pr.forward()
        pairs.append(pr)
    block = KSBlock(pairs, 10, 3)
    if not cluster:
        block.clusters, block.lone, block.in_cluster = [], pairs, set()
    block.apply(h)
    return np.linalg.eigvalsh(h)


def test_a_full_cluster_does_not_move_as_its_orbitals_rotate():
    """Rotations up to 90 degrees: the pairwise levels move by tenths of a
    meV, the cluster's by what its one energy (the mean of the roots, which
    the rotation moves) leaves at second order."""
    ev = 27.211386
    ref_c, ref_p = rotated_levels(0.0, True), rotated_levels(0.0, False)
    moves_c, moves_p = [], []
    for t in np.linspace(0.1, np.pi / 2, 6):
        moves_c.append(np.max(np.abs(rotated_levels(t, True) - ref_c)) * ev)
        moves_p.append(np.max(np.abs(rotated_levels(t, False) - ref_p)) * ev)
    assert max(moves_p) > 1e-4
    assert max(moves_c) < 0.02 * max(moves_p), (moves_c, moves_p)


def test_a_lone_pair_takes_no_cluster():
    """Two orbitals: the pair's own rule, no cluster formed."""
    x = inputs(gap_ac=0.02)
    y = dict(x, eps=x['eps'].copy())
    y['eps'][C] = y['eps'][B] + 0.02
    block, h, _ = build(y, False)
    assert block.clusters == [] and [(p.p, p.q) for p in block.pairs] == [(A, B)]
    pr = block.pairs[0]
    assert h[A, A] == pr.corrections()[0] and h[B, B] == pr.corrections()[1]



def test_the_jet_inverse_square_root_and_its_derivatives():
    """`jsym_inverse_sqrt` of a 3x3 jet matrix against central differences
    of M^-1/2 along the tangent and a gradient slot, and of the slot's
    gradient along the tangent."""
    from src.gradients.gwbse.quasi_boson_hamiltonian_tangent import (
        Jet, jsym_inverse_sqrt)
    rng = np.random.default_rng(2)
    m0 = np.array([[1.2, 0.1, 0.05], [0.1, 1.1, 0.08], [0.05, 0.08, 1.3]])
    mt, mg = [(lambda x: x + x.T)(0.1 * rng.normal(size=(3, 3)))
              for _ in range(2)]
    mgt = (lambda x: x + x.T)(0.1 * rng.normal(size=(3, 3)))

    def inv_sqrt(m):
        w, v = np.linalg.eigh(m)
        return (v / np.sqrt(w)) @ v.T
    jets = [[Jet(m0[i, j], mt[i, j], {'y': mg[i, j]}, {'y': mgt[i, j]})
             for j in range(3)] for i in range(3)]
    r = jsym_inverse_sqrt(jets)
    h = 1e-5
    fd_t = (inv_sqrt(m0 + h * mt) - inv_sqrt(m0 - h * mt)) / (2 * h)
    fd_g = (inv_sqrt(m0 + h * mg) - inv_sqrt(m0 - h * mg)) / (2 * h)

    def dg(t):
        m = m0 + t * mt
        return ((inv_sqrt(m + h * (mg + t * mgt))
                 - inv_sqrt(m - h * (mg + t * mgt))) / (2 * h))
    fd_gt = (dg(1e-4) - dg(-1e-4)) / 2e-4
    for i in range(3):
        for j in range(3):
            assert r[i][j].v == pytest.approx(inv_sqrt(m0)[i, j], abs=1e-12)
            assert r[i][j].t == pytest.approx(fd_t[i, j], abs=1e-7)
            assert r[i][j].g['y'] == pytest.approx(fd_g[i, j], abs=1e-7)
            assert r[i][j].gt['y'] == pytest.approx(fd_gt[i, j], abs=1e-5)


def test_the_switch_sees_one_energy_for_a_degenerate_set():
    """`KSEnergyBlend`: a degenerate pair (b = 1) shows the switch its mean
    root whatever the roots, a pair beyond Delta2 its own, the other side of
    the gap is never blended."""
    from src.gradients.gwbse.qp_switch import ks_energy_blend
    eps = np.array([-0.5, -0.5, -0.3, 0.1, 0.1035, 0.4])
    blend = ks_energy_blend(range(6), eps, 3, (D1, D2))
    w = {0: -0.55, 1: -0.40, 2: -0.33, 3: 0.12, 4: 0.13, 5: 0.45}
    t = blend.apply(w)
    assert t[0] == pytest.approx(-0.475) and t[1] == pytest.approx(-0.475)
    assert 2 not in t and 5 not in t
    assert w[3] < t[3] < t[4] < w[4]
    assert ks_energy_blend([0, 2, 5], eps, 3, (D1, D2)) is None
    assert ks_energy_blend(range(6), eps, 3, None) is None


def test_the_energy_blend_adjoint_matches_finite_differences():
    from src.gradients.gwbse.qp_switch import ks_energy_blend
    eps = np.array([-0.5, -0.4985, -0.4952, 0.1, 0.1035, 0.4])
    w = {0: -0.55, 1: -0.40, 2: -0.43, 3: 0.12, 4: 0.13}
    g = {0: 0.7, 1: -1.3, 2: 0.4, 3: 2.0, 4: -0.6}

    def f(eps, w):
        t = ks_energy_blend(range(5), eps, 3, (D1, D2)).apply(w)
        return sum(g[p] * t[p] for p in t)
    blend = ks_energy_blend(range(5), eps, 3, (D1, D2))
    w_bar, eps_bar = blend.backward({p: g[p] for p in blend.rows}, w, 6)
    h = 1e-7
    for p in w:
        up, dn = dict(w), dict(w)
        up[p] += h
        dn[p] -= h
        assert w_bar.get(p, 0.0) == pytest.approx(
            (f(eps, up) - f(eps, dn)) / (2 * h), rel=1e-6, abs=1e-9)
    for k in range(6):
        up, dn = eps.copy(), eps.copy()
        up[k] += h
        dn[k] -= h
        assert eps_bar[k] == pytest.approx(
            (f(up, w) - f(dn, w)) / (2 * h), rel=1e-5, abs=1e-7)
