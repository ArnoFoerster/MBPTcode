"""The pole model's diagonal residues are fitted >= 0, so no root has a pole
strength above one and a close pair of poles cannot take the quasiparticle.

Every residue of a diagonal correlation self-energy is >= 0,
Sigma^c_pp(w) = sum_s |w_ps|^2 / (w - Om_s). A least squares of unconstrained
sign on poles placed close together fits that pair with residues of
alternating sign; the root then sits beside a negative-residue pole with a
pole strength above one, or no root carries the quasiparticle at all. HNO on
BHandHLYP mean fields (`data/hno_sop_lost_admission.npz`, the
contraction the solve read):

* aug-cc-pVDZ (DF) orbital 16: the unconstrained fit's root of largest weight
  below one is a satellite (Z 0.004, 0.33 Ha off); its quasiparticle root,
  Z 1.025, sits beside a negative-residue pole;
* aug-cc-pVTZ (ISDF 1e-6) orbital 5: the unconstrained fit's largest root has
  Z 0.18, 48 mHa below explicit residues.

`sum_over_poles.nonnegative_support` fits each degenerate block of columns
with residues >= 0 on the same placed poles and keeps the poles it uses as
the block's active set; `PoleSupport` is then the fixed linear map onto them
(least squares on the active set, which IS the constrained fit at the
reference), and its transpose the adjoint.
"""
import pathlib

import numpy as np
import pytest
from scipy.optimize import nnls

from src.SingleReference.GW.sum_over_poles import (
    PoleSupport, degenerate_state_supports, nonnegative_support,
    pole_amplitudes, pole_basis, pole_denominators, qp_energy_sop,
    sop_from_wc)

HNO = pathlib.Path(__file__).resolve().parent / 'data' / 'hno_sop_lost_admission.npz'
#: Ha. The non-negative fit's root against explicit residues on the HNO cases
#: (-2.9e-5 on aug-cc-pVDZ orbital 16, +1.0e-6 on aug-cc-pVTZ ISDF orbital 5).
HNO_ROOT_TOL = 1e-4
#: A quasiparticle root's pole strength, from below (the admission bar).
Z_MIN = 0.5

NU = np.linspace(0.02, 4.0, 32)
POLES = np.array([0.4, 0.75, 1.3, 2.4, 5.0])


def hno(tag):
    with np.load(HNO) as z:
        return {k[len(tag) + 1:]: z[k] for k in z.files if k.startswith(tag + '_')}


def all_roots(p, amp, poles, eps, nocc, xc, half=1.0):
    """Every root of w - eps_p - xc - Sigma(w) within `half` of eps_p, with
    its pole strength, bracketed between the model's poles."""
    num = np.asarray(amp, float).T.ravel()
    pol = pole_denominators(poles, eps, nocc).ravel()
    keep = num != 0.0
    num, pol = num[keep], pol[keep]
    f = lambda w: w - eps[p] - xc - np.sum(num / (w - pol))
    lo, hi = eps[p] - half, eps[p] + half
    edges = np.concatenate([[lo], np.sort(pol[(pol > lo) & (pol < hi)]), [hi]])
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        t = np.linspace(a, b, 400)[1:-1]
        v = np.array([f(x) for x in t])
        for i in np.flatnonzero(np.sign(v[:-1]) != np.sign(v[1:])):
            x0, x1 = t[i], t[i + 1]
            for _ in range(80):
                m = 0.5 * (x0 + x1)
                x0, x1 = (m, x1) if np.sign(f(m)) == np.sign(f(x0)) else (x0, m)
            w = 0.5 * (x0 + x1)
            if abs(f(w)) < 1e-6:
                out.append((w, 1.0 / (1.0 + np.sum(num / (w - pol) ** 2))))
    return out


@pytest.mark.parametrize('tag', ['a2', 'a3'])
def test_the_lost_quasiparticles_come_back_on_hno(tag):
    """The production fit, residues >= 0, puts a quasiparticle above the
    admission bar within HNO_ROOT_TOL of explicit residues, and no root of the
    model within 1 Ha has a pole strength outside [0, 1]."""
    d = hno(tag)
    p, nocc, eps = int(d['orbital']), int(d['nocc']), d['eps']
    support, amp = sop_from_wc(d['wc'], d['nu'], eps, nocc)
    assert np.all(amp >= -1e-14 * np.abs(amp).max())
    w, z = qp_energy_sop(p, amp, support.poles, eps, nocc,
                         xc_correction=float(d['xc']))
    assert Z_MIN < z <= 1.0, z
    assert abs(w - float(d['explicit'])) < HNO_ROOT_TOL, w - float(d['explicit'])
    for _, zr in all_roots(p, amp, support.poles, eps, nocc, float(d['xc'])):
        assert -1e-12 <= zr <= 1.0 + 1e-12, zr


def test_the_constrained_fit_is_the_least_squares_on_its_active_set():
    """At the reference the map onto the active poles reproduces the
    non-negative fit, column by column, and its transpose is its adjoint."""
    rng = np.random.default_rng(3)
    eps = np.array([-1.0, -0.6, 0.3, 0.9, 1.4])
    a = np.abs(rng.normal(size=(len(POLES), len(eps))))
    wc = pole_basis(NU, POLES) @ a
    support = PoleSupport(POLES, nonnegative_support(wc, POLES, NU, eps))
    assert np.allclose(support.amplitudes(wc, NU), a, atol=1e-10)
    # data no non-negative sum fits: the constraint drops a pole, and the map
    # onto the poles kept is that constrained fit
    b = a.copy()
    b[1] = -0.5 * np.abs(a[1]) - 0.1
    wc = pole_basis(NU, POLES) @ b
    support = PoleSupport(POLES, nonnegative_support(wc, POLES, NU, eps))
    assert not support.active.all()
    amp = support.amplitudes(wc, NU)
    assert np.all(amp >= -1e-12)
    for m in range(len(eps)):
        assert np.allclose(amp[:, m], nnls(pole_basis(NU, POLES), wc[:, m])[0],
                           atol=1e-10)
    x, y = rng.normal(size=a.shape), rng.normal(size=wc.shape)
    assert np.isclose(np.sum(support.amplitudes(y, NU) * x),
                      np.sum(y * support.transpose(x, NU)))
    cols = slice(1, 4)
    assert np.allclose(support.amplitudes(wc[:, cols], NU, cols=cols),
                       support.amplitudes(wc, NU)[:, cols])
    # no active sets: the map is F^+ on every pole
    assert np.array_equal(PoleSupport(POLES).amplitudes(wc, NU),
                          pole_amplitudes(wc, POLES, NU))


def test_a_degenerate_block_shares_one_support_whatever_its_rotation():
    """Two degenerate states fitted together (`degenerate_state_supports`):
    their contractions mix under a rotation of the pair, their sum does not,
    so the shared support -- poles and active sets -- is the same in every
    rotation, and the pair's summed amplitudes with it."""
    rng = np.random.default_rng(5)
    eps = np.array([-1.0, -0.7, -0.7, 0.4, 1.1])
    b = rng.normal(size=(2, len(eps), len(POLES)))
    f = pole_basis(NU, POLES)

    def contractions(c, s):
        u = np.array([c * b[0] + s * b[1], c * b[1] - s * b[0]])
        return [f @ (u[k] ** 2).T for k in range(2)]

    base = degenerate_state_supports([1, 2], contractions(1.0, 0.0), NU, eps,
                                     nocc=3, n_poles=8)
    turned_wc = contractions(np.cos(0.4), np.sin(0.4))
    turned = degenerate_state_supports([1, 2], turned_wc, NU, eps, nocc=3,
                                       n_poles=8)
    assert base[0] is base[1] and turned[0] is turned[1]
    assert np.allclose(base[0].poles, turned[0].poles, rtol=0, atol=1e-10)
    assert np.array_equal(base[0].active, turned[0].active)
    total = lambda sup, wcs: sum(sup.amplitudes(w, NU) for w in wcs)
    assert np.allclose(total(base[0], contractions(1.0, 0.0)),
                       total(turned[0], turned_wc), atol=1e-10)
