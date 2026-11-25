"""A Casida problem with an imaginary root is refused as one, not as a
numerical breakdown.

The Davidson's projected block [[a, b], [b, a]] is a congruence of the
Casida Hessian, positive definite only where (A - B) and (A + B) both are.
With (A - B) positive and (A + B) not, the lowest omega^2 is negative: no
subspace or tolerance gives a real root, and "loosen conv_tol" names the
wrong cause (nitrosomethane aug-cc-pVDZ, LRC-wPBEh, full BSE: min eig(A - B)
= +0.034 Ha, min eig(A + B) = -0.0017 Ha). Pinned on model problems:
  - (A + B) indefinite, (A - B) positive: the solve raises `ImaginaryRoot`
    with both minima measured;
  - both positive: the classifier still calls a failed projection a
    numerical breakdown, and says (A + B) is positive.
  - the opt-in after-solve probe refuses an imaginary root whose direction
    the roots never met, and records min eig(A + B) where it is positive.
"""
import numpy as np
import pytest

import src.SingleReference.LinearResponse.davidson as davidson

NOCC, NVIR = 4, 30
#: Ha: the pair whose (A + B) is negative, its A and B
LOW_A, LOW_B = 0.05, -0.07
COUPLING = 1e-3
NROOTS = 3
CONV_TOL = 1e-8
MAX_CYCLE = 50
#: Ha: the probes' minima against the dense ones
PROBE_TOL = 1e-6


def model(low_b):
    rng = np.random.default_rng(7)
    n = NOCC * NVIR
    d = np.sort(rng.uniform(0.3, 2.0, n))
    d[0] = LOW_A
    noise = rng.normal(scale=COUPLING, size=(n, n))
    A = np.diag(d) + (noise + noise.T) / 2
    noise = rng.normal(scale=COUPLING, size=(n, n))
    B = (noise + noise.T) / 2
    B[0, 0] = low_b
    diag_d = d.reshape(NOCC, NVIR)

    def apply_AB(z):
        z = np.asarray(z).reshape(-1, n)
        return ((z @ A).reshape(-1, NOCC, NVIR),
                (z @ B).reshape(-1, NOCC, NVIR))
    return A, B, diag_d, apply_AB


def test_an_imaginary_root_is_refused_as_one():
    A, B, diag_d, apply_AB = model(LOW_B)
    amb, apb = (np.linalg.eigvalsh(A - B)[0], np.linalg.eigvalsh(A + B)[0])
    assert amb > 0 > apb
    with pytest.raises(davidson.ImaginaryRoot) as err:
        davidson._davidson_root(apply_AB, diag_d, NROOTS, CONV_TOL, MAX_CYCLE,
                                None, preconditioner='bare')
    assert abs(err.value.min_eig_apb - apb) < PROBE_TOL
    assert abs(err.value.min_eig_amb - amb) < PROBE_TOL
    assert 'imaginary root' in str(err.value)


def test_a_stable_problem_keeps_the_numerical_breakdown():
    A, B, diag_d, apply_AB = model(-LOW_B / 10)
    assert np.linalg.eigvalsh(A - B)[0] > 0 < np.linalg.eigvalsh(A + B)[0]
    err = davidson._casida_breakdown(apply_AB, diag_d, CONV_TOL)
    assert type(err) is davidson.CasidaBreakdown
    assert 'broke down numerically' in str(err) and 'min eig(A+B)' in str(err)


def test_the_after_solve_probe_refuses_an_imaginary_root():
    """The opt-in probe (`bse.probe=True`) tests (A + B) as well: an
    instability whose direction the solve never met is refused there. The
    sign-only probe certifies from the roots' span, which such a direction
    is not in, as it does for (A - B)."""
    A, B, diag_d, apply_AB = model(LOW_B)
    n = A.shape[0]
    omega = np.ones(1)
    X = np.zeros((n, 1))
    X[-1] = 1.0                    # a root far from the unstable pair
    with pytest.raises(davidson.ImaginaryRoot) as err:
        davidson.probe_after_solve(apply_AB, diag_d, omega, X, 0 * X, True)
    assert err.value.min_eig_apb < 0 < err.value.min_eig_amb


def test_the_after_solve_probe_records_a_stable_a_plus_b():
    A, B, diag_d, apply_AB = model(-LOW_B / 10)
    n = A.shape[0]
    X = np.zeros((n, 1))
    X[0] = 1.0
    stats = {}
    amb = davidson.probe_after_solve(apply_AB, diag_d, np.ones(1), X, 0 * X,
                                     True, stats=stats)
    assert abs(amb - np.linalg.eigvalsh(A - B)[0]) < PROBE_TOL
    assert abs(stats['probe_apb'] - np.linalg.eigvalsh(A + B)[0]) < PROBE_TOL
    assert stats['probe_apb_matvecs'] and 'probe_matvecs' in stats
