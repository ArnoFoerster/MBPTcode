"""Singles-doubles one-particle densities of a coupled-cluster state from the generated CCSDT-level routines, without
their triples terms: the spin-orbital reference of src/SingleReference/CC/ccsdt/density/sd_density_blocks.py.

`generated.spin_orbital.sd_density_terms` holds the singles-doubles terms of the EOM-EE transition densities
rho = <(1+Lambda)|e^-T p^+ q e^T|R> and rho_star = <L|e^-T p^+ q e^T|0> and of the ground-state density
<(1+Lambda)|e^-T p^+ q e^T|0>. The generator writes them from the same terms as the full routines (`ee_density`,
`density.d1_blocks`, validated against the determinant-space oracle in tests/test_eom_ccsdt.py) with every term that
holds a triples array dropped, so that no o^3 v^3 array is formed. This module calls them with the plain einsum and
accumulator (tests/test_sd_density_terms.py checks the result equals the full routines with zero triples).
Spin orbitals, the generated layouts: t1, r1 (v, o); l1 (o, v); t2, r2 (v, v, o, o); l2 (o, o, v, v).
"""
import numpy as np

from src.Base.utils.cached_einsum import einsum
from src.SingleReference.CC.ccsdt.generated.spin_orbital import sd_density_terms as terms
from src.SingleReference.CC.parallel_accum import pacc


def transition_density(lam1, lam2, r1, r2, t1, t2):
    """(nso, nso) <(1+Lambda)|e^-T p^+ q e^T|R> of singles-doubles T, Lambda, R (no reference component of R)."""
    nv, no = t1.shape
    o, v = slice(0, no), slice(no, no + nv)
    kd = np.eye(no + nv)
    rho = np.zeros((no + nv, no + nv))
    for k, (a, b) in {'oo': (o, o), 'vv': (v, v), 'ov': (o, v), 'vo': (v, o)}.items():
        rho[a, b] = getattr(terms, f'rho_{k}')(lam1, lam2, r1, r2, t1, t2, kd, o, v, einsum, pacc)
    return rho


def ground_density(t1, t2, l1, l2):
    """(nso, nso) <(1+Lambda)|e^-T p^+ q e^T|0> of singles-doubles T, Lambda."""
    nv, no = t1.shape
    o, v = slice(0, no), slice(no, no + nv)
    kd = np.eye(no + nv)
    out = np.zeros((no + nv, no + nv))
    for k, (a, b) in {'oo': (o, o), 'vv': (v, v), 'ov': (o, v), 'vo': (v, o)}.items():
        out[a, b] = getattr(terms, f'd1_{k}')(t1, t2, l1, l2, kd, o, v, einsum, pacc)
    return out


def left_transition_density(l1, l2, t1, t2):
    """(nso, nso) <L|e^-T p^+ q e^T|0> of a singles-doubles left vector L."""
    nv, no = t1.shape
    o, v = slice(0, no), slice(no, no + nv)
    kd = np.eye(no + nv)
    out = np.zeros((no + nv, no + nv))
    for k, (a, b) in {'oo': (o, o), 'vv': (v, v), 'ov': (o, v), 'vo': (v, o)}.items():
        out[a, b] = getattr(terms, f'rho_star_{k}')(l1, l2, t1, t2, kd, o, v, einsum, pacc)
    return out


def spin_orbital(x, ket):
    """Spin-orbital singles (v, o) and doubles (v, v, o, o) of block amplitudes x (occupied alpha then beta, virtual
    alpha then beta): a ket's amplitudes (T, R; same-spin doubles as they are, the 1/4 convention) or, ket=False,
    a bra's (Lambda, L: the block metric's same-spin doubles times 4); returned as (x1, x2) in the generated layouts
    (ket: (v, o), (v, v, o, o); bra: (o, v), (o, o, v, v))."""
    nv, no = x.t1a.shape
    x1 = np.zeros((2 * nv, 2 * no))
    x1[:nv, :no], x1[nv:, no:] = x.t1a, x.t1b
    x2 = np.zeros((2 * nv, 2 * nv, 2 * no, 2 * no))
    c = 1.0 if ket else 4.0
    a, b = slice(0, nv), slice(nv, 2 * nv)
    i, j = slice(0, no), slice(no, 2 * no)
    x2[a, a, i, i], x2[b, b, j, j] = c * x.t2aa, c * x.t2bb
    ab = x.t2ab
    x2[a, b, i, j] = ab
    x2[b, a, i, j] = -ab.transpose(1, 0, 2, 3)
    x2[a, b, j, i] = -ab.transpose(0, 1, 3, 2)
    x2[b, a, j, i] = ab.transpose(1, 0, 3, 2)
    if ket:
        return x1, x2
    return x1.T, x2.transpose(2, 3, 0, 1)


def exact_transition_density(ref, tbar, R):
    """(n, n) charge density <Lambda_0| e^-T p^+ q e^T |R~> of the active orbitals, R~ = (r0 + R) e^T|HF>, r0 =
    -tbar . R, from the spin-orbital expansion of the amplitude blocks: the check of the dense oracle's
    (tests/cc2_dense.py)."""
    from tests.cc2_dense import _charge
    r0 = -float(tbar.dot(R))
    t1, t2 = spin_orbital(ref.t, True)
    l1, l2 = spin_orbital(tbar, False)
    r1, r2 = spin_orbital(R, True)
    g = transition_density(l1, l2, r1, r2, t1, t2) + r0 * ground_density(t1, t2, l1, l2)
    return _charge(ref, g)


def exact_left_density(ref, L):
    """(n, n) charge density <L| e^-T p^+ q e^T |0> of the active orbitals from the spin-orbital expansion."""
    from tests.cc2_dense import _charge
    t1, t2 = spin_orbital(ref.t, True)
    l1, l2 = spin_orbital(L, False)
    return _charge(ref, left_transition_density(l1, l2, t1, t2))
