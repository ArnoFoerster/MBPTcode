"""Finite-difference oracles of the ADC(2) derivative couplings and the
spin-vibronic remainder: full ISR eigenvectors of folded roots, carried
between geometries in the symmetric gauge.

The analytic couplings move the orbitals in the symmetric gauge (no
antisymmetric rotation inside the active occupied or the virtual block, the
frozen core kept canonical apart). At a displaced geometry the SCF's canonical
orbitals of each block are rotated by the polar factor R of C0^T S0 C(h)
(block by block), which makes that overlap symmetric and so carries the
reference basis in this gauge to first order; the intermediate states follow
their orbitals (ADC(2) is covariant under rotations inside each block), so an
amplitude u of the displaced canonical basis reads R_o^T u R_v there. A
central difference cancels the second-order term.

The ISR metric of the spin-blocked states (`ee_transition_density
.fold_state`) is the plain sum over every block: each root has unit norm and
two roots of one spin are orthogonal.
"""
import numpy as np

from src.SingleReference.ADC.eeADC import ee_transition_density as etd
from src.SingleReference.ADC.eeADC.ee_spin_blocks import SB


def full_state(spectrum, key):
    """(u1, u2) spin-blocked, the unit ISR eigenvector of a spectrum's root."""
    return etd.fold_state(*spectrum.root(key))


def inner(a, b):
    """<a|b> of two spin-blocked states."""
    return sum(float(np.vdot(a[0].blocks[k], b[0].blocks[k])) for k in a[0].blocks) + \
        sum(float(np.vdot(a[1].blocks[k], b[1].blocks[k])) for k in a[1].blocks)


def polar(M):
    """R with M R symmetric positive (M = U s V^T, R = V U^T)."""
    U, _, Vt = np.linalg.svd(M)
    return Vt.T @ U.T


def rotations(ref, displaced, frozen):
    """(R_o, R_v) of the active occupied and the virtual block carrying the
    reference spectrum's orbitals to the displaced one's (module docstring)."""
    C0 = np.asarray(ref.mf.mo_coeff)
    Ch = np.asarray(displaced.mf.mo_coeff)
    M = C0.T @ ref.mol.intor('int1e_ovlp') @ Ch
    nocc = ref.mol.nelectron // 2
    o, v = slice(frozen, nocc), slice(nocc, None)
    return polar(M[o, o]), polar(M[v, v])


def rotate(X, kinds, Ro, Rv, back=False):
    """An SB tensor with each index (kinds 'o' or 'v') rotated: u -> R^T u
    (displaced canonical to transported) or, back=True, R u."""
    out = {}
    for k, a in X.blocks.items():
        b = a
        for ax, kind in enumerate(kinds):
            R = Ro if kind == 'o' else Rv
            b = np.moveaxis(np.tensordot(b, R.T if back else R, axes=([ax], [0])), -1, ax)
        out[k] = b
    return SB(out, parity=X.parity)


def transported(X, Ro, Rv):
    """A state of the displaced canonical basis in the transported one."""
    return rotate(X[0], 'ov', Ro, Rv), rotate(X[1], 'oovv', Ro, Rv)


def carried(X, Ro, Rv):
    """A reference state held fixed, in the displaced canonical basis."""
    return rotate(X[0], 'ov', Ro, Rv, back=True), rotate(X[1], 'oovv', Ro, Rv, back=True)


def displaced(mol, u, h):
    """mol moved by h u (Bohr)."""
    m = mol.copy()
    m.set_geom_(mol.atom_coords() + h * u, unit='Bohr')
    m.build(False, False)
    return m


def direction(natm, seed=7):
    """A fixed unit Cartesian direction with no net translation."""
    u = np.random.default_rng(seed).normal(size=(natm, 3))
    u -= u.mean(axis=0)
    return u / np.linalg.norm(u)


def richardson(f, steps):
    """(4 f(h/2) - f(h)) / 3 of central differences f(h) at steps (h, h/2)."""
    coarse, fine = steps
    return (4.0 * f[fine] - f[coarse]) / 3.0
