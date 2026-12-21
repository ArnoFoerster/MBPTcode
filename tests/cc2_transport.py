"""Finite-difference oracles of the CC2 couplings (excited-excited and ground-excited).

1. Amplitude transport (d_mn, the amplitude term in the force engine's symmetric gauge): the displaced geometry's
   canonical orbitals of each block are rotated by the polar factor of C0^T S0 C(h) (tests/adc2_transport.py's
   `rotations`); CC2 is covariant under rotations inside the occupied and the virtual block, so an amplitude u of the
   displaced canonical basis reads R^T u on each axis (R_o^T u R_v, adc2_transport). F_mn = d/dh <L_m(R0)| R_n(h)> with R_n(h)
   scaled to <L_n(R0)|R_n(h)> = 1.

2. Determinant space (d_0n, d_n0, the whole coupling with the orbital term): the CC2 states as vectors over every
   determinant of the orbitals at R (pyscf FCI strings, frozen core included as occupied), |CC> = e^T |HF>,
   |R_n~> = (R_n - <Lambda_0|R_n> ) e^T |HF> (the reference component removed so that <Lambda_0|R_n~> = 0, the
   biorthogonality the coupling layer assumes), <Lambda_0| = <HF| (1 + Lambda) e^-T, <L_n| = <HF| L_n e^-T; the
   block metric's same-spin doubles enter a bra with their full sum (4 x the unique coefficient), a ket with 1/4.
   Overlaps between geometries are determinants of C0^T S(R0, R) C(R) on the occupied strings (no electron
   translation factors, as the analytic layer).
"""
import numpy as np
from pyscf import gto
from pyscf.fci import addons, cistring

from tests.adc2_transport import direction, displaced, polar, richardson  # noqa: F401


def block_rotations(ref0, refh):
    """(R_o, R_v) of the active occupied and the virtual block (polar factors of C0^T S0 C(h))."""
    C0, Ch = np.asarray(ref0.mf.mo_coeff), np.asarray(refh.mf.mo_coeff)
    M = C0.T @ ref0.mol.intor('int1e_ovlp') @ Ch
    o, v = slice(ref0.nf, ref0.nocc), slice(ref0.nocc, None)
    return polar(M[o, o]), polar(M[v, v])


def transport(x, Ro, Rv):
    """Amplitudes of the displaced canonical basis in the transported one: every axis contracted with R's first index (R_v, R_o)."""
    def rot(a, kinds):
        for ax, k in enumerate(kinds):
            R = Ro if k == 'o' else Rv
            a = np.moveaxis(np.tensordot(a, R, axes=([ax], [0])), -1, ax)
        return a
    return x.map(lambda a: rot(a, 'vo' if a.ndim == 2 else 'vvoo'))


# ------------------------------------------------------------------------------------------- determinant space

def _apply(vec, ops, norb, nelec):
    """sum_k c_k (product of creation/annihilation ops, rightmost first) |vec>: ops [(c, [(kind, spin, p), ...])]."""
    out = np.zeros_like(vec)
    for c, seq in ops:
        x, ne = vec, list(nelec)
        for kind, spin, p in reversed(seq):
            s = 0 if spin == 'a' else 1
            fn = {('d', 0): addons.des_a, ('d', 1): addons.des_b, ('c', 0): addons.cre_a, ('c', 1): addons.cre_b}
            x = fn[kind, s](x, norb, tuple(ne), p)
            ne[s] += 1 if kind == 'c' else -1
            if not np.any(x):
                break
        else:
            out = out + c * x
    return out


def excitation_ops(x, nf, nocc, bra):
    """The excitation operator of block amplitudes x (Amplitudes, active (v, o) indices) as op lists; bra=True takes
    the block metric's full sums (a bra's coefficients), False the 1/4 of same-spin doubles (a ket's)."""
    ops = []
    o = lambda i: nf + i  # noqa: E731
    v = lambda a: nocc + a  # noqa: E731
    for spin, t1 in (('a', x.t1a), ('b', x.t1b)):
        for a, i in zip(*np.nonzero(t1)):
            ops.append((t1[a, i], [('c', spin, v(a)), ('d', spin, o(i))]))
    for a, b, i, j in zip(*np.nonzero(x.t2ab)):
        ops.append((x.t2ab[a, b, i, j], [('c', 'a', v(a)), ('c', 'b', v(b)), ('d', 'b', o(j)), ('d', 'a', o(i))]))
    w = 1.0 if bra else 0.25
    for spin, t2 in (('a', x.t2aa), ('b', x.t2bb)):
        for a, b, i, j in zip(*np.nonzero(t2)):
            ops.append((w * t2[a, b, i, j], [('c', spin, v(a)), ('c', spin, v(b)), ('d', spin, o(j)),
                                             ('d', spin, o(i))]))
    return ops


def _exp(ops, vec, norb, nelec, sign=1.0, adjoint=False):
    """e^{sign T} |vec> (T or, adjoint=True, T^dagger) by its terminating series."""
    if adjoint:
        ops = [(c, [('c' if k == 'd' else 'd', s, p) for k, s, p in reversed(seq)]) for c, seq in ops]
    out, term, k = vec.copy(), vec.copy(), 0
    while True:
        k += 1
        term = sign * _apply(term, ops, norb, nelec) / k
        if np.abs(term).max() < 1e-15:
            return out
        out = out + term


class DeterminantStates:
    """The CC2 states of one reference as determinant vectors (module docstring)."""

    def __init__(self, ref, tbar):
        self.ref = ref
        self.norb = np.asarray(ref.mf.mo_coeff).shape[1]
        self.nelec = (ref.nocc, ref.nocc)
        na = cistring.num_strings(self.norb, ref.nocc)
        self.hf = np.zeros((na, na))
        self.hf[0, 0] = 1.0
        self.T = excitation_ops(ref.t, ref.nf, ref.nocc, bra=False)
        self.cc = _exp(self.T, self.hf, self.norb, self.nelec)
        self.tbar = tbar
        self.lambda0 = self.bra(tbar, reference=True)

    def ket(self, R):
        """(R - <Lambda_0|R>) e^T |HF>."""
        r = _apply(self.cc, excitation_ops(R, self.ref.nf, self.ref.nocc, bra=False), self.norb, self.nelec)
        return r - float(np.sum(self.lambda0 * r)) * self.cc

    def bra(self, L, reference=False):
        """The vector b with <b|x> = <HF| (1 if reference) + L) e^-T |x>."""
        ops = excitation_ops(L, self.ref.nf, self.ref.nocc, bra=True)
        b = _apply(self.hf, ops, self.norb, self.nelec)
        if reference:
            b = b + self.hf
        return _exp(self.T, b, self.norb, self.nelec, sign=-1.0, adjoint=True)


def string_overlaps(S, norb, nocc):
    """(n_strings, n_strings) <string_I(R0)|string_J(R)> = det S[I, J] of the MO overlap S = C0^T S_AO C(h)."""
    strs = [np.nonzero([(s >> k) & 1 for k in range(norb)])[0] for s in cistring.make_strings(range(norb), nocc)]
    return np.array([[np.linalg.det(S[np.ix_(a, b)]) for b in strs] for a in strs])


def cross_overlap(st0, sth):
    """O with <x(R0)|y(R)> = sum x O y: the alpha and beta string overlaps of the two geometries."""
    m0, mh = st0.ref.mol, sth.ref.mol
    S = np.asarray(st0.ref.mf.mo_coeff).T @ gto.intor_cross('int1e_ovlp', m0, mh) @ np.asarray(sth.ref.mf.mo_coeff)
    Os = string_overlaps(S, st0.norb, st0.ref.nocc)
    return lambda x, y: float(np.sum(x * (Os @ y @ Os.T)))
