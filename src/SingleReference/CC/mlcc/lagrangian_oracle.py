"""The multilevel CC3 (CC3-in-CCSD-in-CC2) Lagrangian in spin orbitals, explicit, with its reverse pass: the dense
oracle of the multilevel CC3 forces at a fixed orbital space (gradients.cc3.mlcc3_gradient). A reference, not a
production path: the CC3 oracle (cc3.lagrangian_oracle) with the multilevel masks, whole arrays, small molecules only.

The orbitals are those of mlcc.multilevel: one rotation inside the occupied and inside the virtual block, the CCSD
space the leading oa occupied and va virtual orbitals, the triples space the leading ot <= oa and vt <= va. With
T2 = T2A + T2S (A: every index in the CCSD space; S: the rest), H^ the T1-dressed Hamiltonian and f the bare Fock
matrix (n x n, not diagonal across the groups):

    Omega_1  = <mu_1| H^ + [H^, T2] + [H^, T3] |0>                          (every orbital)
    Omega_2A = <mu_2A| H^ + [H^, T2] + 1/2 [[H^, T2], T2] + [H^, T3] |0>    (CCSD doubles)
    Omega_2S = <mu_2S| H^ + [H^, T2A] + [f, T2S] |0>                         (CC2 doubles, no triples terms)
    Omega_3  = <mu_3T| [f, T3] + [H^, T2] |0>                                (triples space only, all of T2)
    E_c      = the CCSD energy expression,

the equations of mlcc.multilevel.MultilevelSpace (tests/test_mlcc3_lagrangian.py checks them against it). T3 is
read on the triples space only (zero elsewhere) and Omega_3 is zero outside it, so a triples vector outside the
space never enters; with an empty triples space no triples are formed (the CC2 limit at CC2 cost). Every orbital in
both spaces gives the CC3 oracle; empty spaces give CC2.

`Spaces` carries the sizes; `residual`, `energy`, `triples_source` and `reverse` have the CC3 oracle's signatures
and meaning (S = energy_weight E_c + w . Omega) with the spaces as the last argument.
"""
import numpy as np

from src.SingleReference.CC.cc3 import lagrangian_oracle as c3
from src.SingleReference.CC.cc3 import oracle_tape as tp
from src.SingleReference.CC.cc3.oracle_tape import add, contract, getitem, scale, transpose


class Spaces:
    """The CCSD space (oa, va) and the triples space (ot, vt), leading orbitals of each block, nested, and their
    masks on the spin-orbital layout of no occupied and nv virtual spatial orbitals."""

    def __init__(self, no, nv, ccsd, t3):
        (oa, va), (ot, vt) = (int(x) for x in ccsd), (int(x) for x in t3)
        if not (0 <= ot <= oa <= no and 0 <= vt <= va <= nv):
            raise ValueError(f'spaces must nest: triples {t3} inside CCSD {ccsd} inside ({no}, {nv})')
        self.no, self.nv, self.ccsd, self.t3 = no, nv, (oa, va), (ot, vt)
        lay = c3.Layout(no, nv)
        so, sv = lay.spatial[lay.o], lay.spatial[lay.v] - no
        io, iv = (so < oa).astype(float), (sv < va).astype(float)
        a2 = iv[:, None, None, None] * iv[None, :, None, None] * io[None, None, :, None] * io[None, None, None, :]
        self.mask2a = a2 * lay.mask2
        self.mask2s = (1.0 - a2) * lay.mask2
        to, tv = (np.arange(no) < ot).astype(float), (np.arange(nv) < vt).astype(float)
        m3 = (tv[:, None, None, None, None, None] * tv[None, :, None, None, None, None]
              * tv[None, None, :, None, None, None] * to[None, None, None, :, None, None]
              * to[None, None, None, None, :, None] * to[None, None, None, None, None, :])
        self.mask3 = {k: m3 for k in c3.TRIPLES}
        self.no_triples = min(ot, vt) == 0

    def with_space(self, t):
        """t with its triples restricted to the triples space (on the tape when t is)."""
        return c3.Amplitudes(t.t1, t.t2, {k: tp.mul(x, self.mask3[k]) for k, x in t.t3.items()})


class Forward(c3.Forward):
    """The multilevel residuals at (t; f, B) on the spaces (module docstring)."""

    def __init__(self, t, f, B, no, spaces):
        self.spaces = spaces
        super().__init__(spaces.with_space(t), f, B, no)

    def _fock_doubles(self, F, t2):
        """<mu_2| [F, T2] |0> of a one-body F: P(ab) F_be t_aeij - P(ij) F_mj t_abim."""
        lay = self.lay
        o, v = lay.o, lay.v
        pab = contract('aeij,be->abij', t2, getitem(F, (v, v)))
        pij = contract('abim,mj->abij', t2, getitem(F, (o, o)))
        return add(pab, scale(transpose(pab, (1, 0, 2, 3)), -1.0), scale(pij, -1.0), transpose(pij, (0, 1, 3, 2)))

    def _linear_doubles(self, t2):
        """<mu_2| H^ + [H^, T2] |0> (the CCSD doubles to first order in T2, no triples)."""
        pp = contract('aeim,mbej->abij', t2, self.g('ovvo'))
        pp = add(pp, scale(transpose(pp, (1, 0, 2, 3)), -1.0))
        return add(self.g('vvoo'), self._fock_doubles(self.F, t2),
                   scale(contract('abmn,mnij->abij', t2, self.g('oooo')), 0.5),
                   scale(contract('efij,abef->abij', t2, self.g('vvvv')), 0.5),
                   pp, scale(transpose(pp, (0, 1, 3, 2)), -1.0))

    def doubles(self):
        sp, t2 = self.spaces, self.t.t2
        ccsd = super().doubles()
        t2a, t2s = tp.mul(t2, sp.mask2a), tp.mul(t2, sp.mask2s)
        cc2 = add(self._linear_doubles(t2a), self._fock_doubles(self.f, t2s))
        return add(tp.mul(ccsd, sp.mask2a), tp.mul(cc2, sp.mask2s))

    def triples(self):
        if self.spaces.no_triples:
            return {k: np.zeros_like(m) for k, m in self.spaces.mask3.items()}
        return {k: tp.mul(x, self.spaces.mask3[k]) for k, x in super().triples().items()}

    def _triples_to_singles(self):
        if self.spaces.no_triples:
            return np.zeros((2 * self.lay.nv, 2 * self.lay.no))
        return super()._triples_to_singles()

    def _triples_to_doubles(self):
        if self.spaces.no_triples:
            return np.zeros((2 * self.lay.nv,) * 2 + (2 * self.lay.no,) * 2)
        return super()._triples_to_doubles()


def residual(t, f, B, no, spaces):
    return Forward(t, f, B, no, spaces).residual()


def energy(t, f, B, no, spaces):
    return Forward(t, f, B, no, spaces).energy()


def triples_source(t, f, B, no, spaces):
    """<mu_3|[H^, T2]|0> per stored block on the triples space (zero outside it)."""
    if spaces.no_triples:
        return {k: np.zeros_like(m) for k, m in spaces.mask3.items()}
    fw = Forward(t, f, B, no, spaces)
    return {k: tp.mul(x, spaces.mask3[k]) for k, x in fw.triples_source().items()}


def reverse(t, w, f, B, no, spaces, energy_weight=1.0):
    """(dS/dt, dS/df, dS/dB) of S = energy_weight E_c + w . Omega at fixed w, as cc3.lagrangian_oracle.reverse; dS/dt
    is zero on triples outside the triples space."""
    tape = tp.Tape()
    tl = [tape.leaf(x) for x in t.blocks()]
    tv = c3.Amplitudes.from_list(tl)
    pair = isinstance(f, (tuple, list))
    fl = [tape.leaf(x) for x in f] if pair else [tape.leaf(f)]
    Bl = tape.leaf(B)
    fw = Forward(tv, tuple(fl) if pair else fl[0], Bl, no, spaces)
    r = fw.residual()
    terms = [contract('ai,ai->', w.t1, r.t1), contract('abij,abij->', w.t2, r.t2)]
    terms += [contract('abcijk,abcijk->', w.t3[k], r.t3[k]) for k in c3.TRIPLES]
    if energy_weight != 0.0:
        terms.append(scale(fw.energy(), energy_weight))
    grads = tape.gradients(add(*terms), tl + fl + [Bl])
    nt = len(tl)
    dt = c3.Amplitudes.from_list(grads[:nt])
    df = tuple(grads[nt:nt + 2]) if pair else grads[nt]
    return dt, df, grads[-1]
