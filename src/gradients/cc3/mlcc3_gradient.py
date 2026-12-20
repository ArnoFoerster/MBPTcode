"""Nuclear forces of multilevel CC3 (CC3-in-CCSD-in-CC2) states at a fixed orbital space, dense: the ground state and
an excited state, singlet or triplet, on the multilevel oracle Lagrangian (SingleReference.CC.mlcc.lagrangian_oracle).
Small molecules only; the reference the production multilevel forces are checked against.

The space. Every occupied orbital is in both spaces (canonical); the virtual block is rotated by u_v into three
groups, the triples virtuals (vt), the rest of the CCSD virtuals (va - vt) and the CC2 virtuals, each semicanonical
(mlcc.multilevel.nested_basis). At another geometry the space is CARRIED: the reference geometry's AO virtual vectors
C_v u_v are projected on the virtual space of the new SCF, orthonormalized together (Loewdin), and each group made
semicanonical again (`carried_rotation`). The multilevel energy is invariant to rotations inside each group, so this
defines one energy surface E_a(x) at a fixed space: the energy the force differentiates (no natural orbitals, no
frozen natural orbitals recomputed along the displacement).

The force. To first order in the displacement the carried virtuals are the reference's virtuals moved by the
symmetric connection (the closest orthonormal set, Loewdin) plus the occupied-virtual relaxation, which is the gauge
of the force engine (df_correlation_force); the occupied orbitals enter through invariant quantities only. So the
force is the engine's on the oracle's dL/df and dL/dB of the rotated factors (f_u = u^T f u, B_u = u^T B u) carried
back to the canonical ones: dL/df = u (dL/df_u) u^T and dL/dB_Q = u (dL/dB_u,Q) u^T. The Lagrangian, its solves and
tolerances are CC3's (cc3_gradient: triples explicit, D3 the diagonal of f_u on the triples space, no triples
outside it); the ground state and roots come from the production multilevel solvers (mlcc.multilevel.MLCC3) and are
polished on the oracle.
"""
import numpy as np

from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.mlcc import lagrangian_oracle as ml
from src.SingleReference.CC.mlcc.multilevel import (MLCC3, MultilevelSpace, amplitude_densities, natural_order,
                                                    nested_basis, rotate_state, rotated)
from src.gradients.cc3.cc3_gradient import CC3Reference, force

METHOD = 'mlcc3'


class MLCC3Reference(CC3Reference):
    """Multilevel CC3 at a fixed space on a density-fitted RHF mean field (module docstring): u the rotation of the
    active orbitals (n, n; occupied block the identity), ccsd = (oa, va) and t3 = (ot, vt) the leading orbitals of
    each block in the two spaces. Every method of CC3Reference, on the rotated factors."""

    def __init__(self, mol, mf, frozen, auxbasis, u, ccsd, t3, numerics=None):
        super().__init__(mol, mf, frozen, auxbasis, numerics)
        h1, b, eps = self.canonical
        self.u = np.asarray(u, float)
        self.ccsd, self.t3_space = tuple(int(x) for x in ccsd), tuple(int(x) for x in t3)
        self.spaces = ml.Spaces(self.no, len(eps) - self.no, self.ccsd, self.t3_space)
        self.f = self.u.T @ np.diag(eps) @ self.u
        self.h1, self.b = rotated(h1, b, self.u)
        self.eps = np.diag(self.f).copy()

    def denominators(self):
        """CC3's denominators of the rotated orbital energies; D3 infinite outside the triples space (no triples)."""
        if self._d is None:
            d1, d2, d3 = super().denominators()
            self._d = (d1, d2, {k: np.where(self.spaces.mask3[k] > 0, x, np.inf) for k, x in d3.items()})
        return self._d

    def space(self, spin='singlet'):
        return MultilevelSpace(self.h1, self.b, self.eps, self.no, spin, self.ccsd, self.t3_space,
                               numerics=self.numerics)

    def production(self, space):
        return MLCC3(space)

    def starts(self, spin, nstates):
        """The canonical CC2 roots rotated into the space's orbitals."""
        return [(w,) + rotate_state(self.u, self.no, r1, r2) for w, r1, r2 in super().starts(spin, nstates)]

    def back(self, gf, gB):
        u = self.u
        return u @ gf @ u.T, np.einsum('pr,Qrs,qs->Qpq', u, gB, u, optimize=True)

    def residual(self, t):
        return ml.residual(t, self.f, self.b, self.no, self.spaces)

    def energy(self, t):
        return ml.energy(t, self.f, self.b, self.no, self.spaces)

    def triples_source(self, t):
        return ml.triples_source(t, self.f, self.b, self.no, self.spaces)

    def reverse(self, t, w, energy_weight=1.0):
        return ml.reverse(t, w, self.f, self.b, self.no, self.spaces, energy_weight=energy_weight)


def semicanonical_groups(vectors, eps, sizes):
    """vectors (n, m) rotated inside each group of consecutive columns (sizes, summing to m) to diagonalize
    vectors^T diag(eps) vectors on the group: (rotated vectors, group orbital energies)."""
    cols, energies, k = [], [], 0
    for size in sizes:
        g = vectors[:, k:k + size]
        k += size
        if size == 0:
            continue
        e, rot = np.linalg.eigh(g.T @ (eps[:, None] * g))
        cols.append(g @ rot)
        energies.append(e)
    return np.hstack(cols), np.concatenate(energies)


def group_sizes(nv, ccsd, t3):
    """The sizes of the three virtual groups: triples, CCSD only, CC2 only."""
    return (t3[1], ccsd[1] - t3[1], nv - ccsd[1])


def cc2_natural_rotation(ref, ccsd_vir, t3_vir):
    """u of nested virtual spaces from the natural orbitals of the CC2 ground-state doubles on the reference's
    canonical factors: the CCSD virtuals the leading ccsd_vir, the triples virtuals the leading t3_vir natural
    orbitals of the same density inside them (mlcc.multilevel.nested_basis), each group semicanonical; the
    occupied block the identity."""
    h1, b, eps = ref.canonical
    no = ref.no
    d = EESpace(h1, b, eps, no, 'singlet', numerics=ref.numerics)
    CC2(d).ground()
    _, dv = amplitude_densities(d.t2ab, [])
    vec, _ = natural_order(dv)
    rot, _ = nested_basis(eps[no:], vec, int(ccsd_vir), dv, int(t3_vir))
    u = np.eye(len(eps))
    u[no:, no:] = rot
    return u


def ao_virtuals(ref):
    """The AO coefficients (nao, nv) of the rotated virtuals of a reference: the vectors a carried space keeps."""
    C = np.asarray(ref.mf.mo_coeff)[:, ref.nf + ref.no:]
    return C @ ref.u[ref.no:, ref.no:]


def carried_rotation(mol, mf, frozen, ao_vecs, ccsd, t3):
    """u at a new geometry (mol, mf) of the space carried by the AO virtual vectors ao_vecs (module docstring): the
    vectors projected on mf's virtual space, Loewdin-orthonormalized together, each group semicanonical."""
    C = np.asarray(mf.mo_coeff)
    eps = np.asarray(mf.mo_energy, float)
    no = mol.nelectron // 2
    cv = C[:, no:]
    m = cv.T @ mol.intor('int1e_ovlp') @ ao_vecs
    w, v = np.linalg.eigh(m.T @ m)
    lowdin = m @ (v / np.sqrt(w)) @ v.T
    nv = cv.shape[1]
    rot, _ = semicanonical_groups(lowdin, eps[no:], group_sizes(nv, ccsd, t3))
    na = no - int(frozen)
    u = np.eye(na + nv)
    u[na:, na:] = rot
    return u


def mlcc3_force(ref, spin=None, root=0, nstates=None, flags=None):
    """(dE/dR (natm, 3), info) of the multilevel CC3 ground state (spin None) or root `root` of `spin` at the fixed
    space of ref (an MLCC3Reference), as cc3_gradient.cc3_force."""
    g, info = force(ref, spin, root, nstates, flags)
    info.update(method=METHOD, ccsd=ref.ccsd, t3=ref.t3_space)
    return g, info

