"""The RI-CC2 Lagrangian: the pieces of the CC2 forces and properties with only singles stored and solved, every
doubles quantity made one occupied tile at a time (folded_lagrangian: the closed-shell, tiled reverse pass).

The doubles of the CC2 Lagrangian are explicit in the singles (A_22 = D2 for the canonical f):

    T2       = -(ai|bj)^ / D2                                (the CC2 doubles equation)
    w2       = -(P[s2 + d2(w1)] + s2') / (D2 + shift)        (the multipliers' doubles: P(w A)_2 + shift w2 + s2 = 0)

with s2 the doubles source (s2' a part of it given already projected) and d2(w1) the singles' part of dS/dt2 (pair
sums of rank-naux factors), P the same-spin projection. The singles equation, (w A)_1 + shift w1 = -s1 with w2
eliminated, is solved by restarted GMRES (Solvers.gmres) on o v numbers: the Krylov space costs no doubles. Its
operator w1 [A_11 + A_12 (-shift - D2)^-1 A_21] + shift w1 is cc2.kernel.CC2Fold's folded left product at omega =
-shift on the ground state's dressed Hamiltonian, of the multiplier's spin-flip parity.

A root of CC2Reference.roots is singles only (folded_roots.polish: omega, r1, l1 with <L|R> = 1); its doubles are
made per tile at its omega: R2 = (omega - D2)^-1 A_21 R1 and L2 = P(L1 A)_2 / (omega - D2) (`FoldedState.stepped`,
`left`). These are the full-space eigenvectors of the CC2 Jacobian, so every Lagrangian built on them is the
full-space one.
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.SingleReference.CC.cc2.kernel import CC2Fold
from src.SingleReference.CC.dfbase.packing import SPIN_PARITY
from src.Solvers.gmres import restarted_gmres
from src.gradients.cc2 import folded_lagrangian as fl


class CC2MultipliersNotConverged(RuntimeWarning):
    """The CC2 multiplier equations stopped short of the cc3 section's cc2_multiplier_tol; the last iterate is kept."""


class Combination:
    """sum_k c_k x_k of doubles blocks, tile by tile (each x_k a block with a tile(k0, k1) method)."""

    def __init__(self, *terms):
        self.terms = [(c, x) for c, x in terms if x is not None]

    def tile(self, k0, k1):
        out = None
        for c, x in self.terms:
            y = x.tile(k0, k1).scale(c)
            out = y if out is None else out + y
        return out


class FoldedState:
    """The folded CC2 pieces of a CC2Reference (its ground state solved): the singles, the T2 recipe, the tiles."""

    def __init__(self, ref, tiles=None):
        ref.ground()
        self.ref, self.no = ref, ref.no
        self.f, self.B = ref.f, ref.b
        self.factors = fl.Factors(ref.b, ref.no)          # the contiguous oo, ov, vo blocks, made once
        self.eo, self.ev = ref.eps[:ref.no], ref.eps[ref.no:]
        self.t1 = fl.Dual(np.asarray(ref.t1, float))
        self.tiles = tiles if tiles is not None else ref_tiles(ref)
        self.T2 = self.doubles_t2(self.t1)

    def dressed_vo(self, t1):
        """B^_vo [Q, a, i] of the dressing (1 - T) B (1 + T), a dual in t1 (folded_lagrangian.Dressed)."""
        return fl.Dressed(self.factors, self.no, t1).vo

    def _pairs(self, t1, s=1):
        """(aa, ab) PairSums of the doubles residual's pair part <ab||ij>^ at t1 (a dual: its tangent the right
        Jacobian A_21 along t1's tangent, parity s)."""
        x = self.dressed_vo(t1)
        x = fl.Dual(np.ascontiguousarray(x.b.transpose(1, 2, 0)),
                    None if x.t is None else np.ascontiguousarray(x.t.transpose(1, 2, 0)), x.p)   # alpha [a, i, Q]
        return fl.PairSum().add(1.0, x, x), fl.PairSum().add(1.0, x, fl.beta(x, s))

    def doubles_t2(self, t1):
        """T2: ab = -(ai|bj)^ / D2, aa = ab - ab(b, a, i, j)."""
        aa, ab = self._pairs(t1)
        return fl.Doubles(fl.Over(fl.ABMinus(aa), self.eo, self.ev), fl.Over(ab, self.eo, self.ev), self.tiles)

    def stepped(self, r1, omega, s):
        """(t1 + e R1, T2 + e R2) as duals: R2 = (omega - D2)^-1 A_21 R1, the right root's doubles at its omega."""
        t1 = fl.Dual(self.t1.b, np.asarray(r1, float))
        aa, ab = self._pairs(t1, s)
        base = self.T2
        r2 = (fl.Over(fl.ABMinus(aa.tangent(s)), self.eo, self.ev, omega),
              fl.Over(ab.tangent(s), self.eo, self.ev, omega))
        return t1, fl.Doubles(fl.DualBlock(base.aa, r2[0]), fl.DualBlock(base.ab, r2[1]), self.tiles)

    def left(self, l1, omega, s):
        """(L1, L2) duals of parity s: L2 = P (L1 A)_2 / (omega - D2), the left root's doubles at its omega."""
        L1 = fl.Dual(np.asarray(l1, float), None, s)
        aa, ab = self.reverse(w1=L1, energy_weight=0.0)[3]
        return L1, fl.Doubles(fl.Over(fl.Anti(aa), self.eo, self.ev, omega), fl.Over(ab, self.eo, self.ev, omega),
                              self.tiles)

    def seed(self, lroot, rroot):
        """(xi1, xi2 (aa, ab) PairSums, d<L|A|R>/df, d<L|A|R>/dB as folded_lagrangian.Blocks whose tangents are
        it) of <L| A |R> of a left and a right root (their own parities): the tangents of the reverse pass of
        L . Omega along R."""
        s = parity(rroot)
        t1, t2 = self.stepped(rroot['r1'], float(rroot['omega']), s)
        L1, L2 = self.left(lroot['l1'], float(lroot['omega']), parity(lroot))
        dt1, df, dB, (aa, ab) = fl.reverse(t1, t2, L1, L2, self.f, self.factors, self.no, s, 0.0)
        return dt1.t, (aa.tangent(s), ab.tangent(s)), df.t, dB

    def reverse(self, w1=None, w2=None, energy_weight=1.0, t1=None, t2=None, s=1, fock_spins=False):
        return fl.reverse(self.t1 if t1 is None else t1, self.T2 if t2 is None else t2, w1, w2, self.f, self.factors,
                          self.no, s, energy_weight, fock_spins)

    def eliminate(self, s2, d2, shift=0.0, projected=None):
        """w2 = -(P[s2 + d2] + projected) / (D2 + shift) as Doubles (s2, d2: (aa, ab) PairSums, either may be None;
        projected: (aa, ab) blocks already projected, or None)."""
        if s2 is None:
            aa, ab = d2
        elif d2 is None:
            aa, ab = s2
        else:
            aa, ab = s2[0] + d2[0], s2[1] + d2[1]
        aa = fl.Anti(aa)
        if projected is not None:
            aa, ab = Combination((1.0, aa), (1.0, projected[0])), Combination((1.0, ab), (1.0, projected[1]))
        # Over divides by (omega - D2): omega = -shift gives -(...) / (D2 + shift)
        return fl.Doubles(fl.Over(aa, self.eo, self.ev, -shift, scale=1.0),
                          fl.Over(ab, self.eo, self.ev, -shift, scale=1.0), self.tiles)

    def solve(self, s1, s2, flags=None, shift=0.0, p=1.0, projected=None):
        """(w1, w2 Doubles) of spin-flip parity p with P(w A) + shift w = -(s1, s2 + projected), w2 eliminated
        (module docstring); s1 (vir, occ) array, s2 the (aa, ab) PairSums of the doubles source (not projected) or
        None, projected (aa, ab) doubles blocks of the source already projected, or None."""
        c = self.ref.numerics.cc3
        tol = c.cc2_multiplier_tol
        nv, no = self.t1.shape
        d1 = self.ev[:, None] - self.eo[None, :]
        rhs = -np.asarray(s1, float).ravel()
        if s2 is not None or projected is not None:
            src = self.eliminate(s2, None, shift, projected) if s2 is not None else \
                fl.Doubles(fl.Over(Combination((1.0, projected[0])), self.eo, self.ev, -shift, scale=1.0),
                           fl.Over(Combination((1.0, projected[1])), self.eo, self.ev, -shift, scale=1.0),
                           self.tiles)
            rhs = rhs - self.reverse(None, src, 0.0)[0].b.ravel()
            del src
        # w1 [A_11 + A_12 (-shift - D2)^-1 A_21] + shift w1 on the ground state's dressed Hamiltonian: one folded
        # left product (cc2.kernel.CC2Fold at omega = -shift, parity p); made for the iterations only and released
        # after them
        fold = CC2Fold(self.ref.dressed_hamiltonian(), self.ref.eps, self.no, p)

        def apply(x):
            a, f = fold.images(x.reshape(nv, no), [(-shift, 1)], 'left')
            out = (a + f[0]).ravel()
            return out + shift * x if shift else out
        x, res = restarted_gmres(apply, rhs, d1.ravel() + shift, tol, c.cc2_gmres_restart,
                                 c.cc2_multiplier_max_cycle, self.ref.numerics)
        del apply, fold
        self.ref.release_dressed()
        if not res < tol:
            flag('cc2_multipliers_not_converged', f'CC2 multipliers (shift {shift:.6f}): residual {res:.1e} after '
                 f'{c.cc2_multiplier_max_cycle} GMRES cycles; the last iterate is kept', CC2MultipliersNotConverged,
                 into=flags)
        w1 = x.reshape(nv, no)
        d2 = self.reverse(w1=fl.Dual(w1, None, p), energy_weight=0.0)[3]
        return fl.Dual(w1, None, p), self.eliminate(s2, d2, shift, projected)

    def ground_multipliers(self, flags=None):
        """(tbar1 Dual, tbar2 Doubles) of E_CC2: P(tbar A) = -dE_c/dt, solved once and kept on the reference."""
        if self.ref.tbar is None:
            first = self.reverse(energy_weight=1.0)
            self.ref.tbar = self.solve(first[0].b, first[3], flags)
        return self.ref.tbar

    def right(self, root):
        """(t1, t2) duals stepped along a right root (base the ground state, tangent R1 and its doubles)."""
        return self.stepped(root['r1'], float(root['omega']), parity(root))

    def left_root(self, root):
        """(L1, L2) of a left root, its doubles made per tile at its omega."""
        return self.left(root['l1'], float(root['omega']), parity(root))


def ref_tiles(ref):
    """Occupied tiles of the folded route: CC2Fold's (sizes from CC2_TILE_ELEMENTS, CC2_MIN_TILES)."""
    from src.Base.numerics.constants import CC2_MIN_TILES, CC2_TILE_ELEMENTS
    no, nv = ref.no, len(ref.eps) - ref.no
    kt = max(1, min(CC2_TILE_ELEMENTS // (no * nv * nv), -(-no // CC2_MIN_TILES)))
    return [(k0, min(k0 + kt, no)) for k0 in range(0, no, kt)]


def parity(root):
    """The spin-flip parity of a root dict (+1 singlet, -1 triplet)."""
    return SPIN_PARITY[root['spin']]


def state(ref):
    """The FoldedState of a CC2Reference, made once its ground state is solved and kept on it (o n naux numbers: the
    contiguous oo, ov, vo factor blocks)."""
    if ref.folded_state is None:
        ref.folded_state = FoldedState(ref)
    return ref.folded_state


class FactorDerivative:
    """dL/dB of the folded Lagrangian on the active factors, summed over its pieces: the oo, ov, vo blocks whole
    ([Q, ., .], o n naux) and the virtual-virtual block as rank-no pieces (folded_lagrangian.VV), never formed whole."""

    def __init__(self, naux, no, nv):
        self.oo, self.ov, self.vo = np.zeros((naux, no, no)), np.zeros((naux, no, nv)), np.zeros((naux, nv, no))
        self.vv = []

    def add(self, blocks, which, c=1.0):
        """+ c x the base ('b') or the tangent ('t') of a folded_lagrangian.Blocks."""
        for name in ('oo', 'ov', 'vo'):
            x = getattr(getattr(blocks, name), which)
            if x is not None:
                getattr(self, name)[...] += c * x
        for term in blocks.vv:
            for k, q, P in term.products(which):
                self.vv.append((c * k * q, P, term.side))

    def dense(self):
        """The whole [Q, n, n] array."""
        naux, no, nv = self.ov.shape
        n = no + nv
        out = np.zeros((naux, n, n))
        out[:, :no, :no], out[:, :no, no:], out[:, no:, :no] = self.oo, self.ov, self.vo
        for q, P, side in self.vv:
            out[:, no:, no:] += fl.vv_dense(q, P, side)
        return out

    def factored(self, gamma, nf):
        """The tiled force engine's FactoredDerivatives (df_correlation_force_tiled) of the active gamma and these
        blocks: the vo block folded onto GL (the engine reads Gamma + Gamma^T), Goo whole, the virtual-virtual pieces
        stacked as (y, X) (each read symmetrized, so a piece's (a, b) orientation is free); the pieces are moved into
        X and dropped here."""
        from src.gradients import df_correlation_force_tiled as tcf
        naux, no, nv = self.ov.shape
        o, v = slice(nf, nf + no), slice(nf + no, None)
        GL = np.ascontiguousarray((self.ov + self.vo.transpose(0, 2, 1)).transpose(1, 2, 0)).reshape(no * nv, naux)
        Goo = np.ascontiguousarray(self.oo.transpose(1, 2, 0))
        m = sum(q.shape[1] for q, _, _ in self.vv)
        y, X = np.empty((m, nv)), np.empty((m, nv, naux))
        k0 = 0
        while self.vv:
            q, P, _ = self.vv.pop(0)
            k1 = k0 + q.shape[1]
            y[k0:k1] = q.T
            X[k0:k1] = P.transpose(2, 1, 0)
            k0 = k1
        return tcf.FactoredDerivatives(gamma[o, o], gamma[v, v], GL, Goo, X.reshape(m * nv, naux), y,
                                       g_ov=gamma[o, v])


def lagrangian_pieces(ref, states=(), energy_weight=1.0, flags=None, factored=False):
    """(gamma (nmo, nmo), Gamma (nmo, nmo, naux), (w1, w2)) of energy_weight E_c + sum_k c_k <L_k| A |R_k> in the
    full MO layout of the force engine (cc2_gradient module docstring); states = [(c_k, left root, right root)], root
    dicts of CC2Reference.roots (their singles and omega; the doubles are remade at omega). factored: (gamma, None,
    (w1, w2), FactoredDerivatives) for the tiled force engine, Gamma never formed."""
    ref.release_dressed()                      # the roots are solved: only the multiplier solve reads it again
    st = state(ref)
    first = st.reverse(energy_weight=energy_weight)
    s1, s2 = first[0].b, first[3]
    del first                                  # its dL/dB: the final pass below has the energy's part again
    no, nv, naux = ref.no, st.B.shape[1] - ref.no, st.B.shape[0]
    gf = np.zeros_like(st.f)
    gB = FactorDerivative(naux, no, nv)
    for c, lroot, rroot in states:
        x1, x2, xf, xB = st.seed(lroot, rroot)
        s1 = s1 + c * x1
        s2 = (s2[0] + x2[0].scale(c), s2[1] + x2[1].scale(c))
        gf += c * xf
        gB.add(xB, 't', c)
        del xB
    w1, w2 = st.solve(s1, s2, flags)
    df, dB = st.reverse(w1, w2, energy_weight)[1:3]
    w1 = w1.b
    gf += df.b
    gB.add(dB, 'b')
    del dB
    gamma = np.zeros((ref.nf + len(ref.eps),) * 2)
    gamma[ref.nf:, ref.nf:] = 0.5 * (gf + gf.T)
    if factored:
        return gamma, None, (w1, w2), gB.factored(gamma, ref.nf)
    return gamma, layout(ref, gB.dense()), (w1, w2)


def layout(ref, gB):
    """Gamma (nmo, nmo, naux) of the active dL/dB [Q, p, q]."""
    nf, n, naux = ref.nf, gB.shape[1], gB.shape[0]
    Gam = np.zeros((nf + n, nf + n, naux))
    Gam[nf:, nf:, :] = gB.transpose(1, 2, 0)
    return Gam
