"""Omega_n of BSE@GW on a factor B (density-fitted, or formed from the separable
ones) as a target of the analytic Hessian (`rpa.chain_hessian`): its adjoints on the canonical
orbital energies, on the factor B and on the static shift
<p|Sigma_x - v_xc|q>, and their tangents along a nuclear direction.

The force is Hellmann-Feynman on the Casida vectors followed by the reverse
pass of the quasiparticle energies and of the static screening
(`reverse_fold`). Here the same chain is written on `Dual`s: run with zero
tangents it gives the force's adjoints, run with a direction's it gives their
change as well. Stage by stage, with S_k = [1 - chi0(i nu_k)]^-1 (its static
twin W = S(0) in the kernel) and every frozen convention held, as in the force:

  1. dS_k = S_k dchi0_k S_k                      (`df_chi0_tangent`)
  2. wc_ab[k,q] = B_a[:,q]^T (S_k - 1) B_b[:,q], the poles' residues
     A = F^+ wc through the frozen map F^+, and the pole sums
     P_ab(w, m) = sum_x A_x / (w - d_x)^m        (`SupportPoleSums`)
  3. the roots w_p = eps_p + O_pp + Sigma_pp(w_p), one linear solve each:
     dw = Z (deps + dO + dSigma|_w), dZ = Z^2 dSigma'
  4. the quasiparticle Hamiltonian: the switched pairs or the off-diagonal
     window with the Kohn-Sham pair rule, on second-order numbers
     (`quasi_boson_hamiltonian_tangent.HamiltonianJet`), the inside-scissor
     members' blend, and the outside scissor or curve
  5. the Casida matrix's change on the followed vector and the vector's own:
     over all roots where the solve was dense; else over the roots held plus a
     projected conjugate-gradient solve on the rest, where the shifted matrix
     is positive definite
  6. the adjoints of 5, 4, 3, 2 and 1 in that order.

Where the energies carry one gradient over several intermediates, a scalar
is a `Jet`: value, tangent, gradient over the slots ('eps', p), ('root', p),
('static', a, b) and ('pole', i), and that gradient's tangent.

Covered: the sum-over-poles route with its inside scissor, the diagonal
scheme, the switched pairs (A_sw) and the off-diagonal window (F1) in mode B,
tiers or curve outside, full or Tamm-Dancoff, singlet or triplet, chi0 summed
in frequency or on the time grid. Refused by name: every other residue route, a
group solved to self-consistency, mode A, both couplings at once, and a
degenerate root.
"""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (BSE_HESSIAN_CG_MAXITER,
                                         BSE_HESSIAN_CG_TOL,
                                         BSE_HESSIAN_DEGENERATE_ROOT_TOL,
                                         BSE_HESSIAN_NEAR_DEGENERATE_ROOT_TOL,
                                         KAPPA, QP_MODE_A_RESUMED)
from src.SingleReference.GW.qp_states import frozen_scissor
from src.SingleReference.GW.sum_over_poles import (PoleSupport,
                                                   pole_denominators,
                                                   support_of)
from src.gradients.dual import Dual, einsum, lift, matmul, symmetrized
from src.gradients.gwbse.quasi_boson_hamiltonian_tangent import (
    HamiltonianJet, Jet, PoleSums, jabs, jswitch)
from src.gradients.gwbse.quasi_boson_tangent import HessianNearDegenerateState
from src.gradients.gwbse.static_correction import qp_xc_correction_matrix
from src.gradients.rpa.df_chi0_tangent import PairKernel, PairSpace

#: Newton steps and tolerance (Ha) that settle a root on its frozen poles from
#: the forward's value, and how far (Ha) it may move from there.
ROOT_STEPS, ROOT_TOL, ROOT_MOVED = 30, 1e-14, 1e-3


class HessianRootTangentNotConverged(RuntimeWarning):
    """The followed root's vector tangent stopped above its tolerance; its
    last iterate is kept."""


# ---------------------------------------------------------------------------
# the Casida matrix on Duals
# ---------------------------------------------------------------------------

class CasidaKernel:
    """The Casida blocks as an action on (nocc, nvir) amplitudes, for H
    (norb, norb) the one-body quasiparticle matrix, B and W Duals or arrays.
    E (naux, naux): the exchange's metric on B (`dressed_exchange`), None for
    the bare interaction's 1."""

    def __init__(self, h, B, W, nocc, kappa, tda, E=None):
        o, v = slice(0, nocc), slice(nocc, None)
        h, B, W = lift(h), lift(B), lift(W)
        self.kappa, self.tda, self.E = kappa, tda, E
        self.h_oo, self.h_vv = h[o, o], h[v, v]
        self.ov, self.vv = B[:, o, v], B[:, v, v]
        self.oo = B[:, o, o]
        self.W = W
        self.w_oo = einsum('PQ,Qij->Pij', W, self.oo)
        self.w_ov = None if tda else einsum('PQ,Qia->Pia', W, self.ov)

    def _exchange_potential(self, u):
        """(naux,) E B_jb u_jb."""
        q = einsum('Pjb,jb->P', self.ov, u)
        return q if self.E is None else einsum('PQ,Q->P', self.E, q)

    def exchange_adjoint(self, x, y):
        """E_bar of Omega on Duals: kappa q q^T, q = B_jb u_jb."""
        x, y = lift(x), lift(y)
        q = einsum('Pjb,jb->P', self.ov, x if self.tda else x + y)
        return self.kappa * einsum('P,Q->PQ', q, q)

    def half(self, x, y):
        """A x + B y, the x amplitudes' equation."""
        u = x if self.tda else x + y
        out = einsum('ab,ib->ia', self.h_vv, x) - einsum('ij,ja->ia',
                                                         self.h_oo, x)
        if self.kappa:
            out = out + self.kappa * einsum(
                'Pia,P->ia', self.ov, self._exchange_potential(u))
        out = out - einsum('Pij,Pja->ia', self.w_oo,
                           einsum('Pab,jb->Pja', self.vv, x))
        if not self.tda:
            out = out - einsum('Pja,Pij->ia', self.w_ov,
                               einsum('Pib,jb->Pij', self.ov, y))
        return out

    def action(self, x, y):
        """(A x + B y, B x + A y); the second None under Tamm-Dancoff."""
        x, y = lift(x), lift(y)
        return self.half(x, y), (None if self.tda else self.half(y, x))

    def adjoint(self, x, y):
        """(h_bar, B_bar, W_bar) of Omega = z^T M z on Duals, h_bar and
        W_bar symmetric (`bse_df.df_bse_backward`'s terms)."""
        x, y = lift(x), lift(y)
        parts = ((x, x),) if self.tda else ((x, x), (y, y))
        no, nv = self.ov.v.shape[1:]
        n = no + nv

        def block(rows, cols, m):
            def put(a):
                if a is None:
                    return None
                out = np.zeros(a.shape[:-2] + (n, n))
                out[..., rows, cols] = a
                return out
            return Dual(put(m.v), put(m.t))
        o, v = slice(0, no), slice(no, None)
        h_bar, B_bar, W_bar = lift(0.0), lift(0.0), lift(0.0)
        for s, t in parts:
            h_bar = h_bar + block(v, v, einsum('ia,ib->ab', s, t))
            h_bar = h_bar - block(o, o, einsum('ia,ja->ij', s, t))
        if self.kappa:
            u = x if self.tda else x + y
            q = self._exchange_potential(u)
            B_bar = B_bar + block(o, v, 2.0 * self.kappa
                                  * einsum('P,ia->Pia', q, u))
        for s, t in parts:
            half = einsum('Pab,jb->Pja', self.vv, t)
            H = einsum('ia,Pja->Pij', s, half)
            G = einsum('ia,Pib->Pab', s, einsum('Pij,jb->Pib', self.w_oo, t))
            W_bar = W_bar - einsum('Pij,Qij->PQ', self.oo, H)
            B_bar = B_bar - block(o, o, einsum('PQ,Qij->Pij', self.W, H))
            B_bar = B_bar - block(v, v, G)
        if not self.tda:
            # -2 sum x_ia (aj|W|bi) y_jb, each factor symmetric in its pair
            K = einsum('Pib,jb->Pij', self.ov, y)
            L = einsum('Pja,ia->Pij', self.ov, x)
            W_bar = W_bar - 2.0 * einsum('Pij,Qij->PQ', L, K)
            B_bar = B_bar - block(o, v, 2.0 * einsum(
                'Pij,ia->Pja', einsum('PQ,Qij->Pij', self.W, K), x))
            B_bar = B_bar - block(o, v, 2.0 * einsum(
                'Pij,jb->Pib', einsum('PQ,Qij->Pij', self.W, L), y))
        return symmetrized(h_bar), B_bar, symmetrized(W_bar)


# ---------------------------------------------------------------------------
# pole sums on frozen supports
# ---------------------------------------------------------------------------

class SupportPoleSums(PoleSums):
    """P_ab(w, k) on the frozen poles of the pole model: a diagonal sum on
    the orbital's own `PoleSupport`, an off-diagonal one the mean of both
    orbitals', each on every one of its poles (`qp_window.element_support`).
    wc: {(a, b): Dual (nfreq, norb)}, a <= b; eps a Dual.

    `add` gathers an adjoint coef P_ab(w, k) at fixed w (with its tangent)
    into wc_bar {(a, b): Dual} and eps_bar."""

    def __init__(self, supports, wc, eps, nocc, nu):
        self.nu, self.eps = nu, lift(eps)
        self.sides = {}
        for (a, b), w in wc.items():
            sides = []
            for p in ((a,) if a == b else (a, b)):
                support = (supports[p] if a == b
                           else self._every_pole(supports, p))
                amp = Dual(support.amplitudes(w.v, nu).T,
                           None if w.t is None
                           else support.amplitudes(w.t, nu).T)
                d = pole_denominators(support.poles, self.eps.v, nocc)
                sides.append((support, amp, d, 1.0 if a == b else 0.5))
            self.sides[(a, b)] = sides
        self.wc_bar = {}
        self.eps_bar = Dual(np.zeros_like(self.eps.v),
                            np.zeros_like(self.eps.v))

    @staticmethod
    def _every_pole(supports, p):
        """p's poles with every one on every column, one object an orbital:
        its pseudoinverse is factored once."""
        key = ('all', p)
        if key not in supports:
            supports[key] = PoleSupport(supports[p].poles)
        return supports[key]

    def _at(self, a, b):
        return self.sides[(a, b) if a <= b else (b, a)]

    def value(self, a, b, w, k):
        return float(sum(c * np.sum(amp.v / (w - d) ** k)
                         for _, amp, d, c in self._at(a, b)))

    def fixed_energy_tangent(self, a, b, w, k):
        if self.eps.t is None:
            return 0.0
        out = 0.0
        for _, amp, d, c in self._at(a, b):
            r = 1.0 / (w - d)
            out += c * np.sum(amp.tangent * r ** k
                              + k * amp.v * self.eps.t[:, None] * r ** (k + 1))
        return float(out)

    def add(self, a, b, k, energy, coef, dcoef):
        key = (a, b) if a <= b else (b, a)
        deps = self.eps.tangent[:, None]
        for support, amp, d, c in self._at(a, b):
            r = 1.0 / (energy.v - d)
            r = Dual(r, -r * r * (energy.t - deps))
            power = Dual(r.v ** k, k * r.v ** (k - 1) * r.t)
            f = Dual(c * coef, c * dcoef)
            f = Dual(f.v * power.v, f.t * power.v + f.v * power.t)
            bar = Dual(support.transpose(f.v.T, self.nu),
                       support.transpose(f.t.T, self.nu))
            held = self.wc_bar.get(key)
            self.wc_bar[key] = bar if held is None else held + bar
            self.eps_bar = self.eps_bar + (float(k) * (f * r * amp)).sum(axis=1)


# ---------------------------------------------------------------------------
# the target
# ---------------------------------------------------------------------------

class DFOmegaTarget:
    """Omega of one root of an excited-state chain's forward (module
    docstring), as a target of `chain_hessian`: `partials`, `tangent`.

    B: the factor (naux, norb, norb) of the chain's factorization.

    chain, shared, solution, root: the chain and the `SharedForward`,
    `CasidaSolution` and root index `follower.tracked` gave; what: the
    caller, for the refusals; exchange: the `DressedExchange` of a chain in a
    solvation loop, None otherwise. exchange_bar: the last run's adjoint on
    its E, a `Dual`."""

    def __init__(self, chain, shared, solution, root, what, B, exchange=None):
        self.chain, self.what, self.root = chain, what, int(root)
        self.exchange, self.exchange_bar = exchange, None
        self.nocc, self.resolved = chain.nocc, shared.resolved
        self.eps, self.B = np.asarray(shared.eps, float), B
        direct = getattr(chain, 'direct_chi0', False)
        self.norb = len(self.eps)
        self.members = [int(p) for p in self.resolved.qp_set]
        self._refuse(shared)
        self._routes(shared)
        c = chain.conventions
        self.nu = np.asarray(c.nu, float)
        self.kernel = PairKernel.of(c.gw_grid, direct)
        self.static = (PairKernel(omega=[0.0]) if direct
                       else PairKernel.of(chain.w_grid, False))
        self._held_kernel = self._partials = None
        self.O = (np.asarray(qp_xc_correction_matrix(
            shared.mf, range(self.norb)), float) if chain.is_ks
            else np.zeros((self.norb, self.norb)))
        self.kappa, self.tda = KAPPA[chain.spin], bool(chain.bse_tda)
        self._screen()
        self._settle_roots(shared.eps_qp)
        self._vectors(solution)

    # -- what the forward decided -----------------------------------------
    def _refuse(self, shared):
        chain, what = self.chain, self.what

        def no(why):
            raise NotImplementedError(f'{what}: {why}')
        if chain.residue_route != 'sop':
            no(f'the residue route {chain.residue_route!r}; the second '
               "derivative is the sum-over-poles model's (residues='sop')")
        source = getattr(chain, 'sigma_source', None)
        if source is not None:
            no(source.name)
        qp_h = shared.qp_h
        if qp_h is not None and qp_h.groups:
            no('a group of quasiparticles solved to self-consistency')
        if chain.qp_offdiagonal_at == QP_MODE_A_RESUMED:
            no('couplings taken at the roots (mode A)')
        if chain.qp_offdiagonal is not None and chain.qp_switch is not None \
                and chain.qp_hamiltonian:
            no('the off-diagonal window and the switched pairs at once')

    def _routes(self, shared):
        """Each member's route and poles, the coupled orbitals and pairs."""
        r, chain = self.resolved, self.chain
        poles, scissor = r.sop_poles, r.scissor_map
        self.shift, self.sop, self.supports = {}, [], {}
        for p in self.members:
            s = frozen_scissor(scissor, p)
            if s is not None:
                self.shift[p] = float(s)
            elif poles.get(p) is not None:
                self.sop.append(p)
                self.supports[p] = support_of(poles[p])
            else:
                raise NotImplementedError(
                    f'{self.what}: orbital {p} is on the explicit residues, '
                    'whose second derivative is not implemented')
        window = None if shared.qp_h is None else shared.qp_h.window
        self.pairs, self.ham = [], None
        rule = chain.qp_ks_block
        if chain.qp_offdiagonal is not None:
            coupled = ([] if window is None
                       else [int(p) for p in window.members])
            for u in (() if window is None else window.units):
                self.supports.setdefault(int(u.orbitals[0]), u.support)
            outside = {p for p in coupled if p not in set(self.members)}
            self.ham = SimpleNamespace(
                nocc=self.nocc, ks_rule=rule, coupled=set(coupled),
                mode='full', switch=None, frozen=outside)
            self.passive = sorted(outside)
        else:
            self.passive = []
            if chain.qp_hamiltonian and chain.qp_switch is not None:
                self.ham = SimpleNamespace(
                    nocc=self.nocc, ks_rule=rule, coupled=set(self.sop),
                    mode='A_sw', switch=tuple(chain.qp_switch), frozen=set())
        if window is not None:
            self.pairs = [(min(a, b), max(a, b))
                          for _, _, a, b in window.pairs]
        # a diagonal sum is a root's own, or a Kohn-Sham pair's
        diagonal = sorted((set(self.sop) | {p for ab in self.pairs for p in ab})
                          & set(self.members))
        self.elements = [(p, p) for p in diagonal] + self.pairs

    def _screen(self):
        """[1 - chi0]^-1 at the self-energy's frequencies and at zero."""
        space = PairSpace(self.eps, self.B, self.nocc)
        self.S = [space.screening(self.kernel, k).v
                  for k in range(self.kernel.npoints)]
        self.W = space.screening(self.static, 0).v

    def _settle_roots(self, starts):
        """The sum-over-poles roots on the contractions formed here, from the
        forward's values."""
        eps = lift(self.eps)
        self.wc = self._contractions(lift(self.B), [lift(s) for s in self.S])
        sums = SupportPoleSums(self.supports, self.wc, eps, self.nocc, self.nu)
        self.roots, self.z = {}, {}
        for p in self.sop:
            w = start = float(starts[p])
            for _ in range(ROOT_STEPS):
                f = w - self.eps[p] - self.O[p, p] - sums.value(p, p, w, 1)
                step = f / (1.0 + sums.value(p, p, w, 2))
                w -= step
                if abs(step) < ROOT_TOL:
                    break
            if abs(w - start) > ROOT_MOVED:
                raise ValueError(
                    f'{self.what}: quasiparticle {p} settles at {w:.8f} Ha on '
                    f'its frozen poles, {abs(w - start):.1e} Ha from the '
                    f'forward\'s {start:.8f}')
            self.roots[p] = w
            self.z[p] = 1.0 / (1.0 + sums.value(p, p, w, 2))

    def _vectors(self, solution):
        """The Casida vectors: the followed one and the roots held."""
        no, nv = self.nocc, self.norb - self.nocc
        om, n = np.asarray(solution.omega, float), self.root
        others = np.delete(om, n)
        gap = float(np.abs(others - om[n]).min()) if len(others) else np.inf
        self.omega, self.root_gap = float(om[n]), gap
        if gap < BSE_HESSIAN_DEGENERATE_ROOT_TOL:
            raise ValueError(
                f'{self.what}: BSE root {n} lies {gap:.3e} Ha from another '
                'root: a degenerate excitation energy has no second '
                'derivative')
        if gap < BSE_HESSIAN_NEAR_DEGENERATE_ROOT_TOL:
            flag('hessian_near_degenerate_state',
                 f'BSE root {n} lies {gap:.3e} Ha from another root: its '
                 'Hessian carries the inverse of that gap',
                 HessianNearDegenerateState, stacklevel=3)
        self.om = om
        self.X = np.asarray(solution.x, float).T.reshape(-1, no, nv)
        self.Y = (np.zeros_like(self.X) if self.tda
                  else np.asarray(solution.y, float).T.reshape(-1, no, nv))
        self.whole = len(om) == no * nv

    # -- the forward stages -----------------------------------------------
    def _contractions(self, B, S):
        """{(a, b): Dual (nfreq, norb)} of wc over `elements`."""
        rows = defaultdict(list)
        need = sorted({b for _, b in self.elements})
        for s in S:
            t = {b: matmul(s, B[:, :, b]) - B[:, :, b] for b in need}
            for a, b in self.elements:
                rows[(a, b)].append((B[:, :, a] * t[b]).sum(axis=0))
        return {ab: _stack(r) for ab, r in rows.items()}

    def _hamiltonian(self, eps, O, sums, dw):
        """{(a, b): Jet} of the one-body matrix over the whole spectrum, and
        the pole sums it read. dw {p: tangent of the root}."""
        ej = [Jet.variable(('eps', p), eps.v[p], eps.tangent[p])
              for p in range(self.norb)]

        def static(a, b):
            return Jet.variable(('static', a, b), O.v[a, b], O.tangent[a, b])
        roots = {p: Jet.variable(('root', p), self.roots[p], dw[p])
                 for p in self.sop}
        for p, s in self.shift.items():
            roots[p] = ej[p] + static(p, p) + s
        h = self._outside(ej)
        slots = []
        if self.ham is None:
            h.update({(p, p): j
                      for p, j in self._shared_blocks(roots, ej).items()})
            return h, slots
        for p in self.passive:
            roots[p] = h[(p, p)]
        coupled = sorted(self.ham.coupled)
        off = {(a, b): static(a, b) for i, a in enumerate(coupled)
               for b in coupled[i + 1:]}
        zero = defaultdict(lambda: Jet(0.0))
        jet = HamiltonianJet(self.ham, sums, roots, ej, off, zero)
        h.update(jet.h)
        if self.ham.mode == 'A_sw':
            self._blended_shifts(h, roots, static)
        return h, jet.pole_slots

    def _outside(self, ej):
        """{(p, p): Jet} off the set: eps_p, a frozen shift, or the curve."""
        inside = set(self.members)
        h = {}
        for p in range(self.norb):
            if p not in inside:
                s = frozen_scissor(self.resolved.outside_shift, p)
                h[(p, p)] = ej[p] if s is None else ej[p] + float(s)
        if self.chain.outside_scissor == 'curve':
            for curve in self.resolved.outside_curve.values():
                idx = [int(p) for p in curve.members]
                e = self.eps[idx]
                delta, slope = curve(e)
                for p, d0, d1, d2 in zip(idx, delta, slope,
                                         curve.curvature(e)):
                    h[(p, p)] = ej[p].apply(self.eps[p] + d0, 1.0 + d1, d2)
        return h

    def _shared_blocks(self, roots, ej):
        """The diagonal scheme's energies: a degenerate block's members
        share one correction (`QuasiparticleSet.block_shared`)."""
        out = dict(roots)
        blocks = self.resolved.qp_blocks
        if self.chain.qp_hamiltonian or not blocks:
            return out
        for block in blocks[1]:
            idx = [self.members[i] for i in block]
            mean = Jet(0.0)
            for q in idx:
                mean = mean + (roots[q] - ej[q]) * (1.0 / len(idx))
            for p in idx:
                out[p] = ej[p] + mean
        return out

    def _blended_shifts(self, h, roots, static):
        """The inside-scissor members' shared shifts and static coupling
        (`qp_switch.ScissorBlend`)."""
        members = sorted(self.shift)
        for i, p in enumerate(members):
            for q in members[i + 1:]:
                if (p < self.nocc) != (q < self.nocc):
                    continue
                s = jswitch(jabs(roots[p] - roots[q]), *self.ham.switch)
                if s.v <= 0.0:
                    continue
                d = 0.5 * (self.shift[q] - self.shift[p])
                h[(p, p)] = h[(p, p)] + d * s
                h[(q, q)] = h[(q, q)] - d * s
                h[(p, q)] = s * static(p, q)

    def _root_change(self, eps, O, sums):
        """({p: dw}, {p: dZ}) of the sum-over-poles roots."""
        dw, dz = {}, {}
        for p in self.sop:
            w, z = self.roots[p], self.z[p]
            dw[p] = z * (eps.tangent[p] + O.tangent[p, p]
                         + sums.fixed_energy_tangent(p, p, w, 1))
            dz[p] = -z * z * (sums.fixed_energy_tangent(p, p, w, 2)
                              - 2.0 * sums.value(p, p, w, 3) * dw[p])
        return dw, dz

    # -- the followed vector ----------------------------------------------
    def _vector(self, kernel, h):
        """(x, y) as Duals: the followed root's amplitudes and, where the
        kernel moves, their tangent; h the one-body matrix's value."""
        x, y = self.X[self.root], self.Y[self.root]
        ax, ay = kernel.action(x, y)
        if ax.t is None:
            return Dual(x), Dual(y)
        r = (ax.t, np.zeros_like(x) if ay is None else ay.t)
        dx, dy = self._held_part(r)
        if not self.whole:
            ex, ey = self._rest(h, r)
            dx, dy = dx + ex, dy + ey
        return Dual(x, dx), Dual(y, dy)

    def _held_part(self, r):
        """The response on the roots held; on a dense solve, all of them
        and their negative partners."""
        rx, ry = r
        n = self.root
        c = np.einsum('mia,ia->m', self.X, rx) + np.einsum('mia,ia->m',
                                                           self.Y, ry)
        gap = self.omega - self.om
        gap[n] = np.inf
        c = c / gap
        dx = np.einsum('m,mia->ia', c, self.X)
        dy = np.einsum('m,mia->ia', c, self.Y)
        if self.whole and not self.tda:
            c = -(np.einsum('mia,ia->m', self.Y, rx)
                  + np.einsum('mia,ia->m', self.X, ry)) / (self.omega + self.om)
            dx += np.einsum('m,mia->ia', c, self.Y)
            dy += np.einsum('m,mia->ia', c, self.X)
        return dx, dy

    def _rest(self, h, r):
        """The response outside the span of the roots held: the solution of
        (M - Omega D) dz = -(1 - D Z Z^T) r, D = diag(1, -1), by conjugate
        gradients. The matrix is positive definite there, every root below
        the followed one being held."""
        om = self.omega
        if self._held_kernel is None:       # one for every direction
            self._held_kernel = CasidaKernel(h, self.B, self.W, self.nocc,
                                             self.kappa, self.tda,
                                             None if self.exchange is None
                                             else lift(self.exchange.E))
        k, lam = self._held_kernel, np.diag(h)
        no = self.nocc
        d = lam[None, no:] - lam[:no, None]
        sign = np.array([1.0, -1.0])[:, None, None]
        Z = np.stack([self.X, self.Y], axis=1)            # (m, 2, no, nv)
        if self.tda:
            sign, Z = sign[:1], Z[:, :1]
        pre = np.maximum(np.abs(d[None] - sign * om), 0.05)

        def out_of_span(v):                # 1 - Z Z^T D, on vectors
            c = np.einsum('mpia,pia->m', Z, sign * v)
            return v - np.einsum('m,mpia->pia', c, Z)

        def residual_part(v):              # its transpose, on residuals
            c = np.einsum('mpia,pia->m', Z, v)
            return v - sign * np.einsum('m,mpia->pia', c, Z)

        def apply(v):
            ax, ay = k.action(v[0], v[0] * 0.0 if self.tda else v[1])
            a = ax.v[None] if self.tda else np.stack([ax.v, ay.v])
            return residual_part(a - om * sign * v)
        rhs = -residual_part(np.stack(r)[:len(sign)])
        x, res = np.zeros_like(rhs), rhs.copy()
        z = out_of_span(residual_part(res) / pre)
        p, rz = z.copy(), np.sum(res * z)
        target = BSE_HESSIAN_CG_TOL * max(np.linalg.norm(rhs), 1e-30)
        for _ in range(BSE_HESSIAN_CG_MAXITER):
            if np.linalg.norm(res) <= target:
                break
            q = apply(p)
            a = rz / np.sum(p * q)
            x += a * p
            res -= a * q
            z = out_of_span(residual_part(res) / pre)
            rz, old = np.sum(res * z), rz
            p = z + (rz / old) * p
        if np.linalg.norm(res) > target:
            flag('hessian_root_tangent_not_converged',
                 f'the vector tangent of BSE root {self.root} stopped at '
                 f'residual {np.linalg.norm(res):.2e} (target {target:.1e}); '
                 'its last iterate is kept',
                 HessianRootTangentNotConverged, stacklevel=3)
        x = out_of_span(x)
        return x[0], (np.zeros_like(x[0]) if self.tda else x[1])

    # -- both passes in one -----------------------------------------------
    def _one_body(self, eps, O, wc):
        """(H (norb, norb) as a Dual, its jets, the pole sums they read, the
        slots of these, {p: dw}, {p: dZ})."""
        sums = SupportPoleSums(self.supports, wc, eps, self.nocc, self.nu)
        dw, dz = self._root_change(eps, O, sums)
        jets, slots = self._hamiltonian(eps, O, sums, dw)
        h = np.zeros((2, self.norb, self.norb))
        for (a, b), j in jets.items():
            h[0, a, b] = h[0, b, a] = j.v
            h[1, a, b] = h[1, b, a] = j.t
        return (Dual(h[0], None if eps.t is None else h[1]), jets, sums,
                slots, dw, dz)

    def _run(self, eps, B, O):
        """(eps_bar, B_bar, static weights) as Duals."""
        moving = eps.t is not None
        space = PairSpace(eps, B, self.nocc)
        if moving:
            # S is kept from the first pass; only its tangent is new
            S = [Dual(s, s @ space.chi0(self.kernel, k).t @ s)
                 for k, s in enumerate(self.S)]
            W = Dual(self.W, self.W @ space.chi0(self.static, 0).t @ self.W)
            wc = self._contractions(B, S)
        else:
            S, W, wc = [lift(s) for s in self.S], lift(self.W), self.wc
        h, jets, sums, slots, dw, dz = self._one_body(eps, O, wc)
        E = None
        if self.exchange is not None:
            E = self.exchange.moved if moving else lift(self.exchange.E)
        kernel = CasidaKernel(h, B, W, self.nocc, self.kappa, self.tda, E)
        x, y = self._vector(kernel, h.v)
        if E is not None:
            self.exchange_bar = kernel.exchange_adjoint(x, y)
        h_bar, B_bar, W_bar = kernel.adjoint(x, y)

        # the one-body matrix's adjoint onto its intermediates
        bar, dbar = defaultdict(float), defaultdict(float)
        dh = h_bar.tangent
        for (a, b), j in jets.items():
            two = 1.0 if a == b else 2.0
            for key, g in j.g.items():
                bar[key] += two * h_bar.v[a, b] * g
                dbar[key] += two * dh[a, b] * g
            for key, g in j.gt.items():
                dbar[key] += two * h_bar.v[a, b] * g
        e_bar = np.zeros((2, self.norb))
        w_bar = np.zeros((2, self.norb, self.norb))
        for i, held in enumerate((bar, dbar)):
            for key, g in held.items():
                if key[0] == 'eps':
                    e_bar[i, key[1]] += g
                elif key[0] == 'static':
                    w_bar[i, key[1], key[2]] += 0.5 * g
                    w_bar[i, key[2], key[1]] += 0.5 * g
        for p in self.sop:
            g, dg = bar[('root', p)], dbar[('root', p)]
            c, dc = self.z[p] * g, self.z[p] * dg + dz[p] * g
            for i, v in enumerate((c, dc)):
                e_bar[i, p] += v
                w_bar[i, p, p] += v
            sums.add(p, p, 1, Jet(self.roots[p], dw[p]), c, dc)
        for i, (a, b, k, energy) in enumerate(slots):
            g, dg = bar[('pole', i)], dbar[('pole', i)]
            if g != 0.0 or dg != 0.0:
                sums.add(a, b, k, energy, g, dg)

        chi = space.adjoint()
        chi.add(self.static, 0, matmul(matmul(W, W_bar), W))
        B_bar = B_bar + self._screening_adjoint(sums.wc_bar, B, S, chi)
        e2, b2 = chi.result()
        return (Dual(e_bar[0], e_bar[1]) + sums.eps_bar + e2, B_bar + b2,
                Dual(w_bar[0], w_bar[1]))

    def _screening_adjoint(self, wc_bar, B, S, chi):
        """The contractions' adjoint onto B, returned, and onto chi0 at every
        frequency, gathered in `chi`."""
        out = np.zeros((2,) + self.B.shape)
        if not wc_bar:
            return Dual(out[0])
        need = sorted({p for ab in wc_bar for p in ab})
        moving = B.t is not None
        for k, s in enumerate(S):
            t = {b: matmul(s, B[:, :, b]) - B[:, :, b] for b in need}
            s_bar = lift(0.0)
            for (a, b), w in wc_bar.items():
                g = w[k]
                left = B[:, :, a] * g
                parts = (((a, t[b] * g),) if a != b else ())
                parts += ((b, t[a] * g),) if a != b else ((a, 2.0 * (t[a] * g)),)
                for p, m in parts:
                    out[0, :, :, p] += m.v
                    if moving:
                        out[1, :, :, p] += m.tangent
                s_bar = s_bar + matmul(left, B[:, :, b].transpose(1, 0))
            chi.add(self.kernel, k,
                    matmul(matmul(s, symmetrized(s_bar)), s))
        return Dual(out[0], out[1] if moving else None)

    # -- what `FactorCorrelation` calls -----------------------------------
    def partials(self):
        if self._partials is None:
            e, b, w = self._run(lift(self.eps), lift(self.B), lift(self.O))
            self._partials = e.v, b.v, (w.v if self.chain.is_ks else None)
        return self._partials

    def tangent(self, deps, dB, dO):
        e, b, w = self._run(Dual(self.eps, np.asarray(deps, float)),
                            Dual(self.B, dB),
                            Dual(self.O, np.zeros_like(self.O) if dO is None
                                 else np.asarray(dO, float)))
        return e.tangent, b.tangent, (w.tangent if self.chain.is_ks else None)


def _stack(rows):
    """Duals of one shape stacked along a new first axis."""
    t = (None if rows[0].t is None else np.stack([r.t for r in rows]))
    return Dual(np.stack([r.v for r in rows]), t)
