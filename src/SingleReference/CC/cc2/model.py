"""RI-CC2 on a DF space (dfbase.space.DFSpace): ground state, folded Jacobian products, diagonal and roots (the
triples correction of its states is cc3.corrections, called by the driver).

CC2 (Christiansen, Koch, Jorgensen, CPL 243, 409 (1995)) with T1 in the integrals (H^):
    Omega_1 = <mu_1| H^ + [H^, T2] |0>,  T2 = -<mu_2|H^|0> / D2;
the Jacobian folds its doubles exactly onto the singles (A_22 = D2),
    A_eff(w) r1 = A_11 r1 + A_12 (w - D2)^-1 A_21 r1,   r2 = (w - D2)^-1 A_21 r1,
    l1 A_eff(w) = l1 A_11 + [l1 A_12 (w - D2)^-1] A_21,  l2 = l1 A_12 (w - D2)^-1,
solved by a Davidson on the singles inside a secant on lambda(w) = w (RI-CC2; Haettig, Weigend, JCP 113, 5154
(2000)); the products come from the spin-adapted RI-CC2 kernel (cc2/kernel.py: doubles per occupied tile, tiles over
the MPI ranks).
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.CC.dfbase.space import EECC3NotConverged
from src.Solvers.diis import make_diis, update_or_restart
from src.Solvers.folded_davidson import chebyshev_nodes, folded_davidson, overlap


class CC2:
    """The CC2 model on a DF space: ground(), product(x, w) (A_eff(w) on singles), diagonal() and roots()."""
    name = 'cc2'

    def __init__(self, space):
        self.space = space

    # ---- ground state -------------------------------------------------------------------------------------------
    def ground(self, triples=False):
        """The CC2 ground state (Jacobi steps on D1 + DIIS on T1; T2 follows from T1 every iteration and its residual
        vanishes), converged to the cc3 section's ground_conv_tol; triples=True marks the noniterative CC3 T3 of the
        converged T1, T2 for the triples correction. Returns the correlation energy."""
        d = self.space
        num = d.numerics.cc3
        conv_tol = num.ground_conv_tol
        t1, t2ab = np.zeros_like(d.d1), np.zeros((d.nv, d.nv, d.no, d.no))
        # the 2 x diis_space amplitude-sized vectors in host memory, or in a file past what the host has free
        diis = make_diis(num, t1.size + t2ab.size, d.log)
        for it in range(num.ground_max_cycle):
            d.set_amplitudes(t1, t2ab, triples, 'cc2')
            # Omega_2 = <mu_2|H^|0> + D2 T2 vanishes exactly for the current T1; the singles residual and the
            # energy from the RI-CC2 kernel
            t2ab = d.cc2_kernel().t2()
            d.set_cc2_doubles(t2ab)
            r1, energy = d.cc2_kernel().ground()
            energy -= d.e_ref
            res = max(np.max(np.abs(r1)), 0.0)
            d.log(f'cc2 it {it}: E {energy:.12f} max|r| {res:.2e}')
            if res < conv_tol:
                return energy
            # CC2's T2 follows from T1 (rebuilt every iteration) and its residual vanishes: DIIS on T1 alone, the
            # same extrapolation without the 2 x diis_space doubles-sized vectors
            x, diis = update_or_restart(diis, (t1 - r1 / d.d1).ravel(), -(r1 / d.d1).ravel(),
                                        lambda: make_diis(num, t1.size + t2ab.size, d.log), 'cc2 ground state')
            t1 = x.reshape(d.d1.shape)
        flag('ee_cc3_ground_not_converged', f'cc2 ground state not converged in {num.ground_max_cycle} cycles '
             f'(max|r| {res:.2e}); the last iterate is kept', EECC3NotConverged)
        return d.energy()

    # ---- products -----------------------------------------------------------------------------------------------
    def doubles(self, r1, omega, side='right'):
        """r2 = (w - D2)^-1 A_21 r1 (right) or l2 = l1 A_12 (w - D2)^-1 (left) of CC2 (aaaa, abab)."""
        return self.space.cc2_kernel().doubles(r1, omega, side)

    def product(self, x, omega, side='right'):
        """A_eff(w) x (right) or x A_eff(w) (left) of CC2, singles only."""
        a, f = self.space.cc2_kernel().images(x, [(omega, 1)], side)
        return a + f[0]

    def right(self, r1, omega):
        """A_eff(w) r1 of CC2 and its doubles r2."""
        return self.product(r1, omega, 'right'), self.doubles(r1, omega)

    def left(self, l1, omega):
        """l1 A_eff(w) of CC2 and the left doubles l2 = l1 A_12 (w - D2)^-1."""
        return self.product(l1, omega, 'left'), self.doubles(l1, omega, 'left')

    def diagonal(self):
        """The orbital-energy differences of the singles."""
        return self.space.d1.ravel()

    def pair_overlap(self, l1, wl, r1, wr):
        """The doubles' part of <L|R> of a left and a right root, summed per tile (cc2.kernel.CC2Fold.pair_overlap)."""
        return self.space.cc2_kernel().pair_overlap(l1, wl, r1, wr)

    # ---- roots --------------------------------------------------------------------------------------------------
    def _taylor_images(self, side, wc):
        """v -> (S v, [F_n v]): the folded CC2 operator A_eff(w) = S + sum_n (wc - w)^n F_n about wc, right
        (S = A_11, F_n = A_12 (wc - D2)^-(n+1) A_21) or left (the transposes); one doubles build per vector."""
        d = self.space
        dens = [(wc, n + 1) for n in range(d.numerics.cc3.fold_orders)]

        def images(v):
            a, f = d.cc2_kernel().images(v.reshape(d.d1.shape), dens, side)
            return lockstep((a.ravel(), [x.ravel() for x in f]))
        return images

    def _root(self, side, wc, x0, avoid):
        """One exact CC2 root (right or left) from a start (wc, x0): Davidsons on the Taylor model about wc
        (Solvers.folded_davidson.model_root: the Ritz vector closest to the previous one, apart from the vectors to
        avoid), re-expanded about the converged w until it moves less than the cc3 section's omega_tol (within omega_max_iter
        expansions) and the exact residual is below its cc2_residual_tol. None (flagged) when w reaches the lowest
        doubles pole 2 min D1: the follow left the start's root (a start that is a found root or overlaps one above 0.5
        is deflated onto a far Ritz root) and the Taylor model about a w past the pole diverges until (wc - w)^n
        overflows (cyanogen, ozone and diacetylene CC2 walks)."""
        d = self.space
        num = d.numerics.cc3
        diag = self.diagonal()
        pole, start = 2.0 * float(d.d1.min()), wc
        for _ in range(num.omega_max_iter):
            w, x = d.model_root(self._taylor_images(side, wc), wc, x0, diag, avoid, num.cc2_residual_tol)
            if w >= pole:
                flag('ee_cc3_root_not_converged', f'CC2 {d.spin} {side} root from {start:.10f} ran to {w:.6f}, past '
                     f'the lowest doubles pole {pole:.6f}; this finish is dropped', EECC3NotConverged)
                return None
            res = np.linalg.norm(self.product(x.reshape(d.d1.shape), w, side).ravel() - w * x)
            res = float(lockstep(np.array([res]))[0])
            if abs(w - wc) < num.omega_tol and res < num.cc2_residual_tol:
                return w, x.reshape(d.d1.shape)
            wc, x0 = w, x
        flag('ee_cc3_root_not_converged', f'CC2 {d.spin} {side} root at {w:.10f} not converged (exact residual '
             f'{res:.2e}); the last iterate is kept', EECC3NotConverged)
        return w, x.reshape(d.d1.shape)

    def _fold_images(self, nodes, side):
        """v -> (A_11 v, [A_12 (w_p - D2)^-1 A_21 v for the nodes]) on the right, or the left transposes (l A_11,
        [(l A_12 (w_p - D2)^-1) A_21]): one doubles build per vector."""
        d = self.space
        dens = [(w, 1) for w in nodes]

        def images(v):
            a, f = d.cc2_kernel().images(v.reshape(d.d1.shape), dens, side)
            return a.ravel(), [x.ravel() for x in f]
        return images

    @staticmethod
    def _new(x, found):
        return not any(abs(np.vdot(x.ravel(), r.ravel())) > 0.5 * np.linalg.norm(x) * np.linalg.norm(r)
                       for _, r in found)

    def roots(self, nstates, targets=None, left=True, doubles=True):
        """Lowest CC2 roots (or, with targets, the roots closest to the given singles vectors): omega, right (r1, r2)
        and left (l1, l2) vectors with <L|R> = 1; with left=False only omega and r1 (the same bits; no left solve and
        no doubles kept: doubles(r1, omega) gives r2, again the same bits); with doubles=False the roots keep no
        r2 (the same bits otherwise; the triples correction makes it again at the CC2 amplitudes). With
        Numerics.cc3.cc2_route 'folded' (the folded CC2 Lagrangian's roots) the roots keep omega, r1 and l1 only, l1
        normalized with the doubles' part of <L|R> summed per tile (CC2Fold.pair_overlap): no doubles vector is held.

        The fold moves states by eV and reorders them relative to A_11, so the roots are located on the folded
        operator itself: an interpolated folded Davidson (Solvers.folded_davidson, the cc3 section's folded_nodes nodes
        between folded_range_low x the lowest orbital-energy gap and the nsolve-th gap, below folded_pole_margin x the
        lowest doubles pole) gives the nstates + root_buffer lowest fixed points of the model. Without targets the lowest of them are finished exactly
        (_root), each apart from the roots found before it, until nstates are found and the next model root lies
        above them; the lowest nstates are kept. With targets (one singles vector per wanted root, e.g. full-space
        roots projected on frozen natural virtuals) each target takes the model root of largest singles overlap and
        only those are finished, in the targets' order: the buffer roots, which may sit near a doubles pole or in a
        near-degenerate pair where no finish converges, are never finished. The left roots follow the same way,
        started from the right vectors and paired by w (within the cc3 section's degeneracy: combined by their overlap with
        the right vector)."""
        d = self.space
        num = d.numerics.cc3
        if targets is not None:
            nstates = len(targets)
        nsolve = min(nstates + num.root_buffer, d.d1.size)
        diag = self.diagonal()
        gaps = np.sort(diag)
        # the lowest doubles energy min D2 = 2 min D1
        nodes = chebyshev_nodes(num.folded_range_low * gaps[0],
                                min(gaps[nsolve - 1], num.folded_pole_margin * (2.0 * d.d1.min())), num.folded_nodes)
        # a Davidson started from as many unit vectors as roots can converge to a higher root: twice as many
        guess = [np.eye(1, diag.size, int(i)).ravel() for i in np.argsort(diag)[:2 * nsolve]]
        model = folded_davidson(self._fold_images(nodes, 'right'), nodes, diag, guess, nsolve, d.numerics)
        found = []
        if targets is not None:
            free = list(model)
            for t in targets:
                w, x = max(free, key=lambda m: overlap(np.ravel(t), m[1]))
                free = [m for m in free if m[1] is not x]
                root = self._root('right', w, x, [r.ravel() / np.linalg.norm(r) for _, r in found])
                if root is not None:
                    found.append(root)
        else:
            for w, x in model:
                # the model roots come in increasing w: once nstates are exact, stop at the first model root above
                # all of them (the buffer roots above are only there so that no lower root is missed, and may sit
                # near a doubles pole where no finish converges); a model root at or below one found keeps being
                # finished, since that one may be a higher root an earlier finish slid onto
                if len(found) >= nstates and w > max(c[0] for c in found) + num.degeneracy:
                    break
                # deflated: a start below which the follow could slide onto a found root keeps apart from them
                root = self._root('right', w, x, [r.ravel() / np.linalg.norm(r) for _, r in found])
                if root is None:
                    continue
                w, r1 = root
                if self._new(r1, found):
                    found.append((w, r1))
            found = sorted(found, key=lambda c: c[0])[:nstates]
        if len(found) < nstates:
            flag('ee_cc3_roots_missing', f'CC2 {d.spin}: {len(found)} distinct roots found of the {nstates} asked '
                 'for; the rows hold the roots found', EECC3NotConverged)
        if not left:
            for n, (w, r1) in enumerate(found):
                d.log(f'CC2 {d.spin} root {n}: {w:.10f}')
            d.release_cc2_kernel()
            return [dict(omega=w, r1=r1) for w, r1 in found]
        lmodel = folded_davidson(self._fold_images(nodes, 'left'), nodes, diag, [r.ravel() for _, r in found] + guess,
                                 nsolve, d.numerics)
        roots = []
        for n, (w, r1) in enumerate(found):
            near = [y for wl, y in lmodel if abs(wl - w) < num.degeneracy]
            if not near:
                near = [min(lmodel, key=lambda c: abs(c[0] - w))[1]]
            start = sum(y * np.vdot(y, r1.ravel()) for y in near)
            # a left finish past the pole (flagged) keeps its start
            wl, l1 = self._root('left', w, start, []) or (w, start.reshape(d.d1.shape))
            if abs(wl - w) > num.cc2_residual_tol:
                flag('ee_cc3_left_right_unpaired', f'CC2 {d.spin}: left root {wl:.10f} does not pair with right '
                     f'{w:.10f}; the right frequency is kept', EECC3NotConverged)
            if num.cc2_route == 'folded':
                # singles only: <L|R> with the doubles' part summed per tile, no doubles vector kept
                norm = d.dot((l1, None), (r1, None)) + self.pair_overlap(l1, w, r1, w)
                roots.append(dict(omega=w, r1=r1, l1=l1 / norm))
                d.log(f'CC2 {d.spin} root {n}: {w:.10f}')
                continue
            r2, l2 = self.doubles(r1, w), self.left(l1, w)[1]
            norm = d.dot((l1, l2), (r1, r2))
            l1, l2 = l1 / norm, [x / norm for x in l2]
            roots.append(dict(omega=w, r1=r1, r2=r2, l1=l1, l2=l2) if doubles else dict(omega=w, r1=r1, l1=l1, l2=l2))
            r2 = None
            d.log(f'CC2 {d.spin} root {n}: {w:.10f}')
        # the kernel's layouts and ground-state intermediates are not kept past the roots
        d.release_cc2_kernel()
        return roots
