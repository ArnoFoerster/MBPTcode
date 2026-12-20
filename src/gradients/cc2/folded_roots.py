"""CC2 roots of the forces and properties: the ee-cc3 roots refined on the folded singles problem, singles only (no
doubles vector of a root is held; the folded Lagrangian remakes each root's doubles per tile at its omega).

The folded CC2 eigenproblem A_eff(w) x = w x, A_eff(w) = A_11 + A_12 (w - D2)^-1 A_21 (cc2.kernel.CC2Fold.images), is
exact for CC2 at its own w. Each root is refined by fixed-point steps on w (at most cc2_root_max_steps): a Davidson
for the eigenvector of the linear A_eff(w) that follows the previous one, then w <- its Ritz value, until w moves by
less than the cc3 section's cc2_root_residual and the residual norm of the unit vector is below it (right side; the
left side on the transposes, from the left ee-cc3 vector). The right vector is scaled to unit norm over its
unrestricted singles and doubles blocks (the spin-orbital vector, doubles made per tile), so elements linear in one
root's R or L alone carry a fixed scale. The left vector is scaled to the unfolded
<L|R> = 2 l1.r1 + sum over tiles (1/2 l2aa.r2aa + l2ab.r2ab) = 1 (the determinant metric of drivers.ee), its doubles
made per tile and dropped.

A root is flagged 'cc2_near_complex_root' when a residual or the right - left frequency
stays above that tolerance (a complex pair has no real Ritz vector that converges), or the unit <L|R> drops below
CC2_BIORTHOGONAL_MIN. The roots are refined one by one, each from its own ee-cc3 root, so two that end on one state
are flagged 'cc2_roots_coincide'.
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import CC2_BIORTHOGONAL_MIN, CC2_ROOTS_COINCIDE_COS
from src.SingleReference.CC.cc2.kernel import CC2Fold
from src.Solvers.folded_davidson import model_root
from src.gradients.cc2.reference import CC2RootWarning


def _kernel(ref, spin):
    d = ref.driver(spin)
    return CC2Fold(d.hd, ref.eps, ref.no, d.s)


def _refine(fold, side, w, x0, d1, numerics):
    """(w, unit vector, residual) of one folded root, w self-consistent (module docstring): at each w the eigenpair
    of the linear A_eff(w) that follows the previous vector (Solvers.folded_davidson.model_root on the fixed
    operator, preconditioner (w - D1)^-1) to cc2_inner_fraction of the cc3 section's cc2_root_residual, at most
    cc2_root_max_steps steps."""
    c = numerics.cc3
    tol, diis_dir = c.cc2_root_residual, c.diis_dir
    shape = d1.shape
    diag = d1.ravel()

    def op_at(wc):
        def op(v):
            a, f = fold.images(v.reshape(shape), [(wc, 1)], side)
            return (a + f[0]).ravel(), []
        return op
    x, res = x0.ravel(), np.inf
    for _ in range(c.cc2_root_max_steps):
        lam, x, res = model_root(op_at(w), w, x, diag, [], c.cc2_inner_fraction * tol, diis_dir)
        moved = abs(lam - w)
        w = lam
        if moved < tol and res < tol:
            break
    return w, x.reshape(shape), res


def polish(ref, spin, raw):
    """Folded CC2 root dicts of one spin from the ee-cc3 roots `raw` (omega, r1, l1), lowest first: omega, spin, r1,
    l1 (ee-cc3 layout, <L|R> = 1 unfolded), residual, converged, biorthogonal (module docstring)."""
    fold = _kernel(ref, spin)
    tol = ref.numerics.cc3.cc2_root_residual
    d1 = ref.eps[ref.no:][:, None] - ref.eps[:ref.no][None, :]
    out = []
    for r in raw:
        w0 = float(r['omega'])
        wr, x, rr = _refine(fold, 'right', w0, np.asarray(r['r1'], float), d1, ref.numerics)
        wl, y, rl = _refine(fold, 'left', wr, np.asarray(r['l1'], float), d1, ref.numerics)
        x = x / _spin_orbital_norm(fold, x, wr)
        norm = 2.0 * float(np.vdot(y, x)) + fold.pair_overlap(y, wl, x, wr)
        y = y / norm
        overlap = abs(float(np.vdot(y, x))) / (np.linalg.norm(y) * np.linalg.norm(x))
        e = max(rr, rl)
        converged = e < tol and abs(wr - wl) < tol
        if not converged or overlap < CC2_BIORTHOGONAL_MIN:
            flag('cc2_near_complex_root', f'CC2 {spin} root at {wr:.10f} Ha (folded): residual {e:.1e}, right - left '
                 f'{wr - wl:.1e} Ha, unit <L|R> {overlap:.3f}; a near-degenerate (possibly complex) pair, kept',
                 CC2RootWarning)
        out.append(dict(omega=wr, spin=spin, r1=x, l1=y, residual=float(e), converged=bool(converged),
                        biorthogonal=float(overlap)))
    order = np.argsort([x['omega'] for x in out], kind='stable')
    out = [out[k] for k in order]
    _flag_coinciding(out, spin)
    return out


def _spin_orbital_norm(fold, r1, omega):
    """Norm of the whole right vector over its unrestricted blocks (t1a, t1b, t2aa, t2ab, t2bb), r2 = (w - D2)^-1 A_21
    r1 made one occupied tile at a time: sqrt(2 r1.r1 + sum over tiles (2 r2aa.r2aa + r2ab.r2ab)), the beta blocks
    of a closed shell equal to the alpha ones up to the spin sign. The tiles summed in tile order."""
    xp, pr = fold.xp, fold.factors(r1, 'right')
    parts = []
    for t, k0, k1 in fold.mine:
        ra, rb = fold.spin_blocks(*fold.pair(*pr, k0, k1), k0, k1, omega)
        parts.append((t, np.array([2.0 * float(xp.vdot(ra, ra)) + float(xp.vdot(rb, rb))])))
    return float(np.sqrt(2.0 * float(np.vdot(r1, r1)) + fold._sum(parts, (1,))[0]))


def _flag_coinciding(roots, spin):
    """Flag 'cc2_roots_coincide' where two refined roots stand on one state (unit right singles parallel beyond
    CC2_ROOTS_COINCIDE_COS): each root is refined on its own, so two raw roots of a near-degenerate pair can reach one
    fixed point, the list then holding that state twice and missing another; the roots are kept."""
    units = [r['r1'].ravel() / np.linalg.norm(r['r1']) for r in roots]
    for m in range(len(roots)):
        for n in range(m + 1, len(roots)):
            cos = abs(float(np.dot(units[m], units[n])))
            if cos > CC2_ROOTS_COINCIDE_COS:
                flag('cc2_roots_coincide', f"CC2 {spin} roots {m} and {n} (folded) at {roots[m]['omega']:.10f} and "
                     f"{roots[n]['omega']:.10f} Ha: right singles parallel to {cos:.4f}, one state twice and "
                     'another missing; kept (raise cc2_nroots)', CC2RootWarning)
