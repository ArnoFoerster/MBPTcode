"""The self-energy as a sum over M auxiliary poles: no contour, no residues.

Contour deformation reaches the real axis by splitting Sigma^c into an
imaginary-axis integral and a sum over the poles of G that the rotation sweeps
(`GW.contour_deformation`). Every one of those residues needs W at a REAL
frequency, and therefore its own naux^3 inversion of [1 - chi0(omega')]; the
ones beyond the particle-hole gap need an O(N^4) chi0(omega') as well, because
the cosh transform of the imaginary-time susceptibility diverges there.

Modelling W itself by M common poles removes the split instead of accelerating
it,

    Wt_pq,qp(z) ~= sum_m A^pq_m [1/(z - Om_m) - 1/(z + Om_m)] ,

which, put into the frequency convolution, integrates in closed form to

    Sigma^c_pp(omega) = sum_{i,m} A^pi_m / (omega - eps_i + Om_m)
                      + sum_{a,m} A^pa_m / (omega - eps_a - Om_m) .

The omega dependence is then analytic: no argument of W depends on omega, so
the screening is never evaluated off the imaginary axis, the bracketed root search
costs nothing after the fit, and there is no residue SET whose membership can
change along a nuclear coordinate.

What the fit consumes is exactly `GW.contour_deformation.screening_contraction`'s
wc[k, q] = Bp[:,q]^T [W(i.nu_k) - I] Bp[:,q], which the integral term already
builds, so it costs no screening evaluation of its own. With the Om_m FROZEN
after `fit_poles`, A = F^+ wc is a fixed LINEAR map of that data, which is what
makes the adjoint of the whole route that map transposed
(`gradients.gwbse.sum_over_poles_adjoint`).

THE WALL. The pole condition: the denominators stay bounded away from
zero only while |eps_q - omega| < Om_1, the lowest true neutral excitation, for
which the dRPA guarantees the particle-hole gap E_g as a lower bound. Inside
it the self-energy sees the pole distribution of W through a smooth functional
and M poles reproduce it. Beyond it one excitation is resonant, the individual
Om_m matter rather than their envelope, and no M converges -- the error scatters
with M rather than falling. `compressible` is that condition, on E_g and on the
poles the contour would sweep, and it is what makes a number here believable:
a core or inner-valence state fails it permanently, as it does for the Laplace
residue route, and a fitted pole set that has crowded onto the evaluation point
fails `pole_clearance` instead.
"""

import numpy as np
import scipy.linalg
import scipy.sparse.linalg

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (QP_ROOT_TOL, QP_SUBSPACE_DENSE_MAX,
                                         QP_SUBSPACE_GMRES_MAXITER,
                                         QP_SUBSPACE_GMRES_RESTART,
                                         QP_SUBSPACE_GMRES_RTOL,
                                         QP_SUBSPACE_POLE_CHUNK,
                                         QP_SUBSPACE_MAX_ITER, QP_SUBSPACE_TOL,
                                         SOP_CLEARANCE_MIN, SOP_FIT_RCOND,
                                         SOP_FIT_STRIDE, SOP_GROUP_MERGE_STEP,
                                         SOP_N_POLES, SOP_POLE_MERGE_TOL)
from src.SingleReference.GW.real_screening import residue_set
from src.Base.orbital_spaces import ov_energies
from src.Base.numerics.numerics import numerics_or_default
from src.Base.utils.linear_algebra.krylov import root_driven_solve
from src.Base.utils.parallel.mpi_grid import (contiguous_block, current_comm,
                                              lockstep, reduce_sum)
from src.Solvers.qp_equation import (solve_qp_equation_poles,
                                     solve_qp_hamiltonian)


def initial_poles(n_poles, gap, e_max):
    """Log-spaced starting poles on [gap, e_max], the naive common-pole set.

    Log spacing rather than linear because W varies on the scale of the gap at
    the bottom of the range and on the scale of the whole particle-hole
    spectrum at the top.
    """
    if not 0.0 < gap < e_max:
        raise ValueError(f'poles need 0 < gap < e_max, got {gap} and {e_max}')
    return np.logspace(np.log10(gap), np.log10(e_max), int(n_poles))


def pole_basis(nu_points, poles):
    """F[k, m] = 1/(i.nu_k - Om_m) - 1/(i.nu_k + Om_m), which is REAL.

    The two terms of the model combine to 2 Om/((i.nu)^2 - Om^2) =
    -2 Om/(nu^2 + Om^2): the model is even in z and the fit is real arithmetic
    throughout, which is why no complex least squares appears anywhere here.
    """
    nu = np.asarray(nu_points, float)[:, None]
    om = np.asarray(poles, float)[None, :]
    return -2.0 * om / (nu ** 2 + om ** 2)


def pole_pseudoinverse(nu_points, poles, rcond=SOP_FIT_RCOND):
    """F^+, the fixed linear map from imaginary-axis data to amplitudes.

    The forward fit and its adjoint must be the SAME operator or the gradient
    is the derivative of a slightly different function; both go through here so
    that a truncation of the least-squares spectrum cannot differ between them.
    """
    return np.linalg.pinv(pole_basis(nu_points, poles), rcond=rcond)


def pole_amplitudes(wc, poles, nu_points, rcond=SOP_FIT_RCOND):
    """A[m, q] = F^+ wc[:, q], one solve per orbital.

    The columns are independent and share F, so this is one factorization and
    a matrix product -- the linearity that makes the derivative a transpose.
    """
    return pole_pseudoinverse(nu_points, poles, rcond) @ np.asarray(wc, float)


class VectorFitFallback(RuntimeWarning):
    """The vector-fitting least squares fell back to another LAPACK driver."""


class SubspaceGMRESShort(RuntimeWarning):
    """A large group's GMRES on (1 - J) x = rhs stopped above its tolerance;
    its last iterate is kept."""


def _vector_fit_lstsq(block, rhs):
    """The vector-fitting least squares, by LAPACK gelsd; by gelss where
    gelsd's SVD does not converge, which it can on finite, well-scaled
    blocks, and by gelsy (pivoted QR, no SVD iteration) if gelss fails too."""
    try:
        return np.linalg.lstsq(block, rhs, rcond=None)[0]
    except np.linalg.LinAlgError as exc:
        failed = exc
    # numpy's rcond=None cut, so a rank-deficient block keeps its rank
    cut = np.finfo(float).eps * max(block.shape)
    for driver, what in (('gelss', 'QR-iteration SVD'), ('gelsy', 'pivoted QR')):
        flag('vector_fit_lstsq_fallback',
             f'vector fitting: the least squares failed on a {block.shape} '
             f'block ({failed}); solved by {driver} ({what}) instead',
             VectorFitFallback, stacklevel=3)
        try:
            return scipy.linalg.lstsq(block, rhs, cond=cut,
                                      lapack_driver=driver)[0]
        except np.linalg.LinAlgError as exc:
            failed = exc
    raise failed


def merge_poles(poles, tol=SOP_POLE_MERGE_TOL):
    """The poles, sorted, with every run of neighbours closer than `tol`
    relative merged into one at the run's mean u = Om^2.

    A run is chained: each pole within tol of the previous one joins it.
    Poles the relocation clips onto a bound, or that come out of a complex
    pair's real part, are identical, and duplicate columns make the pole
    basis singular (SOP_POLE_MERGE_TOL); tol=None returns them sorted.
    """
    om = np.sort(np.asarray(poles, float))
    if tol is None or om.size < 2:
        return om
    runs, run = [], [om[0]]
    for w in om[1:]:
        if w - run[-1] <= tol * run[-1]:
            run.append(w)
        else:
            runs.append(run)
            run = [w]
    runs.append(run)
    return np.array([r[0] if len(r) == 1 else np.sqrt(np.mean(np.square(r)))
                     for r in runs])


def fit_poles(wc, nu_points, poles, n_iter=5, stride=1, bounds=None,
              state=None, merge_tol=SOP_POLE_MERGE_TOL):
    """Relocate the poles by vector fitting, in the variable u = z^2.

    Gustavsen-Semlyen: solve the linear problem for the amplitudes of f and of
    a weight sigma sharing the same poles, then take the new poles as the zeros
    of sigma, the eigenvalues of diag(u_m) - 1 b^T. The model is even in z, so
    everything is done in u = z^2 -- samples at u = -nu^2 < 0, poles at
    u = Om^2 > 0 -- and stays real; a complex-conjugate pair in u would mean the
    fit had left the physical manifold, which the clip to `bounds` prevents.

    The relocation buys about a factor two in M (benzene/cc-pVDZ: M = 8 fitted
    matches M = 16 log-spaced, and M = 12 is within 0.012 meV of the CD value),
    and it is done ONCE, because the poles are then frozen for the gradient.

    Coalesced poles are merged (`merge_poles`) before every pass and after
    the last, so the set returned may hold fewer than len(poles): a pole the
    clip or a complex pair puts on top of another is a duplicate column of
    the least squares, whose rank deficiency would hand the next relocation
    to rounding.

    The amplitudes of f are eliminated before each solve, so the least
    squares has M unknowns whatever the number of columns.

    stride: fit every stride-th column of wc. The poles are common to all
            orbitals, so they need only enough columns to be determined, and
            the least-squares problem grows linearly in the number kept.
    state:  the orbital whose self-energy wc is, named by a refusal.
    merge_tol: `merge_poles`'s tolerance; None keeps every pole.
    """
    wc = np.asarray(wc, float)
    if not np.isfinite(wc).all():
        bad = np.unique(np.argwhere(~np.isfinite(wc))[:, 1])
        raise FloatingPointError(
            f'W_c on the imaginary axis is not finite'
            f'{"" if state is None else f" for orbital {state}"}: columns '
            f'{bad[:10].tolist()}{" ..." if bad.size > 10 else ""} of '
            f'{wc.shape[1]}; no pole model is fitted to it')
    om = np.asarray(poles, float).copy()
    lo, hi = bounds if bounds is not None else (om[0], om[-1])
    u_s = -np.asarray(nu_points, float) ** 2
    f = wc[:, ::max(int(stride), 1)].T
    for _ in range(int(n_iter)):
        if merge_tol is not None:
            om = merge_poles(om, merge_tol)
        n_poles = om.size
        kern = 1.0 / (u_s[:, None] - (om ** 2)[None, :])
        # Column j's rows are K a_j - diag(f_j) K b = f_j. The a_j are free,
        # so the residual is least over them where it is orthogonal to the
        # range of K: with P = 1 - Q Q^T, Q K's left singular vectors above
        # lstsq's rank cut, the weight's b alone solves P diag(f_j) K b =
        # -P f_j over every column, (n_col * nfreq) x M instead of
        # (n_col * nfreq) x (n_col + 1) M. It is the full problem's b where
        # that block has full numerical rank; where the spread between the
        # K and f K columns puts it below the cut, this b is the one of
        # smaller residual. The cut keeps a coalesced pair's null direction
        # out of Q.
        q, sv, _ = np.linalg.svd(kern, full_matrices=False)
        q = q[:, sv > sv[0] * np.finfo(float).eps * max(kern.shape)]
        fk = f[:, :, None] * kern[None]
        fk -= q[None] @ (q.T[None] @ fk)
        pf = f - (f @ q) @ q.T
        b = _vector_fit_lstsq(fk.reshape(-1, n_poles), -pf.reshape(-1))
        zeros = np.linalg.eigvals(np.diag(om ** 2)
                                  - np.ones((n_poles, 1)) @ b[None, :])
        om = np.sqrt(np.sort(np.clip(np.real(zeros), lo ** 2, hi ** 2)))
    return om if merge_tol is None else merge_poles(om, merge_tol)


def denominators(omega, poles, eps, nocc):
    """D[q, m] = omega - eps_q + Om_m for occupied q, - Om_m for virtual q."""
    sign = np.where(np.arange(len(eps)) < nocc, 1.0, -1.0)
    return (omega - np.asarray(eps, float))[:, None] + sign[:, None] * np.asarray(
        poles, float)[None, :]


def pole_clearance(omega, poles, eps, nocc):
    """min |D| / Om_1: how close the model is to a resonance of its own.

    Necessary and NOT sufficient: it passes a carbon 1s at 0.935 that is still
    32 meV out. `compressible` decides; this only catches a model whose poles
    have crowded onto the evaluation point.
    """
    return float(np.abs(denominators(omega, poles, eps, nocc)).min()
                 / np.min(poles))


def compressible(omega, eps, nocc, pair_energies=None):
    """(ok, reach) for the compression condition: is every pole the contour
    sweeps closer to omega than the particle-hole gap?

    THE THRESHOLD IS E_g, NOT THE LOWEST FITTED POLE. Om_1 of the condition is
    the lowest true neutral excitation and the dRPA guarantees Om_1 >= E_g; a
    fitted pole set is free to place its smallest member above the gap, which
    loosens the test where it has to bite -- a state 734 meV out passes at
    0.9936 against its own poles.

    On E_g this is "how many residues lie above the gap", so it needs no
    screening, no fit and no poles, and can be asked before fitting anything.

    Only the SWEPT poles matter: every other orbital reaches the model through a
    denominator bounded away from zero and an amplitude the fit reproduces in
    the aggregate. An amplitude-weighted measure of the self-energy coming from
    |eps_q - omega| >= Om_1 therefore ranks the states BACKWARDS -- frontier
    0.28 to 0.59, carbon 1s 0.015 -- and must not be used. The residue count
    separates them exactly.

    The same wall as `GW.real_screening.LaplaceRealScreening`: a state within
    one gap of the frontier is compressible AND has a cubic residue route,
    and a deeper one has neither.

    reach: the worst swept pole in units of E_g. ok is reach < 1.

    pair_energies: the screening's particle-hole energies when they are not
    the ones (eps, nocc) spans -- both spins of an unrestricted reference,
    whose E_g is the smaller of the two channels' while the swept poles are
    the channel's own.
    """
    limit = float((ov_energies(eps, nocc) if pair_energies is None
                   else np.asarray(pair_energies, float)).min())
    return pole_condition(omega, eps, nocc, limit)


def pole_condition(omega, eps, nocc, limit):
    """(ok, reach) of the pole condition at omega against Om_1 = limit: reach
    is the worst pole the contour sweeps in units of limit, ok is reach < 1."""
    swept = residue_set(eps, nocc, omega)
    reach = max((abs(eps[q] - omega) for q, _ in swept), default=0.0) / limit
    return bool(reach < 1.0), float(reach)


def sigma_sop(omega, amplitudes, poles, eps, nocc, check=True, out=None):
    """Sigma^c_pp(omega) from the pole model -- closed form, no screening call.

    check: warn about the states the compression condition excludes
           (`compressible`) and the near-resonant models `pole_clearance`
           catches. Beyond the wall the error scatters with M rather than
           falling, so a converged-looking value at one M means nothing.
    out: a dict that receives each warned condition by name (refuse inputs,
    warn numerics): 'compression_excluded'
         (the reach, in gaps) and 'resonant' (the clearance), for the
         caller's record; the value returned does not depend on it.

    Read by the tests alone: the closed form the pole-model route and its
    adjoint are gated against.
    """
    if check:
        ok, reach = compressible(omega, eps, nocc)
        if not ok:
            if out is not None:
                out['compression_excluded'] = reach
            flag('sop_compression_excluded',
                f'omega = {omega:.4f} sweeps a pole {reach:.2f} gaps '
                f'away, so the pole condition excludes this state from '
                f'the compression: the individual poles of W matter there and '
                f'no number of them converges. Use the real-axis route.',
                RuntimeWarning, stacklevel=2)
        clear = pole_clearance(omega, poles, eps, nocc)
        if clear < SOP_CLEARANCE_MIN:
            if out is not None:
                out['resonant'] = float(clear)
            flag('sop_resonant',
                f'the pole model is resonant at omega = {omega:.4f}: its '
                f'closest denominator is {clear:.2g} of the lowest auxiliary '
                f'pole.', RuntimeWarning, stacklevel=2)
    return float(np.sum(np.asarray(amplitudes, float).T
                        / denominators(omega, poles, eps, nocc)))


def sigma_sop_slope(omega, amplitudes, poles, eps, nocc):
    """dSigma^c_pp/domega at fixed (eps, A) -- the closed form that sets Z.

    Contour deformation pays a W build and a solve per residue for this; here
    it is the same sum with squared denominators.

    Read by the tests alone, beside `sigma_sop`.
    """
    return -float(np.sum(np.asarray(amplitudes, float).T
                         / denominators(omega, poles, eps, nocc) ** 2))


def qp_energy_sop(p, amplitudes, poles, eps, nocc, xc_correction=0.0,
                  tol=QP_ROOT_TOL, follow=None, branch=None):
    """(eps^QP_p, Z_p) from w = eps_p + <Sigma_x - v_xc> + Sigma^c(w).

    The model's Sigma^c is a sum of known poles (`pole_denominators`), so
    every root is bracketed between neighbouring poles and the one of largest
    Z is the quasiparticle (`Solvers.qp_equation.solve_qp_equation_poles`):
    no seed, the same rule at every geometry, intervals no bound lets beat the
    best Z skipped. follow: a walk's previous root and the labels of its
    poles, (w, (lo, hi)), followed between the same two poles whatever its
    weight (`find_qp_root`); branch: a dict that receives the labels of the
    root kept and its branch (`solve_qp_equation_poles`). A label is a
    pole's index in amplitudes.T.ravel(): orbital s and pole m of the model
    are s * n_poles + m. What can still fail is the compression condition, which
    `pole_clearance` reports and which no root search repairs.
    """
    num = np.asarray(amplitudes, float).T.ravel()
    pol = pole_denominators(poles, eps, nocc).ravel()
    return solve_qp_equation_poles(num, pol, float(eps[p] + xc_correction),
                                   tol=tol, label=f'orbital {p}',
                                   follow=follow, out=branch)


def sop_from_wc(wc, nu_points, eps, nocc, n_poles=SOP_N_POLES, relocate=True,
                stride=SOP_FIT_STRIDE, e_max=None, pair_energies=None,
                state=None):
    """(poles, amplitudes) for one state, from its imaginary-axis data.

    The one entry point a caller needs: the poles are fitted here and are then
    the frozen object a gradient differentiates through. pair_energies: the
    screening's particle-hole energies, which bound the poles, when they are
    not the ones (eps, nocc) spans -- see `compressible`. state: the orbital,
    named if its wc is refused.
    """
    d = (ov_energies(eps, nocc) if pair_energies is None
         else np.asarray(pair_energies, float))
    gap, top = float(d.min()), float(e_max if e_max is not None else d.max())
    poles = initial_poles(n_poles, gap, top)
    if relocate:
        poles = fit_poles(wc, nu_points, poles, stride=stride,
                          bounds=(gap, top), state=state)
    return poles, pole_amplitudes(wc, poles, nu_points)


def pole_basis_condition(nu_points, poles):
    """The condition number of `pole_basis`: how far the amplitudes' fit
    F^+ amplifies its data's rounding."""
    sv = np.linalg.svd(pole_basis(nu_points, poles), compute_uv=False)
    return float(sv[0] / sv[-1])


def group_poles(wcs, nu_points, eps, nocc, numerics=None):
    """One set of poles for a group of orbitals, from every element of its
    contraction, {(a, b): wc_ab (nfreq, norb)} for a <= b over the members.
    numerics: the run's `Numerics`, whose `qp` section gives the start's
    pole count (default where None).

    THE FIT DOES NOT DEPEND ON HOW THE GROUP'S ORBITALS ROTATE INTO EACH
    OTHER. Under a rotation U of the members W -> U W U^T, which maps the
    elements wc_aa and sqrt(2) wc_ab (a < b) orthogonally into each other, so
    one vector fit of those columns stacked (`fit_poles`, whose least squares
    an orthogonal map of its columns leaves unchanged) has the same poles in
    every basis; so do its start, the log-spaced `initial_poles` on the
    particle-hole energies, and its bound. Every element is fitted, so a pole
    one member's self-energy needs is kept, which a fit to the trace can
    cancel against another member's. While the basis of the poles found is
    worse conditioned than the start's (`pole_basis_condition`), the merge
    tolerance grows by SOP_GROUP_MERGE_STEP and the coarser set is fitted
    again: poles a few percent apart are not resolved on the frequency grid,
    and on them the amplitudes' pseudoinverse truncates by rounding.

    The members' diagonal elements alone, or a start or bound taken from
    each member's own fit, are basis dependent: a group of near-degenerate
    orbitals then gets other poles from every mean field that hands it over
    in another rotation (benzaldehyde [18, 19, 20]: a Newton converged, or
    not at all, by run; formaldehyde's crossing pair: 0.38 meV).
    """
    qp = numerics_or_default(numerics).qp
    d = ov_energies(eps, nocc)
    bounds = (float(d.min()), float(d.max()))
    start = initial_poles(qp.n_poles, *bounds)
    bar = pole_basis_condition(nu_points, start)
    columns = np.hstack([np.asarray(w, float) * (1.0 if a == b else np.sqrt(2.0))
                         for (a, b), w in sorted(wcs.items()) if a <= b])
    poles = fit_poles(columns, nu_points, start, bounds=bounds)
    tol = SOP_POLE_MERGE_TOL
    while poles.size > 1 and pole_basis_condition(nu_points, poles) > bar:
        tol *= SOP_GROUP_MERGE_STEP
        poles = fit_poles(columns, nu_points, merge_poles(poles, tol),
                          bounds=bounds)
    return poles


def pole_denominators(poles, eps, nocc):
    """d[s, m], where each auxiliary pole of Sigma^c sits on the real axis:
    eps_s - Om_m for occupied s, eps_s + Om_m for virtual s, so that
    Sigma^c(omega) = sum_sm A_sm / (omega - d_sm)."""
    sign = np.where(np.arange(len(eps)) < nocc, 1.0, -1.0)
    return (np.asarray(eps, float)[:, None]
            - sign[:, None] * np.asarray(poles, float)[None, :])


def subspace_residues(wc, poles, nu_points):
    """A[x, a, b], x = (s, m) s-major, of a subspace on ONE set of poles.

    wc: {(a, b): wc_ab} for a <= b positions in the subspace, each (nfreq,
    norb), B_a^T [W(i.nu) - I] B_b column by column. The amplitudes are the
    fixed linear map F^+ of every element, so A is the pole model of the
    subspace's Sigma^c as an operator: rotating the orbitals rotates A.
    """
    n = 1 + max(b for _, b in wc)
    pinv = pole_pseudoinverse(nu_points, poles)
    first = next(iter(wc.values()))
    out = np.zeros((first.shape[1] * len(poles), n, n))
    for (a, b), w in wc.items():
        amp = (pinv @ np.asarray(w, float)).T.ravel()
        out[:, a, b] = amp
        out[:, b, a] = amp
    return out


def _resolvent_terms(h, amp, d):
    """(e, U, r, U^T A U) of H: its eigenpairs, r[x, k] = 1/(e_k - d_x) and
    the residues in its eigenbasis."""
    e, u = np.linalg.eigh(h)
    r = 1.0 / (e[None, :] - np.asarray(d, float).ravel()[:, None])
    return e, u, r, u.T @ amp @ u


def subspace_self_energy_jacobian(r, at):
    """J[(k, l), (a, b)], the derivative of Sigma^c[H] on H in H's eigenbasis,
    from dR_x = -R_x dH R_x: delta_ak T1[k, l, b] + delta_bl T2[k, l, a] with
    T1 = -1/2 sum_x r_xk r_xb A_x,bl and T2 = -1/2 sum_x A_x,ka r_xa r_xl."""
    n = r.shape[1]
    t1 = -0.5 * np.einsum('xk,xb,xbl->klb', r, r, at)
    t2 = -0.5 * np.einsum('xka,xa,xl->kla', at, r, r)
    jac = np.zeros((n, n, n, n))
    for k in range(n):
        jac[k, :, k, :] += t1[k]
    for l in range(n):
        jac[:, l, :, l] += t2[:, l, :]
    return jac.reshape(n * n, n * n)


class PoleSlice:
    """The rank's share of a group's poles x in H's eigenbasis: r[x, k] =
    1/(e_k - d_x) and the residues A_x there, kept as one array of
    (X / ranks, n, n) so a large group holds no n^4 Jacobian and no
    all-pole temporary. `reduce` sums a partial over the ranks.

    The eigenpairs are rank 0's on every rank (`lockstep`): each rank's share
    is taken in that one eigenbasis, so the reduced partials are partials of
    one H. A group is near-degenerate by construction, and a degenerate pair's
    eigenvectors are any rotation of the pair, so two ranks' own eigh of the
    same H need not agree."""

    def __init__(self, h, amp, d, comm):
        self.comm = comm
        size = 1 if comm is None else comm.Get_size()
        rank = 0 if comm is None else comm.Get_rank()
        lo, hi = contiguous_block(len(amp), rank, size)
        e, u = np.linalg.eigh(h)
        self.e, self.u = lockstep((e, u), comm)
        u = self.u
        d = np.asarray(d, float).ravel()[lo:hi]
        self.r = 1.0 / (self.e[None, :] - d[:, None])
        self.at = np.empty((hi - lo,) + amp.shape[1:])
        for a in range(0, hi - lo, QP_SUBSPACE_POLE_CHUNK):
            part = slice(a, min(a + QP_SUBSPACE_POLE_CHUNK, hi - lo))
            self.at[part] = u.T @ amp[lo:hi][part] @ u

    def reduce(self, a):
        return reduce_sum(a, self.comm)

    def sigma(self):
        """Sigma^c[H] in H's eigenbasis."""
        g = 0.5 * (np.einsum('xkl,xk->kl', self.at, self.r)
                   + np.einsum('xkl,xl->kl', self.at, self.r))
        return self.reduce(g)

    def apply(self, v, transpose=False):
        """J v (or J^T v) for an n x n matrix v, J the derivative of Sigma^c[H]
        on H (`subspace_self_energy_jacobian`), as batched products."""
        out = np.zeros_like(v)
        for a in range(0, len(self.r), QP_SUBSPACE_POLE_CHUNK):
            part = slice(a, a + QP_SUBSPACE_POLE_CHUNK)
            r, at = self.r[part], self.at[part]
            if transpose:
                t1, t2 = v @ at, at @ v
                out -= 0.5 * np.einsum('xk,xkb,xb->kb', r, t1, r)
                out -= 0.5 * np.einsum('xa,xal,xl->al', r, t2, r)
            else:
                t1 = (v[None] * r[:, None, :]) @ at
                t2 = (at * r[:, None, :]) @ v
                out -= 0.5 * np.einsum('xk,xkl->kl', r, t1)
                out -= 0.5 * np.einsum('xkl,xl->kl', t2, r)
        return self.reduce(out)

    def solve(self, rhs, transpose=False):
        """(1 - J) x = rhs (or (1 - J^T) x = rhs) by GMRES on the operator,
        root-driven (`krylov.root_driven_solve`): rank 0 iterates on its rhs
        and every rank applies its vectors, so the ranks' iteration counts
        pair and every rank holds rank 0's x. A GMRES that stops above its
        tolerance keeps its last iterate and is flagged
        ('qp_subspace_gmres_not_converged'), on every rank alike."""
        n = len(rhs)
        rhs = np.asarray(rhs, float).ravel()

        def apply(x):
            v = x.reshape(n, n)
            return (v - self.apply(v, transpose)).reshape(-1, 1)

        def gmres(act):
            op = scipy.sparse.linalg.LinearOperator(
                (n * n, n * n), matvec=lambda x: act(x).ravel(), dtype=float)
            return scipy.sparse.linalg.gmres(
                op, rhs, rtol=QP_SUBSPACE_GMRES_RTOL, atol=0.0,
                restart=QP_SUBSPACE_GMRES_RESTART,
                maxiter=QP_SUBSPACE_GMRES_MAXITER)

        x, info = root_driven_solve(gmres, apply, rows=n * n, comm=self.comm)
        if info != 0:
            flag('qp_subspace_gmres_not_converged',
                 f'the subspace Newton equation (1 - J) x = rhs of a group of '
                 f'{n} orbitals stopped above its GMRES tolerance (info '
                 f'{info}); the last iterate is kept', SubspaceGMRESShort)
        return np.asarray(x, float).reshape(n, n)


def large_group(n):
    return n > QP_SUBSPACE_DENSE_MAX


def lockstep_group(comm, *arrays):
    """Rank 0's copies of a large group's replicated inputs (`lockstep`,
    checked): the residues, written in place where they are a C-ordered float
    array, the rest as float copies. A one-ulp difference in H between ranks
    can rotate a degenerate pair differently on each."""
    out = [np.ascontiguousarray(a, float) if np.ndim(a) == 3
           else np.array(a, float) for a in arrays]
    return lockstep(tuple(out), comm, check=True)


def subspace_hamiltonian(e0, amp, d, seed, tol=QP_SUBSPACE_TOL,
                         max_iter=QP_SUBSPACE_MAX_ITER):
    """(H, iterations, converged): the quasiparticle Hamiltonian of one
    subspace at self-consistency,

        H = e0 + 1/2 sum_x [(H - d_x)^-1 A_x + A_x (H - d_x)^-1] ,

    e0 = F + Sigma_x - v_xc on the subspace (with Sigma^env in a continuum),
    A the residues on the subspace's common poles (`subspace_residues`), d
    their positions (`pole_denominators`). In H's eigenbasis element kl is
    [Sigma^c_kl(e_k) + Sigma^c_kl(e_l)] / 2: the symmetrized quasiparticle
    self-consistent form (Faleev, van Schilfgaarde and Kotani, Phys. Rev. B
    70, 126406 (2004), Eq. (2)) restricted to the subspace, on the G0W0
    self-energy. Every term is an operator on the subspace and Sigma^c is
    taken at the eigenvalues, never at an orbital's own root, so U^T H U is
    the H of the rotated basis U: the eigenvalues do not depend on how the
    orbitals of a near-degenerate group rotate into each other. A subspace
    of one orbital is the diagonal equation w = e0 + Sigma^c(w).

    Solved by Newton from `seed` (`Solvers.qp_equation.solve_qp_hamiltonian`),
    (1 - J) dH = e0 + Sigma^c[H] - H with J the derivative of Sigma^c[H]
    (`subspace_self_energy_jacobian`).
    """
    e0 = np.asarray(e0, float)
    n = len(e0)

    if large_group(n):
        # rank 0's inputs, H and residual at every step: each rank's share
        # of the poles is a share of one H, and the stop is one decision
        comm = current_comm()
        e0, amp, d, seed = lockstep_group(comm, e0, amp, d, seed)

        def newton_step(h):
            poles = PoleSlice(h, amp, d, comm)
            res = poles.u.T @ e0 @ poles.u + poles.sigma() - np.diag(poles.e)
            res = 0.5 * (res + res.T)
            step = poles.solve(res)
            h = h + poles.u @ (0.5 * (step + step.T)) @ poles.u.T
            h, size = lockstep((0.5 * (h + h.T), np.array([np.abs(res).max()])),
                               comm, check=True)
            return h, float(size[0])

        return solve_qp_hamiltonian(newton_step, seed, tol=tol,
                                    max_iter=max_iter)

    def newton_step(h):
        e, u, r, at = _resolvent_terms(h, amp, d)
        g = 0.5 * (np.einsum('xkl,xk->kl', at, r)
                   + np.einsum('xkl,xl->kl', at, r))
        res = u.T @ e0 @ u + g - np.diag(e)
        res = 0.5 * (res + res.T)
        jac = subspace_self_energy_jacobian(r, at)
        step = np.linalg.solve(np.eye(n * n) - jac, res.ravel()).reshape(n, n)
        h = h + u @ (0.5 * (step + step.T)) @ u.T
        return 0.5 * (h + h.T), float(np.abs(res).max())

    return solve_qp_hamiltonian(newton_step, seed, tol=tol, max_iter=max_iter)


def subspace_pole_strengths(h, amp, d):
    """Z_k = [1 - <k| dSigma^c/domega (e_k) |k>]^-1 for each eigenvector k of
    the subspace's H: a quasiparticle when it lies in (0, 1]."""
    if large_group(len(h)):
        comm = current_comm()
        h, amp, d = lockstep_group(comm, h, amp, d)
        poles = PoleSlice(h, amp, d, comm)
        slope = poles.reduce(-np.einsum('xkk,xk->k', poles.at, poles.r ** 2))
        return lockstep(1.0 / (1.0 - slope), comm, check=True)
    _, _, r, at = _resolvent_terms(h, amp, d)
    slope = -np.einsum('xkk,xk->k', at, r ** 2)
    return 1.0 / (1.0 - slope)
