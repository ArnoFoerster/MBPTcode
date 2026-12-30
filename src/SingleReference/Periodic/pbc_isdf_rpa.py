"""THC-RPA correlation energy with k-point sampling.

Consumes the factorization from `pbc_isdf.build_isdf_kpts` and produces the
same number as `pbc_rpa.ri_rpa_ecorr`, by the same formula, with the RI-V
auxiliary basis replaced by the THC one:

    E_c = (1/Nq) sum_q (1/2pi) int dw [ logdet(1 - V^q Pi^q(iw)) + Tr(V^q Pi^q(iw)) ]

WHERE THE CONJUGATIONS GO, since this is the step that silently produces a
plausible wrong number. Writing B^{q,k}_{mu,ia} = X^{k*}_{i mu} X^{k+q}_{a mu}
for the THC factor of an occupied-virtual pair density (i occupied at k, a
virtual at k+q -- pbc_rpa's convention, kept deliberately), the ring
interaction is

    v_{ia,jb} = (ia|bj) = sum_{mu nu} B_{mu,ia} V^q_{mu nu} conj(B_{nu,jb})

-- note the SECOND pair is (bj), not (jb): both pairs in a ring carry transfer
+q, but an ERI needs its two pair densities to carry OPPOSITE momenta, and
(bj) is what reconciles those. Then Tr ln(1 - chi0 v) = Tr ln(1 - V^q Pi^q)
with

    Pi^q_{nu mu}(iw) = (2/Nk) sum_k sum_{ia} conj(B_{nu,ia}) chi_ia(w) B_{mu,ia}

so the conjugate sits on the FIRST index. Pi is Hermitian either way, which is
exactly why getting it backwards would not announce itself.

Three routes to the same Pi, each validating the next, all on the
occupation-weighted transition space of `pbc_occupations` (a gap is its
integer-occupation case):

  * `polarizability_q_frequency` -- the definition, O(Nk N_mu^2 n_pairs) per
    (q, w). No factorization exploited, no time grid, nothing to converge. It
    exists to be right, not to be fast, and it is the reference the other two
    are held to.
  * `polarizability_tau` -- the cubic route. In imaginary time the pair sum
    factorizes into a hole and a particle Green's function at the
    interpolation points and Pi is their elementwise product,
    Pi^q(tau) = sum_k Go^k(tau) * Gv^{k+q}(tau). At a temperature both factors
    are the one Matsubara Green's function, at beta - tau and at tau.
  * `polarizability_tau_all_q_fft` -- the same, with the k-sum done as an FFT
    over the mesh, O(Nk ln Nk) instead of O(Nk^2) for the whole q-set. This is
    the only genuinely new algorithmic step on the consumer side.

The time route at T = 0 (a minimax half-line grid) holds for integer
occupations only; `require_integer_occupation` refuses anything else there
rather than returning a plausible wrong number. A metal takes a bosonic IR
grid at its temperature, with Fermi occupations (`require_fermi_occupation`)
and the Matsubara sum `rpa_grand_potential_matsubara` in place of the integral.

THE STATIC FERMI-SURFACE TERM. Two partly filled states of equal energy (one
state with itself at q = 0, or two degenerate ones) have f_m = f_n, so
`transition_pairs` lists no transition between them, yet
-(f_m - f_n)/(e_m - e_n) tends to -df/de = beta f (2 - f)/2 there: a
contribution to Pi at zero frequency and at no other. The time route with a
temperature contains it, since its Green's functions run over all orbitals. The
frequency route does not. For a gapped system the term vanishes as
e^{-beta gap / 2}.
"""
import hashlib
import json
import os

import numpy as np
from scipy.special import expit

from src.Base.factorization.separable_ri import write_json_atomic
from src.Base.numerical_flags import collecting, flag
from src.Base.numerics.constants import (IR_EPS, PBC_OCCUPATION_THRESHOLD,
                                         PBC_RPA_NFREQ)
from src.Base.pyscf.kpoint_mean_field import only_levels, without_placeholders
from src.Base.utils.grids.grids import gap_scaled_w0, gauss_legendre_grid
from src.Base.utils.grids.matsubara import thermal_e_min
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.SingleReference.Periodic.pbc_integrals import get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_isdf import (InterpolationIncomplete, build_isdf_kpts,
                                                   has_own_inverse,
                                                   isdf_prepare, isdf_vq,
                                                   resolve_grid,
                                                   resolve_npoints)
from src.SingleReference.Periodic.pbc_occupations import (
    fermi_level_from_mf, is_fermi_smearing, is_integer_occupation, levels_of_orbitals,
    split_transition_window, transition_pairs, transition_window)
from src.SingleReference.LinearResponse.space_time import NonPositiveDielectric, dielectric_log_determinant
from src.SingleReference.Periodic.pbc_rpa import (check_reference_filling, fermi_beta_from_mf,
                                                 warn_if_grid_misses_window)
from src.SingleReference.Periodic.pbc_rpa_damping import (kmesh_from_kpts,
                                                         require_inverse_kpts)


def require_integer_occupation(mo_occ, who='THC-RPA'):
    """Refuse a partially occupied or ragged k-point occupation, and return
    the one occupied count.

    The T = 0 routes (the minimax time grid here, `pbc_isdf_gw.sigma_c_diag_thc`)
    use ONE integer `nocc` applied at every k-point for their grid window and
    the HOMO/LUMO split. For a gapped insulator that is exact. For a metal it is
    simply wrong, and, worse, wrong without complaining: measured per-k
    occupied counts are [8, 9, 11] for a Li monolayer (gth-dzvp, 3x3,
    sigma = 0.02) and [3, 4, 4, 6, 4, 6, 6, 8] for bulk BCC Li at 2x2x2, so a
    single count taken from k-point 0 is wrong at every k but one. A metal
    takes the finite-temperature grids instead.

    Why a guard and not a warning: the failure is a CONTINUITY failure across
    a parameter, not a pointwise one. Every pointwise check -- reduction to
    the integer path, a limit at fixed geometry, a consistency relation --
    passes while the answer is wrong, because at ANY single geometry the
    integer split is self-consistent. It shows up only in a physical curve
    (an equation of state jumping when a per-k count steps). Nothing in this
    module's test suite would catch it.
    """
    f = np.asarray(mo_occ, dtype=float)
    if not is_integer_occupation(f):
        raise NotImplementedError(
            f"{who}: fractional occupations detected (a smeared / metallic "
            f"mean field). This module slices occ/virt with a single integer "
            f"nocc at every k-point, which is wrong for a metal and silently "
            f"so. Use the occupation-weighted response "
            f"(src/SingleReference/Periodic/pbc_occupations.py) instead, or "
            f"pass an unsmeared gapped mean field.")
    counts = (f > 1e-8).sum(axis=1)
    if len(np.unique(counts)) > 1:
        raise NotImplementedError(
            f"{who}: the occupied count varies across k-points "
            f"({counts.tolist()}). Occupations are integer, but the band "
            f"filling is not k-independent, so one nocc cannot describe every "
            f"k-point. Same remedy as above.")
    return int(counts[0])


def require_fermi_occupation(mo_energy, mo_occ, beta, mu):
    """Refuse occupations that are not 2 / (1 + e^{beta (eps - mu)}) to within
    PBC_OCCUPATION_THRESHOLD: `green_function_tau_matsubara` holds for no others.

    That covers a beta that is not the smearing's 1/sigma, a mu that is not its
    chemical potential, and Gaussian or Methfessel-Paxton occupations. Integer
    occupations pass when mu lies in the gap and beta times the distance to
    the nearest level is large enough for the Fermi function to be 0 or 2.
    """
    e, f = (np.asarray(x, dtype=float) for x in only_levels(mo_energy, mo_occ))
    fermi = 2.0 * expit(-beta * (e - mu))
    off = np.abs(f - fermi)
    if not off.max() <= PBC_OCCUPATION_THRESHOLD:
        i = np.unravel_index(np.argmax(off), off.shape)
        raise ValueError(
            f"the occupations are not the Fermi function of beta = {beta:g} and "
            f"mu = {mu:.6f}: the state at {e[i]:.6f} has {f[i]:.6f}, the Fermi "
            f"function gives {fermi[i]:.6f}. Take beta from "
            f"`matsubara.beta_from_mf` and mu from "
            f"`pbc_occupations.fermi_level_from_mf`. Integer occupations need "
            f"mu in the gap and a beta large against the inverse gap, or the "
            f"T = 0 route (beta=None).")


def chemical_potential_from_mf(mf, beta=None):
    """mu for the occupations of `mf`: solved for with Fermi smearing
    (`fermi_level_from_mf`), else `chemical_potential`, which is midgap for a gap.

    With `beta` the occupations must be the Fermi function of beta and that mu
    (`require_fermi_occupation`). Those of a gapped system are 0 and 2 under any
    narrow smearing and pass; a metal with another smearing is refused.
    """
    mf = without_placeholders(mf)
    e, f = np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)
    fermi = is_fermi_smearing(mf)
    mu = fermi_level_from_mf(mf) if fermi else None
    if mu is None:
        mu = chemical_potential(e, f)
    if beta is None:
        return mu
    try:
        require_fermi_occupation(e, f, beta, mu)
    except ValueError as exc:
        if fermi:
            raise
        raise ValueError(
            f"the occupations come from smearing_method={mf.smearing_method!r} and "
            f"are not the Fermi function of beta = {beta:g} at mu = {mu:.6f}. For "
            f"a metal rerun the mean field with method='fermi' and sigma = "
            f"1/beta. For a gapped system take a beta that is large against the "
            f"inverse gap, or the T = 0 route.") from exc
    return mu


def polarizability_tau(Go, Gv, kplus, q):
    """Pi^q(i.tau) = sum_k Go^k * Gv^{k+q}, elementwise. Direct O(Nk) k-sum."""
    return sum(Go[k] * Gv[kplus[q, k]] for k in range(len(Go)))


def polarizability_tau_all_q_fft(Go, Gv, kmesh):
    """All q at once via the lattice transform, shape (nkpts, npts, npts).

    The k-sum sum_k Go^k * Gv^{k+q} is a correlation over the mesh, so

        sum_k Go_k * Gv_{k+q} = (1/Nk) FFT_m->q [ Go_{-m} * Gv_m ]

    with Go_m the transform of Go_k. Requires the k-points in
    `cell.make_kpts(kmesh)` order, i.e. C-order over the mesh triple.
    """
    kmesh = tuple(int(n) for n in kmesh)
    nk = int(np.prod(kmesh))
    if len(Go) != nk:
        raise ValueError(f"{len(Go)} k-points for kmesh {kmesh} (expected {nk}) "
                         "-- the FFT route needs the full regular mesh in "
                         "make_kpts order.")
    shape = kmesh + Go.shape[1:]
    axes = (0, 1, 2)
    Go_m = np.fft.ifftn(Go.reshape(shape), axes=axes) * nk
    Gv_m = np.fft.ifftn(Gv.reshape(shape), axes=axes) * nk
    neg = np.ix_(*[(-np.arange(n)) % n for n in kmesh])
    h = Go_m[neg] * Gv_m
    return (np.fft.fftn(h, axes=axes) / nk).reshape(nk, *Go.shape[1:])


def rpa_ecorr_from_pi(Pi_all_q, V, omega_weights, flags=None):
    """E_c = (1/Nq) sum_q (1/2pi) int dw [logdet(1 - V^q Pi^q) + Tr(V^q Pi^q)].

    Pi_all_q[q] is (nfreq, npts, npts). Returns (E_c, per-q contributions).
    flags: a dict that receives the numerical flags (`ecorr_q_from_pi`).
    """
    nq = len(V)
    per_q = np.array([ecorr_q_from_pi(Pi_all_q[q], V[q], omega_weights, q=q,
                                      flags=flags)
                      for q in range(nq)])
    return per_q.sum() / nq, per_q


def ecorr_q_from_pi(Pi_block, Vq, weights_block, q=0, flags=None):
    """The (q, omega-block) contribution to E_c, unnormalized by 1/Nq.

    Pulled out of `rpa_ecorr_from_pi` so the streaming route can call it on a
    BLOCK of frequencies and then discard them; the all-q function is a thin
    loop over this. A det(1 - V Pi) that is not positive is warned and
    flagged, not refused (`space_time.dielectric_log_determinant`; w counts within the
    block).
    """
    acc = 0.0
    for w, f in enumerate(rpa_integrand(Pi_block, Vq, q=q, flags=flags)):
        acc += weights_block[w] * f
    return acc / (2.0 * np.pi)


def rpa_integrand(Pi_block, Vq, q=0, flags=None):
    """F^q(i.omega) = logdet(1 - V^q Pi^q) + Tr(V^q Pi^q) at every frequency of
    the block, shape (nfreq,)."""
    eye = np.eye(Vq.shape[0])
    F = np.empty(len(Pi_block))
    for w, Pi in enumerate(Pi_block):
        M = Vq @ Pi
        logdet = dielectric_log_determinant(eye - M, (int(q), int(w)), flags)
        F[w] = logdet.real + np.trace(M).real
    return F


class MatsubaraFitInaccurate(RuntimeWarning):
    """The IR basis does not reproduce the dRPA integrand it was fitted to."""


def rpa_grand_potential_matsubara(Pi_all_q, V, grid, flags=None):
    """The dRPA correlation part of the grand potential at the temperature of
    `grid` (a bosonic `TimeFrequencyGrid.ir`), per cell:

        (1/Nq) sum_q (1/beta) [ F^q(0)/2 + sum_{n>0} F^q(i.nu_n) ],

    F from `rpa_integrand`, the static term with half the weight of the others.
    F is even in nu, so the bracket is half the sum over all n, and
    (1/beta) sum_n F(i.nu_n) = F(tau = 0). F is sampled at the sparse
    frequencies of the grid, fitted to the IR basis and evaluated at tau = 0; the
    1/beta in `grid.omega_weights` belongs to a sum over ALL n and is no
    quadrature weight on those frequencies.

    The spectrum of F reaches the largest RPA excitation energy, which lies
    above the largest transition, and `grid` must cover it (`rpa_spectral_bound`):
    a range that is too short gives a wrong energy at a small fit residual.

    Taken at the chemical potential of the mean field. To first order in the
    correlation the grand potential at fixed mu and the free energy at fixed
    electron number change by the same amount, so this number is added to
    the mean field's free energy (pyscf's `e_free`), not to its energy
    `e_tot` or to the extrapolation `e_zero`. For a gapped system it tends
    to the T = 0 correlation energy as e^{-beta gap / 2}.

    Returns (value, per-q contributions, relative residual of the fit).
    """
    basis, n, beta = (grid.meta[k] for k in ('basis', 'n_matsubara', 'beta'))
    F = np.array([rpa_integrand(Pi_all_q[q], V[q], q=q, flags=flags)
                  for q in range(len(V))])                      # (nq, nfreq)
    c = basis.fit_matsubara(n, F.T)                             # (L, nq)
    off = np.abs(basis.evaluate_matsubara(c.T, n) - F).max()
    residual = float(off / max(np.abs(F).max(), 1e-300))
    if not residual < 1e3 * IR_EPS:
        flag('matsubara_fit_inaccurate',
             f"the IR basis reproduces the dRPA integrand to {residual:.1e} of "
             f"its largest value, against {IR_EPS:.0e} for the basis itself; "
             f"the energy carries an error of that order or larger.",
             MatsubaraFitInaccurate, stacklevel=2)
        if flags is not None:
            flags['matsubara_fit_inaccurate'] = residual
    # 2/beta: uhat integrates over x in [-1, 1], not over tau (`fit_matsubara`)
    per_q = 0.5 * (2.0 / beta) * (basis.u_at([-1.0])[:, 0] @ c)
    return per_q.sum() / len(V), per_q, residual


def rpa_spectral_bound(Pi_high, V, nu, e_max):
    """An upper bound of the RPA excitation energies of all q, from Pi^q at ONE
    frequency nu (Pi_high[q], shape (npts, npts)) and the largest transition energy.

    The squared excitation energies are the eigenvalues of D^2 + K, D the
    transition energies and K the positive coupling, so they are at most
    e_max^2 + max K. The nonzero eigenvalues of K are those of V M with M the
    first moment of Pi, sum_t 2 D_t w_t (...), and since
    1/(nu^2 + D^2) >= 1/(nu^2 + e_max^2), M <= -(nu^2 + e_max^2) Pi(i.nu). The
    bound is tight for nu well above e_max.
    """
    top = max(np.linalg.eigvals(-Vq @ P).real.max() for P, Vq in zip(Pi_high, V))
    return float(np.sqrt(e_max ** 2 + (nu ** 2 + e_max ** 2) * max(top, 0.0)))


# the flags that making a transfer can raise, and the class each warns with when it comes from a file
TRANSFER_FLAGS = {'nonpositive_det': NonPositiveDielectric, 'pbc_isdf_points_incomplete': InterpolationIncomplete}


def _checkpoint_path(checkpoint_dir, q):
    return os.path.join(checkpoint_dir, f'ec_q{int(q):04d}.json')


def _read_checkpoint(checkpoint_dir, q):
    """The per-q record, or None if absent. A CORRUPT file is not 'absent'. `raised`: the entries of the flags
    raised while the transfer was made; `nonpositive`: the (q, w) of 'nonpositive_det'. Both are empty for a file
    that does not name them."""
    path = _checkpoint_path(checkpoint_dir, q)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as fh:
            rec = json.load(fh)
        return {'ec_q': float(rec['ec_q']), 'signature': str(rec['signature']),
                'raised': [{'flag': str(entry['flag']), 'message': str(entry['message'])} for entry in rec.get('numerical_flags', [])],
                'nonpositive': [tuple(where) for where in rec.get('nonpositive_det', [])]}
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise ValueError(
            f"checkpoint {path} exists but could not be read ({exc}). Treating "
            f"it as missing would silently recompute one transfer with no "
            f"record of why; delete it deliberately instead.") from exc


def _write_checkpoint(checkpoint_dir, q, ec_q, signature, raised=(), nonpositive=()):
    """Write atomically: a half-written file read by a merge job is a wrong
    energy, not a crash, and an array job is exactly where that happens.

    A job array runs one q per task, one task per machine, sharing this
    directory, so the temporary name must be unique across machines, not just
    processes -- see `write_json_atomic`."""
    path = _checkpoint_path(checkpoint_dir, q)
    write_json_atomic(path, {'q': int(q), 'ec_q': float(ec_q), 'signature': signature,
                             'numerical_flags': list(raised), 'nonpositive_det': [list(where) for where in nonpositive]})


def _run_signature(cell, kpts, mo, mo_energy, mo_occ, npoints, freqs, mesh, occ_cut,
                   coulG_fn):
    """A fingerprint of everything a per-q E_c depends on.

    Checkpoints exist to let a long run resume or a job array merge, and the
    way that goes wrong is a stale file being silently reused after a parameter
    changed -- the answer then looks converged and is a mixture of two
    calculations. So each file carries this, and a mismatch RAISES.

    Covers the rank, the frequency grid (which encodes nw and the transition
    window), the real-space mesh, the crystal and its k-points, the orbitals,
    their energies and occupations, the occupation threshold `occ_cut` and the kernel: its
    name and tags, and its values at some q+G, since two kernels of a caller may
    share a name. The orbitals enter bit for bit, so the tasks of a job array
    have to read one saved mean field.

    The interpolation points follow from these and from the rule that selects them. They are not
    known here, since a run whose transfers are all on file builds nothing. So the rule enters where
    it is not that of zero transfer alone, on a mesh without a k-point that is its own inverse
    (`pbc_isdf.select_points_kpts`); a change of either rule has to change this.
    """
    h = hashlib.sha256()
    occ_cut = PBC_OCCUPATION_THRESHOLD if occ_cut is None else occ_cut
    for a in (npoints, freqs, mesh, mo_energy, mo_occ, occ_cut, kpts,
              cell.lattice_vectors(), cell.atom_coords()):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    for c in mo:
        h.update(np.ascontiguousarray(c, dtype=np.complex128).tobytes())
    tags = [getattr(coulG_fn, name, None) for name in
            ('__name__', 'damping', 'slab_constant', 'constant_head_q')]
    h.update(repr(tags).encode())
    if not has_own_inverse(cell, kpts):
        h.update(b'points of every transfer')
    if coulG_fn is not None:
        Gv = np.array(list(np.ndindex(3, 3, 3)), dtype=float) @ cell.reciprocal_vectors()
        for q in (0.0 * kpts[0], kpts[-1] - kpts[0]):
            v = np.asarray(coulG_fn(cell, q, Gv), dtype=float)
            # ten digits: the last ones differ between the machines of a job array
            h.update(' '.join(f'{x:.9e}' for x in v).encode())
    return h.hexdigest()[:32]


def rpa_ecorr_thc_streaming(cell, mf, npoints=None, alpha=None, nw=PBC_RPA_NFREQ,
                            freq_block=None, q_list=None, mesh=None,
                            ke_cutoff=None, coulG_fn=None, threshold=None,
                            checkpoint_dir=None, return_per_q=False,
                            beta=None, flags=None):
    """dRPA correlation energy with the q-OUTER, omega-blocked loop.

    Same number as `rpa_ecorr_thc(route='frequency')` -- pinned bit-for-bit in
    the tests -- with the memory discipline a quadruple-zeta slab requires.
    The all-q route materializes two objects this one never forms:

        V for every q            nq x M^2
        Pi for every (q, omega)  nq x nw x M^2

    and the second is why this exists. Note that omega-blocking is needed even
    PER TRANSFER: Pi^q(i.omega) over a 32-point grid is 32 x M^2, so a q-outer
    loop alone does not fit either.

    The structure, which is also the parallel decomposition: each q is
    independent and contributes one scalar, so `q_list` lets a rank own a
    subset and the reduction is a sum. Nothing couples the transfers until
    that sum.

    `freq_block=None` uses one block, i.e. the same footprint per q as the
    all-q route divided by Nq. Any block size gives the same energy, and
    on a smeared metal it is incomplete in the way of the frequency route
    (`rpa_ecorr_thc`). The molecular counterpart (`GW/space_time.py`) measures
    its equivalent exact to 6e-15.

    flags: a dict that receives the numerical flags, as in `pbc_rpa.ri_rpa_ecorr`. What was flagged while a
    transfer was made is in its file in `checkpoint_dir`, and is flagged again by a run that reads it.
    """
    mf = without_placeholders(mf)
    kpts = np.asarray(mf.kpts)
    mo = [np.asarray(c) for c in mf.mo_coeff]
    mo_energy = np.asarray(mf.mo_energy)
    mo_occ = np.asarray(mf.mo_occ)
    require_inverse_kpts(cell, kpts)
    kplus = get_momentum_transfer_map(cell, kpts)
    kw = {} if threshold is None else {'threshold': threshold}

    # Defaulted from the mean field, so a smeared SCF gets a grid that matches
    # its own temperature without the caller restating it -- the same defaulting
    # `ri_rpa_ecorr` does. An unsmeared mf leaves this None and keeps its T = 0
    # grid; beta=0 forces the old unfloored grid.
    if beta is None:
        beta = fermi_beta_from_mf(mf)
    check_reference_filling(mo_energy, mo_occ, cell, kpts, flags)
    freqs, wts, _, _ = frequency_grid(mo_energy, mo_occ, nw, beta=beta,
                                      threshold=threshold, flags=flags)
    nq = len(kpts)
    q_list = list(range(nq)) if q_list is None else list(q_list)
    blk = nw if freq_block is None else int(freq_block)
    if blk <= 0:
        raise ValueError(f"freq_block must be positive, got {freq_block}")

    # Resolve the rank and the grid BEFORE anything expensive: the checkpoint
    # signature has to be the same whether or not the factorization gets built
    # this call, and both resolvers are cheap.
    npoints = resolve_npoints(npoints, alpha, np.shape(mo[0])[1])
    _, mesh = resolve_grid(cell, mesh, ke_cutoff)

    per_q, todo, read = {}, list(q_list), []
    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        sig = _run_signature(cell, kpts, mo, mo_energy, mo_occ, npoints, freqs, mesh,
                             threshold, coulG_fn)
        todo = []
        for q in q_list:
            rec = _read_checkpoint(checkpoint_dir, q)
            if rec is None:
                todo.append(q)
            elif rec['signature'] != sig:
                raise ValueError(
                    f"checkpoint for q={q} in {checkpoint_dir} was written by a "
                    f"DIFFERENT calculation (signature {rec['signature']} "
                    f"against {sig}). Reusing it would silently mix two runs. "
                    f"Point checkpoint_dir somewhere else, or delete it.")
            else:
                per_q[q] = rec['ec_q']
                read.append(rec)

    said = []                      # the flags of this run's own transfers
    if todo:                       # only build the factorization if needed
        with collecting(said):                           # of the points, which every transfer has
            ctx = isdf_prepare(cell, mo, kpts, npoints=npoints, mesh=mesh,
                               coulG_fn=coulG_fn)
        X, of_points = ctx['X'], list(said)
        for q in todo:
            raised, own = [], {}
            with collecting(raised):
                Vq = isdf_vq(ctx, q, coulG_fn=coulG_fn)  # M^2, kept for this q
                acc = 0.0
                for lo in range(0, nw, blk):             # omega block
                    hi = min(lo + blk, nw)
                    Pi = polarizability_q_frequency(X, mo_energy, mo_occ,
                                                        kplus, q, freqs[lo:hi],
                                                        **kw)
                    acc += ecorr_q_from_pi(Pi, Vq, wts[lo:hi], q=q, flags=own)
                    del Pi                               # and DISCARD
            per_q[q] = acc
            del Vq
            said += raised
            nonpositive = own.get('nonpositive_det', [])
            if flags is not None and nonpositive:
                flags.setdefault('nonpositive_det', []).extend(nonpositive)
            if checkpoint_dir is not None:
                _write_checkpoint(checkpoint_dir, q, acc, sig, of_points + raised, nonpositive)

    for rec in read:                                     # what the runs that wrote the files said, each once
        for entry in rec['raised']:
            if entry not in said:
                said.append(entry)
                flag(entry['flag'], entry['message'], TRANSFER_FLAGS.get(entry['flag'], RuntimeWarning))
        if flags is not None and rec['nonpositive']:
            flags.setdefault('nonpositive_det', []).extend(rec['nonpositive'])

    e_c = sum(per_q.values()) / nq
    if return_per_q:
        return e_c, per_q
    return e_c


def rpa_ecorr_thc(cell, mf, npoints=None, nw=PBC_RPA_NFREQ, kmesh=None, mesh=None,
                  coulG_fn=None, route='frequency', ntau=None, beta=None,
                  threshold=None, ke_cutoff=None, alpha=None):
    """dRPA correlation energy from a converged KRHF/KRKS, through THC.

    ONE PATH, NOT A DISPATCH. The frequency route always uses the
    occupation-weighted response, including for a gapped system, because a gap
    is exactly its T -> 0 limit -- verified to 4e-17 in E_c and 5e-16 in Pi on
    diamond. Keeping an integer fast path and choosing between them is how the
    GDF route once went wrong: beta was threaded into the grid, the integer
    chi0 was still being called, every unit test passed, and it surfaced only
    as a discontinuous equation of state. There is nothing here to choose wrongly.

    route='frequency' -- quartic: the integral over frequency. For a gapped
                         system this is the T = 0 correlation energy. ON A
                         SMEARED METAL IT IS INCOMPLETE as a finite-temperature
                         energy: it puts the T = 0 integral, in which a single
                         frequency has no weight, in place of the Matsubara sum, and
                         its Pi lacks the static Fermi-surface term (module
                         docstring).
    route='time'      -- cubic. With a temperature: Fermi occupations, a
                         bosonic IR grid, and the correlation part of the grand
                         potential (`rpa_grand_potential_matsubara`, which says
                         what to add it to), the static Fermi-surface term
                         included. Without one: the T = 0 minimax grid with `ntau`
                         points, integer occupations only and guarded.

    `beta` defaults to 1/sigma of a Fermi-smeared mean field in both routes;
    beta=0 asks for the T = 0 grid. With a temperature the time route takes mu
    from the mean field (`chemical_potential_from_mf`) and refuses occupations that
    are not the Fermi function of beta and mu, before the factorization.

    `kmesh` is DERIVED from mf.kpts, not taken on trust: the time route feeds it
    to a lattice FFT, so a mesh that disagrees with the k-points it is indexing
    would reorder the transform silently. It stays in the signature only so an
    explicit value can be CHECKED; passing a wrong one raises, and so do k-points
    in another order than `cell.make_kpts` (`kmesh_from_kpts`). The frequency route
    takes any order. Both need -k on the mesh for every k.

    Returns (E_c, diagnostics); diagnostics['numerical_flags']['nonpositive_det']
    lists the (q, w) whose det(1 - V Pi) was not positive (warned, not refused).
    The time route with a temperature adds 'beta', 'mu', 'omega_max' (the range
    of the IR basis) and 'fit_residual'.
    """
    mf = without_placeholders(mf)
    kpts = np.asarray(mf.kpts)
    mo = [np.asarray(c) for c in mf.mo_coeff]
    mo_energy = np.asarray(mf.mo_energy)
    mo_occ = np.asarray(mf.mo_occ)
    kplus = get_momentum_transfer_map(cell, kpts)
    kw = {} if threshold is None else {'threshold': threshold}

    require_inverse_kpts(cell, kpts)
    if route == 'time' or kmesh is not None:
        derived = kmesh_from_kpts(cell, kpts)
        if kmesh is not None and tuple(int(n) for n in kmesh) != derived:
            raise ValueError(
                f"kmesh={tuple(kmesh)} does not match the {derived} mesh behind "
                f"mf.kpts. The time route FFTs over this mesh, so a mismatch would "
                f"reorder the transform rather than fail.")
        kmesh = derived

    if route not in ('frequency', 'time'):
        raise ValueError(f"route={route!r}; choose 'frequency' or 'time'.")
    # Same defaulting as the streaming driver and as ri_rpa_ecorr: a T = 0
    # grid regardless of smearing is undefined for a metal. beta=0 asks
    # for the T = 0 grid.
    if beta is None:
        beta = fermi_beta_from_mf(mf)
    flags = {'nonpositive_det': []}
    check_reference_filling(mo_energy, mo_occ, cell, kpts, flags)
    if route == 'time' and beta:
        mu = chemical_potential_from_mf(mf, beta)

    X, V, info = build_isdf_kpts(cell, mo, kpts, npoints, mesh=mesh,
                                 coulG_fn=coulG_fn, ke_cutoff=ke_cutoff,
                                 alpha=alpha)
    diag = {'npoints': len(info['points']), 'info': info, 'numerical_flags': flags}

    if route == 'time' and beta:
        grid, Pi = polarizability_matsubara(X, V, mo_energy, mo_occ, beta, mu,
                                            kmesh)
        e_c, per_q, residual = rpa_grand_potential_matsubara(Pi, V, grid,
                                                             flags=flags)
        diag.update(per_q=per_q, freqs=grid.omega_points, beta=beta, mu=mu,
                    omega_max=grid.meta['omega_max'], fit_residual=residual)
        return e_c, diag

    if route == 'frequency':
        freqs, wts, e_min, e_max = frequency_grid(
            mo_energy, mo_occ, nw, beta=beta, threshold=threshold, flags=flags)
        Pi = [polarizability_q_frequency(X, mo_energy, mo_occ, kplus, q,
                                             freqs, **kw)
              for q in range(len(kpts))]
    else:
        nocc = require_integer_occupation(mo_occ, who="rpa_ecorr_thc(route='time')")
        grid = TimeFrequencyGrid.minimax(
            ntau or 18, *split_transition_window(mo_energy, nocc))
        Pi = polarizability_all_q_imaginary_time(X, mo_energy, mo_occ, grid,
                                                kmesh, kplus=kplus)
        freqs, wts = grid.omega_points, grid.omega_weights

    e_c, per_q = rpa_ecorr_from_pi(Pi, V, wts, flags=flags)
    diag.update(per_q=per_q, freqs=freqs)
    return e_c, diag


# ---------------------------------------------------------------------------
# The occupation-weighted response
# ---------------------------------------------------------------------------
#
# Every route here uses the ragged, occupation-weighted transition space of
# `pbc_occupations`, which is correct for a metal and gives the integer answer
# for a gap.
#
# THE WEIGHT IS NOT THE SAME OBJECT IN THE TWO DOMAINS, and conflating them is
# a 1e12 error, not a factor of two. Measured on a 4-level Fermi-Dirac model
# against the Lehmann form:
#
#   * IN FREQUENCY the weight is (f_m - f_n). It is NOT the product
#     f_m (2 - f_n)/2 -- at f_m = f_n = 1 those are 0 and 0.5.
#   * IN IMAGINARY TIME the weight is the product f_m (2 - f_n)/2 over ALL
#     ordered orbital pairs, and (f_m - f_n) comes out of the integral over the
#     finite interval, 1 - e^{-beta (e_n - e_m)} times that product for Fermi
#     occupations. The pair (n, m) of the reversed transition is the mirror
#     tau -> beta - tau of the first and is already in the sum over all pairs:
#     symmetrizing in addition, or doubling the prefactor, counts it twice.
#
# Consequence for the tau route on a metal, which is stronger than the range
# trap of `pbc_isdf_gw`: a T = 0 half-line grid is wrong TWICE -- the summand
# f_m e^{(eps_m - mu) tau} is unbounded past tau = beta (1.0 at beta/2, 2.0 at
# beta, 1.0e22 at 1.5 beta), AND the integral over the half line does not turn the
# product into (f_m - f_n). thermal_e_min fixes the grid's SCALE; only the
# interval [0, beta] fixes its EXTENT and its WEIGHT.
#
# THE FACTOR OF TWO. An integer-occupation Pi carries (2/N_k). That 2 is NOT a
# spin factor -- it is the occupation difference itself, f_m - f_n = 2 - 0 for
# a restricted gapped calculation. Folding sqrt(f_m - f_n) into the pair factor
# therefore moves it out of the prefactor, which becomes (1/N_k). The GDF route
# reaches the same displacement independently by matching spectral W against
# (1 - Pi0)^-1.


def pair_factor_q(X, mo_energy, mo_occ, kplus, q, k,
                  threshold=PBC_OCCUPATION_THRESHOLD, plane_wave=None):
    """(B, gap) for one (q, k): B[mu, t] = sqrt(f_m - f_n) X^{k*}_{m mu} X^{k+q}_{n mu}.

    Folding sqrt(f_m - f_n) into the pair factor is what keeps the weighting
    invisible downstream -- Pi's formula, its conjugation convention and the
    k -> R FFT identity are all unchanged. Same move as
    `pbc_occupations.stacked_Lw`.

    The pair list is ragged and ORDERED so that f_m > f_n, which makes the
    weight positive by construction and (given monotonicity of f in e, which
    Fermi-Dirac at one chemical potential gives identically) makes gap > 0.

    plane_wave (nk, nmo, nmo): the elements <m k|e^{-iqr}|n k+q>, one row more in B.

    Levels and occupations are those of `levels_of_orbitals`, which the caller asks before its loop.
    They cannot be checked here: a level that is NaN counts as no orbital.
    """
    kq = kplus[q, k]
    m_idx, n_idx, w, gap = transition_pairs(mo_energy, mo_occ, k, kq,
                                            threshold=threshold)
    if not len(m_idx):
        return None, None
    B = (X[k][:, m_idx].conj() * X[kq][:, n_idx]) * np.sqrt(w)[None, :]
    if plane_wave is not None:
        B = np.vstack([B, plane_wave[k][m_idx, n_idx] * np.sqrt(w)])
    return B, gap


def polarizability_q_frequency(X, mo_energy, mo_occ, kplus, q, freqs,
                                   threshold=PBC_OCCUPATION_THRESHOLD, plane_wave=None):
    """Pi^q(i.omega) by the definition, shape (nfreq, npts, npts),
    occupation-weighted. Right for a gap, and for a metal at every frequency but
    zero: at omega = 0 the static Fermi-surface term is missing (module
    docstring), the partly filled pairs of equal energy, which carry no
    occupation difference.

    kplus[q, k] = index of k + q (pbc_integrals.get_momentum_transfer_map).
    plane_wave: that of `pair_factor_q`, which makes the G = 0 plane wave the last of
    npts + 1 functions.
    """
    mo_energy, mo_occ = levels_of_orbitals(X, mo_energy, mo_occ)
    nkpts, npts = len(X), X[0].shape[0] + (plane_wave is not None)
    Pi = np.zeros((len(freqs), npts, npts), dtype=np.complex128)
    for k in range(nkpts):
        B, gap = pair_factor_q(X, mo_energy, mo_occ, kplus, q, k, threshold, plane_wave)
        if B is None:
            continue
        for w, omega in enumerate(freqs):
            chi = -2.0 * gap / (omega ** 2 + gap ** 2)
            Pi[w] += (1.0 / nkpts) * (B.conj() * chi) @ B.T
    return Pi


def frequency_grid(mo_energy, mo_occ, nw, beta=None, threshold=None, flags=None):
    """Gauss-Legendre frequency grid scaled by the occupation-weighted window.

    The scale is floored at the first Matsubara frequency, pi/beta, whenever
    `beta` is given. Unfloored, the grid is scaled by the smallest particle-hole
    transition, which in a metal is set by the level spacing at mu rather than
    by the system: it collapses as the k-mesh refines, so the quadrature comes
    to span a small fraction of the transition spectrum while still returning a
    plausible energy. `thermal_e_min` returns max(gap, pi/beta), leaving a
    gapped system's grid bit-identical.

    beta=0 selects the unfloored grid, since `thermal_e_min` rejects it.

    Warns when the grid is too narrow for the transitions, as
    `pbc_rpa.build_freq_grid` does (`flags`: `warn_if_grid_misses_window`).
    """
    kw = {} if threshold is None else {'threshold': threshold}
    e_min, e_max = transition_window(mo_energy, mo_occ, **kw)
    smallest = e_min
    if beta is not None and beta > 0:
        e_min = thermal_e_min(beta, e_min)
    freqs, wts = gauss_legendre_grid(nw, w0=gap_scaled_w0(gap=e_min))
    warn_if_grid_misses_window(freqs, wts, smallest if is_integer_occupation(mo_occ) else e_min,
                               e_max, flags)
    return freqs, wts, e_min, e_max


def green_functions_tau(X, mo_energy, mo_occ, tau, mu):
    """(Go, Gv) with occupation weights, summed over ALL orbitals.

        Go^k_{nu mu}(tau) = sum_m      f_m  X^k_{m nu}  X^{k*}_{m mu} e^{+(eps_m - mu) tau}
        Gv^k_{nu mu}(tau) = sum_n (2 - f_n) X^{k*}_{n nu} X^k_{n mu}  e^{-(eps_n - mu) tau}

    A SINGLE product of these is the correct imaginary-time object -- see the
    section note. Both sums run over every orbital, not over an occupied or a
    virtual slice, which is why the result is only bounded on [0, beta]: for a state well above mu, f_m ~ e^{-beta(eps_m-mu)}
    so the summand goes as e^{(eps_m - mu)(tau - beta)}.

    FORMED IN LOG SPACE, which is not optional. The product f_m e^{(eps_m-mu)tau}
    is bounded for tau <= beta only because the two factors cancel: f_m ~
    e^{-beta(eps_m-mu)} underflows exactly as the exponential overflows.
    Computing them separately and multiplying gives 0 * inf = NaN at any beta
    large enough to matter (measured: NaN at beta = 100 on diamond). In logs,
    log f_m + (eps_m - mu) tau ~ (eps_m - mu)(tau - beta), which is simply
    small. No Fermi-Dirac form is assumed -- only that mo_occ is the occupation.

    Levels and occupations are those of `levels_of_orbitals`, which the caller asks before its loop.
    They cannot be checked here: a level that is NaN counts as no orbital.
    """
    e = np.asarray(mo_energy)
    f = np.asarray(mo_occ, dtype=float)
    Go, Gv = [], []
    with np.errstate(divide='ignore', invalid='ignore'):
        logf, logh = np.log(f), np.log(2.0 - f)
    for k in range(len(X)):
        Xk, x = X[k], e[k] - mu
        eo = np.where(f[k] > 0, np.exp(logf[k] + x * tau), 0.0)
        ev = np.where((f[k] < 2.0) & ~np.isnan(x), np.exp(logh[k] - x * tau), 0.0)
        Go.append((Xk * eo) @ Xk.conj().T)
        Gv.append((Xk.conj() * ev) @ Xk.T)
    return np.asarray(Go), np.asarray(Gv)


def green_function_tau_matsubara(X, mo_energy, mo_occ, tau, beta, mu):
    """G^k(tau) for 0 <= tau <= beta, shape (nk, M, M). ONE object, no </> split.

        G_{nu mu}(tau) = -sum_m X_{m nu} X^*_{m mu} (1 - f_m/2) e^{-x_m tau}

    with x = eps - mu. For Fermi occupations at this beta and mu,

        (1 - f/2) e^{-x tau} = (f/2) e^{-x (tau - beta)},

    two forms of ONE term, so a state enters through one of them: the first for
    f <= 1, the second above. Near f = 2 the difference 1 - f/2 has lost its
    digits, near f = 0 the occupation may have been set to zero. At integer
    occupations the two are the T = 0 virtual and occupied sums.
    `require_fermi_occupation` checks what this assumes.

    Formed in LOGS: the small factor underflows where its exponential
    overflows. The product is bounded on [0, beta]; neither factor is.

    Levels and occupations are those of `levels_of_orbitals`, which the caller asks before its loop.
    They cannot be checked here: a level that is NaN counts as no orbital.
    """
    e = np.asarray(mo_energy)
    h = 0.5 * np.asarray(mo_occ, dtype=float)
    G = []
    for k in range(len(X)):
        Xk, x = X[k], e[k] - mu
        filled = h[k] > 0.5
        w = np.empty_like(x)
        w[~filled] = np.exp(np.log1p(-h[k][~filled]) - x[~filled] * tau)
        w[filled] = np.exp(np.log(h[k][filled]) - x[filled] * (tau - beta))
        w[np.isnan(x)] = 0.0                            # a place without an orbital
        G.append(-(Xk * w) @ Xk.conj().T)
    return np.asarray(G)


def polarizability_all_q_imaginary_time(X, mo_energy, mo_occ, grid, kmesh,
                                        mu=None, kplus=None, use_fft=True):
    """Pi^q(i.omega) for every q via imaginary time, shape (nk, nfreq, npts, npts).

    On a bosonic IR grid (`TimeFrequencyGrid.ir(beta, ..., statistics='boson')`),

        Pi^q(tau) = -(2/Nk) sum_k G^k(beta - tau) * conj(G^{k+q}(tau)),

    elementwise, G from `green_function_tau_matsubara`: one formula for integer
    and fractional occupations, which must be the Fermi function of the grid's beta and
    of `mu` (`require_fermi_occupation`). The 2 is the spin. G runs over all
    orbitals, so every ordered pair (m, n) is in the product, with weight
    (f_m/2)(1 - f_n/2) e^{-(e_n - e_m) tau}. The pair (n, m) is its mirror
    tau -> beta - tau, and the integral over [0, beta] gives
    -(1/Nk) (f_m - f_n) (e_n - e_m) / (nu^2 + (e_n - e_m)^2) per ordered pair.
    A pair of equal energy is constant in tau: the static Fermi-surface term, at
    nu = 0 only, which `polarizability_q_frequency` lacks (module docstring).

    On a T = 0 half-line grid (minimax) the occupations must be integer: Go and
    Gv of `green_functions_tau` are then twice the occupied and the virtual sums and
    -(2/Nk) times the product of those sums is the zero-temperature Pi.
    A metal is refused there: the summand grows past tau = beta, and the
    integral over the half line does not turn f_m (2 - f_n)/2 into f_m - f_n.
    """
    mo_energy, mo_occ = levels_of_orbitals(X, mo_energy, mo_occ)
    mu = chemical_potential(mo_energy, mo_occ) if mu is None else mu
    nk, npts = len(X), X[0].shape[0]
    bosonic = grid.method == 'IR' and grid.meta.get('statistics') == 'boson'
    if bosonic:
        beta = grid.meta['beta']
        require_fermi_occupation(mo_energy, mo_occ, beta, mu)
        scale = -2.0 / nk
    elif grid.method == 'minimax' and is_integer_occupation(mo_occ):
        scale = -0.5 / nk
    else:
        raise ValueError(
            f"occupation-weighted imaginary time needs a bosonic IR grid; got "
            f"method={grid.method!r}, statistics={grid.meta.get('statistics')!r}. "
            f"A T = 0 half-line grid (minimax) holds only for integer "
            f"occupations and is wrong for a metal (see this function's "
            f"docstring). Build it with "
            f"TimeFrequencyGrid.ir(beta, omega_max, statistics='boson').")

    Pi = np.zeros((nk, grid.nfreq, npts, npts), dtype=np.complex128)
    for t, tau in enumerate(grid.tau_points):
        if bosonic:
            Go = green_function_tau_matsubara(X, mo_energy, mo_occ, beta - tau,
                                              beta, mu)
            Gv = green_function_tau_matsubara(X, mo_energy, mo_occ, tau, beta,
                                              mu).conj()
        else:
            Go, Gv = green_functions_tau(X, mo_energy, mo_occ, tau, mu)
        P = (polarizability_tau_all_q_fft(Go, Gv, kmesh) if use_fft else
             np.asarray([polarizability_tau(Go, Gv, kplus, q)
                         for q in range(nk)]))
        Pi += scale * grid.cosft_wt[None, :, t, None, None] * P[:, None]
    return Pi


def polarizability_matsubara(X, V, mo_energy, mo_occ, beta, mu, kmesh):
    """(grid, Pi): the bosonic IR grid at 1/beta whose range covers the RPA
    excitation energies, and Pi^q(i.nu) of every q on it.

    The range starts at 1.5 times the largest transition energy. Pi at the
    highest frequency then bounds the excitation energies
    (`rpa_spectral_bound`); if the bound lies above the range, the grid and Pi are
    built once more with the bound as the range.
    """
    mo_energy, mo_occ = levels_of_orbitals(X, mo_energy, mo_occ)
    e_max = float(np.ptp(only_levels(mo_energy)))
    omega_max = 1.5 * e_max
    grid = TimeFrequencyGrid.ir(beta, omega_max, statistics='boson')
    Pi = polarizability_all_q_imaginary_time(X, mo_energy, mo_occ, grid, kmesh, mu=mu)
    top = int(np.argmax(grid.omega_points))
    bound = rpa_spectral_bound(Pi[:, top], V, grid.omega_points[top], e_max)
    if bound > omega_max:
        del Pi
        grid = TimeFrequencyGrid.ir(beta, bound, statistics='boson')
        Pi = polarizability_all_q_imaginary_time(X, mo_energy, mo_occ, grid,
                                                 kmesh, mu=mu)
    return grid, Pi


def chemical_potential(mo_energy, mo_occ, threshold=0.5):
    """Midpoint of the partially occupied band, for the tau exponentials only.

    Uses the occupations rather than an integer split, so it is defined for a
    metal. Falls back to the midgap when the occupations are integer.
    """
    e = np.asarray(mo_energy)
    f = np.asarray(mo_occ, dtype=float)
    partial = (f > threshold) & (f < 2.0 - threshold)
    if partial.any():
        return float(e[partial].mean())
    occ, virt = f > 1.0, f <= 1.0
    return 0.5 * (float(e[occ].max()) + float(only_levels(e[virt]).min()))
