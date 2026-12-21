"""What a rank holds through an excited-state step, estimated before the first SCF.

The excited-state step of a photophysics run (vert, and every point of the S1
and T1 walks) holds, on each rank, its share of a few large arrays whose size
is set by the molecule, the basis, the grid and the rank count alone:

  * 'factors': its grid rows of the separable factors, X_mo, X_ao and one D a
    gauge (a continuum carries the dressed and the bare one); under a
    density-fitted realization the factor B (naux, nao, nao), whole;
  * 'proj_tau': its auxiliary rows of proj(tau) and of its adjoint;
  * 'screening': one frequency's chi0, its factorization and W, whole on the
    rank that owns the frequency, and the BSE's static W;
  * 'continuum': pyscf's surface matrices of the cavity (K, S and D) and the
    reaction field's two response factors, whole on every rank;
  * 'cavity': the cavity tiles a rank keeps (PCM_CAVITY_CACHE_GB) and the
    reaction-field matrix's working set (`pcm_factorization._get_vmat`): one
    tile's integrals (PCM_CAVITY_BLOCK_GB), a window of terms with their
    slices (at least PCM_CAVITY_BLOCK_GB, at least three (nao, nao) terms),
    the running sum and the result.

`excited_step_estimate` adds them up (GB a rank); `require_excited_step_fits`
refuses a run whose estimate exceeds max_memory before its first SCF, naming
each part, instead of an out-of-memory kill minutes into vert. The estimate
counts the default pivoted grid (ISDF_PIVOT_POINTS_PER_ATOM a atom) and the
arrays above; what a route sizes against what is left of max_memory at run
time (the explicit residues, pyscf's own buffers) is checked there.
"""
import math

from src.Base.numerics.constants import (ISDF_PIVOT_POINTS_PER_ATOM,
                                         MB_PER_GB, PCM_CAVITY_BLOCK_GB,
                                         PCM_CAVITY_CACHE_GB)

#: Bytes of one float64.
_F8 = 8.0
#: Bytes in a GB, as MB_PER_GB counts them.
_GB = MB_PER_GB * 1e6


def excited_step_estimate(nao, naux, natm, nranks, numerics, n_surf=None,
                          npts=None, density_fitted=False):
    """{part: GB a rank} of the excited-state step (module docstring).

    nao: basis functions (and orbitals); naux: the factors' auxiliary
    functions; natm: atoms; nranks: the ranks the step runs over; numerics:
    the run's `Numerics` (the self-energy's tau points); n_surf: the
    cavity's surface points (None in the gas phase); npts: the factors' grid
    points (None: the default pivoted count, `numerics.isdf.pivot_points_per_atom`
    (else ISDF_PIVOT_POINTS_PER_ATOM) a atom); density_fitted: the factors are the density-fitted B
    (naux, nao, nao), whole on the one rank its realization runs on, and
    no grid points."""
    nranks = max(int(nranks), 1)
    ntau = int(numerics.quadrature.ntau_gw)
    per_atom = numerics.isdf.pivot_points_per_atom or ISDF_PIVOT_POINTS_PER_ATOM
    npts = per_atom * int(natm) if npts is None else int(npts)
    gauges = 1 if n_surf is None else 2
    rows = math.ceil(npts / nranks)
    factors = (naux * nao * nao if density_fitted
               else rows * (2 * nao + gauges * naux))
    out = {
        'factors': factors * _F8 / _GB,
        'proj_tau': 2 * ntau * math.ceil(naux / nranks) * naux * _F8 / _GB,
        'screening': 4 * naux * naux * _F8 / _GB,
    }
    if n_surf is not None:
        out['continuum'] = 5 * float(n_surf) ** 2 * _F8 / _GB
        term = nao * nao * _F8 / _GB
        out['cavity'] = (PCM_CAVITY_CACHE_GB + PCM_CAVITY_BLOCK_GB
                         + max(PCM_CAVITY_BLOCK_GB, 3 * term) + 2 * term)
    return out


def require_excited_step_fits(estimate, max_memory, nranks):
    """Refuse (MemoryError) where the estimate (`excited_step_estimate`)
    exceeds max_memory (MB a rank, pyscf's convention), naming each part.
    Returns the total, GB a rank."""
    total = sum(estimate.values())
    budget = float(max_memory) / MB_PER_GB
    if total > budget:
        parts = ', '.join(f'{name} {gb:.3g}' for name, gb in estimate.items())
        raise MemoryError(
            f'the excited-state step needs about {total:.3g} GB a rank over '
            f'{int(nranks)} rank(s) ({parts}; GB) and max_memory is '
            f'{budget:.3g} GB a rank. Run on more ranks, or with fewer ranks '
            f'a node and a larger --max-memory.')
    return total
