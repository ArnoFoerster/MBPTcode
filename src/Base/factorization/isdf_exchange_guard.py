"""The exchange guard of an ISDF-K mean field: is the converged state a state
of the fitted operator alone?

An ISDF-K exchange operator is positive semidefinite by construction
(K = X^T [Z .* (X D X^T)] X with Z = M^T V M), but it is not bounded by the
exact one. In the directions its fit resolves worst it can be several times
too large, and a variational SCF finds them: on selenoformaldehyde at
def2-TZVPP the SCF fills the two near-null overlap directions (S_min 6.2e-4),
where tr(D K_ISDF) is 11x tr(D K_DF), and lands up to 200 Ha below the
density-fitted energy, sometimes with pyscf reporting convergence. Nothing in
the SCF itself sees it.

Two checks of the final density, both recorded on the SCF's history, run
after the serial SCF of the chain's factory and after the SCF the surface
converges over ranks (`reference_mean_field.converged_factory`):

  `exchange_offset`  E_x(ISDF-K) - E_x(DF) with K density-fitted on the same
                     auxiliary set, one K build. Above
                     ISDF_EXCHANGE_OFFSET_WARN it is warned about and flagged
                     'isdf_exchange_offset' (inaccurate numerics).
  `null_population`  the largest population of the density in an overlap
                     direction below ISDF_NULL_OVERLAP_CUT, recorded beside
                     the first cycle's.

The state is refused, the SCF failing with `ISDFExchangeCollapse` (a
`StepFailed`: a walk treats it as a failed SCF), where the fitted exchange
overshoots the density-fitted one by more than ISDF_EXCHANGE_OVERSHOOT_REFUSE
of it, or where the null population grew ISDF_NULL_POPULATION_GROWTH-fold
past ISDF_NULL_POPULATION_FLOOR: a wrong state, not inaccurate numerics.
"""
import time

import numpy as np
import scipy.linalg
from pyscf import df

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (EXCHANGE_GUARD_BLOCK_GB,
                                         ISDF_EXCHANGE_OFFSET_WARN,
                                         ISDF_EXCHANGE_OVERSHOOT_REFUSE,
                                         ISDF_NULL_OVERLAP_CUT,
                                         ISDF_NULL_POPULATION_FLOOR,
                                         ISDF_NULL_POPULATION_GROWTH)
from src.Base.step_failed import StepFailed
from src.Base.utils.parallel.mpi_grid import (current_comm, lockstep,
                                              ordered_sum, partition)


class ISDFExchangeOffset(RuntimeWarning):
    """An ISDF-K mean field whose exchange energy at its own density is more
    than ISDF_EXCHANGE_OFFSET_WARN from the density-fitted one."""


class ISDFExchangeCollapse(StepFailed):
    """An ISDF-K SCF that converged to a state of the fitted operator alone:
    its exchange tr(DK) overshoots the density-fitted one at the same density
    by more than ISDF_EXCHANGE_OVERSHOOT_REFUSE, or its density filled a
    near-null overlap direction."""


def isdf_exchange(mf):
    """The ISDF-K handle of `mf`, or None for any other exchange."""
    from src.Base.factorization.isdf_jk import ISDFJK
    w = getattr(mf, 'with_df', None)
    return w if isinstance(w, ISDFJK) else None


def df_exchange_trace(mol, auxbasis, dm, omega=None,
                      block_gb=EXCHANGE_GUARD_BLOCK_GB, comm=None):
    """tr(D K_DF[D]) of the symmetric density `dm`, K density-fitted on
    `auxbasis` (erf-attenuated by `omega` where given), without the dense
    (naux, nao, nao) tensor pyscf's DF K stores.

    With dm = sum_a s_a u_a u_a^T (its eigenvectors of nonzero eigenvalue),
    tr(D K[D]) = sum_ab s_a s_b (ab|ab)_DF = sum_ab s_a s_b |L^-1 (P|ab)|^2,
    V = L L^T the auxiliary metric. The integrals come in blocks of
    auxiliary shells of at most `block_gb` (rows x nao x nao), each
    transformed at once to (P|ab) for this rank's a (`partition` over
    `comm`'s ranks) and every b, so a rank holds one block, its
    (naux, nocc_r, nocc) slab and the metric; the orbitals' sums are added
    in orbital order (`ordered_sum`): every rank holds the same bits, and
    another rank count differs by round-off alone (a rank's column block
    sets the BLAS blocking).
    The same quantity as pyscf's DF K to round-off: the metric's
    Cholesky factor, else (a metric it refuses) its eigenvectors above
    pyscf's linear-dependence cut."""
    comm = current_comm() if comm is None else comm
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    dm = np.asarray(dm, float)
    s, u = np.linalg.eigh(0.5 * (dm + dm.T))
    keep = np.abs(s) > 1e-12 * max(np.abs(s).max(), 1e-300)
    s, u = s[keep], np.ascontiguousarray(u[:, keep])
    mine = np.asarray(list(partition(len(s), rank, size)), dtype=int)
    auxmol = df.addons.make_auxmol(mol, auxbasis)
    nao, naux = mol.nao_nr(), auxmol.nao_nr()
    om = 0.0 if omega is None else float(omega)
    with mol.with_range_coulomb(om), auxmol.with_range_coulomb(om):
        V = auxmol.intor('int2c2e', aosym='s1')
        # Fortran order, so the metric's solve overwrites it in place
        T = np.empty((naux, len(mine) * len(s)), order='F')
        rows = max(1, int(block_gb * 1e9 / (8.0 * nao * nao)))
        aux_loc = auxmol.ao_loc_nr()
        k0 = 0
        while k0 < auxmol.nbas and len(mine):
            k1 = k0 + 1
            while (k1 < auxmol.nbas
                   and aux_loc[k1 + 1] - aux_loc[k0] <= rows):
                k1 += 1
            p0, p1 = aux_loc[k0], aux_loc[k1]
            ints = df.incore.aux_e2(
                mol, auxmol, 'int3c2e', aosym='s1',
                shls_slice=(0, mol.nbas, 0, mol.nbas, k0, k1))
            ints = ints.reshape(nao, nao, p1 - p0)
            half = np.einsum('ma,mnP->anP', u[:, mine], ints, optimize=True)
            ints = None
            T[p0:p1] = np.einsum('anP,nb->Pab', half, u,
                                 optimize=True).reshape(p1 - p0, -1)
            half = None
            k0 = k1
    try:
        low = scipy.linalg.cholesky(V, lower=True)
        X = scipy.linalg.solve_triangular(low, T, lower=True,
                                          overwrite_b=True)
    except np.linalg.LinAlgError:
        w, Z = scipy.linalg.eigh(V)
        good = w > df.incore.LINEAR_DEP_THR
        X = (Z[:, good] / np.sqrt(w[good])).T @ T
    T = None
    # each orbital a's sum over P and b, added in a's order at any rank count
    cols = np.einsum('Pc,Pc->c', X, X).reshape(len(mine), len(s))
    X = None
    parts = [(int(a), np.array([s[a] * float(cols[i] @ s)]))
             for i, a in enumerate(mine)]
    return float(ordered_sum(parts, comm if size > 1 else None,
                             shape=(1,))[0])


def exchange_offset(mf, dm, reference=None):
    """{'dE_x', 'trDK_isdf', 'trDK_df', 'seconds', 'ranks', 'df_on'}:
    E_x(ISDF-K) - E_x(DF) of the closed-shell density `dm` (Ha), K
    density-fitted on the set the ISDF handle fits its exchange on
    (`ISDFJK.fit_auxbasis`, by `df_exchange_trace`; `reference`: a
    pyscf DF object to use instead), with the hybrid and long-range exchange
    fractions of `mf`'s functional (all of it, unscreened, for Hartree-Fock,
    which has no functional; none for a pure functional, whose record is
    then all zeros).

    Under ranks (a mean field `distributed_mean_field` converged over them)
    the ISDF K is the distributed SCF's own, every rank taking part
    (`distributed_fock`), and the density-fitted trace is divided over
    them too (`df_exchange_trace`), the record then locked to rank 0's
    (`lockstep`): one decision on every rank. Neither forms the dense
    three-index tensor: a rank holds one block of integrals and its share
    of the occupied block (naux, nocc_r, nocc)."""
    t0 = time.perf_counter()
    w = isdf_exchange(mf)
    mol = mf.mol
    comm = current_comm()
    ranks = 1 if comm is None else comm.Get_size()
    root = ranks == 1 or comm.Get_rank() == 0
    if ranks > 1:
        from src.Base.factorization.distributed_df import distributed_fock

        def isdf_k(dm, om):
            with distributed_fock(mf, build=False):
                return mf.get_k(mol, dm, hermi=1, omega=om)
    else:
        def isdf_k(dm, om):
            return w.get_jk(dm, hermi=1, with_j=False, omega=om)[1]
    if hasattr(mf, 'xc'):
        omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc,
                                                             spin=mol.spin)
    else:
        omega, alpha, hyb = 0.0, 1.0, 1.0
    terms = [(None, hyb)] + ([(omega, alpha - hyb)] if omega != 0 else [])
    out = {'trDK_isdf': 0.0, 'trDK_df': 0.0, 'dE_x': 0.0}
    for om, weight in terms:
        if weight == 0:
            continue
        t_isdf = float(np.einsum('ij,ji->', dm, isdf_k(dm, om)))
        if reference is not None:
            t_df = 0.0
            if root:
                k_df = reference.get_jk(dm, hermi=1, with_j=False,
                                        omega=om)[1]
                t_df = float(np.einsum('ij,ji->', dm, k_df))
        else:
            t_df = df_exchange_trace(mol, w.fit_auxbasis, dm, omega=om,
                                     comm=comm if ranks > 1 else None)
        out['trDK_isdf'] += t_isdf
        out['trDK_df'] += t_df
        out['dE_x'] += -0.25 * weight * (t_isdf - t_df)
    out['seconds'] = time.perf_counter() - t0
    out['ranks'] = ranks
    out['df_on'] = ('serial' if ranks == 1 else
                    'rank 0' if reference is not None else 'every rank')
    return lockstep(out) if ranks > 1 else out


def null_population(mol, dm, cut=None):
    """The largest population s_u u^T D u of `dm` in an overlap eigenvector
    direction u whose eigenvalue s_u is below `cut` (default
    ISDF_NULL_OVERLAP_CUT); 0 where there is none."""
    cut = ISDF_NULL_OVERLAP_CUT if cut is None else cut
    s, u = np.linalg.eigh(mol.intor_symmetric('int1e_ovlp'))
    keep = s < cut
    if not keep.any():
        return 0.0
    return float(np.max(s[keep] * np.einsum('pu,pq,qu->u', u[:, keep], dm,
                                            u[:, keep])))


def guard_exchange(mf, first_dm=None, reference=None):
    """Both checks on the converged ISDF-K mean field `mf` (module
    docstring): the record, {} where `mf`'s exchange is not ISDF-K; raises
    `ISDFExchangeCollapse` on a refused state. `first_dm` the density the SCF
    started from, for the null-direction growth."""
    if isdf_exchange(mf) is None:
        return {}
    dm = mf.make_rdm1()
    if np.ndim(dm) != 2:
        raise NotImplementedError('the ISDF-K exchange guard takes a '
                                  'closed-shell density')
    record = exchange_offset(mf, dm, reference=reference)
    record['null_population'] = null_population(mf.mol, dm)
    record['null_population_first'] = (None if first_dm is None else
                                       null_population(mf.mol, first_dm))
    de = abs(record['dE_x'])
    # no exchange term (a pure functional): nothing to overshoot
    record['overshoot'] = (0.0 if record['trDK_df'] == 0.0 else
                           abs(record['trDK_isdf'] - record['trDK_df'])
                           / abs(record['trDK_df']))
    first = record['null_population_first']
    filled = (first is not None
              and record['null_population'] > ISDF_NULL_POPULATION_FLOOR
              and record['null_population']
              > ISDF_NULL_POPULATION_GROWTH * first)
    if record['overshoot'] > ISDF_EXCHANGE_OVERSHOOT_REFUSE or filled:
        raise ISDFExchangeCollapse(
            f'the ISDF-K SCF converged to an unphysical state: its exchange '
            f'tr(DK) is {record["trDK_isdf"]:.4f} against {record["trDK_df"]:.4f} '
            f'density-fitted at the same density ({100 * record["overshoot"]:.2f}%, '
            f'bar {100 * ISDF_EXCHANGE_OVERSHOOT_REFUSE:g}%; dE_x '
            f'{1e3 * record["dE_x"]:+.1f} mHa), the largest near-null overlap '
            f'population {record["null_population"]:.2e}'
            + ('' if first is None else f' ({first:.2e} at the first cycle)')
            + '. The fitted K is too large in directions the SCF found; the '
              'state is the fit\'s, not the functional\'s.')
    if de > ISDF_EXCHANGE_OFFSET_WARN:
        flag('isdf_exchange_offset',
             f'ISDF-K exchange energy {1e3 * record["dE_x"]:+.2f} mHa from the '
             f'density-fitted one at the converged density '
             f'({100 * record["overshoot"]:.3f}% of tr(DK); warned above '
             f'{1e3 * ISDF_EXCHANGE_OFFSET_WARN:g} mHa)',
             ISDFExchangeOffset, stacklevel=2)
    return record
