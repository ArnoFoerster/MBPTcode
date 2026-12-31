"""Nuclear derivatives of the ISDF factors, as adjoint contractions.

The space-time route returns sensitivities with respect to the factors,
(eps_bar, X_bar, D_bar), and this module turns the X and D parts into forces.
The derivative tensor dX/dR is never formed, only its contraction against a
given adjoint.

On the row-distributed fit both parts run in the fit's own tiles
(`row_fit_adjoint` over `isdf_fit_adjoint.fit_rows_adjoints`, and X_mo^T X_bar by
`orbital_rotation_rows`), so no rank forms an array of the grid by a factor's
or the fit's width, and the result is the same bits at every rank count. The
whole forms (`dfactor_adjoint_gauges`, `collocation_adjoint`) serve the
replicated fit; the whole fit adjoint is refused above
`WHOLE_FIT_ADJOINT_MAX_GB` (`require_whole_fit_adjoint`).

One fit adjoint per force: the interpolated exchange skeletons of a force (the
relaxed density's, Sigma_x - v_xc's and the ISDF-K mean field's own)
differentiate the same row fit as the chain wherever their grid is its points,
and that adjoint is linear in its seeds. Inside a force's `one_fit_adjoint`
window each skeleton leaves its request (`PendingFitAdjoint`), and the chain's
assembly makes the seeds of all of them in one sweep over the grid
(`skeleton_tiles.isdf_exchange_sweep`) and contracts them with its own in one
`fit_rows_adjoints` call per fit: the seed-free work (Gram factor,
three-centre pass, collocations, derivative integrals) once, the seed-linear
part per point chain and per separately reported force.

X depends on the geometry three times: through the fit and the collocation,
through the points translating with their atom, and through the local frames
turning with the environment. All three are needed to gate below 1e-4.

An axis of a frame carries a pure gauge sign, and no sign convention is
continuous everywhere, so `continued_frames` carries the convention over from
a reference and differentiates that. Frozen frames turn with the whole
molecule instead: F_i = F0_i Q, with Q the Kabsch rotation of the geometry
onto the reference (`body_frame.BodyFrame`), so a rigid rotation does not move
the molecule against its own interpolation clouds. The point chain carries
dE/dQ = sum_i F0_i^T dE/dF_i through the rotation's derivative, so the force
is the derivative of the energy and carries no net torque.

Derivative-integral signs are measured, not transcribed: pyscf's int2c2e_ip1,
int3c2e_ip1 and int3c2e_ip2 are all +(grad .), so every nuclear derivative
built from them carries a minus.
"""
import threading
from contextlib import contextmanager

import numpy as np
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (ISDF_DUCHEMIN_BLASE, FIT_CHOLESKY_BLOCK,
                                         FIT_REALIZATIONS, ISDF_TEST_SETS,
                                         THREE_CENTER_BLOCK_BYTES,
                                         WHOLE_FIT_ADJOINT_MAX_GB)
import scipy.linalg
from pyscf import df as pyscf_df

from src.Base.factorization.df_distribution import distributed_handles
from src.Base.factorization.distributed_isdf_jk import DistributedISDFJK
from src.environments.environment import dresses_interaction
from src.Base.factorization.isdf_jk import interpolated_exchange, isdf_grid
from src.Base.factorization.separable_ri import (ANGULAR_WEIGHTS, FRAME_DECAY, ao_l_labels,
                                                 content_key, atomic_frames,
                                                 fit_settings, aux_metric_sqrt, fit_M,
                                                 rows_transpose_product,
                                                 screened_layout, fit_test_set_D,
                                                 fit_test_set_layout)
from src.gradients.isdf_fit_adjoint import AdjointSeeds, GaugeSeeds
from src.gradients.ao_product_fit_adjoint import (exchange_skeleton,
                                                  row_fit_adjoints)
from src.gradients.isdf_adjoint_pieces import (GaugeAdjoint, PointChain,
                                               basis_centre_forces,
                                               isdf_exchange_adjoints,
                                               mean_field_point_chain,
                                               point_chain, point_layout,
                                               sqrtm_adjoint,
                                               two_centre_adjoint)
from src.gradients.skeleton_tiles import (ExchangeRequest,
                                          isdf_exchange_seeds,
                                          isdf_exchange_sweep)
from src.Base.factorization.ao_product_fit import three_centre_block
from src.Base.factorization.shell_runs import functions_to_atoms, shell_runs
from src.Base.utils.parallel.mpi_grid import current_comm, lockstep
from src.Base.pyscf.pyscf_interface import exchange_channels
from src.Base.factorization.factor_storage import is_sliced, is_tiled, copied

#: The row-fit adjoint pending on this thread (`one_fit_adjoint`): each
#: simulated rank is a thread assembling its own force.
_PENDING = threading.local()


class FitKey:
    """What a row fit's adjoint is a function of, by content: the test set,
    the molecule, the auxiliary basis, the points, the pair layout (None on
    the AO-product test set, which screens nothing), the tile edge and the
    estimator's settings. Seeds of one key share one call (`contract`):
    `isdf_fit_adjoint.fit_rows_adjoints`, or on the AO-product test set
    `ao_product_fit_adjoint.ao_product_fit_rows_adjoints`.

    eigensystems: the forward fit's `separable_ri.MetricEigensystems`, which
    the call reads instead of decomposing the fit's metrics again; not part
    of the key (what it holds is a function of the key's content)."""

    def __init__(self, mol, auxmol, coords, layout, block, numerics=None,
                 test_set=ISDF_DUCHEMIN_BLASE, eigensystems=None):
        l_max_second, regularization, block_memory_gb = fit_settings(
            numerics, 'l_max_second', 'regularization', 'block_memory_gb')
        if test_set not in ISDF_TEST_SETS:
            raise ValueError(f'test_set={test_set!r} not in {ISDF_TEST_SETS}')
        if (layout is None) != (test_set == 'ao_products'):
            raise ValueError(
                f'the {test_set!r} row fit takes '
                + ('no pair layout' if test_set == 'ao_products'
                   else 'the pair layout its fit kept'))
        self.test_set = test_set
        self.eigensystems = eigensystems
        self.mol, self.auxmol = mol, auxmol
        self.coords, self.layout = np.asarray(coords), layout
        self.block = int(block)
        self.numerics = numerics
        self.settings = dict(l_max_second=int(l_max_second),
                             regularization=float(regularization),
                             block_memory_gb=float(block_memory_gb))
        self.key = (test_set, content_key(mol), content_key(auxmol),
                    self.coords.tobytes(),
                    () if layout is None else
                    tuple(np.asarray(a, dtype=kind).tobytes() for a, kind
                          in zip(layout, (np.int64, np.int64, np.float64))),
                    self.block, tuple(sorted(self.settings.items())))

    def __eq__(self, other):
        return isinstance(other, FitKey) and self.key == other.key

    def __hash__(self):
        return hash(self.key)

    def contract(self, targets):
        """[RowFitAdjoint] of `targets` (`AdjointSeeds`) on this fit."""
        return row_fit_adjoints(self.test_set, self.mol, self.auxmol,
                                self.coords, self.layout, targets,
                                numerics=self.numerics, block=self.block,
                                eigensystems=self.eigensystems)


class PendingFitAdjoint:
    """The interpolated exchange skeletons of one force on `mf`, left for its
    assembly instead of being evaluated one by one (`one_fit_adjoint`).

    A skeleton inside the window deposits its `ExchangeRequest` (`deposit`)
    and returns zeros. The assembly evaluates them (`contract`, from
    `row_fit_adjoint`): one sweep over the grid makes the seeds of the
    deposits, added up, and beside them those of the mean field's own
    skeleton where its force follows (`mean_field`), which is reported apart
    (`isdf_exchange_sweep`); then one `fit_rows_adjoints` call per fit
    contracts them with the chain's. All of the mean field's stand on its one
    fit and point chain. Where those are the chain's too the deposits' seeds
    join the chain's own target, its seeds first
    (`isdf_fit_adjoint.summed_seeds`); else (the chain's frozen frames
    against the mean field's turning ones) they are a target of their own, as
    the mean field's always are, sharing every seed-free part. The deposits'
    share of the force is `settle`'s; the mean field's skeleton waits in
    `stash` for that force (`take`).

    The window holds a second kind of term: a skeleton channel linear in its
    density at the SCF density (a four-centre exchange channel, the
    exchange-correlation grid skeleton) whose caller hands the window
    `hold_skeleton` instead of evaluating. The densities of one channel are
    summed, so the orbital response's skeleton and the static correction's
    take one pass between them; `take_skeletons` hands the sums to the
    assembly (`mean_field_response.held_skeletons`).

    Third, the mean field's own fitted Coulomb skeleton, which the relaxed
    density's pass makes beside its own (`hold_coulomb`) and the mean field's
    force reads (`take_coulomb`).
    """

    def __init__(self, mf, mean_field=False):
        self.mf = mf
        self.mean_field = bool(mean_field)
        self.open = True
        self.deposits = []
        self.share = None
        self.stash = None
        self.skeletons = {}
        self.coulomb = None

    def hold_coulomb(self, auxmol, D, skeleton):
        """Keep the (natm, 3) skeleton of the mean field's Coulomb energy
        fitted on `auxmol` at its density D for the mean field's own force."""
        self.coulomb = (content_key(auxmol), np.array(D, dtype=float), skeleton)

    def take_coulomb(self, auxmol, D):
        """What `hold_coulomb` kept, once; None where nothing was kept or it
        is another fit's or another density's, decided alike on every rank
        (every rank calling)."""
        held, self.coulomb = self.coulomb, None
        if held is None:
            return None
        same = (held[0] == content_key(auxmol)
                and np.array_equal(held[1], np.asarray(D, dtype=float)))
        return held[2] if bool(lockstep(np.array([same]))[0]) else None

    def hold_skeleton(self, channel, g_ao, D):
        """Add g_ao (weight included) to the density held for `channel`,
        ('exchange', omega) or ('xc', None), whose other density is D. Every
        deposit of a channel must carry the same D, the SCF density: the sum
        is one pass only because the channel is linear in g_ao at fixed D."""
        held = self.skeletons.get(channel)
        if held is None:
            self.skeletons[channel] = (np.array(g_ao, dtype=float),
                                       np.asarray(D, dtype=float))
            return
        if not np.array_equal(held[1], np.asarray(D, dtype=float)):
            raise ValueError(
                f'skeleton channel {channel} was held with another density '
                'D: summing the densities is exact only at one D')
        held[0][...] += g_ao

    def take_skeletons(self):
        """{channel: (summed g_ao, D)} in deposit order, emptied."""
        held, self.skeletons = self.skeletons, {}
        return held

    def deposit(self, request):
        """Hold one skeleton's `ExchangeRequest` for the assembly's sweep."""
        self.deposits.append(request)

    def take(self, request):
        """The mean field's exchange skeleton for the `ExchangeRequest`
        `request` where it was contracted ahead, once; else None."""
        if self.stash is None or not _same_request(self.stash[0], request):
            return None
        value, self.stash = self.stash[1], None
        return value

    def contract(self, key=None, seeds=None, chain=None):
        """The chain's own target's `RowFitAdjoint` (None without one), with
        every deposit evaluated in one sweep and contracted in the call of
        its fit; the window closes.

        Where the deposits' fit and point chain are the chain's, their seeds
        pool into the chain's target and their share is inside the chain's
        branches but for the attenuated metrics' term; else all of it adds
        into `share`. The mean field's skeleton rides along where its force
        follows and its fit is one this call contracts, and waits in `stash`.
        """
        self.open = False
        #: (fit, seeds, None) of the chain's own target, then (fit, seeds,
        #: (whose, attenuated metrics' term)) of the swept ones
        targets = [] if seeds is None else [(key, [seeds], None)]
        requests, self.deposits = self.deposits, []
        ahead = self._mean_field_request()
        turning = None
        if requests or ahead is not None:
            fit, turning, mt, X = _exchange_rows_fit(self.mf)
            on_own = seeds is not None and key == fit
            if not requests and not on_own:
                ahead = None        # no call of this fit for it to ride
            asked = {}
            if requests:
                asked['deposits'] = requests
            if ahead is not None:
                asked['mean field'] = [ahead]
            swept = [] if not asked else isdf_exchange_sweep(
                fit.mol, fit.auxmol, fit.coords, fit.layout,
                list(asked.values()), mt=mt, X=X, block=fit.block,
                numerics=fit.numerics, test_set=fit.test_set)[0]
            for whose, (left, two) in zip(asked, swept):
                if whose == 'deposits' and on_own and chain.same(turning):
                    targets[0][1].append(left)
                    self._add_share(lockstep(two))
                else:
                    targets.append((fit, [left], (whose, two)))
        own = None
        for k in dict.fromkeys(k for k, _, _ in targets):
            group = [t for t in targets if t[0] == k]
            outs = k.contract([pool for _, pool, _ in group])
            for (_, _, swept_one), out in zip(group, outs):
                if swept_one is None:
                    own = out
                    continue
                whose, two = swept_one
                value = lockstep(out.fit_centre + out.coll_centre + two
                                 + turning(k.mol, out.fit_points
                                           + out.coll_points))
                if whose == 'deposits':
                    self._add_share(value)
                else:
                    self.stash = (ahead, value)
        return own

    def _mean_field_request(self):
        """The `ExchangeRequest` of the mean field's own force where that
        force follows in this window and has none waiting, else None."""
        if (not self.mean_field or self.stash is not None
                or not mean_field_exchange_wanted(self.mf)):
            return None
        return ExchangeRequest(self.mf.make_rdm1(), None, 1.0,
                               exchange_channels(self.mf))

    def _add_share(self, value):
        self.share = value if self.share is None else self.share + value

    def discard(self):
        """Drop the deposits uncontracted and close the window: the caller
        wanted the orbital branch's inputs only (a relaxed density), so no
        force is assembled and nothing of the fit reaches the nuclei."""
        self.deposits = []
        self.skeletons = {}
        self.open = False

    def settle(self):
        """(natm, 3): the deposits' share of the force, contracted now where
        no chain target took them; 0.0 without any. The window closes."""
        if self.deposits:
            self.contract()
        self.open = False
        share, self.share = self.share, None
        return 0.0 if share is None else share


def continued_frames(mol, frames_ref, decay=FRAME_DECAY):
    """`atomic_frames` with each axis matched to a reference frame.

    Axis k is the raw axis with the largest |overlap| with frames_ref[i, k],
    signed to make that overlap positive, so the convention varies continuously
    with the geometry instead of following `eigh`'s arbitrary output sign. A
    proper rotation is restored at the end, since matching may leave an odd
    number of flips.
    """
    raw = atomic_frames(mol, decay=decay)[0]
    out = np.empty_like(raw)
    for i in range(mol.natm):
        taken = []
        for k in range(3):
            ov = raw[i] @ frames_ref[i, k]
            cand = [j for j in range(3) if j not in taken]
            j = cand[int(np.argmax(np.abs(ov[cand])))]
            taken.append(j)
            out[i, k] = raw[i, j] * (1.0 if ov[j] >= 0 else -1.0)
        if np.linalg.det(out[i]) < 0:
            # the reference is a proper rotation, so an odd number of flips
            # means the least-determined axis should carry the parity
            ov = np.abs([out[i, k] @ frames_ref[i, k] for k in range(3)])
            out[i, int(np.argmin(ov))] *= -1.0
    return out


def collocation_adjoint(mol, coords, Xao_bar, pts_local, atom_of_point,
                        frames=None, decay=FRAME_DECAY, with_frames=True,
                        body=None):
    """(natm, 3) gradient of sum_{g,mu} Xao_bar[g,mu] chi_mu(r_g).

    The orbital-basis case: AO centres plus the shared point chain.
    `Xao_bar` is the adjoint on the AO-basis collocation; from an adjoint on
    X_mo = X_ao C it is X_bar C^T.
    """
    centre, P = basis_centre_forces(mol, coords, Xao_bar)
    return centre + point_chain(mol, P, pts_local, atom_of_point, frames=frames,
                                decay=decay, with_frames=with_frames,
                                body=body)


# ---------------------------------------------------------------------------
# the fit: adjoint of the regularized least-squares estimator
# ---------------------------------------------------------------------------

def fit_adjoint(D, F, M_bar, numerics=None):
    """(D_bar, F_bar) of sum_{beta k} M_bar[beta,k] M[beta,k], M from `fit_M`.

    `fit_M` row-balances D, forms a regularized Gram matrix and solves

        s_k = ||D[k,:]||,   d = 1/s,   Dt = d D
        G   = Dt Dt^T + reg I
        M   = (F Dt^T) G^-1 d

    so the reverse pass is that read backwards. With B = A G^-1 (A = F Dt^T)
    and A_bar = B_bar G^-1, the inverse contributes

        G_bar = -G^-1 A^T B_bar G^-1 = -B^T A_bar,

    low rank and formed from those two single solves -- the row fit's
    G_bar = -W Z^T (`isdf_fit_adjoint.fit_rows_adjoints`). No dM/dR is ever
    formed, and G is the matrix the forward pass already factorized.

    Nothing here forms G^-1. G is floored by `regularization` and reaches a
    large condition number on a large basis. Applying G^-1 to the
    (nk, nk) product A^T B_bar and again to its result carries a last-bit
    change of M_bar about 1e4 times further than the low-rank form does, as
    on the row fit (tests/test_fit_adjoint_stability.py), and an explicit
    inverse loses most of double precision. G is symmetric positive definite,
    so one Cholesky factorization serves every solve.
    """
    regularization, = fit_settings(numerics, 'regularization')
    s = np.sqrt(np.einsum('kr,kr->k', D, D))
    s = np.where(s == 0.0, 1.0, s)
    d = 1.0 / s
    Dt = D * d[:, None]
    G = Dt @ Dt.T
    G[np.diag_indices_from(G)] += regularization
    cho = scipy.linalg.cho_factor(G, lower=True)
    del G
    A = F @ Dt.T
    B = scipy.linalg.cho_solve(cho, A.T).T      # A G^-1, G symmetric

    B_bar = M_bar * d[None, :]
    d_bar = np.einsum('bk,bk->k', M_bar, B)
    A_bar = scipy.linalg.cho_solve(cho, B_bar.T).T
    del A, B_bar, cho
    # G_bar = -G^-1 A^T B_bar G^-1 = -B^T A_bar: low rank, from the two
    # single solves already made, never G^-1 applied to an (nk, nk) product
    G_bar = -(B.T @ A_bar)
    del B
    F_bar = A_bar @ Dt
    # Dt_bar = A_bar^T F + (G_bar + G_bar^T) Dt, the Dt term formed first so
    # that Dt is gone before the F term: three arrays of D's shape at most
    S = G_bar + G_bar.T
    del G_bar
    Dt_bar = S @ Dt
    del S, Dt
    Dt_bar += A_bar.T @ F
    del A_bar

    d_bar = d_bar + np.einsum('kr,kr->k', Dt_bar, D)
    s_bar = -d_bar * d ** 2                    # d = 1/s
    D_bar = Dt_bar
    D_bar *= d[:, None]
    c = s_bar / s                              # s = ||D[k,:]||
    for r0 in range(0, len(c), FIT_CHOLESKY_BLOCK):
        r1 = r0 + FIT_CHOLESKY_BLOCK
        D_bar[r0:r1] += c[r0:r1, None] * D[r0:r1]
    return D_bar, F_bar


# ---------------------------------------------------------------------------
# the grid itself: the fit error differentiated in the interpolation points
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# the D factor: D = M^T V^(1/2), all the way back to the nuclei
# ---------------------------------------------------------------------------


def three_centre_adjoint(mol, auxmol, G3, omega=0.0, max_bytes=THREE_CENTER_BLOCK_BYTES):
    """(natm, 3) gradient of sum_{mn P} G3[m,n,P] (mn|P).

    omega != 0 takes the erf-attenuated operator, set on both molecules since
    `aux_e2` reads the range parameter from the combined environment.

    G3 is not symmetric in (m, n), because the ISDF test set pairs every AO with
    only the low-l ones, so the two orbital positions are contracted separately.
    The derivative integrals are contracted where they are made, blocked over
    the shells of the differentiated index, since a whole (3, nao, nao, naux)
    tensor is gigabytes on a large system.
    """
    nao, naux = mol.nao_nr(), auxmol.nao_nr()
    ao_loc = mol.ao_loc_nr()
    t_first, t_second = np.zeros((3, nao)), np.zeros((3, nao))
    t_aux = np.zeros((3, naux))
    per_ao = 3 * int(nao) * int(naux) * 8
    with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
        for sh0, sh1 in shell_runs(mol.ao_loc_nr(), max_bytes // int(per_ao)):
            a0, a1 = ao_loc[sh0], ao_loc[sh1]
            run = (sh0, sh1, a0, a1)
            d1 = three_centre_block(mol, auxmol, run, 'int3c2e_ip1', 3)
            # minus, for the same reason as the two-centre case
            t_first[:, a0:a1] = -np.einsum('xmnP,mnP->xm', d1, G3[a0:a1],
                                           optimize=True)
            t_second[:, a0:a1] = -np.einsum('xnmP,mnP->xn', d1, G3[:, a0:a1],
                                            optimize=True)
            del d1
            d2 = three_centre_block(mol, auxmol, run, 'int3c2e_ip2', 3)
            t_aux -= np.einsum('xmnP,mnP->xP', d2, G3[a0:a1], optimize=True)
            del d2
    grad = functions_to_atoms(t_first, mol) + functions_to_atoms(t_second, mol)
    return grad + functions_to_atoms(t_aux, auxmol)


def product_pairs(mol, numerics=None):
    """(mu, nu, weight) of every pair of the test set's product basis, (all
    AOs) x (AOs with l <= l_max_second), in `fit_test_set_layout`'s order.

    These are the columns the Gram matrix of `fit_M_streaming` and
    `fit_rows` sums over, screened or not: S = (A A^T) o (B B^T) is the
    product form of D D^T over all of them, while F D^T keeps the screened
    ones. A frozen `fit_test_set_layout` is a subsequence of this list.
    """
    l_max_second, = fit_settings(numerics, 'l_max_second')
    l_ao = ao_l_labels(mol)
    second = np.flatnonzero(l_ao <= l_max_second)
    w = np.array([ANGULAR_WEIGHTS.get(l_ao[j], 1.0) for j in second])
    nao = mol.nao_nr()
    return (np.repeat(np.arange(nao), len(second)), np.tile(second, nao),
            np.tile(w, nao))


def whole_fit_adjoint_gb(nao, naux, npoint, ngram):
    """GB the fit adjoint formed whole holds at once on one rank: the test
    set over `ngram` product pairs and the auxiliaries, (npoint, ngram +
    naux), three times (D_test, its adjoint, one temporary), F of that
    width, and the (nao, nao, naux) three-centre tensor with its adjoint."""
    width = ngram + naux
    return 8 * (3 * npoint * width + naux * width
                + 2 * nao * nao * naux) / 1e9


def require_whole_fit_adjoint(nao, naux, npoint, ngram, what):
    """`whole_fit_adjoint_gb`, refused above `WHOLE_FIT_ADJOINT_MAX_GB`
    before any of those arrays exists; the row fit's adjoint serves the same
    estimator in grid-row tiles."""
    gb = whole_fit_adjoint_gb(nao, naux, npoint, ngram)
    if gb > WHOLE_FIT_ADJOINT_MAX_GB:
        raise MemoryError(
            f'{what} forms the fit adjoint whole: the test set over every '
            f'product pair, ({npoint}, {ngram} + {naux}), three times, F and '
            f'the ({nao}, {nao}, {naux}) three-centre tensor with its '
            f'adjoint, {gb:.3g} GB on every rank, above '
            f'WHOLE_FIT_ADJOINT_MAX_GB = {WHOLE_FIT_ADJOINT_MAX_GB:g} GB. Use '
            f"the row fit, fit='rows' (a FrozenFactorization with "
            f"sliced=True, fit='rows'; the default of the exchange "
            f'skeletons), whose adjoint runs in the grid-row tiles of '
            f'`isdf_fit_adjoint.fit_rows_adjoint`.')
    return gb


def dfactor_adjoint_gauges(mol, auxmol, coords, gauges, layout, pts_local,
                           atom_of_point, frames=None, decay=FRAME_DECAY,
                           numerics=None,
                           with_frames=True, gram_layout=None, body=None):
    """(natm, 3) gradient of sum over `gauges` of sum_{gP} D_bar[g,P] D[g,P].

    The whole D branch. Split D into the fit and the metric root, run the fit's
    Z-vector (`fit_adjoint`), then land the test-set adjoints on integrals.

        D[g,P] = sum_Q M[Q,g] Vh[Q,P]      Mbar = Vh Dbar^T,  Vhbar = M Dbar
        Mbar  --fit_adjoint-->  (Dtest_bar, F_bar)
        Dtest  columns are collocations: AO pairs, then auxiliaries
        F      columns are w_c V^-1 (mu nu|.) for pairs, and the
               identity for auxiliaries, which therefore contributes nothing
        Vh     contributes through the square-root Frechet adjoint, and V^-1
               inside F contributes a second term to V_bar

    Each gauge is a `GaugeAdjoint`, or the bare (D_bar, environment) pair. A
    solvated target carries two gauges of one fit, since the self-energy screens
    bare while the kernel keeps the cavity. Everything below the metric root is
    common to them, so the fit is built once and each gauge contributes its own
    adjoints to shared accumulators. Both bases collocate on the same points, so
    their centre terms differ but the point and frame chain is shared.

    gram_layout: the (mu, nu, weight) pairs the Gram matrix and the row
    balancing sum over; None is every product pair (`product_pairs`), the
    estimator of `fit_M_streaming` and `fit_rows`. Its columns beyond
    `layout`'s enter D_test and carry F = 0, so they reach the force through
    the collocation alone. Refused above `WHOLE_FIT_ADJOINT_MAX_GB`
    (`require_whole_fit_adjoint`).
    """
    if gram_layout is None:
        gram_layout = product_pairs(mol)
    require_whole_fit_adjoint(mol.nao_nr(), auxmol.nao_nr(), len(coords),
                              len(gram_layout[0]), 'dfactor_adjoint_gauges')
    mu, nu, wc = layout
    naux = auxmol.nao_nr()
    ao = mol.eval_gto('GTOval_sph', coords)
    V = auxmol.intor('int2c2e', aosym='s1')

    e3c = pyscf_df.incore.aux_e2(mol, auxmol, intor='int3c2e', aosym='s1')
    e3c = e3c.reshape(mol.nao_nr(), mol.nao_nr(), naux)
    g_cols = e3c[mu, nu, :].T                              # (naux, npair)
    # the adjoint on (mu nu|P) in the integrals' own memory order, which the
    # derivative contraction's BLAS calls read; zeros stay unmapped until used
    G3 = np.zeros_like(e3c)
    del e3c
    F_pairs = np.linalg.solve(V, g_cols) * wc[None, :]
    del g_cols
    gmu, gnu, gw = gram_layout
    cols = pair_positions(layout, gram_layout, mol.nao_nr())
    F = np.zeros((naux, len(gmu) + naux))
    F[:, cols] = F_pairs
    F[:, len(gmu):] = np.eye(naux)
    del F_pairs
    ngram = len(gmu)
    D_test = fit_test_set_D(mol, auxmol, coords, (gmu, gnu, gw))
    M = fit_M(D_test, F, numerics)

    V_bar = np.zeros_like(V)
    ao_bar = np.zeros_like(ao)
    aux_bar = np.zeros((len(coords), auxmol.nao_nr()))
    env_grad = None
    for gauge in gauges:
        gauge = gauge if isinstance(gauge, GaugeAdjoint) else GaugeAdjoint(*gauge)
        D_bar, environment = gauge.d_bar, gauge.environment
        dressed = dresses_interaction(environment, auxmol)
        # a bare gauge's root V^(1/2) takes an adjoint as a dressed one's
        # does (the split partition's static half on the bare interaction);
        # only a vtilde adjoint has nowhere to land
        if not dressed and gauge.kernel_bar is not None:
            raise ValueError(
                f'{environment!r} dresses nothing, so this gauge has no '
                'vtilde for a kernel adjoint to land on; it belongs to the '
                'gauge that carries the environment')
        V_gauge = V + environment.aux_kernel(auxmol) if dressed else V
        Vh = aux_metric_sqrt(auxmol, environment, V=V)

        M_bar = Vh @ D_bar.T                               # (naux, nk)
        Vh_bar = M @ D_bar                                 # (naux, naux)
        if gauge.root_bar is not None:
            Vh_bar = Vh_bar + gauge.root_bar
        Dtest_bar, F_bar = fit_adjoint(D_test, F, M_bar, numerics)

        # --- the metric: the root of the dressed gauge, and the bare V^-1
        # inside F's pair columns. Y is the adjoint on V_env and reaches V and
        # vtilde alike.
        Y = sqrtm_adjoint(V_gauge, Vh_bar)
        Fp_bar = F_bar[:, cols]
        VinvFb = np.linalg.solve(V, Fp_bar)                # (naux, npair)
        V_bar += Y - F[:, cols] @ VinvFb.T
        g_bar = VinvFb * wc[None, :]                       # adjoint on (mu nu|P)
        np.add.at(G3, (mu, nu), g_bar.T)
        if dressed:
            # V_gauge = V + vtilde, so Y is the adjoint on both; a term that
            # differentiated vtilde alone adds only here.
            kernel_bar = (Y if gauge.kernel_bar is None
                          else Y + gauge.kernel_bar)
            k_grad = environment.aux_kernel_adjoint(auxmol, kernel_bar)
            env_grad = k_grad if env_grad is None else env_grad + k_grad

        # --- the test set's collocations, sharing one point chain, in blocks
        # of grid rows: each element still adds its pairs in the same order
        for r0 in range(0, len(coords), FIT_CHOLESKY_BLOCK):
            r1 = r0 + FIT_CHOLESKY_BLOCK
            pair_bar = Dtest_bar[r0:r1, :ngram] * gw[None, :]
            np.add.at(ao_bar[r0:r1].T, gmu,
                      (pair_bar * ao[r0:r1, gnu]).T)       # chi_mu's slot
            np.add.at(ao_bar[r0:r1].T, gnu,
                      (pair_bar * ao[r0:r1, gmu]).T)       # chi_nu's slot
            del pair_bar
        aux_bar += Dtest_bar[:, ngram:]
        # nothing of this gauge's test-set width outlives it into the next
        del Dtest_bar, F_bar, Fp_bar, VinvFb, g_bar
    del D_test, F, M

    grad = two_centre_adjoint(auxmol, V_bar) + three_centre_adjoint(mol, auxmol, G3)
    if env_grad is not None:
        grad = grad + env_grad
    c_ao, P = basis_centre_forces(mol, coords, ao_bar)
    c_aux, P_aux = basis_centre_forces(auxmol, coords, aux_bar)
    grad += c_ao + c_aux
    grad += point_chain(mol, P + P_aux, pts_local, atom_of_point, frames=frames,
                        decay=decay, with_frames=with_frames, body=body)
    return grad


def row_fit_adjoint(mol, auxmol, coords, d_bar, x_bar, mo_coeff, layout,
                    pts_local, atom_of_point, frames=None, decay=FRAME_DECAY,
                    with_frames=True, block=None, pending=None, body=None,
                    gauges=(), test_set=ISDF_DUCHEMIN_BLASE,
                    eigensystems=None):
    """(g_collocation, g_fit, held): the collocation branch of X_bar and the
    fit branch of D_bar on the row-distributed fit, `fit_rows`' estimator on
    the frozen `layout` (its Gram matrix over every product pair), or with
    test_set 'ao_products' the AO-product row fit's (layout None,
    `ao_product_fit_adjoint.ao_product_fit_rows_adjoints`).

    d_bar is the BARE gauge's adjoint (None where no target reads it);
    gauges: `GaugeAdjoint`s of dressed factors on the same fit, each with
    the environment that dresses its metric root, which ride the same call
    as `isdf_fit_adjoint.GaugeSeeds` -- `dfactor_adjoint_gauges`' gauges, in
    the fit's tiles. A gauge whose environment dresses nothing is the bare
    factor itself (the static half of a split continuum on the bare
    interaction): its D adjoint joins d_bar and its root adjoint the bare
    root's (`AdjointSeeds.root_bar`), as `dfactor_adjoint_gauges` lands it;
    a vtilde adjoint on it is refused (it has no vtilde).

    `isdf_fit_adjoint.fit_rows_adjoints` runs both in the fit's tiles and
    returns their centre terms and point adjoints, the same bits on every
    rank at every rank count; the point and frame chain closes them here, on
    the (nk, 3) point adjoints, which are not grid-by-width.
    `dfactor_adjoint_gauges` with `gram_layout=product_pairs(mol)` and
    `collocation_adjoint` are the same derivatives formed whole, to the
    rounding of the fit's balanced Gram matrix.

    pending: the force's `PendingFitAdjoint`, whose skeletons' seeds ride
    the same call (`PendingFitAdjoint.contract`); a skeleton pooled into
    this target arrives inside these two branches. eigensystems: the
    forward fit's `separable_ri.MetricEigensystems` (`FitKey`), or None.
    """
    key = FitKey(mol, auxmol, coords, layout,
                 FIT_CHOLESKY_BLOCK if block is None else block,
                 test_set=test_set, eigensystems=eigensystems)
    chain = PointChain(pts_local, atom_of_point, frames, with_frames, decay,
                       body=body)
    dressed, bare, bare_root = [], [d_bar], []
    for g in gauges:
        if not dresses_interaction(g.environment, auxmol):
            if g.kernel_bar is not None:
                raise ValueError(
                    f'{g.environment!r} dresses nothing, so this gauge has no '
                    'vtilde for a kernel adjoint to land on')
            bare.append(g.d_bar)
            bare_root.append(g.root_bar)
            continue
        dressed.append(GaugeSeeds(g.d_bar, g.environment,
                                  root_bar=g.root_bar,
                                  kernel_bar=g.kernel_bar))
    seeds = AdjointSeeds(d_bar=_bare_sum(bare), x_bar=x_bar, mo_coeff=mo_coeff,
                         gauges=dressed, root_bar=_bare_sum(bare_root))
    adjoint = (key.contract([seeds])[0] if pending is None
               else pending.contract(key, seeds, chain))
    g_coll = adjoint.coll_centre + chain(mol, adjoint.coll_points)
    g_fit = adjoint.fit_centre + chain(mol, adjoint.fit_points)
    return g_coll, g_fit, adjoint.held


def _bare_sum(values):
    """The sum of the adjoints `values` on one array (None where none),
    whole or `GridTileRows`, added in their order onto a copy of the first
    tiled one (a tiled sum stays in tiles; `GridTileRows` adds whole arrays
    by its own tiles), else of the first."""
    values = [v for v in values if v is not None]
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    tiled = [i for i, v in enumerate(values) if is_tiled(v)]
    first = values.pop(tiled[0] if tiled else 0)
    out = copied(first, float)
    for v in values:
        out += v
    return out


def orbital_rotation_rows(x_mo, x_bar, block=None):
    """Y = X_mo^T X_bar, the orbital-rotation gradient of an adjoint on
    X_mo = X_ao C, from grid rows: `SlicedFactors` over the current ranks,
    or X_mo whole on one. `separable_ri.rows_transpose_product` in fixed
    tiles of `block` points: no rank holds X_mo whole, and Y is the same
    bits at every rank count."""
    if is_sliced(x_mo):
        comm = x_mo.require(current_comm()).comm
        return rows_transpose_product(x_mo.X_mo, x_mo.rows[0], x_bar,
                                      block=block, comm=comm)
    return rows_transpose_product(x_mo, 0, x_bar, block=block)

def pair_positions(layout, gram_layout, nao):
    """Where each (mu, nu) of `layout` sits in `gram_layout`, both in
    ascending (mu, nu) order; a pair the Gram layout lacks is refused."""
    key = np.asarray(gram_layout[0]) * nao + np.asarray(gram_layout[1])
    want = np.asarray(layout[0]) * nao + np.asarray(layout[1])
    pos = np.searchsorted(key, want)
    if (np.any(pos >= len(key))
            or not np.array_equal(key[np.minimum(pos, len(key) - 1)], want)):
        raise ValueError('the F test set holds pairs the Gram layout does not')
    return pos


# ---------------------------------------------------------------------------
# the interpolated exchange: E_K = -(a_x/4) sum_PQ Z_PQ W_PQ^2, W = X D X^T
# ---------------------------------------------------------------------------


def isdf_fock_partial_exchange(mf, gamma, channels=None, fit=None):
    """(natm, 3) exchange half of a folded Fock partial, from ISDF factors.

    The folded two-particle density Gamma_abcd = gamma_ab D_cd - gamma_ac D_bd/2
    contributes -(w/2) Tr[gamma K[D]] per channel, while the SCF energy is
    -(a_x/4) Tr[D K[D]]. So the bilinear coefficient is twice the SCF's, not
    eight times.

    A finite difference cannot fix that factor, since the reference and the
    analytic side share it. What pins it is agreement with
    `fock_partial_skeleton_df` at the same gamma.

    `channels` overrides the reference's own, because
    `qp_xc_correction_skeleton` needs Sigma_x - v_xc, one full-range unit minus
    each of the reference's channels. `fit` is `isdf_exchange_skeleton`'s.
    """
    C = mf.mo_coeff
    g_ao = C @ (0.5 * (gamma + gamma.T)) @ C.T
    return isdf_exchange_skeleton(mf, dm=g_ao, dm_other=mf.make_rdm1(),
                                  prefactor=2.0, channels=channels, fit=fit)


def exchange_fit(fit=None):
    """The realization of the fit an ISDF exchange skeleton differentiates,
    both of the SCF's estimator: `fit` as given, else 'rows', the row fit's
    tiles on any rank count (the distributed ISDF-K SCF's own). The whole form
    ('replicated') differentiates the same estimator through the dense Gram
    matrix, whose conditioning holds it to 1e-8 of the SCF energy's derivative
    on ethylene/cc-pVDZ PBE0 (one reassociation of it moves the force 2.1e-8)
    where the rows reach 5e-10."""
    if fit is None:
        return 'rows'
    if fit not in FIT_REALIZATIONS:
        raise ValueError(f'fit={fit!r}: one of {FIT_REALIZATIONS}')
    return fit


def isdf_scf_handle(mf):
    """The `DistributedISDFJK` a distributed ISDF-K SCF left on `mf` for the
    current ranks, or None."""
    handles = distributed_handles(mf)
    if handles is None or not isinstance(handles[0], DistributedISDFJK):
        return None
    return handles[0]


def isdf_exchange_skeleton(mf, dm=None, dm_other=None, prefactor=1.0,
                           channels=None, fit=None):
    """(natm, 3) of d/dR E_K^ISDF with the density matrix held fixed.

    The whole ISDF branch of the force: the collocation's adjoint, the fit's
    Z-vector, and the derivative integrals underneath them. Z = M^T V M is
    differentiated as it is built in `z_mode='dense'`. `z_mode='factored'` holds
    L = V^(1/2) M instead, and its Z differs by the modes the square root
    truncates, which is negligible on a bare Coulomb metric.

    fit: 'replicated' rebuilds the fit whole below, W and Z (M, M) and the
    Gram matrix (M, M) on every rank, and is refused above
    `WHOLE_FIT_ADJOINT_MAX_GB`; 'rows' is `_exchange_skeleton_rows`, in the
    row fit's grid-row tiles over the ranks; None is `exchange_fit`'s choice.
    On the AO-product test set 'rows' is the same skeleton on the AO-product
    row fit, and 'replicated' its whole reverse pass
    (`ao_product_fit_adjoint.exchange_skeleton`).
    """
    fit = exchange_fit(fit)
    dm = mf.make_rdm1() if dm is None else np.asarray(dm)
    channels = exchange_channels(mf) if channels is None else list(channels)
    if (fit == 'replicated'
            and getattr(mf.with_df, 'test_set', None) == 'ao_products'):
        return exchange_skeleton(mf, dm, dm_other, prefactor, channels)
    if fit == 'rows':
        return _exchange_skeleton_rows(mf, dm, dm_other, prefactor, channels)
    with_df = mf.with_df
    require_placed_grid(with_df, 'the ISDF exchange skeleton')
    mol, auxmol, crd = with_df.mol, with_df.fit_mole(), with_df.coords
    nao, naux = mol.nao_nr(), auxmol.nao_nr()

    # The fit is rebuilt, not taken from the mean field, so that the function
    # differentiated is a single realization of the SCF's estimator
    # (`fit_M_streaming`: the Gram matrix over every product pair, F over the
    # screened ones): `fit_adjoint` reverses `fit_M` on D over every
    # product pair with F zero on the screened ones. Taking the SCF's own M
    # instead mixes two realizations, which on water/cc-pVDZ differ by
    # 1.1e-08 relative in the fit's near-null space and move this force by
    # 3.5e-08 Ha/Bohr on Hartree-Fock, above the 1e-8 floor.
    gram = product_pairs(mol, numerics=with_df.numerics)
    gmu, gnu, gw = gram
    ngram = len(gmu)
    require_whole_fit_adjoint(nao, naux, len(crd), ngram,
                              "isdf_exchange_skeleton(fit='replicated')")
    # the pair columns the SCF's fit kept: a walk's frozen layout, else the
    # screen at these points
    layout = (with_df.pair_layout if with_df.pair_layout is not None else
              fit_test_set_layout(mol, crd, numerics=with_df.numerics))
    mu, nu, wc = layout
    cols = pair_positions(layout, gram, nao)
    D_test = fit_test_set_D(mol, auxmol, crd, gram)
    V = auxmol.intor('int2c2e', aosym='s1')
    e3c = pyscf_df.incore.aux_e2(mol, auxmol, intor='int3c2e',
                                 aosym='s1').reshape(nao, nao, naux)
    F = np.zeros((naux, ngram + naux))
    F[:, cols] = np.linalg.solve(V, e3c[mu, nu, :].T) * wc[None, :]
    F[:, ngram:] = np.eye(naux)
    M = fit_M(D_test, F, with_df.numerics)
    X = mol.eval_gto('GTOval_sph', crd)

    # One channel per exchange operator, sharing the fit. The ISDF route keeps
    # the bare M and builds Z_w = M^T V_w M, which is what holds
    # K_SR + K_LR = K_bare, so a range-separated hybrid adds metrics and not
    # fits. W = X dm X^T is the same for every channel and is never rebuilt.
    X_bar = np.zeros((len(crd), nao))
    M_bar = np.zeros_like(M)
    V_bar = np.zeros_like(V)
    attenuated = []
    for omega, weight in channels:
        if weight == 0.0:
            continue
        if omega == 0.0:
            V_w = V
        else:
            with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
                V_w = auxmol.intor('int2c2e', aosym='s1')
        xb, Z_bar = isdf_exchange_adjoints(X, M.T @ (V_w @ M), dm,
                                           prefactor * weight, dm_other)
        # Z = M^T V M: M sits on both sides of a symmetric adjoint, V between.
        X_bar += xb
        M_bar += 2.0 * (V_w @ M) @ Z_bar
        if omega == 0.0:
            V_bar += M @ Z_bar @ M.T
        else:
            attenuated.append((omega, M @ Z_bar @ M.T))
    Dtest_bar, F_bar = fit_adjoint(D_test, F, M_bar, with_df.numerics)

    # F's pair columns are w_c V^-1 (mu nu|P), so they reach the metric a
    # second time and the three-centre integrals once; its screened columns
    # are zero and its auxiliary block the identity, and neither
    # contributes.
    VinvFb = np.linalg.solve(V, F_bar[:, cols])
    V_bar -= F[:, cols] @ VinvFb.T
    G3 = np.zeros_like(e3c)
    np.add.at(G3, (mu, nu), (VinvFb * wc[None, :]).T)

    # One collocation adjoint for both slots: the exchange's own X and the
    # test set's AO pairs are the same evaluation on the same points.
    ao_bar = X_bar.copy()
    pair_bar = Dtest_bar[:, :ngram] * gw[None, :]
    np.add.at(ao_bar.T, gmu, (pair_bar * X[:, gnu]).T)
    np.add.at(ao_bar.T, gnu, (pair_bar * X[:, gmu]).T)

    # The attenuated metrics reach the fit nowhere else -- F is built on the
    # bare operator -- so they contribute through their own derivative alone.
    grad = (two_centre_adjoint(auxmol, V_bar)
            + three_centre_adjoint(mol, auxmol, G3))
    for omega, vb in attenuated:
        grad = grad + two_centre_adjoint(auxmol, vb, omega=omega)
    c_ao, P = basis_centre_forces(mol, crd, ao_bar)
    c_aux, P_aux = basis_centre_forces(auxmol, crd, Dtest_bar[:, ngram:])
    grad += c_ao + c_aux
    pts_local, owner = point_layout(mol, with_df.grid_radii,
                                    with_df.grid_origins)
    return grad + mean_field_point_chain(with_df, mol, pts_local,
                                         owner)(mol, P + P_aux)


def _exchange_skeleton_rows(mf, dm, dm_other, prefactor, channels):
    """`isdf_exchange_skeleton` on the row fit (`skeleton_tiles`), rank 0's
    on every rank.

    The grid is the mean field's own, from its placed points or, where the
    distributed SCF left its ISDFJK unbuilt, from the same `isdf_grid` call
    that SCF's handle placed its points with; the handle's M^T and
    collocation tiles are reused rather than refitted. The pair layout is
    the one the SCF's fit kept: a walk's frozen layout (`ISDFJK.pair_layout`),
    else the row fit's own screen at these points.

    Inside a force's `one_fit_adjoint` window nothing is run here: the
    request goes to the window and this returns zeros, the skeleton arriving
    with the assembly's one sweep and one call; a mean-field skeleton that
    call contracted ahead is read from it. Where
    every operator's channels sum to a zero weight -- a pure functional's
    exchange, or Sigma_x - v_xc on Hartree-Fock -- E_K is zero and nothing
    is run.
    """
    weights = {}
    for omega, weight in channels:
        weights[omega] = weights.get(omega, 0.0) + weight
    if not any(weight != 0.0 for weight in weights.values()):
        return np.zeros((mf.mol.natm, 3))
    pending = pending_fit_adjoint(mf)
    if pending is not None:
        request = ExchangeRequest(dm, dm_other, prefactor, channels)
        ahead = pending.take(request)
        if ahead is not None:
            return ahead
        if pending.open:
            require_placed_grid(mf.with_df, 'the ISDF exchange skeleton')
            pending.deposit(request)
            return np.zeros((mf.mol.natm, 3))
    key, chain, mt, X = _exchange_rows_fit(mf)
    seeds, two, _ = isdf_exchange_seeds(
        key.mol, key.auxmol, key.coords, key.layout, dm, dm_other=dm_other,
        prefactor=prefactor, channels=channels, mt=mt, X=X, block=key.block,
        numerics=key.numerics, test_set=key.test_set)
    adjoint = key.contract([seeds])[0]
    centre = adjoint.fit_centre + adjoint.coll_centre + two
    return lockstep(centre + chain(key.mol, adjoint.fit_points
                                   + adjoint.coll_points))


def _exchange_rows_fit(mf):
    """(FitKey, PointChain, M^T tiles, X tiles) of the row fit the ISDF-K
    mean field's exchange skeleton differentiates: its grid, the distributed
    SCF's tiles where it carries them (None elsewhere), and its points'
    chain, which follows the atomic frames of each geometry, or the frozen
    ones the fit was placed on (`mean_field_point_chain`)."""
    with_df = mf.with_df
    require_placed_grid(with_df, 'the ISDF exchange skeleton')
    if getattr(with_df, 'test_set', None) == 'ao_products':
        return _ao_exchange_rows_fit(mf)
    mol = with_df.mol
    handle = isdf_scf_handle(mf)
    if with_df.coords is not None:
        coords, radii, origins = (with_df.coords, with_df.grid_radii,
                                  with_df.grid_origins)
    else:
        coords, radii, origins = lockstep(isdf_grid(
            mol, counts=with_df.counts if with_df.named_counts else None,
            radii=with_df.radii, auxbasis=with_df.grid_auxbasis,
            n_start=with_df.n_start, return_info=True,
            frames=with_df.frozen_frames,
            runtime_radii=with_df.numerics.isdf.runtime_radii))
    if handle is not None and not np.array_equal(handle.coords, coords):
        raise RuntimeError(
            "the distributed SCF's interpolation points are not this mean "
            "field's grid, so its fit is not the one the energy used")
    # the exchange fit's set (`ISDFJK.fit_auxbasis`), not J's
    auxmol = (handle.fit_auxmol if handle is not None
              else with_df.fit_mole())
    block = handle.tile if handle is not None else FIT_CHOLESKY_BLOCK
    layout = (with_df.pair_layout if with_df.pair_layout is not None else
              screened_layout(mol, coords, numerics=with_df.numerics,
                              block=block))
    key = FitKey(mol, auxmol, coords, layout, block,
                 numerics=with_df.numerics)
    pts_local, owner = point_layout(mol, radii, origins)
    chain = mean_field_point_chain(with_df, mol, pts_local, owner)
    if handle is None:
        return key, chain, None, None
    return key, chain, handle.MT, handle.X


def _ao_exchange_rows_fit(mf):
    """`_exchange_rows_fit` on the AO-product test set: the mean field's
    points (its own, the distributed SCF's, or placed as its build places
    them), the clouds of its pivoted selection or of its grid, and no pair
    layout (the test set screens nothing)."""
    with_df = mf.with_df
    mol = with_df.mol
    handle = isdf_scf_handle(mf)
    radii, origins = with_df.grid_radii, with_df.grid_origins
    if with_df.coords is not None:
        coords = with_df.coords
    elif handle is not None and handle.coords is not None:
        coords = handle.coords
    else:
        coords, radii, origins = lockstep(with_df.place_grid())
    if with_df.selection is None and radii is None:
        # a mean field that never placed its grid (one converged on another's
        # distributed slices): its build's own placement, the pivoted
        # selection among it, which the clouds must be
        placed_here, radii, origins = lockstep(with_df.place_grid())
        if not np.allclose(placed_here, coords, rtol=0.0, atol=1e-10):
            raise RuntimeError(
                "the points this mean field places are not the ones its "
                "distributed slices were fitted on, so its point chain "
                "would differentiate another fit")
    if with_df.selection is not None:
        pts_local, owner = with_df.selection
    else:
        pts_local, owner = point_layout(mol, radii, origins)
    if handle is not None and not np.array_equal(handle.coords, coords):
        raise RuntimeError(
            "the distributed SCF's interpolation points are not this mean "
            "field's grid, so its fit is not the one the energy used")
    if len(owner) != len(coords):
        raise RuntimeError(
            f'the mean field\'s fit holds {len(coords)} points and its point '
            f'chain {len(owner)}: the chain would differentiate another fit')
    # the exchange fit's set (`ISDFJK.fit_auxbasis`), not J's
    auxmol = (handle.fit_auxmol if handle is not None
              else with_df.fit_mole())
    block = handle.tile if handle is not None else FIT_CHOLESKY_BLOCK
    key = FitKey(mol, auxmol, coords, None, block, numerics=with_df.numerics,
                 test_set='ao_products')
    chain = mean_field_point_chain(with_df, mol, pts_local, owner)
    if handle is None:
        return key, chain, None, None
    return key, chain, handle.MT, handle.X


def require_placed_grid(with_df, what):
    """Raise if the ISDF factorization's points were handed in from outside
    (`coords` set, `grid_radii` None): the point chain needs the radii that
    placed them and which atom owns which point, and neither is known."""
    if with_df.coords is not None and with_df.grid_radii is None:
        raise NotImplementedError(
            f'{what} needs the interpolation points as atom-local clouds, and '
            f'this factorization was handed its `coords` from outside, so the '
            f'radii that placed them -- and which atom owns which point -- are '
            f'unknown. Let ISDFJK.build pick the grid.')


def require_fitted_coulomb(mf, what):
    """Raise if `mf` builds J from the interpolation (`j_route` not
    'df-direct'): every ISDF-K skeleton takes the Coulomb derivative from the
    density-fitted one, which is the derivative of another function then."""
    with_df = getattr(mf, 'with_df', None)
    if interpolated_exchange(mf) and with_df.j_route != 'df-direct':
        raise NotImplementedError(
            f'{what} takes the Coulomb derivative from the density-fitted '
            f'skeleton, which is the right function only for '
            f"j_route='df-direct'; this mean field builds J from the "
            f'interpolation (j_route={with_df.j_route!r}), whose derivative is '
            'not built. That route is measurably unsafe in an SCF anyway -- '
            'see ISDFJK.build.')


def mean_field_exchange_wanted(mf):
    """Whether the ISDF-K mean-field force of `mf` carries an interpolated
    exchange skeleton: a hybrid's, the one predicate that force and the
    pending call's stash both read. Every exchange channel counts, so a
    screened hybrid with no long-range exact exchange (alpha = 0) still has
    its short-range term."""
    return (interpolated_exchange(mf)
            and any(w != 0.0 for _, w in exchange_channels(mf)))


def _same_request(a, b):
    """Whether two `ExchangeRequest`s ask for the same number."""
    (dm_a, other_a, p_a, ch_a), (dm_b, other_b, p_b, ch_b) = a, b
    if (other_a is None) != (other_b is None):
        return False
    return (np.array_equal(dm_a, dm_b)
            and (other_a is None or np.array_equal(other_a, other_b))
            and float(p_a) == float(p_b)
            and [tuple(map(float, c)) for c in ch_a]
            == [tuple(map(float, c)) for c in ch_b])


def pending_fit_adjoint(mf):
    """The `PendingFitAdjoint` of the force this thread assembles on `mf`,
    or None."""
    pending = getattr(_PENDING, 'current', None)
    return pending if pending is not None and pending.mf is mf else None


@contextmanager
def one_fit_adjoint(mf, mean_field=False):
    """A window in which the exchange skeletons of one force on `mf` leave
    their requests for its assembly, which makes their seeds in one sweep and
    contracts them with its own in one `fit_rows_adjoints` call per fit
    (`PendingFitAdjoint`).

    Opened around every skeleton that reaches a nuclear gradient and that
    gradient itself; a window already open on `mf` is joined. The first
    `PendingFitAdjoint.contract` or `settle` closes it, so a skeleton called
    after the assembly runs its own adjoint again. mean_field: the mean
    field's own force follows inside this block, and its exchange skeleton
    rides the same call, read back when that force asks for it. Leaving the
    block with requests no assembly evaluated, or with their share never
    read (`PendingFitAdjoint.settle`), raises: that force would miss them.
    """
    outer = getattr(_PENDING, 'current', None)
    if outer is not None and outer.mf is mf and outer.open:
        outer.mean_field = outer.mean_field or bool(mean_field)
        yield outer
        return
    pending = PendingFitAdjoint(mf, mean_field)
    _PENDING.current = pending
    try:
        yield pending
    finally:
        _PENDING.current = outer
    if pending.deposits:
        raise RuntimeError(
            f'{len(pending.deposits)} exchange skeleton(s) were left to a '
            'nuclear assembly and no nuclear assembly contracted them: the '
            'force would miss them')
    if pending.share is not None:
        raise RuntimeError(
            'the exchange skeletons left to a nuclear assembly were '
            'contracted and their share of the force was never read')
    if pending.skeletons:
        raise RuntimeError(
            f'skeleton channel(s) {sorted(pending.skeletons, key=str)} were '
            'held and no nuclear assembly evaluated them: the force would '
            'miss them')
    if pending.stash is not None:
        flag('exchange_skeleton_unused',
             'the mean-field exchange skeleton was contracted ahead of a '
             'force that never asked for it', RuntimeWarning, stacklevel=1)
