"""BSE@G0W0 on an unrestricted (UHF/UKS) reference: spin-conserving and
spin-flip excitations, Tamm-Dancoff or full, dense or matrix-free.

The front end `solve_bse` sends an unrestricted mean field here
(`unrestricted_bse`); the restricted routes are untouched.

SPIN CHANNELS. With s, t in {alpha, beta}, B^s the three-index factor of
spin s ((pq|rs) = B^s_pq . B^t_rs) and W the static screened interaction in
the same auxiliary gauge ((pq|W|rs) = B^s_pq . W_aux . B^t_rs), built from
chi0_alpha + chi0_beta at the mean-field spectrum:

  'conserving' (dMs = 0), pairs (i a) of spin alpha, then of spin beta:
      A_ia,jb^{st} = delta_st [delta_ij delta_ab d^s_ia - (ij|W|ab)^s] + (ia|jb)^{st}
      B_ia,jb^{st} = delta_st [-(ib|W|ja)^s]                            + (ia|jb)^{st}
  'flip_up'   (dMs = +1): occupied beta -> virtual alpha; from a doublet
              with Ms = +1/2 the Ms = 3/2 (quartet) states.
  'flip_down' (dMs = -1): occupied alpha -> virtual beta.
      A_ia,jb = delta_ij delta_ab d_ia - (ij|W|ab), i, j of the occupied
      spin and a, b of the virtual one, no Hartree term. The full problem
      couples the two flip channels (B_(i a),(j b) = -(ib|W|ja), an excitation
      of one channel with a de-excitation of the other), so it is solved on
      the stacked pair space flip_down + flip_up and a root belongs to the
      channel holding most of its X; the Tamm-Dancoff problem takes the
      requested channel alone.

In the closed-shell limit (a restricted mean field carried as UHF) the
conserving roots are the restricted singlets and triplets together, and the
flip channels are the Ms = +-1 triplet components.

kernel='screened' (default) is BSE; 'bare' puts v in place of W (TDHF/CIS
on a Hartree-Fock reference), the limit the tests check against pyscf.

ROUTES. integrals='df': pyscf's cderi of each spin and W from the
particle-hole sum in that basis (exact at omega = 0); 'isdf': the factor the
separable fit implies for each spin's orbitals (`isdf_df_coefficients` of
X_ao C_s) and W from `static_screening_matrix_unrestricted` on the same
factors. solver='dense' builds A and B (`LinearResponseSolver`'s unrestricted
blocks for 'conserving', `build_spin_flip_casida_matrices` for a flip);
'davidson' runs the Casida (or Hermitian TDA) Davidson of
`LinearResponse.davidson.run_davidson` on the three-index block action below,
the pair space carried on a (1, n_pair) grid.

QUASIPARTICLES. qp='G0W0' corrects every orbital of both spins: the
space-time route on the separable factors for 'isdf', the Casida GW route for
'df'; an array (2, n) is used as given; None/False is BSE@mean-field.

<S^2> of each root (`spin_square`) from its X amplitudes renormalised to one
(the Tamm-Dancoff vector; for the full problem the usual X-only estimate),
in closed form on the alpha-beta MO overlap.
"""

import time

import numpy as np

from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import numerics_or_default
from src.Base.pyscf.pyscf_interface import (get_density_fitting_coefficients,
                                            get_orbital_energies, noccs_of)
from src.Base.factorization.sliced_factors import unpack_factors
from src.SingleReference.LinearResponse.casida import CasidaSolver
from src.SingleReference.LinearResponse.davidson import (bse_settings,
                                                         davidson_flags,
                                                         run_davidson)
from src.SingleReference.LinearResponse.davidson_shared import check_preconditioner
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver
from src.SingleReference.LinearResponse.space_time import (
    static_screening_grid, static_screening_matrix_unrestricted)

SPIN_CHANNELS = ('conserving', 'flip_up', 'flip_down')
UNRESTRICTED_INTEGRALS = ('df', 'isdf')
KERNELS = ('screened', 'bare')
#: |Im omega| / max(1, max|omega|) below which a root of the full spin-flip
#: non-Hermitian problem counts as real
FLIP_IMAG_TOL = 1e-8


# ----------------------------------------------------------------- inputs
def qp_diagonal_unrestricted(mf, mol, integrals, qp, factors=None,
                             numerics=None, gw_kwargs=None):
    """(eps (2, n), eps_mf (2, n), extras): the BSE diagonal of both spins.

    qp='G0W0': every orbital of each spin by the route's own GW (space-time on
    `factors` for 'isdf', both spins off one screened interaction, its W(0)
    left in extras['w_static']; the Casida GW route on the mean field's DF for 'df'); an array of shape (2, n) as given;
    None/False the mean field."""
    eps_mf = np.asarray(get_orbital_energies(mf, representation='spatial'), float)
    extras = {}
    if qp is None or qp is False:
        return eps_mf.copy(), eps_mf, extras
    if not isinstance(qp, str):
        eps = np.asarray(qp, float)
        if eps.shape != eps_mf.shape:
            raise ValueError(f'qp energies have shape {eps.shape}; an unrestricted '
                             f'mean field needs {eps_mf.shape} (alpha, beta).')
        return eps, eps_mf, extras
    if qp.upper() != 'G0W0':
        raise ValueError(f"qp='{qp}'; choose 'G0W0', an energy array, or False.")
    gw_kwargs = dict(gw_kwargs or {})
    nocc = noccs_of(mf)
    if integrals == 'isdf':
        from src.SingleReference.GW.space_time import solve_qp_diagonal_space_time
        eps, _ = solve_qp_diagonal_space_time(
            mf, mol, nocc, factors=factors, spin_channel='both', extras=extras,
            numerics=numerics, **gw_kwargs)
        return np.asarray(eps, float), eps_mf, extras
    from src.SingleReference.GW.qp_energy import calc_qp_energy
    n = eps_mf.shape[1]
    eps = np.empty_like(eps_mf)
    for s, channel in enumerate(('alpha', 'beta')):
        out = calc_qp_energy(mf, selfenergy='GW', polarizability='RPA',
                             mode='casida', df=True, state=list(range(n)),
                             spin_channel=channel, numerics=numerics,
                             **gw_kwargs)
        eps[s] = np.array([out[p]['GW'] for p in range(n)]) / HARTREE_TO_EV
    return eps, eps_mf, extras


def spin_factors(mf, mol, integrals, factors=None, numerics=None):
    """((B_alpha, B_beta), factors): the three-index factor of each spin,
    (naux, n, n), on the route's representation of the interaction."""
    if integrals == 'df':
        if getattr(mf, 'with_df', None) is None:
            raise ValueError("integrals='df' reads the mean field's own density "
                             'fitting: build it with mf.density_fit(auxbasis=...)')
        B = get_density_fitting_coefficients(mol, mf, representation='spatial')
        return (np.asarray(B[0]), np.asarray(B[1])), None
    if factors is None:
        from src.SingleReference.GW.space_time import separable_factors
        factors = separable_factors(mf, mol, numerics=numerics)
    _, D, X_ao = unpack_factors(factors)[:3]
    if X_ao is None:
        raise ValueError('an unrestricted reference needs the AO collocation of '
                         'the factors, (X_mo, D, X_ao[, coords])')
    from src.SingleReference.BSE.solve import isdf_df_coefficients
    return tuple(isdf_df_coefficients(X_ao @ c, D) for c in mf.mo_coeff), factors


def static_screening_unrestricted(mf, integrals, B, nocc, factors=None,
                                  numerics=None):
    """W_aux = [1 - v chi0(0)]^-1 in the factors' auxiliary gauge, chi0 the sum
    of both spins at the mean-field spectrum; on 'isdf' over the time grid of
    `numerics` (`ntau_w`, `tau_target`), the GW stage's own."""
    eps_mf = get_orbital_energies(mf, representation='spatial')
    if integrals == 'df':
        lr = LinearResponseSolver((eps_mf[0], eps_mf[1]), coeff_df=B,
                                  spin_mode='unrestricted')
        return lr.static_screening_aux(nocc)
    _, D, X_ao = unpack_factors(factors)[:3]
    X_mos = [X_ao @ c for c in mf.mo_coeff]
    spectra = tuple(np.asarray(e, float) for e in eps_mf)
    q = numerics_or_default(numerics).quadrature
    return static_screening_matrix_unrestricted(
        X_mos, D, spectra, tuple(nocc),
        static_screening_grid(spectra, tuple(nocc), ntau=q.ntau_w,
                              tau_target=q.tau_target))


# ---------------------------------------------------------- pair spaces
class PairSpace:
    """The blocks of one spin channel's pair space, in order: (occupied spin,
    virtual spin, nocc, nvir) each, flattened i-major."""

    def __init__(self, spin, nocc, norb):
        na, nb = nocc
        self.spin = spin
        if spin == 'conserving':
            blocks = [(0, 0, na, norb - na), (1, 1, nb, norb - nb)]
        elif spin in ('flip_up', 'flip_down'):
            # the coupled order of build_spin_flip_casida_matrices: ab then ba
            blocks = [(0, 1, na, norb - nb), (1, 0, nb, norb - na)]
        else:
            raise ValueError(f'spin={spin!r}; choose one of {SPIN_CHANNELS}')
        self.blocks = blocks
        self.sizes = [o * v for _, _, o, v in blocks]
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)]).astype(int)
        self.size = int(self.offsets[-1])
        #: the block holding the channel's excitations (flips: X lives there)
        self.target = 1 if spin == 'flip_up' else 0

    def split(self, z):
        """z (k, n_pair) -> per-block views (k, o, v)."""
        return [z[:, a:b].reshape(z.shape[0], o, v)
                for (_, _, o, v), a, b in zip(self.blocks, self.offsets[:-1],
                                              self.offsets[1:])]

    def restrict(self, block):
        """The space of one block alone (the Tamm-Dancoff flip)."""
        sub = PairSpace.__new__(PairSpace)
        sub.spin, sub.blocks = self.spin, [self.blocks[block]]
        sub.sizes = [self.sizes[block]]
        sub.offsets = np.array([0, self.sizes[block]])
        sub.size, sub.target = self.sizes[block], 0
        return sub


def pair_diagonal(space, eps):
    """d_ia = eps_a - eps_i on every block of the space, (n_pair,): occupied
    orbitals of the block's occupied spin, virtuals of its virtual spin."""
    out = []
    for so, sv, o, v in space.blocks:
        ev = np.asarray(eps[sv], float)
        out.append((ev[ev.size - v:][None, :] - np.asarray(eps[so], float)[:o][:, None]).ravel())
    return np.concatenate(out)


# ------------------------------------------------------------- the action
class UnrestrictedBlockAction:
    """The Casida block action z -> (A z, B z) on a `PairSpace`, from the
    three-index factors of both spins and W_aux (None: the bare exchange).

    W_aux dresses the occupied-occupied and the occupied-virtual factors once,
    when a term first reads them, as the restricted DF action does: a trial
    vector then costs n_aux o v (o + v) for each screened term and no product
    with W_aux. The dressed factors are as large as the bare ones."""

    def __init__(self, space, eps, B, W_aux, nocc, tda=False):
        self.space, self.tda, self.nocc = space, tda, tuple(int(n) for n in nocc)
        self.d = pair_diagonal(space, eps)
        self.W = None if W_aux is None else np.asarray(W_aux, float)
        self.B = B
        self.naux = B[0].shape[0]
        self._f = {}
        self._dressed = {}

    def _block(self, spin, kind):
        """B^spin restricted to oo / ov / vv of that spin's own occupations."""
        key = (spin, kind)
        if key not in self._f:
            o = self.nocc[spin]
            b = self.B[spin]
            sl = {'oo': (slice(0, o), slice(0, o)), 'ov': (slice(0, o), slice(o, None)),
                  'vv': (slice(o, None), slice(o, None))}[kind]
            self._f[key] = np.ascontiguousarray(b[:, sl[0], sl[1]])
        return self._f[key]

    def _screened(self, spin, kind):
        """W_aux^T B^spin on the block of `_block`, formed once: the left factor
        of (pq|W|rs) = B_pq . W_aux . B_rs with W_aux on it; the block itself
        where the exchange is bare."""
        if self.W is None:
            return self._block(spin, kind)
        key = (spin, kind)
        if key not in self._dressed:
            b = self._block(spin, kind)
            self._dressed[key] = (self.W.T @ b.reshape(self.naux, -1)
                                  ).reshape(b.shape)
            if kind == 'oo':
                # read dressed alone; the Hartree term reads 'ov' bare too
                del self._f[key]
        return self._dressed[key]

    def direct(self, so, sv, x):
        """sum_jb (ij|W|ab) x_jb, i, j of spin so and a, b of spin sv;
        x (k, o, v)."""
        boo, bvv = self._screened(so, 'oo'), self._block(sv, 'vv')
        Y = np.einsum('Lab,kjb->Lkja', bvv, x, optimize=True)
        return np.einsum('Kij,Kkja->kia', boo, Y, optimize=True)

    def swap(self, left, right, x):
        """sum_(u v) (x_ v|W|u y) z_uv: out_(i a) = sum_(j b) (ib|W|ja) z_jb
        with (i, b) the occupied-virtual pair of spin `left` and (j, a) that of
        spin `right`; z (k, o_right, v_left)."""
        bl, br = self._screened(left, 'ov'), self._block(right, 'ov')
        P = np.einsum('Lja,kjb->Lkba', br, x, optimize=True)
        return np.einsum('Kib,Kkba->kia', bl, P, optimize=True)

    def hartree(self, xs):
        """sum_t (ia|jb)^{st} x^t_jb for the conserving blocks."""
        rho = sum(np.einsum('Kjb,kjb->Kk', self._block(s, 'ov'), x, optimize=True)
                  for s, x in enumerate(xs))
        return [np.einsum('Kia,Kk->kia', self._block(s, 'ov'), rho, optimize=True)
                for s in range(len(xs))]

    def __call__(self, z):
        z3 = np.asarray(z, float)
        k = z3.shape[0]
        flat = z3.reshape(k, -1)
        xs = self.space.split(flat)
        A = [None] * len(xs)
        Bz = [None] * len(xs)
        if self.space.spin == 'conserving':
            H = self.hartree(xs)
            for s, x in enumerate(xs):
                A[s] = H[s] - self.direct(s, s, x)
                if not self.tda:
                    Bz[s] = H[s] - self.swap(s, s, x)
        else:
            for blk, (so, sv, _, _) in enumerate(self.space.blocks):
                A[blk] = -self.direct(so, sv, xs[blk])
            if not self.tda and len(xs) == 2:
                # B[(i_a a_b), (j_b b_a)] = -(i_a b_a|j_b a_b): ab <- ba and back
                Bz[0] = -self.swap(0, 1, xs[1])
                Bz[1] = -self.swap(1, 0, xs[0])
        Az = np.concatenate([a.reshape(k, -1) for a in A], axis=1) + flat * self.d
        if self.tda:
            Bzf = np.zeros_like(Az)
        else:
            Bzf = np.concatenate([b.reshape(k, -1) for b in Bz], axis=1)
        return Az.reshape(z3.shape), Bzf.reshape(z3.shape)

    def screened_diagonal(self):
        """d - (ii|W|aa) on every block, (1, n_pair)."""
        out = []
        for so, sv, _, _ in self.space.blocks:
            bii = np.einsum('Kii->Ki', self._screened(so, 'oo'))
            baa = np.einsum('Kaa->Ka', self._block(sv, 'vv'))
            out.append((bii.T @ baa).ravel())
        return (self.d - np.concatenate(out))[None, :]


# ------------------------------------------------------------- dense
def dense_matrices(space, eps, B, W_aux, nocc, tda=False):
    """(A, B) of the space as matrices: `LinearResponseSolver`'s unrestricted
    builders (conserving) or `build_spin_flip_casida_matrices` (flips)."""
    lr = LinearResponseSolver((eps[0], eps[1]), coeff_df=B, spin_mode='unrestricted')
    if space.spin == 'conserving':
        A, Bm = lr.build_casida_matrices(tuple(nocc), lBSE=True, W_aux=W_aux)
    else:
        # lBSE with W_aux None is the bare exchange there
        A, Bm = lr.build_spin_flip_casida_matrices(tuple(nocc), lBSE=True, W_aux=W_aux)
    return A, Bm


# ------------------------------------------------------------- <S^2>
def spin_square(mf, mol, spin, X):
    """<S^2> of each root (columns of X, (n_pair, k), the channel's own pair
    space: both conserving blocks, or the one flip block), from its X
    amplitudes renormalised to one.

    Closed forms of <S_- S_+> + Sz (Sz + 1) on S = C_alpha^T S_ao C_beta:
    spin conserving,
      <S_-S_+> = N_b - [tr(D^a Q^a) + tr(D^b Q^b) + 2 sum X^a_ia X^b_jb S_ij S_ab]
    with D^s the excited-state density of spin s and Q^a = S_ob S_ob^T,
    Q^b = S_oa^T S_oa; flip_up (beta occupied -> alpha virtual),
      <S_-S_+> = (N_b - 1) - [|X|^2 s0 - tr(X X^T G_b) + tr(X^T X G_a) - (sum X_ia S_ai)^2]
    and flip_down the mirror with alpha and beta exchanged (<S_+S_-> +
    Sz (Sz - 1))."""
    ca, cb = mf.mo_coeff
    S = ca.T @ mol.intor_symmetric('int1e_ovlp') @ cb
    na, nb = noccs_of(mf)
    X = np.asarray(X, float)
    X = X / np.linalg.norm(X, axis=0)[None, :]
    sz0 = 0.5 * (na - nb)
    out = np.empty(X.shape[1])
    if spin == 'conserving':
        n = S.shape[0]
        va, vb = n - na, n - nb
        Soo, Svv = S[:na, :nb], S[na:, nb:]
        Qa = S[:, :nb] @ S[:, :nb].T            # alpha x alpha
        Qb = S[:na, :].T @ S[:na, :]            # beta x beta
        for r in range(X.shape[1]):
            xa = X[:na * va, r].reshape(na, va)
            xb = X[na * va:, r].reshape(nb, vb)
            t = 0.0
            for x, Q, o in ((xa, Qa, na), (xb, Qb, nb)):
                w = float(np.sum(x * x))
                t += (w * np.trace(Q[:o, :o]) - np.sum((x @ x.T) * Q[:o, :o])
                      + np.sum((x.T @ x) * Q[o:, o:]))
            t += 2.0 * np.einsum('ia,jb,ij,ab->', xa, xb, Soo, Svv, optimize=True)
            out[r] = nb - t + sz0 * (sz0 + 1.0)
        return out
    if spin == 'flip_up':
        sz = sz0 + 1.0
        Sob = S[:na, :nb]
        s0 = float(np.sum(Sob ** 2))
        Gb = Sob.T @ Sob                          # (nb, nb)
        Svo = S[na:, :nb]                         # alpha virtual x beta occupied
        Ga = Svo @ Svo.T                          # (va, va)
        for r in range(X.shape[1]):
            x = X[:, r].reshape(nb, -1)           # (i beta occ, a alpha vir)
            t = (s0 - np.sum((x @ x.T) * Gb) + np.sum((x.T @ x) * Ga)
                 - float(np.sum(x * Svo.T)) ** 2)
            out[r] = (nb - 1) - t + sz * (sz + 1.0)
        return out
    if spin == 'flip_down':
        sz = sz0 - 1.0
        Soa = S[:na, :nb]
        s0 = float(np.sum(Soa ** 2))
        Ga = Soa @ Soa.T                          # (na, na)
        Sov = S[:na, nb:]                         # alpha occupied x beta virtual
        Gb = Sov.T @ Sov                          # (vb, vb)
        for r in range(X.shape[1]):
            x = X[:, r].reshape(na, -1)           # (i alpha occ, a beta vir)
            t = (s0 - np.sum((x @ x.T) * Ga) + np.sum((x.T @ x) * Gb)
                 - float(np.sum(x * Sov)) ** 2)
            out[r] = (na - 1) - t + sz * (sz - 1.0)
        return out
    raise ValueError(f'spin={spin!r}; choose one of {SPIN_CHANNELS}')


# ------------------------------------------------------------- driver
def unrestricted_bse(mf, mol=None, numerics=None, solver='davidson',
                     integrals='df', qp='G0W0', spin='conserving', tda=False,
                     kernel='screened', factors=None, gw_kwargs=None,
                     progress=False):
    """BSE excitations of an unrestricted mean field: (omega, X, Y, info).

    spin: 'conserving', 'flip_up' or 'flip_down' (module docstring). X and Y
    are (n_pair, nroots) on the channel's own pair space (both conserving
    blocks alpha then beta; one flip block), <X|X> - <Y|Y> = 1.

    info: eps (2, n), eps_mf, W_aux, spin, pair_blocks ((occ spin, vir spin,
    nocc, nvir) each), s2 (<S^2> per root), oscillator_strength and
    transition_dipole ('conserving' only, None for the flips), channel_weight
    (the X weight on the requested flip block, full flip only), timings (the
    Davidson's breakdown among them) and davidson_flags, what a root returned
    unconverged is marked with (`davidson_flags`; empty where all converged
    and on the dense solver).
    """
    mol = mf.mol if mol is None else mol
    t = {}
    if spin not in SPIN_CHANNELS:
        raise ValueError(f'spin={spin!r}; an unrestricted reference takes one of '
                         f'{SPIN_CHANNELS}')
    if integrals not in UNRESTRICTED_INTEGRALS:
        raise NotImplementedError(
            f"integrals={integrals!r} on an unrestricted reference: the open-shell "
            f"BSE runs on three-index factors, {UNRESTRICTED_INTEGRALS}.")
    if kernel not in KERNELS:
        raise ValueError(f'kernel={kernel!r}; choose one of {KERNELS}')
    if solver not in ('dense', 'davidson'):
        raise ValueError(f"solver={solver!r}; 'dense' or 'davidson'")
    from src.SingleReference.BSE.solve import refuse_unread_self_energy
    refuse_unread_self_energy(qp, 'G0W0', numerics, 'unrestricted_bse')
    num = numerics_or_default(numerics)
    nocc = noccs_of(mf)
    norb = np.asarray(mf.mo_coeff).shape[-1]

    t0 = time.time()
    B, factors = spin_factors(mf, mol, integrals, factors=factors, numerics=numerics)
    t['factors'] = time.time() - t0
    t0 = time.time()
    eps, eps_mf, extras = qp_diagonal_unrestricted(
        mf, mol, integrals, qp, factors=factors, numerics=numerics,
        gw_kwargs=gw_kwargs)
    t['qp'] = time.time() - t0
    t0 = time.time()
    W_aux = None
    if kernel == 'screened':
        W_aux = extras.get('w_static')
        if W_aux is None:
            W_aux = static_screening_unrestricted(mf, integrals, B, nocc,
                                                  factors=factors,
                                                  numerics=numerics)
    t['W'] = time.time() - t0

    space = PairSpace(spin, nocc, norb)
    t0 = time.time()
    if solver == 'dense':
        omega, X, Y, weight = _solve_dense(space, eps, B, W_aux, nocc, tda,
                                           numerics)
    else:
        omega, X, Y, weight = _solve_davidson(space, eps, B, W_aux, nocc, tda,
                                              numerics, t)
    t['solve'] = time.time() - t0

    blocks = space.blocks if spin == 'conserving' else [space.blocks[space.target]]
    if spin == 'conserving':
        f, dip = oscillator_strengths_unrestricted(mf, mol, nocc, omega, X, Y)
    else:
        f = dip = None
    s2 = spin_square(mf, mol, spin, X)
    info = dict(eps=eps, eps_mf=eps_mf, W_aux=W_aux, spin=spin, tda=tda,
                kernel=kernel, pair_blocks=[tuple(int(v) for v in b) for b in blocks],
                s2=s2, oscillator_strength=f, transition_dipole=dip,
                channel_weight=weight, timings=t, solver=solver,
                integrals=integrals, factors=factors if integrals == 'isdf' else None,
                coeff_df=B if integrals == 'df' else None, nocc=nocc,
                davidson_flags=davidson_flags(t),
                numerics_identity=num.identity())
    return omega, X, Y, info


def _solve_dense(space, eps, B, W_aux, nocc, tda, numerics):
    nroots, = bse_settings(numerics, 'nroots')
    A, Bm = dense_matrices(space, eps, B, W_aux, nocc, tda)
    weight = None
    if space.spin != 'conserving' and not tda:
        return _flip_nonhermitian(space, A, Bm, numerics)
    if space.spin != 'conserving':
        a, b = space.offsets[space.target], space.offsets[space.target + 1]
        A, Bm = A[a:b, a:b], np.zeros((b - a, b - a))
    omega, X, Y = CasidaSolver(A, Bm).solve(tda=tda, numerics=numerics)
    order = np.argsort(omega)
    omega, X, Y = omega[order], X[:, order], Y[:, order]
    if nroots is not None:
        omega, X, Y = omega[:nroots], X[:, :nroots], Y[:, :nroots]
    return omega, X, Y, weight


def _flip_nonhermitian(space, A, Bm, numerics):
    """The full spin-flip roots of the requested channel from its own
    non-Hermitian block.

    On the coupled space (X on ab + ba, Y on ab + ba) the equations close on
    (X_t, Y_o), t the target block and o the other one, since A is block
    diagonal and B only couples the two blocks:

        [[A_tt, B_to], [-B_ot, -A_oo]] (X_t, Y_o) = omega (X_t, Y_o).

    Its real roots with <X|X> - <Y|Y> > 0 are the channel's excitations. The
    other channel's spin-rotation mode of an open-shell reference can make
    (A +- B) indefinite, so the Casida omega^2 reduction is not used; complex
    pairs are flagged and left out."""
    from src.Base.numerical_flags import flag
    t, o = space.target, 1 - space.target
    ts = slice(space.offsets[t], space.offsets[t + 1])
    os_ = slice(space.offsets[o], space.offsets[o + 1])
    nt = ts.stop - ts.start
    M = np.block([[A[ts, ts], Bm[ts, os_]], [-Bm[os_, ts], -A[os_, os_]]])
    w, v = np.linalg.eig(M)
    real = np.abs(w.imag) <= FLIP_IMAG_TOL * max(1.0, float(np.abs(w.real).max()))
    n_complex = int(np.count_nonzero(~real)) // 2
    if n_complex:
        flag('spin_flip_complex_roots',
             f'full spin-flip BSE ({space.spin}): {n_complex} complex pair(s) of '
             f'roots; the real ones are returned.', RuntimeWarning)
    w, v = w.real[real], v.real[:, real]
    X, Y = v[:nt], v[nt:]
    norm = np.sum(X ** 2, axis=0) - np.sum(Y ** 2, axis=0)
    keep = (norm > 0) & (w > 0)
    w, X, Y, norm = w[keep], X[:, keep], Y[:, keep], norm[keep]
    X, Y = X / np.sqrt(norm), Y / np.sqrt(norm)
    order = np.argsort(w)
    nroots, = bse_settings(numerics, 'nroots')
    if nroots is not None:
        order = order[:nroots]
    X, Y = X[:, order], Y[:, order]
    weight = np.sum(X ** 2, axis=0) / (np.sum(X ** 2, axis=0) + np.sum(Y ** 2, axis=0))
    return w[order], X, Y, weight


def _solve_davidson(space, eps, B, W_aux, nocc, tda, numerics, timings=None):
    nroots, conv_tol, max_cycle, guess_factor, preconditioner = bse_settings(
        numerics, 'nroots', 'conv_tol', 'max_cycle', 'guess_factor',
        'preconditioner')
    check_preconditioner(preconditioner)
    if nroots is None:
        raise ValueError("nroots=None asks for the whole spectrum, which only "
                         "solver='dense' computes; give Davidson a root count.")
    if space.spin != 'conserving' and not tda:
        raise NotImplementedError(
            "the full (non-Tamm-Dancoff) spin-flip BSE couples dMs = +1 and -1, "
            "whose spin-rotation mode can be imaginary, so it is solved as the "
            "non-Hermitian problem by solver='dense'; the Davidson route runs "
            "spin flip with tda=True.")
    work = space.restrict(space.target) if (space.spin != 'conserving' and tda) else space
    action = UnrestrictedBlockAction(work, eps, B, W_aux, nocc, tda=tda)
    omega, X, Y = run_davidson(action, action.d[None, :], min(nroots, work.size),
                               conv_tol, max_cycle, None, guess_factor,
                               timings=timings,
                               preconditioner=preconditioner, tda=tda,
                               complete_lowest=True)
    return omega, X, Y, None


def oscillator_strengths_unrestricted(mf, mol, nocc, omega, X, Y):
    """Length-gauge f and <0|r|n> of conserving roots: <0|r|n> =
    sum_s sum_ia (X + Y)^s_ia <i_s|r|a_s> (spin orbitals, no sqrt 2)."""
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        ao_dip = mol.intor_symmetric('int1e_r', comp=3)
    rows = []
    for s, c in enumerate(mf.mo_coeff):
        o = nocc[s]
        rows.append(np.einsum('xmn,mi,na->xia', ao_dip, c[:, :o], c[:, o:],
                              optimize=True).reshape(3, -1))
    d_ov = np.concatenate(rows, axis=1)
    Z = np.asarray(X) + (0.0 if Y is None else np.asarray(Y))
    dip = (d_ov @ Z).T
    f = (2.0 / 3.0) * np.asarray(omega) * np.einsum('nx,nx->n', dip, dip)
    return f, dip
