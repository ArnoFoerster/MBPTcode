"""Vertex corrections on top of self-consistent GW: scGW + GWGammaInf, static or dynamical.

The vertex is the `SelfEnergyCorrection` of `scgw_correction.py`

    Delta[G] = Sigma^GWGammaInf[G] - Sigma^GW[G],

held while scGW converges and rebuilt from the converged G. At the fixed point
Sigma = Sigma^GWGammaInf[G], and the Galitskii-Migdal energy is that of this Sigma.

    ScGWVertex              which vertex: kernel, screening, dynamical part, controls; its Delta
    vertex_self_energy      Sigma^GWGammaInf(tau) of one G on an `IRPair`
    scgw_vertex_bse.py      the static BSE and the static vertex
    scgw_vertex_dynamic.py  the first-order dynamical vertex
    Numerics.scgw_vertex    solver, tolerances, truncations

`solve_qp_energy_scgw(mf, mol, nocc, vertex=ScGWVertex(...))` is the entry point.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.utils.choices import require_choice
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.GW.scgw_correction import SelfEnergyCorrection, natural_orbitals
from src.SingleReference.GW.scgw_vertex_bse import (TauBSE, bse_static_screening,
                                                    bse_static_screening_tau,
                                                    pair_space_self_energy,
                                                    pair_space_self_energy_tau)
from src.SingleReference.GW.scgw_vertex_dynamic import first_order_vertex, flag_degenerate_cut

KERNELS = ('static', 'bare')
SCREENINGS = ('rpa', 'bse')
PARTS = ('both', 'rung', 'closing')


@dataclass(frozen=True)
class ScGWVertex(SelfEnergyCorrection):
    """
    The vertex of a vertex-corrected scGW. With W0 the static screened interaction and L the
    singlet two-particle propagator of the BSE with kernel 2v - W0 on the dressed G,

        Sigma_pq(tau) = -sum_rs G_rs(tau) sum (pr|tu) L_{tu,vw}(tau) [2 (vw|sq) - (ws|W0|vq)].

    kernel: 'static', W0 in the BSE and in the closing of Sigma, or 'bare', v in place of
        W0 in both (TDHF on G; its third-order part is exact, term by term).
    screening: W0 from the RPA on G ('rpa'), or from the BSE's own density response, iterated
        to its fixed point ('bse'). They differ at third order in v, Sigma at fourth.
    dynamic: add the dynamical part of the screened interaction, W(tau) - W0 delta(tau), to
        first order in the kernel and in the closing, with the static BSE summed on both
        sides; W is the one `screening` names.
    mirror: count the closing exchange beyond second order twice before Sigma is
        symmetrized, so that the diagrams that are not their own mirror images enter at full
        weight together with their mirrors. It completes the third order of the bare kernel;
        with a screened W0 the added terms are partly in the screening already. The weight
        exists for the static part only, so it is refused together with dynamic=True.
    parts: 'both'; or one alone, for analysis: 'rung' (the exchange in the kernel of L only)
        or 'closing' (in the closing of Sigma only, on the RPA response).
    """
    kernel: str = 'static'
    screening: str = 'rpa'
    dynamic: bool = False
    mirror: bool = False
    parts: str = 'both'

    rebuild = 'converged'       # no field: a build costs many scGW iterations

    def __post_init__(self):
        for name, choices in (('kernel', KERNELS), ('screening', SCREENINGS), ('parts', PARTS)):
            object.__setattr__(self, name, require_choice(getattr(self, name), choices, name))
        if self.kernel == 'bare' and (self.screening == 'bse' or self.dynamic):
            raise ValueError("kernel='bare' has no screened interaction: it takes neither "
                             "screening='bse' nor dynamic=True")
        if self.dynamic and self.mirror:
            raise ValueError('mirror=True weights the diagrams of the static vertex only: it '
                             'does not take dynamic=True')
        if self.parts != 'both' and (self.kernel != 'static' or self.mirror or self.dynamic):
            raise ValueError(f'parts={self.parts!r} is a control of the static vertex: it takes '
                             'no bare kernel, mirror or dynamical part')

    def check(self, settings):
        """Refuse truncations or a solver that do not define this vertex."""
        truncated = settings.window is not None or settings.pair_tol > 0
        if self.dynamic and settings.solver != 'tau':
            raise ValueError("the dynamical vertex needs scgw_vertex.solver='tau'")
        if truncated and (self.dynamic or self.screening == 'bse' or self.parts != 'both'):
            raise ValueError('scgw_vertex.window and pair_tol take the static or bare vertex with '
                             "RPA screening and parts='both' only")
        if settings.rows is not None and (settings.solver != 'tau' or self.kernel != 'static'
                                          or self.mirror or self.screening != 'rpa'
                                          or truncated):
            raise ValueError("scgw_vertex.rows needs solver='tau' and the static kernel with RPA "
                             'screening, no mirror, window or pair_tol')
        if settings.line_rank is not None and not self.dynamic:
            raise ValueError('scgw_vertex.line_rank truncates the dynamical vertex: it needs '
                             'dynamic=True')

    @property
    def needs(self):
        return 'W' if self.dynamic and self.screening == 'rpa' else 'W0'

    def delta(self, G_tau, inputs):
        """Sigma^GWGammaInf[G] - Sigma^GW[G]. Sigma^GW is that of the routine the cycle itself adds,
        so that at the fixed point nothing but Sigma^GWGammaInf is left."""
        sigma, complete = vertex_self_energy(inputs.ir, G_tau, inputs.three_index, self,
                                             inputs.settings, W0=inputs.W0, W_iw=inputs.W_iw,
                                             isdf=inputs.isdf, state=inputs.state)
        delta = inputs.ir.to_matsubara(sigma, 'fermion')
        return delta - inputs.gw if complete else delta

    def scheme(self, settings):
        """`vertex_scheme`, or None for a subclass, which may have another Delta: one that names
        itself puts a name of its own before `self.vertex_scheme(settings)`."""
        return self.vertex_scheme(settings) if type(self) is ScGWVertex else None

    def vertex_scheme(self, settings):
        """The vertex and the truncations that define its correction, as one string."""
        return repr((self.kernel, self.screening, self.dynamic, self.mirror, self.parts,
                     settings.window, settings.pair_tol, settings.rows, settings.rows_born,
                     settings.line_rank))

    def record(self):
        return {'kernel': self.kernel, 'screening': self.screening, 'dynamic': self.dynamic,
                'mirror': self.mirror, 'parts': self.parts}


def vertex_self_energy(grid, G, B, vertex, settings, W0=None, W_iw=None, isdf=None, state=None):
    """
    (Sigma^GWGammaInf(tau), complete) of a closed-shell G in an orthonormal orbital basis.

    grid: `IRPair`. G: (ntau, n, n) real, on its tau points. B: (naux, n, n) with
    (pq|rs) = sum_P B^P_pq B^P_rs.
    W0: the static RPA interaction of G in the auxiliary space of B, 1 + W~(0); unused with
        the bare kernel, the start of the iteration with screening='bse'.
    W_iw: (nw, naux, naux), the RPA W~ = W - 1 on the bosonic points; read by the dynamical
        vertex with RPA screening only.
    isdf: (X, D) with B^P_pq = sum_k X_kp X_kq D_kP; the 'tau' solver then runs the
        exchange on the interpolation points.
    settings: a `ScGWVertexNumerics`. window=k keeps the k natural orbitals of G on each
        side of the occupation gap, pair_tol the pairs (t, u) of them with
        max[(1 - n_t) n_u, (1 - n_u) n_t] above it. rows and rows_born truncate the ladder of
        the response to the leading eigenvectors of W0 (strongest screening first), with RPA
        and one exchange rung on the rest; the closing stays complete.
    state: a dict kept by the caller between calls. It holds the last W0, the GMRES
        solutions that start the next ones ('Y', 'V'), the occupations and natural orbitals the
        truncations stay on ('natural', those of the first call where the caller sets none), and
        the seconds per stage ('timings').

    complete is True when Sigma is the whole GWGammaInf self-energy, its GW part included.
    With window or pair_tol it is False and Sigma is the vertex correction alone, the
    difference to the GW of the same pair space, in which their truncation largely cancels.
    """
    vertex.check(settings)
    state = {} if state is None else state
    n, naux = G.shape[-1], len(B)
    truncated = settings.window is not None or settings.pair_tol > 0

    if vertex.kernel == 'bare':
        W0 = np.eye(naux)
    elif W0 is None:
        raise ValueError("kernel='static' needs W0")
    if truncated:
        G, B, isdf, back, keep = _natural_space(grid, G, B, isdf, settings, state)
    else:
        back, keep = None, None

    rotation, exact_rows = None, None
    if settings.rows is not None:
        lam, rotation = _screening_eigenvectors(W0)
        exact_rows = _count(settings.rows, naux, 'rows')
        flag_degenerate_cut('rows', lam, exact_rows, isdf=isdf is not None)
        B = np.einsum('Pk,Prs->krs', rotation, B, optimize=True)
        W0 = rotation.T @ W0 @ rotation
        isdf = None if isdf is None else (isdf[0], isdf[1] @ rotation)

    tau = settings.solver == 'tau'
    bse = TauBSE(grid, G, B, settings, isdf, pairs=keep) if tau else None
    if vertex.screening == 'bse':
        start = state.get('W0', W0)
        if tau:
            W0, Y = bse_static_screening_tau(bse, start, guess=state.get('Y'))
            state.setdefault('Y', {}).update(Y)
        else:
            W0 = bse_static_screening(grid, G, B, start, settings)
        state['W0'] = W0

    def pair_sigma(with_vertex):
        if not tau:
            return pair_space_self_energy(grid, G, B, W0, with_vertex, keep=keep,
                                          mirror=vertex.mirror and with_vertex,
                                          parts=vertex.parts)
        sigma, Y = pair_space_self_energy_tau(
            bse, W0, with_vertex, guess=state.get('Y'), mirror=vertex.mirror,
            parts=vertex.parts, exact_rows=exact_rows, born=settings.rows_born)
        state.setdefault('Y', {}).update(Y)
        return sigma

    sigma = pair_sigma(True)
    if vertex.dynamic:
        if vertex.screening == 'bse':
            W_iw = None
        elif W_iw is None:
            raise ValueError("the dynamical vertex with screening='rpa' needs W_iw")
        elif rotation is not None:
            W_iw = np.einsum('Pk,mPQ,Ql->mkl', rotation, W_iw, rotation, optimize=True)
        sigma = sigma + first_order_vertex(
            bse, W0, state['Y'], screening=vertex.screening, W_iw=W_iw,
            guess=state.setdefault('V', {}), timings=state.setdefault('timings', {}))
    if not truncated:
        return sigma, True
    sigma = sigma - pair_sigma(False)
    return np.einsum('mp,kpq,nq->kmn', back, sigma, back, optimize=True), False


def _count(value, total, name):
    """An int, or a float in (0, 1] as a fraction of `total`, as a count in 0..total."""
    count = int(round(value * total)) if isinstance(value, float) else int(value)
    if not 0 <= count <= total:
        raise ValueError(f'scgw_vertex.{name}={value!r} is outside 0..{total}')
    return count


def _screening_eigenvectors(W0):
    """(eigenvalues, eigenvectors) of W0, smallest eigenvalue (strongest screening) first, each
    vector with its largest component positive."""
    lam, U = np.linalg.eigh(W0)
    return lam, lockstep(U * np.sign(U[np.argmax(np.abs(U), axis=0), np.arange(U.shape[1])]))


def _natural_space(grid, G, B, isdf, settings, state):
    """G, B and isdf in the natural orbitals of G that `window` keeps, the orbitals
    themselves (n, k), and the kept ordered pairs (k, k) bool, None for all of them."""
    n = G.shape[-1]
    if 'natural' not in state:
        state['natural'] = natural_orbitals(grid, G)
    occ, U = state['natural']
    lo, hi = 0, n
    if settings.window is not None:
        nocc = int(round(occ.sum()))
        lo, hi = max(0, nocc - int(settings.window)), min(n, nocc + int(settings.window))
        for cut in (lo, hi):
            flag_degenerate_cut('window', occ, cut)
    U, occ = U[:, lo:hi], occ[lo:hi]
    keep = None
    if settings.pair_tol > 0:
        keep = np.maximum(np.outer(1.0 - occ, occ), np.outer(occ, 1.0 - occ)) > settings.pair_tol
    G = np.einsum('mp,kmn,nq->kpq', U, G, U, optimize=True)
    B = np.einsum('Pmn,mp,nq->Ppq', B, U, U, optimize=True)
    return G, B, None if isdf is None else (isdf[0] @ U, isdf[1]), U, keep
