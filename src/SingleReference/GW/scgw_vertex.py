"""Vertex corrections on top of self-consistent GW: scGW + GWGammaInf, static or dynamical.

The vertex enters as a correction to the self-energy of the scGW cycle (`GW.scgw`),

    Delta[G] = Sigma^GWGammaInf[G] - Sigma^GW[G],

in the nested scheme: scGW is converged with Delta held, Delta is rebuilt from the converged G,
and so on until neither the energy nor Delta changes. The scGW cycle itself is the one of
`scgw.py`, handed in as a callable, and sees Delta as a constant added to its Sigma. At the
fixed point Sigma = Sigma^GWGammaInf[G], and the Galitskii-Migdal energy is that of this Sigma.

    ScGWVertex              which vertex: kernel, screening, dynamical part, controls
    vertex_self_energy      Sigma^GWGammaInf(tau) of one G on an `IRPair`
    VertexCorrection        Delta(i.omega) of one G, on the grids and factors of the cycle
    solve_vertex_scgw       the nested cycle, with its checkpoint
    scgw_vertex_bse.py      the static BSE and the static vertex
    scgw_vertex_dynamic.py  the first-order dynamical vertex
    Numerics.scgw_vertex    solver, tolerances, truncations

`solve_qp_energy_scgw(mf, mol, nocc, vertex=ScGWVertex(...))` is the entry point.
"""
import os
import time
from dataclasses import dataclass

import numpy as np
from pyscf import lib

from src.Base.basis.ri_fallback import paired_auxbasis
from src.Base.numerical_flags import flag, flags_into_out
from src.Base.numerics.constants import SURFACE_GRID_ACCURACY
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import get_orbital_energies
from src.Base.utils.choices import require_choice
from src.Base.utils.grids.ir_pair import IRPair
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.Base.utils.parallel.mpi_grid import (broadcast, current_comm, distributed, is_root,
                                              lockstep, lockstep_mean_field,
                                              on_root_with_node_cpus)
from src.SingleReference.GW.dyson import build_G_from_F, ir_grid_rule
from src.SingleReference.GW.scgw_dyson import build_new_F
from src.SingleReference.GW.scgw_sigma import build_B_ri, calc_new_sigma, ri_blocks
from src.SingleReference.GW.scgw_vertex_bse import (TauBSE, bse_static_screening,
                                                    bse_static_screening_tau,
                                                    pair_space_self_energy,
                                                    pair_space_self_energy_tau)
from src.SingleReference.GW.scgw_vertex_dynamic import first_order_vertex, flag_degenerate_cut
from src.SingleReference.GW.space_time import separable_factors

KERNELS = ('static', 'bare')
SCREENINGS = ('rpa', 'bse')
PARTS = ('both', 'rung', 'closing')

# A checkpoint belongs to the molecule and basis at hand when its orbitals span the same space:
# C_old^T S C_new orthogonal to this
CHECKPOINT_SPAN_TOL = 1e-6
# ... and to the grid asked for when beta and omega_max agree to this relative difference
CHECKPOINT_GRID_TOL = 1e-6
# ... and to the Hamiltonian when the Fock matrix of its reference density agrees to this, in Ha
CHECKPOINT_FOCK_TOL = 1e-7


class ScGWVertexNotConverged(RuntimeWarning):
    """The nested scGW + vertex cycle stopped before the vertex correction settled."""


@dataclass(frozen=True)
class ScGWVertex:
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


def check_vertex_settings(vertex, settings):
    """Refuse a `ScGWVertex` with truncations or a solver that do not define it."""
    if not isinstance(vertex, ScGWVertex):
        raise TypeError(f'vertex={vertex!r}: expected a ScGWVertex')
    truncated = settings.window is not None or settings.pair_tol > 0
    if vertex.dynamic and settings.solver != 'tau':
        raise ValueError("the dynamical vertex needs scgw_vertex.solver='tau'")
    if truncated and (vertex.dynamic or vertex.screening == 'bse' or vertex.parts != 'both'):
        raise ValueError('scgw_vertex.window and pair_tol take the static or bare vertex with '
                         "RPA screening and parts='both' only")
    if settings.rows is not None and (settings.solver != 'tau' or vertex.kernel != 'static'
                                      or vertex.mirror or vertex.screening != 'rpa'
                                      or truncated):
        raise ValueError("scgw_vertex.rows needs solver='tau' and the static kernel with RPA "
                         'screening, no mirror, window or pair_tol')
    if settings.line_rank is not None and not vertex.dynamic:
        raise ValueError('scgw_vertex.line_rank truncates the dynamical vertex: it needs '
                         'dynamic=True')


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
    check_vertex_settings(vertex, settings)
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


def natural_orbitals(grid, G):
    """(occupations, orbitals as columns) of G(tau), the largest occupation first."""
    occ, U = np.linalg.eigh(-grid.at_beta(G))
    return lockstep((occ[::-1].copy(), U[:, ::-1].copy()))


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


def three_index_from_isdf(X, D):
    """B^P_pq = sum_k X_kp X_kq D_kP, (naux, n, n)."""
    naux, n = D.shape[1], X.shape[1]
    B = np.empty((naux, n, n))
    for blk in ri_blocks(naux, n):
        B[blk] = np.stack([(X.T * d) @ X for d in D[:, blk].T])
    return B


class VertexCorrection:
    """
    Delta(i.omega) = Sigma^GWGammaInf[G] - Sigma^GW[G] on the fermion points of the scGW cycle.

    grids: the cycle's (grid_f, grid_b), None on the ranks that do not run it. method: 'ISDF'
    with (X_mo, D) or 'RI' with B, as `calc_new_sigma` takes them. Sigma^GW is that routine's,
    the one the cycle itself adds, so that at the fixed point nothing but Sigma^GWGammaInf is
    left. A collective call: the GW part runs on rank 0, the vertex on every rank of
    `current_comm()`.
    """

    def __init__(self, grids, vertex, settings, method='ISDF', X_mo=None, D=None, B=None):
        self.grids, self.vertex, self.settings = grids, vertex, settings
        self.method, self.X_mo, self.D, self.B = method.upper(), X_mo, D, B
        self.ir = IRPair(*grids) if is_root() else IRPair(None, None)
        self.isdf = (X_mo, D) if self.method == 'ISDF' else None
        self.three_index = three_index_from_isdf(X_mo, D) if self.method == 'ISDF' else B
        self.state = {}

    def _to_tau(self, G):
        G_tau = self.ir.to_tau(G, 'fermion')
        return 0.5 * (G_tau + G_tau.transpose(0, 2, 1))

    def truncate_on(self, G):
        """Let the truncations stay on the natural orbitals of G(i.omega)."""
        self.state['natural'] = natural_orbitals(self.ir, self._to_tau(G))

    def __call__(self, G):
        """(Delta(i.omega), Sigma^GW(i.omega)) of G(i.omega) (nfreq, n, n)."""
        G_tau = self._to_tau(G)
        gw, W0, W_iw = _from_root(self._on_root(lambda: self._gw(G)))
        sigma, complete = vertex_self_energy(self.ir, G_tau, self.three_index, self.vertex,
                                             self.settings, W0=W0, W_iw=W_iw, isdf=self.isdf,
                                             state=self.state)
        delta = self.ir.to_matsubara(sigma, 'fermion')
        if complete:
            delta = delta - gw
        return lockstep(delta), gw

    @staticmethod
    def _on_root(fn):
        comm = current_comm()

        def serial():
            with distributed(None):
                return fn()
        return on_root_with_node_cpus(serial, comm)

    def _gw(self, G):
        """(Sigma^GW, W0, W~(iW) or None) of G."""
        grid_f, grid_b = self.grids
        factors = dict(X_mo=self.X_mo, D=self.D, B=self.B, method=self.method)
        if self.vertex.dynamic and self.vertex.screening == 'rpa':
            _, _, W, gw = calc_new_sigma(G, grid_f, grid_b, return_all=True, **factors)
            W0 = W[0].copy()                                     # Omega = 0 comes first
            W[:, np.arange(W.shape[1]), np.arange(W.shape[1])] -= 1.0
            return gw, 0.5 * (W0 + W0.T), W
        gw, W0 = calc_new_sigma(G, grid_f, grid_b, return_W0=True, **factors)
        return gw, 0.5 * (W0 + W0.T), None


def _from_root(arrays):
    """Rank 0's tuple of arrays (or None entries) on every rank of `current_comm()`; the other
    ranks pass None."""
    comm = current_comm()
    if comm is None or comm.Get_size() == 1:
        return arrays
    shapes = broadcast(None if arrays is None else
                       [None if a is None else (a.shape, a.dtype.str) for a in arrays], comm)
    if arrays is None:
        arrays = [None if s is None else np.empty(s[0], dtype=np.dtype(s[1])) for s in shapes]
    return tuple(None if a is None else lockstep(a, comm) for a in arrays)


# --------------------------------------------------------------------- the nested cycle
def correction_change(ir, new, old, dmu):
    """max |new - old| (Ha) of two corrections on the fermion points, the second built at a
    chemical potential lower by dmu, at the same physical energies.

    A correction is a function of z = mu + i.omega. In a gapped system every mu in the gap
    gives the same G(z) at T -> 0, and with a vertex that does not conserve the electron count
    exactly mu moves a little at every build: the values at fixed i.omega then change by
    dmu dDelta/dz for ever, while Delta(z) has converged. In imaginary time the move is the
    factor e^{dmu tau} on the particle side and e^{-dmu (beta - tau)} on the hole side."""
    side = np.where(ir.tau < 0.5 * ir.beta, ir.tau, ir.tau - ir.beta)
    moved = np.exp(dmu * side)[:, None, None] * ir.to_tau(old, 'fermion')
    return float(np.abs(ir.to_matsubara(ir.to_tau(new, 'fermion') - moved, 'fermion')).max())


def _scheme(vertex, settings):
    """The vertex and the truncations that define its correction, as one string."""
    return repr((vertex.kernel, vertex.screening, vertex.dynamic, vertex.mirror, vertex.parts,
                 settings.window, settings.pair_tol, settings.rows, settings.rows_born,
                 settings.line_rank))


def _definition(mol, nocc, method, auxbasis, grid_level, factors):
    """What defines plain scGW beside the molecule, the basis and the IR grid, as strings under
    the names of the arguments. Factors the caller hands in do not say what they were built
    from: they are described by their size."""
    if method == 'RI':
        grid_level = 'none'
    elif factors is not None:
        points, naux = factors[1].shape
        auxbasis = f'{naux} functions of the factors handed in'
        grid_level = f'{points} points of the factors handed in'
    else:
        auxbasis = auxbasis or paired_auxbasis(mol.basis)
    return {'nocc': str(int(nocc)), 'method': method,
            'auxbasis': str(auxbasis).strip().lower(),
            'grid_accuracy': str(grid_level).strip().lower()}


def _check_definition(path, held, definition):
    """Refuse a checkpoint whose plain scGW is not the one of this run."""
    for name, asked in definition.items():
        written = str(held.get(name, 'not recorded'))
        if written != asked:
            raise ValueError(f'{path}: {name} is {asked!r} in this run, but {written!r} in the '
                             'checkpoint')


def _reference_fock(mf, gamma):
    """h + 2J[gamma] - K[gamma] in the orbitals of `mf`: with the density of a determinant, what
    tells the Hamiltonian that plain scGW takes from `mf`."""
    return build_new_F(gamma, mf, mf.mo_coeff.T @ mf.get_hcore(mf.mol) @ mf.mo_coeff)


def _check_hamiltonian(path, written, here, gamma):
    """Refuse a checkpoint written with another Hamiltonian in the same basis: other nuclei, an
    exact and a density-fitted J and K, a relativistic core Hamiltonian or an external field.
    Compared is F gamma, the Fock matrix on the occupied orbitals of the reference: an energy
    does not see a field that symmetry forbids, and between two virtual orbitals of a nearly
    linearly dependent basis the rounding of J and K is amplified."""
    off = np.inf if written is None else np.abs((here - written) @ gamma).max()
    if not off < CHECKPOINT_FOCK_TOL:
        raise ValueError(f'{path}: the checkpoint is of another Hamiltonian: the Fock matrices of '
                         f'its reference density, on the occupied orbitals, differ by {off:.1e} Ha')


def _save_checkpoint(path, ir, mf, sigma, F, mu, delta, energies, change, scheme, definition,
                     natural):
    """The nested cycle's state, written by rank 0 and moved into place in one step. natural:
    the (occupations, orbitals) of plain scGW, on which a truncation stays."""
    if not is_root():
        return
    data = dict(sigma=sigma, F=F, mu=mu, mo_coeff=mf.mo_coeff, n=ir.n['fermion'],
                beta=ir.beta, omega_max=ir.omega_max, energies=np.asarray(energies),
                change=change, scheme=scheme, natural_occupations=natural[0],
                natural_orbitals=natural[1], **definition)
    if delta is not None:
        data['delta'] = delta
    tmp = path + '.tmp.npz'
    np.savez(tmp, **data)
    os.replace(tmp, path)


def _read_checkpoint(path, mf):
    """The state of `_save_checkpoint` as a dict, its matrices in the orbitals of `mf`."""
    with np.load(path) as f:
        c = {key: f[key] for key in f.files}
    C = c.pop('mo_coeff')
    same = C.shape == mf.mo_coeff.shape
    if same:
        R = C.T @ mf.get_ovlp() @ mf.mo_coeff
        same = np.abs(R.T @ R - np.eye(len(R))).max() < CHECKPOINT_SPAN_TOL
    if not same:
        raise ValueError(f'{path}: the checkpoint is of another molecule, geometry or basis')
    for key in ('sigma', 'F', 'delta', 'reference_gamma', 'reference_fock'):
        if key in c:
            c[key] = R.T @ c[key] @ R
    c['natural_orbitals'] = R.T @ c['natural_orbitals']          # (n, n), one per column
    return c


def _grid_parameters(eps, nocc, held, beta, omega_max):
    """(beta, omega_max, n_matsubara_factor): the checkpoint's grid where there is one."""
    if held is not None:
        for name, asked in (('beta', beta), ('omega_max', omega_max)):
            if asked is not None and abs(asked - held[name]) > CHECKPOINT_GRID_TOL * asked:
                raise ValueError(f'{name}={asked!r}, but the checkpoint was written at '
                                 f'{float(held[name])!r}')
        beta, omega_max = float(held['beta']), float(held['omega_max'])
    return ir_grid_rule(eps, nocc, beta=beta, omega_max=omega_max)


@flags_into_out
def solve_vertex_scgw(gw_cycle, mf, mol, nocc, vertex, numerics=None, checkpoint=None, out=None,
                      method='ISDF', save_file=None, factors=None, auxbasis=None,
                      beta=None, omega_max=None, **kwargs):
    """
    Self-consistent GW with a vertex, up to (not including) the real axis.

    gw_cycle: the scGW cycle, `scgw._solve_qp_energy_scgw`; it is called with the vertex
        correction as `held_sigma`, a `start` and this function's `grids`. It runs on rank 0,
        the vertex on every rank of `current_comm()`.
    vertex: `ScGWVertex`. numerics: a `Numerics`; its scgw_vertex section is read.
    checkpoint: an .npz path, written when plain scGW has converged and after every vertex
        build. An existing file is resumed from, on its own beta and omega_max: a correction of
        the same vertex continues the cycle; one of another vertex only starts it, before the
        first of the `max_builds` builds. Either way a truncation (window, pair_tol) stays on
        the natural orbitals of plain scGW, which the file holds. It is refused for another
        molecule, basis, Hamiltonian (`mf.get_hcore`, `mf.get_jk`), electron count, method,
        auxiliary basis or ISDF grid level (of `factors` handed in, their size is compared).
    out: a dict that receives the history: 'e_scgw' (plain scGW), 'energies' (one per vertex
        build), 'correction_change', 'converged', 'correction' (the last Delta), 'timings',
        'numerical_flags'.
    save_file and the remaining arguments: those of the scGW cycle; the .h5 is written once, at
        the end, with the vertex under 'scgw/vertex'.

    A cycle that has not settled after `max_builds` vertex builds warns, raises the flag
    'scgw_vertex_unconverged' and returns its last iterate.

    Returns (sigma, F, mu, omega_points, E_gm) as the scGW cycle does; sigma contains the vertex.
    """
    settings = (Numerics() if numerics is None else numerics).scgw_vertex
    check_vertex_settings(vertex, settings)
    comm = current_comm()
    lockstep_mean_field(mf, comm)
    out = {} if out is None else out
    method = require_choice(method, ('ISDF', 'RI'), 'method')

    grid_level = kwargs.get('grid_accuracy', SURFACE_GRID_ACCURACY)
    definition = _definition(mol, nocc, method, auxbasis, grid_level, factors)

    def on_root(step):
        """step() on rank 0, outside the communicator; its value on every rank."""
        def run():
            with distributed(None):
                return step()
        return broadcast(on_root_with_node_cpus(run, comm), comm)

    held = None
    if checkpoint is not None:
        held = broadcast(_read_checkpoint(checkpoint, mf)
                         if is_root() and os.path.exists(checkpoint) else None, comm)
        if held is not None:
            _check_definition(checkpoint, held, definition)
            gamma = held.get('reference_gamma')
            _check_hamiltonian(checkpoint, held.get('reference_fock'), None if gamma is None
                               else on_root(lambda: _reference_fock(mf, gamma)), gamma)
        gamma = np.diag((np.arange(mf.mo_coeff.shape[1]) < nocc).astype(float))
        definition.update(reference_gamma=gamma,
                          reference_fock=on_root(lambda: _reference_fock(mf, gamma)))

    # --- grids and factors, built once for every cycle ---
    eps = get_orbital_energies(mf, representation='spatial')
    beta, omega_max, factor = _grid_parameters(eps, nocc, held, beta, omega_max)
    grids = (tuple(TimeFrequencyGrid.ir(beta, omega_max, statistics=stat,
                                        n_matsubara_factor=factor)
                   for stat in ('fermion', 'boson')) if is_root() else None)
    X_mo = D = B = None
    if method == 'ISDF':
        if factors is None:
            factors = separable_factors(mf, mol, auxbasis=auxbasis,
                                        grid_accuracy=grid_level)
        X_mo, D = factors[0], factors[1]
    else:
        if auxbasis is None:
            raise ValueError("If method == 'RI' auxbasis must be specified")
        B = lockstep(build_B_ri(mol, mf.mo_coeff, auxbasis))
    correction = VertexCorrection(grids, vertex, settings, method, X_mo=X_mo, D=D, B=B)
    ir = correction.ir
    scheme = _scheme(vertex, settings)

    def cycle(start=None, delta=None, **extra):
        return on_root(lambda: gw_cycle(
            mf, mol, nocc, method=method, factors=factors, B=B, auxbasis=auxbasis, beta=beta,
            omega_max=omega_max, grids=grids, start=start, held_sigma=delta, **kwargs, **extra))

    def report(text):
        if is_root():
            print(text, flush=True)

    # --- plain scGW, or the state of an earlier run ---
    delta, delta_mu, energies, changes = None, None, [], []
    if held is None:
        sigma, F, mu, omega, energy = cycle()
        out['e_scgw'] = energy
        correction.truncate_on(build_G_from_F(mu, omega, sigma, F))
        if checkpoint is not None:
            _save_checkpoint(checkpoint, ir, mf, sigma, F, mu, None, [energy], np.inf, scheme,
                             definition, correction.state['natural'])
    else:
        F, mu = held['F'], float(held['mu'])
        sigma = ir.resample(held['n'], held['sigma'], 'fermion')
        omega = ir.iw['fermion']
        out['e_scgw'] = float(held['energies'][0])
        correction.state['natural'] = held['natural_occupations'], held['natural_orbitals']
        if 'delta' in held:
            delta, delta_mu = ir.resample(held['n'], held['delta'], 'fermion'), mu
        if delta is not None and str(held['scheme']) == scheme:
            energies = [float(e) for e in held['energies'][1:]]
            changes = [float(held['change'])]
        report(f'scGW + vertex: resumed from {checkpoint}')

    # --- vertex builds, each followed by the scGW cycle with the correction held ---
    resumed = delta is not None
    if resumed and not changes:             # a correction of another vertex: a start only
        sigma, F, mu, omega, energy = cycle((sigma, F, mu), delta)
        resumed = False
    converged = False
    for _ in range(int(settings.max_builds)):
        t0 = time.time()
        if not resumed:
            G = build_G_from_F(mu, omega, sigma, F)
            new, gw = correction(G)
            changes.append(correction_change(ir, new, delta, mu - delta_mu) if changes
                           else np.inf)
            delta, delta_mu, sigma = new, mu, gw + new
            if checkpoint is not None:
                _save_checkpoint(checkpoint, ir, mf, sigma, F, mu, delta,
                                 [out['e_scgw']] + energies, changes[-1], scheme, definition,
                                 correction.state['natural'])
        resumed = False
        sigma, F, mu, omega, energy = cycle((sigma, F, mu), delta)
        change = abs(energy - energies[-1]) if energies else np.inf
        energies.append(energy)
        report(f'scGW + vertex build {len(energies)}: E = {energy:.10f}, |dE| = {change:.2e}, '
               f'max |d correction| = {changes[-1]:.2e} ({time.time() - t0:.1f} s)')
        if change < settings.energy_tol and changes[-1] < settings.correction_tol:
            converged = True
            break
    if not converged:
        flag('scgw_vertex_unconverged',
             f'scGW + vertex not converged in {settings.max_builds} vertex builds (last change of '
             f'the correction: {changes[-1]:.2e} Ha, bound {settings.correction_tol:.0e}; energies '
             f'{energies[-2:]}); the last iterate is used.', ScGWVertexNotConverged)
    out.update(energies=energies, correction_change=changes, converged=converged,
               correction=delta, timings=correction.state.get('timings', {}))

    if save_file is not None:
        sigma, F, mu, omega, energy = cycle((sigma, F, mu), delta, save_file=save_file)
        if is_root():
            _save_vertex(save_file + '.h5', vertex, settings, out)
    return sigma, F, mu, omega, energy


def _save_vertex(path, vertex, settings, out):
    """The vertex, its truncations and its energies, next to the cycle's results."""
    lib.chkfile.save(path, 'scgw/vertex', {
        'kernel': vertex.kernel, 'screening': vertex.screening, 'dynamic': vertex.dynamic,
        'mirror': vertex.mirror, 'parts': vertex.parts, 'scheme': _scheme(vertex, settings),
        'e_scgw': out['e_scgw'], 'energies': np.asarray(out['energies']),
        'converged': out['converged']})
