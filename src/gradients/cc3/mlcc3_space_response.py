"""The space response of multilevel CC3 forces (CC3-in-CCSD-in-CC2): the force of the multilevel energy whose
spaces are re-selected at every geometry, by a Lagrangian constraint on the selection. Dense, small molecules only,
on the oracles of mlcc3_gradient.

The selection. The virtual spaces are natural orbitals of one shared density of CC2 quantities, the same at every
geometry:

    D = D_0 / tr D_0 + D_S1 / tr D_S1 + D_T1 / tr D_T1,

with D_0 the virtual density of the CC2 ground-state doubles and D_S1, D_T1 those of the lowest singlet and triplet
CC2 right vectors (singles and doubles; mlcc.multilevel.amplitude_densities). Natural orbitals V in descending
occupation n; the triples virtuals are the leading k_T, the CCSD virtuals the leading k_S, and each of the three
groups is semicanonical (`Selection`). Every occupied orbital is in both spaces. The counts are the cc3 section's
mlcc3_counts, or (None) chosen by the gap-seeking rule (`gap_seeking_counts`: the threshold's count moved to the largest occupation gap ratio within
MLCC3_GAP_WINDOW), and are then fixed for the force at that geometry. The density is built from CC2 right vectors,
whose error is about the square root of the eigenvalue tolerance: a force converges them to
MLCC3_FORCE_CC2_RESIDUAL_TOL and MLCC3_FORCE_OMEGA_TOL (`force_numerics`, tightening only).

The force. The multilevel energy is invariant to rotations inside each group, so it depends on the selection only
through the rotations kappa_pq between groups (p, q in different groups, in the natural-orbital basis V' = V (1 +
kappa), kappa antisymmetric). At fixed amplitudes and multipliers the multilevel Lagrangian L (mlcc3_gradient) has
the orbital gradient W_pq = dL/dkappa_pq = X_pq - X_qp, X = V^T (2 f gamma + sum_Q B_Q (Gamma_Q + Gamma_Q^T)) V on
the virtual block (gamma, Gamma its derivative pieces). The natural orbitals make D^V_pq = 0 between groups;
stationarity of L + sum lambda_pq D^V_pq in kappa gives

    lambda_pq = W_pq / (n_q - n_p),        F_b = F_a + d/dx sum_{p<q between groups} lambda_pq D^V_pq,

F_a the force at the space carried along (mlcc3_gradient) and the derivative of D^V taken in the same transported
frame (the force engine's symmetric connection). Phi = sum lambda_pq D^V_pq is a function of the CC2 ground doubles
and of the S1 and T1 right vectors, so its force is a CC2 one (the multilevel oracle with empty spaces, in the frame
V): the ground source dPhi/dt, and for each state X the response zeta_X (A - w_X) = -dPhi/dR_X, solved with the
rank-one deflation v -> v (A - w) + (v . R) L (so zeta . R = 0), whose seed is the transition density
<zeta| dA |R> (cc3_gradient.transition_seed). D_X is homogeneous of degree zero in R_X, so the normalization of R
needs no response. One engine call on the summed pieces gives F_b; F_b - F_a and max |lambda| go with every force.

The selection detector (`detect`) compares a geometry's selection with the reference one: the counts that the cuts
placed midway at the reference give, the smallest singular value of the overlap between the reference kept space
carried along and the re-selected one, per cut, and the gap ratios (n_k - n_{k+1}) / n_k. A cut whose gap ratio is
below MLCC3_CUT_GAP_MIN raises the named flag 'mlcc3_cut_in_small_gap' (warned, never refused): the force there
stays exact, but the two orbitals at the cut can swap within a geometry step.
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (MLCC3_CUT_GAP_MIN, MLCC3_FORCE_CC2_RESIDUAL_TOL, MLCC3_FORCE_OMEGA_TOL,
                                         MLCC3_GAP_WINDOW, MLCC3_SELECTION_OVERLAP_MIN)
from src.Base.numerics.numerics import required_numerics
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3 import lagrangian_oracle as c3
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.mlcc.multilevel import amplitude_densities, kept_count, natural_order
from src.Solvers.gmres import restarted_gmres
from src.gradients import df_correlation_force as dcf
from src.gradients.cc3.cc3_gradient import CC3OracleNotConverged, CC3Reference, lagrangian_pieces, transition_seed
from src.gradients.cc3.mlcc3_gradient import MLCC3Reference, group_sizes, semicanonical_groups
from src.gradients.isdf_mean_field import mean_field_skeleton_force

METHOD = 'mlcc3_b'
# the states whose CC2 right vectors enter the shared selection density
SELECTION_SPINS = ('singlet', 'triplet')


class MLCC3CutInSmallGap(RuntimeWarning):
    """A cut of the multilevel selection lies where consecutive natural occupations nearly coincide: the space
    response (lambda ~ 1 / (n_k - n_k+1)) is large and the kept space can jump nearby."""


def selection_density(h1, b, eps, no, numerics):
    """The shared selection density D (nv, nv) in the given canonical orbitals (module docstring), from the CC2 ground
    state and the lowest root of each spin of SELECTION_SPINS."""
    ground = EESpace(h1, b, eps, no, 'singlet', numerics=numerics)
    CC2(ground).ground()
    states = []
    for spin in SELECTION_SPINS:
        d = EESpace(h1, b, eps, no, spin, numerics=numerics)
        d.share_ground_state(ground)
        r = CC2(d).roots(1)[0]
        states.append((r['r1'], r['r2']))
    return amplitude_densities(ground.t2ab, states)[1]


class Selection:
    """The natural orbitals of a selection density (vectors (nv, nv), occupations descending) and the counts
    ccsd_vir = k_S, t3_vir = k_T; groups: the triples, CCSD-only and CC2-only virtuals as index ranges."""

    def __init__(self, density, ccsd_vir, t3_vir, flags=None):
        self.density = density
        # the cuts of the gap-seeking rule that chose the counts (select), None for counts given
        self.rule = None
        self.vectors, self.n = natural_order(density)
        self.k_s, self.k_t = int(ccsd_vir), int(t3_vir)
        nv = len(self.n)
        if not 0 <= self.k_t <= self.k_s <= nv:
            raise ValueError(f'counts must nest: triples {t3_vir} inside CCSD {ccsd_vir} inside {nv}')
        self.label = np.zeros(nv, int)
        self.label[self.k_t:self.k_s] = 1
        self.label[self.k_s:] = 2
        for name, ratio in self.gap_ratios().items():
            if ratio is not None and ratio < MLCC3_CUT_GAP_MIN:
                flag('mlcc3_cut_in_small_gap', f'multilevel {name} cut in a small occupation gap: (n_k - n_k+1) / n_k '
                     f'{ratio:.2e} < {MLCC3_CUT_GAP_MIN}; the selection can change within a geometry step', MLCC3CutInSmallGap,
                     into=flags)

    def gap_ratios(self):
        """(n_k - n_{k+1}) / n_k at each cut (None for a cut at either end of the list)."""
        n, out = self.n, {}
        for name, k in (('ccsd', self.k_s), ('t3', self.k_t)):
            out[name] = float((n[k - 1] - n[k]) / n[k - 1]) if 0 < k < len(n) else None
        return out

    def cross(self):
        """Mask (nv, nv) of the pairs in different groups."""
        return (self.label[:, None] != self.label[None, :]).astype(float)

    def rotation(self, eps, no):
        """u (n, n) of the multilevel space: occupied block the identity, virtual block the natural orbitals with each
        group semicanonical (eps: canonical orbital energies)."""
        rot, _ = semicanonical_groups(self.vectors, eps[no:], group_sizes(len(self.n), (no, self.k_s), (no, self.k_t)))
        return _block(no, rot)

    def frame(self, no):
        """u (n, n) of the natural orbitals themselves (no semicanonicalization)."""
        return _block(no, self.vectors)

    def cuts(self):
        """(cut_ccsd, cut_t3) placed midway between the counts' neighbours: mlcc.multilevel.kept_count gives back k_S on
        the occupations and k_T on the leading k_S of them (the nesting of multilevel_spaces)."""
        return _midway_cut(self.n, self.k_s), _midway_cut(self.n[:self.k_s], self.k_t)


def _block(no, rot):
    u = np.eye(no + rot.shape[0])
    u[no:, no:] = rot
    return u


def _midway_cut(n, k):
    c = np.cumsum(n) / np.sum(n)
    if k <= 0 or k >= len(n):
        return 0.0
    return float(1.0 - 0.5 * ((c[k - 2] if k >= 2 else 0.0) + c[k - 1]))


def counts_from_cuts(n, cuts):
    """(k_S, k_T) the cuts give on occupations n (descending), nested as in mlcc.multilevel.multilevel_spaces."""
    k_s = kept_count(n, cuts[0])
    return k_s, min(k_s, kept_count(n[:k_s], cuts[1]))


def gap_seeking_count(n, cut, window=MLCC3_GAP_WINDOW):
    """The count of a cut by the gap-seeking rule: k0 = mlcc.multilevel.kept_count(n, cut) (None: every orbital), then
    the k within window of k0 (1 <= k < len(n)) with the largest gap ratio (n_k-1 - n_k) / n_k-1."""
    k0 = len(n) if cut is None else kept_count(n, cut)
    lo, hi = max(1, k0 - window), min(len(n) - 1, k0 + window)
    if cut is None or lo > hi:
        return k0
    ratios = [(n[k - 1] - n[k]) / n[k - 1] for k in range(lo, hi + 1)]
    return lo + int(np.argmax(ratios))


def gap_seeking_counts(n, cuts, window=MLCC3_GAP_WINDOW):
    """(k_S, k_T) of cuts = (cut_ccsd, cut_t3) on occupations n (descending) by the gap-seeking rule, the triples
    count on the leading k_S (the nesting of mlcc.multilevel.multilevel_spaces)."""
    k_s = gap_seeking_count(n, cuts[0], window)
    return k_s, min(k_s, gap_seeking_count(n[:k_s], cuts[1], window))


def select(ref, flags=None):
    """The Selection of a reference (CC3Reference: its canonical factors and numerics): at the cc3 section's
    mlcc3_counts (k_S, k_T), or (None) at the gap-seeking counts of its mlcc3_cut_ccsd and mlcc3_cut_t3 (the Selection
    keeps the cuts as its rule, which the detector then applies)."""
    h1, b, eps = ref.canonical
    density = selection_density(h1, b, eps, ref.no, ref.numerics)
    rule, counts = None, ref.numerics.cc3.mlcc3_counts
    if counts is None:
        rule = (ref.numerics.cc3.mlcc3_cut_ccsd, ref.numerics.cc3.mlcc3_cut_t3)
        counts = gap_seeking_counts(natural_order(density)[1], rule)
    sel = Selection(density, *counts, flags=flags)
    sel.rule = rule
    return sel


def force_numerics(numerics):
    """The numerics of a multilevel force: the selection density is built from CC2 right vectors, which converge only
    to about the square root of the eigenvalue tolerance, so cc2_residual_tol and omega_tol are tightened to
    MLCC3_FORCE_CC2_RESIDUAL_TOL and MLCC3_FORCE_OMEGA_TOL (never loosened; energies keep their own). Returns
    (numerics, the changed fields)."""
    num = required_numerics(numerics, 'mlcc3_force_b')
    change = {}
    if num.cc3.cc2_residual_tol > MLCC3_FORCE_CC2_RESIDUAL_TOL:
        change['cc2_residual_tol'] = MLCC3_FORCE_CC2_RESIDUAL_TOL
    if num.cc3.omega_tol > MLCC3_FORCE_OMEGA_TOL:
        change['omega_tol'] = MLCC3_FORCE_OMEGA_TOL
    if not change:
        return num, change
    return num.derive('multilevel CC3 force: the selection density needs CC2 right vectors converged as tightly as '
                      'the energies', cc3=change), change


# ---- the selection's Lagrangian -----------------------------------------------------------------------------------
def orbital_gradient(ref, gamma, Gam, selection):
    """W (nv, nv) = dL/dkappa in the natural-orbital basis of a Lagrangian with derivative pieces gamma (nmo, nmo) and
    Gam (nmo, nmo, naux) in the full MO layout (module docstring); antisymmetric."""
    nf, no = ref.nf, ref.no
    h1, b, eps = ref.canonical
    g = gamma[nf:, nf:]
    G = Gam[nf:, nf:, :].transpose(2, 0, 1)
    X = 2.0 * eps[:, None] * g + np.einsum('Qpr,Qrq->pq', b, G + G.transpose(0, 2, 1), optimize=True)
    V = selection.vectors
    Xv = V.T @ X[no:, no:] @ V
    return Xv - Xv.T


def multipliers(W, selection):
    """lambda (nv, nv), symmetric, on the pairs between groups: lambda_pq = W_pq / (n_q - n_p) for p < q."""
    n = selection.n
    with np.errstate(divide='ignore', invalid='ignore'):
        lam = np.where(selection.cross() > 0, W / (n[None, :] - n[:, None]), 0.0)
    lam = np.triu(lam, 1)
    return lam + lam.T


def _density_part(x, singles):
    """(the spatial virtual density 1/2 (D^so_AA + D^so_BB) of D^so = t1 t1^T (singles only) + 1/2 t2 t2, the layout):
    amplitude_densities' part of a closed-shell vector of either spin."""
    lay = c3.Layout(x.t1.shape[1] // 2, x.t1.shape[0] // 2)
    d = 0.5 * np.einsum('acij,bcij->ab', x.t2, x.t2, optimize=True)
    if singles:
        d = d + x.t1 @ x.t1.T
    A, B = lay.vs
    return 0.5 * (d[A, A] + d[B, B]), lay


def _density_gradient(x, M, singles):
    """d tr(M D_part(x)) / dx (projected) for a symmetric M (nv, nv)."""
    _, lay = _density_part(x, singles)
    Mso = 0.5 * np.kron(np.eye(2), M)
    g2 = np.einsum('ab,bcij->acij', Mso, x.t2, optimize=True)
    g1 = 2.0 * Mso @ x.t1 if singles else np.zeros_like(x.t1)
    return c3.Amplitudes(g1, g2, {k: np.zeros_like(v) for k, v in x.t3.items()}).project(lay)


def _part_weight(x, lam, singles):
    """(Phi_part = 1/2 tr(lam D) / tr D, M = d Phi_part / dD) of one part."""
    d, _ = _density_part(x, singles)
    tr = np.trace(d)
    phi = 0.5 * np.sum(lam * d) / tr
    return phi, (0.5 * lam - phi * np.eye(len(d))) / tr


def state_response(cc2, root, g, flags=None):
    """zeta' with zeta' (A - w) = -g, zeta' . R = 0 (module docstring) on the CC2 oracle cc2 at its ground state."""
    num = cc2.numerics.cc3
    tol = num.cc2_multiplier_tol
    d1, d2, _ = cc2.denominators()
    n1 = d1.size
    w, R, L = root['omega'], root['R'], root['L']
    tmpl = R.sd().map(np.zeros_like)

    def pack(a):
        return np.concatenate([a.t1.ravel(), a.t2.ravel()])

    def unpack(v):
        return c3.Amplitudes(v[:n1].reshape(d1.shape), v[n1:].reshape(d2.shape), tmpl.t3)
    pr, pl = pack(R), pack(L)

    def apply(v):
        return pack(cc2.left(unpack(v))) - w * v + (v @ pr) * pl
    x, res = restarted_gmres(apply, -pack(g), np.concatenate([d1.ravel(), d2.ravel()]) - w, tol,
                             num.cc2_gmres_restart, num.cc2_multiplier_max_cycle, cc2.numerics)
    if not res < tol:
        flag('cc3_oracle_not_converged', f'CC2 selection response ({root["spin"]}): residual {res:.1e}; the last '
             f'iterate is kept', CC3OracleNotConverged, into=flags)
    z = unpack(x)
    return z - L.scale(z.dot(R))


def selection_pieces(cc2, lam, flags=None):
    """(gamma, Gam, phi) of Phi = 1/2 tr(lam D^V) on the CC2 oracle cc2 (empty spaces, frame V): the derivative
    pieces in the full MO layout of the force engine."""
    cc2.ground()
    phi, M = _part_weight(cc2.t, lam, singles=False)
    source = _density_gradient(cc2.t, M, singles=False)
    states = []
    for spin in SELECTION_SPINS:
        root = cc2.roots(spin, 1)[0]
        p, M = _part_weight(root['R'], lam, singles=True)
        phi += p
        z = state_response(cc2, root, _density_gradient(root['R'], M, singles=True), flags)
        states.append((1.0, {'L': z}, {'R': root['R']}))
    gamma, Gam, _ = lagrangian_pieces(cc2, states, energy_weight=0.0, flags=flags, source=source)
    return gamma, Gam, float(phi)


def oracle_density(cc2):
    """D^V of the CC2 oracle's own ground state and roots (the selection density in its frame)."""
    cc2.ground()
    d = _density_part(cc2.t, False)[0]
    d = d / np.trace(d)
    for spin in SELECTION_SPINS:
        x = _density_part(cc2.roots(spin, 1)[0]['R'], True)[0]
        d = d + x / np.trace(x)
    return d


# ---- the force ------------------------------------------------------------------------------------------------------
def mlcc3_force_b(mol, mf, frozen, auxbasis, spin=None, numerics=None, flags=None):
    """(F_b = dE/dR (natm, 3), info) of the multilevel CC3 ground state (spin None) or the lowest root of `spin` with
    the spaces re-selected (module docstring) at the cc3 section's mlcc3_counts = (k_S, k_T) virtuals, or (None) at the
    gap-seeking counts of its cuts; the numerics are force_numerics'. info: F_a (the force at the carried space),
    dF_max = max |F_b - F_a|, lambda_max, the gap ratios, the largest |W| inside a group (zero up to the solves),
    the tightened numerics fields, the selection and the references (ml, cc2)."""
    numerics, tightened = force_numerics(numerics)
    base = CC3Reference(mol, mf, frozen, auxbasis, numerics)
    sel = select(base, flags)
    no, eps = base.no, base.canonical[2]
    ml = MLCC3Reference(mol, mf, frozen, auxbasis, sel.rotation(eps, no), (no, sel.k_s), (no, sel.k_t), numerics)
    ml.ground()
    states = []
    if spin is not None:
        r = ml.roots(spin, 1)[0]
        states = [(1.0, r, r)]
    gamma, Gam, _ = lagrangian_pieces(ml, states, flags=flags)
    W = orbital_gradient(ml, gamma, Gam, sel)
    lam = multipliers(W, sel)
    cc2 = MLCC3Reference(mol, mf, frozen, auxbasis, sel.frame(no), (0, 0), (0, 0), numerics)
    gphi, Gphi, phi = selection_pieces(cc2, lam, flags)
    skeleton = mean_field_skeleton_force(mf, ml.numerics)
    fa = skeleton + dcf.correlation_force(mol, mf, ml.ri, gamma, Gam, ml.nf, None, ml.numerics, flags)[0]
    fb = skeleton + dcf.correlation_force(mol, mf, ml.ri, gamma + gphi, Gam + Gphi, ml.nf, None, ml.numerics,
                                          flags)[0]
    info = dict(method=METHOD, e_hf=ml.e_hf, e_c=ml.e_c, F_a=fa, dF_max=float(np.max(np.abs(fb - fa))),
                lambda_max=float(np.max(np.abs(lam))), lam=lam, gaps=sel.gap_ratios(), phi=phi,
                W_inside=float(np.max(np.abs(W * (1.0 - sel.cross())))), selection=sel, ml=ml, cc2=cc2,
                ccsd=(no, sel.k_s), t3=(no, sel.k_t), tightened=tightened)
    if spin is not None:
        info['omega'] = ml._roots[(spin, 1)][0]['omega']
    return fb, info


# ---- the selection-change detector ---------------------------------------------------------------------------------
def carried_frame(mol, mf, ao_vecs):
    """The reference's AO virtual vectors carried to (mol, mf): projected on mf's virtual space and Loewdin-
    orthonormalized together, as columns in mf's canonical virtuals (no semicanonicalization)."""
    no = mol.nelectron // 2
    cv = np.asarray(mf.mo_coeff)[:, no:]
    m = cv.T @ mol.intor('int1e_ovlp') @ ao_vecs
    w, v = np.linalg.eigh(m.T @ m)
    return m @ (v / np.sqrt(w)) @ v.T


def ao_natural_orbitals(mol, mf, selection):
    """AO coefficients (nao, nv) of a selection's natural orbitals at (mol, mf)."""
    no = mol.nelectron // 2
    return np.asarray(mf.mo_coeff)[:, no:] @ selection.vectors


def detect(reference, ao_vecs, mol, mf, selection):
    """The selection detector at (mol, mf) against the reference Selection whose natural orbitals ao_vecs carries:
    the counts of the reference's rule (its cuts, gap-seeking; for given counts the cuts placed midway at the
    reference, plain kept_count), sigma_min per cut (carried kept space against the re-selected one), gap ratios, and
    changed = a count differs or a sigma_min < MLCC3_SELECTION_OVERLAP_MIN."""
    carried = carried_frame(mol, mf, ao_vecs)
    rule = reference.rule
    counts = counts_from_cuts(selection.n, reference.cuts()) if rule is None else \
        gap_seeking_counts(selection.n, rule)
    sigma = {}
    for name, k in (('ccsd', reference.k_s), ('t3', reference.k_t)):
        sigma[name] = float(np.linalg.svd(carried[:, :k].T @ selection.vectors[:, :k], compute_uv=False).min()) \
            if k > 0 else 1.0
    changed = counts != (reference.k_s, reference.k_t) or min(sigma.values()) < MLCC3_SELECTION_OVERLAP_MIN
    return dict(counts=counts, sigma_min=sigma, gaps=selection.gap_ratios(), changed=bool(changed))
