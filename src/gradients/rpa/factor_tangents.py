"""First-order change of the ISDF factors along a nuclear coordinate, at fixed
molecular orbitals: the tangents (dX_ao, dD) and their second derivatives,
the analytic form of the fit derivatives `separable_correlation` reads.

The factors are those of `FactorChain.factors` on the replicated AO-product
fit (`ao_product_fit`), gas phase:

    points  r_g = p_g F0_i Q(R) + R_i       (owner atom i, frozen frames F0,
                                             body-frame rotation Q, `BodyFrame`)
    X[g,m]  = chi_m(r_g)
    A = X X^T,  s_g = A_gg,  d = 1/s
    G = (A o A) o (d d^T) + reg I
    E[P,g] = sum_mn (P|mn) X_gm X_gn,   F = V^-1 E
    M = F diag(d) G^-1 diag(d),          D = M^T V^(1/2)

and their tangents along a coordinate y follow the same lines forward:

    dQ    = Q Omega,  K Omega + Omega K = Q^T dA - dA^T Q,  K = Q^T A,
            A = (R0 - c0)^T (R - c),  dA = (R0 - c0)^T (dR - dc)
    dr_g  = e_y [g owned by the moved atom] + p_g F0_i dQ
    dX    = grad chi_m(r_g) . dr_g - [m on the moved atom] d chi_m/dr_y
    dG    = 2 A o dA_X o (d d^T) + (A o A) o (dd d^T + d dd^T),
            dA_X = dX X^T + X dX^T,  dd = -2 d^2 (X o dX) 1
    dE    = sum_mn d(P|mn) X X + 2 sum_mn (P|mn) dX_gm X_gn
    dF    = V^-1 (dE - dV F)
    Y = F diag(d) G^-1:  dY = (dF diag(d) + F diag(dd) - Y dG) G^-1
    dM    = dY diag(d) + Y diag(dd)
    dV^(1/2) = U [U^T dV U / (s_a + s_b)] U^T      (Daleckii-Krein on the kept
                                                   spectrum, as `sqrtm_adjoint`)
    dD    = dM^T V^(1/2) + M^T dV^(1/2)

Each line is the forward twin of a branch of `FactorChain.whole_fit_branches`
(collocation, point chain, body frame, fit, metric root), so the contraction
sum_y [<X_bar, dX_y> + <D_bar, dD_y>] e_y is that force.

Whole arrays per coordinate (the three-centre derivative integrals among
them): the reference for small molecules, as `df_second_derivative` is on the
dense route. Refused here: the row fit, sliced factors, the Duchemin-Blase
test set, a screening environment, a linear or nearly linear reference (whose
body frame is not the superposing rotation, `BodyFrame.mode`).
"""
import numpy as np
import scipy.linalg

from src.Base.factorization.ao_product_fit import balanced_gram
from src.Base.factorization.separable_ri import (aux_metric_sqrt,
                                                 metric_eigensystem,
                                                 metric_spectrum)
from src.Base.geometry.body_frame import centred
from src.Base.numerics.constants import BODY_FRAME_MIN_SPREAD, BYTES_PER_GB
from src.gradients.df_second_derivative import FittedIntegrals, three_centre


def unsupported_factors(chain, mol, auxmol):
    """Why these tangents do not follow a chain's factorization, or None."""
    fz = chain.factorization
    if getattr(fz, 'test_set', None) != 'ao_products':
        return 'the fit is on the Duchemin-Blase test set, not the AO products'
    if fz.fit == 'rows' or fz.slice_comm() is not None:
        return ('the fit is the row fit or its factors are sliced, not the '
                'replicated whole fit')
    if chain.environment_at(mol).aux_kernel(auxmol) is not None:
        return 'a screening environment dresses the metric root'
    if not chain.body.fixed and chain.body.mode != 'kabsch':
        return ('a (nearly) linear reference turns by its axis frame, or by a '
                'blend of that and the superposing rotation')
    kept = metric_spectrum(metric_eigensystem(auxmol.intor('int2c2e'))['w'],
                           False)
    if not kept.all():
        return (f'the metric root drops {int((~kept).sum())} directions, a '
                'cut that moves with the geometry')
    return None


def factor_tangent_gb(mol, auxmol, npts):
    """GB `FactorTangents` holds for a Hessian over npts points:

      fitted integrals   (mn|P), its fitted copy and both first-derivative
                         sets, every atom's d(mn|P) and d(P|Q), the metric
                         and its inverse, root and eigenvectors
      fit                the Gram matrix and its factor, four fit-sized
                         arrays, the points' three-centre images, the AO
                         values, gradient and Hessian on the points,
                         the points and their per-point vectors
      second order       the three- and two-centre second derivatives of
                         every atom pair (four and two sets of nine) and of
                         the current pair
      each coordinate    collocation, point shifts, four Gram-sized, four
                         fit-sized and three metric-sized pieces
    """
    nao, naux, ncoord = mol.nao, auxmol.nao, 3 * mol.natm
    three, metric, gram = nao * nao * naux, naux * naux, npts * npts
    words = (three * (8 + ncoord) + metric * (9 + ncoord)
             + 2 * gram + 4 * naux * npts + nao * naux * npts
             + 13 * npts * nao + 8 * npts + 2 * naux
             + 36 * three + 18 * metric
             + 9 * (three + metric)
             + ncoord * (npts * nao + 4 * gram + 4 * naux * npts
                         + 2 * metric + 5 * npts))
    return words * 8 / BYTES_PER_GB


class _Kabsch:
    """The body-frame rotation at `coords` and the Sylvester solve its
    derivatives share: K Omega + Omega K = C for antisymmetric C."""

    def __init__(self, body, coords):
        self.a0 = centred(body.reference)
        q = body.rotation(coords)
        self.q = np.eye(3) if q is None else q
        self.k = self.q.T @ (self.a0.T @ centred(coords))
        self.k = 0.5 * (self.k + self.k.T)
        lam, self.w = np.linalg.eigh(self.k)
        self.pair = lam[:, None] + lam[None, :]
        off = self.pair[~np.eye(3, dtype=bool)]
        if off.min() <= BODY_FRAME_MIN_SPREAD * max(abs(lam).max(), 1.0):
            raise ValueError(
                'the geometry is (nearly) linear or turned by 180 degrees '
                'against the reference: the superposing rotation is not '
                'unique there and has no derivative')
        # Omega is antisymmetric: its diagonal is zero, and on a planar
        # molecule 2 k_a is a rounding-sized divisor there (as in
        # `rotation_adjoint`)
        np.fill_diagonal(self.pair, 1.0)

    def solve(self, c):
        c = self.w.T @ c @ self.w
        np.fill_diagonal(c, 0.0)
        return self.w @ (c / self.pair) @ self.w.T

    def da(self, dcoords):
        return self.a0.T @ centred(dcoords)

    def omega(self, dcoords):
        da = self.da(dcoords)
        return self.solve(self.q.T @ da - da.T @ self.q)


def rotation_tangent(body, coords, dcoords):
    """dQ of the body-frame rotation at `coords` along `dcoords` (natm, 3);
    zero for a single atom (`BodyFrame.fixed`)."""
    if body.fixed:
        return np.zeros((3, 3))
    kb = _Kabsch(body, coords)
    return kb.q @ kb.omega(dcoords)


def rotation_second(body, coords, d1, d2):
    """d^2 Q along the displacements d1 and d2 (natm, 3). With dQ_i = Q
    Omega_i, differentiating K Omega_1 + Omega_1 K = Q^T dA_1 - dA_1^T Q
    along d2 (A is linear in the coordinates, K = Q^T A symmetric, dK_2 =
    -Omega_2 K + Q^T dA_2):

        K W + W K = dQ_2^T dA_1 - dA_1^T dQ_2 - dK_2 Omega_1 - Omega_1 dK_2,
        d^2 Q = dQ_2 Omega_1 + Q W.
    """
    if body.fixed:
        return np.zeros((3, 3))
    kb = _Kabsch(body, coords)
    q, k = kb.q, kb.k
    da1, da2 = kb.da(d1), kb.da(d2)
    om1, om2 = kb.omega(d1), kb.omega(d2)
    dq2 = q @ om2
    dk2 = -om2 @ k + q.T @ da2
    dk2 = 0.5 * (dk2 + dk2.T)
    w = kb.solve(dq2.T @ da1 - da1.T @ dq2 - dk2 @ om1 - om1 @ dk2)
    return dq2 @ om1 + q @ w


def ao_hessian(mol, coords):
    """(3, 3, nk, nao): d^2 chi_m / dr_a dr_b at the points."""
    v = mol.eval_gto('GTOval_sph_deriv2', coords)[4:]   # xx xy xz yy yz zz
    out = np.empty((3, 3) + v.shape[1:])
    for k, (a, b) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2),
                                (2, 2))):
        out[a, b] = out[b, a] = v[k]
    return out


def _pair_tensor(pieces, shape):
    """(3, 3) + shape of a comp-9 integral block, comp = 3 i + j."""
    return pieces.reshape((3, 3) + shape)


class FactorTangents:
    """(dX_ao, dD) of a chain's factors at `mol`, coordinate by coordinate,
    and their second derivatives (d^2 X_ao, d^2 D) along pairs.

    chain: a `FactorChain` on the replicated AO-product fit, gas phase.
    `along(atom, x)` is the tangent along nuclear coordinate (atom, x),
    `along_vector(v)` along a direction;
    `contract(X_bar, D_bar)` is sum over the coordinates of the adjoints'
    inner products with them, (natm, 3): the fit's collocation and fit
    branches of the force. `second(a, x, b, y)` is the second derivative
    along (a, x) and (b, y), every line of the module docstring
    differentiated once more (the metric root by the second-order
    Daleckii-Krein formula, sqrt's second divided difference
    -1 / ((s_i + s_k)(s_k + s_j)(s_i + s_j))); `second_contract(X_bar,
    D_bar)` is its contraction, (natm, natm, 3, 3): the derivative of the
    fit's branches of the force at fixed adjoints. The metric root must keep
    its whole spectrum (a cut moves with the geometry).
    """

    def __init__(self, chain, mol):
        self.mol = mol
        self.auxmol = auxmol = chain.auxmol(mol)
        why = unsupported_factors(chain, mol, auxmol)
        if why:
            raise ValueError(f'factor tangents: {why}')
        self.coords = chain.coords(mol)
        self.body = chain.body
        self.frames = np.asarray(chain.frames, float)
        self.pts_local = chain.pts_local
        self.owner = np.asarray(chain.owner)
        X, M, V = chain.factorization.shareable_factors(mol, auxmol,
                                                        self.coords)
        # `_fit` makes the fit with the default settings: mirror them
        G, d = balanced_gram(X, None)
        self.cho = scipy.linalg.cho_factor(G, lower=True)
        self.A = X @ X.T
        self.X, self.M, self.V, self.d = X, M, V, d
        self.ints = FittedIntegrals(mol, auxmol)
        # JX[m, P, g] = sum_n (mn|P) X_gn
        self.JX = np.einsum('mnP,gn->mPg', self.ints.J, X, optimize=True)
        E = np.einsum('mPg,gm->Pg', self.JX, X, optimize=True)
        self.F = np.linalg.solve(V, E)
        self.Y = M / d[None, :]
        entry = metric_eigensystem(V)
        self.Uk = entry['v']
        self.sk = np.sqrt(entry['w'])
        self.f2 = 1.0 / (self.sk[:, None] + self.sk[None, :])
        self.root = aux_metric_sqrt(auxmol, None, V=V)
        self.D = M.T @ self.root
        self.grad_ao = mol.eval_gto('GTOval_ip_sph', self.coords)  # +d chi/dr
        self.ao_slices = mol.aoslice_by_atom()
        self.aux_slices = auxmol.aoslice_by_atom()
        self._firsts = {}
        self._atoms = {}
        self._seconds = None
        self._pair = None

    # ------------------------------------------------------------ first order

    def _atom_integrals(self, atom):
        if atom not in self._atoms:
            self._atoms[atom] = (self.ints.dJ(atom), self.ints.dV(atom))
        return self._atoms[atom]

    def _unit(self, atom, x):
        dR = np.zeros((self.mol.natm, 3))
        dR[atom, x] = 1.0
        return dR

    def _points(self, dq):
        fr = np.einsum('iab,bc->iac', self.frames, dq)
        return np.vstack([self.pts_local[ia] @ fr[ia]
                          for ia in range(self.mol.natm)])

    def point_tangent(self, atom, x):
        """(nk, 3) dr_g along coordinate (atom, x)."""
        dq = rotation_tangent(self.body, self.mol.atom_coords(),
                              self._unit(atom, x))
        dr = self._points(dq)
        dr[self.owner == atom, x] += 1.0
        return dr

    def collocation_tangent(self, atom, x):
        """(nk, nao) dX_ao along coordinate (atom, x)."""
        return self._first(atom, x)['dX']

    def _first(self, atom, x):
        """Every first-order piece along (atom, x), kept for the pairs."""
        key = (atom, x)
        if key in self._firsts:
            return self._firsts[key]
        X, d, F, Y = self.X, self.d, self.F, self.Y
        dr = self.point_tangent(atom, x)
        dX = np.einsum('cgm,gc->gm', self.grad_ao, dr)
        p0, p1 = self.ao_slices[atom, 2:]
        dX[:, p0:p1] -= self.grad_ao[x, :, p0:p1]
        dJ, dV = self._atom_integrals(atom)
        dJ, dV = dJ[x], dV[x]
        ds = 2.0 * np.einsum('gm,gm->g', X, dX)
        dd = -d ** 2 * ds
        dA = dX @ X.T
        dA += dA.T
        dP = 2.0 * self.A * dA
        dN = np.outer(dd, d)
        dN += dN.T
        dG = dP * np.outer(d, d) + self.A ** 2 * dN
        dE = np.einsum('mnP,gm,gn->Pg', dJ, X, X, optimize=True)
        dE += 2.0 * np.einsum('mPg,gm->Pg', self.JX, dX, optimize=True)
        dF = np.linalg.solve(self.V, dE - dV @ F)
        rhs = dF * d[None, :] + F * dd[None, :] - Y @ dG
        dY = scipy.linalg.cho_solve(self.cho, rhs.T).T
        dM = dY * d[None, :] + Y * dd[None, :]
        Ek = self.Uk.T @ dV @ self.Uk
        dR = self.Uk @ (Ek * self.f2) @ self.Uk.T
        out = dict(dr=dr, dX=dX, dJ=dJ, dV=dV, ds=ds, dd=dd, dA=dA, dP=dP,
                   dN=dN, dG=dG, dF=dF, dY=dY, dM=dM, Ek=Ek, dR=dR,
                   dD=dM.T @ self.root + self.M.T @ dR)
        self._firsts[key] = out
        return out

    def along(self, atom, x):
        """(dX_ao, dD) along nuclear coordinate (atom, x)."""
        f = self._first(atom, x)
        return f['dX'], f['dD']

    def along_vector(self, v):
        """(dX_ao, dD) along a nuclear direction v (natm, 3)."""
        dX, dD = np.zeros_like(self.X), np.zeros_like(self.D)
        for atom, x in zip(*np.nonzero(v)):
            f = self._first(atom, x)
            dX += v[atom, x] * f['dX']
            dD += v[atom, x] * f['dD']
        return dX, dD

    def contract(self, X_bar, D_bar):
        """(natm, 3): sum_y [<X_bar, dX_y> + <D_bar, dD_y>] e_y."""
        out = np.zeros((self.mol.natm, 3))
        for atom in range(self.mol.natm):
            for x in range(3):
                dX, dD = self.along(atom, x)
                out[atom, x] = np.sum(X_bar * dX) + np.sum(D_bar * dD)
        return out

    # ----------------------------------------------------------- second order

    def _second_integrals(self):
        if self._seconds is None:
            mol, aux = self.mol, self.auxmol
            nao, naux = mol.nao, aux.nao
            s3, s2 = (nao, nao, naux), (naux, naux)
            self._seconds = dict(
                ao=ao_hessian(mol, self.coords),
                ipip1=_pair_tensor(three_centre(mol, aux, 'int3c2e_ipip1', 9),
                                   s3),
                ipvip1=_pair_tensor(three_centre(mol, aux, 'int3c2e_ipvip1',
                                                 9), s3),
                ip1ip2=_pair_tensor(three_centre(mol, aux, 'int3c2e_ip1ip2',
                                                 9), s3),
                ipip2=_pair_tensor(three_centre(mol, aux, 'int3c2e_ipip2', 9),
                                   s3),
                v_ipip1=_pair_tensor(aux.intor('int2c2e_ipip1', comp=9), s2),
                v_ip1ip2=_pair_tensor(aux.intor('int2c2e_ip1ip2', comp=9),
                                      s2))
        return self._seconds

    def three_centre_second(self, a, b):
        """(3, 3, nao, nao, naux): d^2 (mn|P) / dR_a,x dR_b,y. Each nuclear
        derivative is minus pyscf's electron gradient, so two of them carry
        a plus."""
        s = self._second_integrals()
        p0, p1 = self.ao_slices[a, 2:]
        r0, r1 = self.ao_slices[b, 2:]
        q0, q1 = self.aux_slices[a, 2:]
        t0, t1 = self.aux_slices[b, 2:]
        out = np.zeros((3, 3) + self.ints.J.shape)
        if a == b:
            out[:, :, p0:p1] += s['ipip1'][:, :, p0:p1]
            out[:, :, :, p0:p1] += s['ipip1'][:, :, p0:p1].transpose(
                0, 1, 3, 2, 4)
            out[..., q0:q1] += s['ipip2'][..., q0:q1]
        # one derivative on each AO: m on a (x), n on b (y), and the reverse
        out[:, :, p0:p1, r0:r1] += s['ipvip1'][:, :, p0:p1, r0:r1]
        out[:, :, r0:r1, p0:p1] += s['ipvip1'][:, :, r0:r1, p0:p1].transpose(
            1, 0, 2, 3, 4)
        # an AO on a (x) and the auxiliary on b (y), either AO position
        blk = s['ip1ip2'][:, :, p0:p1, :, t0:t1]
        out[:, :, p0:p1, :, t0:t1] += blk
        out[:, :, :, p0:p1, t0:t1] += blk.transpose(0, 1, 3, 2, 4)
        # the auxiliary on a (x) and an AO on b (y)
        blk = s['ip1ip2'][:, :, r0:r1, :, q0:q1].transpose(1, 0, 2, 3, 4)
        out[:, :, r0:r1, :, q0:q1] += blk
        out[:, :, :, r0:r1, q0:q1] += blk.transpose(0, 1, 3, 2, 4)
        return out

    def two_centre_second(self, a, b):
        """(3, 3, naux, naux): d^2 (P|Q) / dR_a,x dR_b,y."""
        s = self._second_integrals()
        q0, q1 = self.aux_slices[a, 2:]
        t0, t1 = self.aux_slices[b, 2:]
        out = np.zeros((3, 3) + self.V.shape)
        if a == b:
            out[:, :, q0:q1] += s['v_ipip1'][:, :, q0:q1]
            out[:, :, :, q0:q1] += s['v_ipip1'][:, :, q0:q1].transpose(
                0, 1, 3, 2)
        out[:, :, q0:q1, t0:t1] += s['v_ip1ip2'][:, :, q0:q1, t0:t1]
        out[:, :, t0:t1, q0:q1] += s['v_ip1ip2'][:, :, t0:t1, q0:q1].transpose(
            1, 0, 2, 3)
        return out

    def _pair_integrals(self, a, b):
        """(three_centre_second, two_centre_second) of the atom pair (a, b),
        kept for the pair's nine components (`second_contract` visits them
        in order)."""
        if self._pair is None or self._pair[0] != (a, b):
            self._pair = ((a, b), self.three_centre_second(a, b),
                          self.two_centre_second(a, b))
        return self._pair[1:]

    def collocation_second(self, a, x, b, y):
        """(nk, nao) d^2 X_ao along (a, x) and (b, y): the AO Hessian on the
        two point-minus-centre displacements, plus the gradient on the
        points' second derivative (the body frame's d^2 Q)."""
        s = self._second_integrals()
        H, g = s['ao'], self.grad_ao
        drx, dry = self._first(a, x)['dr'], self._first(b, y)['dr']
        d2q = rotation_second(self.body, self.mol.atom_coords(),
                              self._unit(a, x), self._unit(b, y))
        d2r = self._points(d2q)
        out = np.einsum('abgm,ga,gb->gm', H, drx, dry, optimize=True)
        out += np.einsum('agm,ga->gm', g, d2r)
        p0, p1 = self.ao_slices[a, 2:]
        r0, r1 = self.ao_slices[b, 2:]
        out[:, p0:p1] -= np.einsum('bgm,gb->gm', H[x, :, :, p0:p1], dry)
        out[:, r0:r1] -= np.einsum('agm,ga->gm', H[:, y, :, r0:r1], drx)
        if a == b:
            out[:, p0:p1] += H[x, y, :, p0:p1]
        return out

    def second(self, a, x, b, y):
        """(d^2 X_ao, d^2 D) along (a, x) and (b, y)."""
        X, d, F, Y, J = self.X, self.d, self.F, self.Y, self.ints.J
        fx, fy = self._first(a, x), self._first(b, y)
        d2X = self.collocation_second(a, x, b, y)
        d2s = 2.0 * (np.einsum('gm,gm->g', fx['dX'], fy['dX'])
                     + np.einsum('gm,gm->g', X, d2X))
        d2d = 2.0 * d ** 3 * fx['ds'] * fy['ds'] - d ** 2 * d2s
        d2A = d2X @ X.T + fx['dX'] @ fy['dX'].T
        d2A += d2A.T
        d2P = 2.0 * (fx['dA'] * fy['dA'] + self.A * d2A)
        d2N = np.outer(d2d, d) + np.outer(fx['dd'], fy['dd'])
        d2N += d2N.T
        d2G = (d2P * np.outer(d, d) + fx['dP'] * fy['dN']
               + fy['dP'] * fx['dN'] + self.A ** 2 * d2N)
        ein = 'mnP,gm,gn->Pg'
        d2J, d2V = self._pair_integrals(a, b)
        d2E = np.einsum(ein, d2J[x, y], X, X, optimize=True)
        d2E += 2.0 * np.einsum(ein, fx['dJ'], fy['dX'], X, optimize=True)
        d2E += 2.0 * np.einsum(ein, fy['dJ'], fx['dX'], X, optimize=True)
        d2E += 2.0 * np.einsum('mPg,gm->Pg', self.JX, d2X, optimize=True)
        d2E += 2.0 * np.einsum(ein, J, fx['dX'], fy['dX'], optimize=True)
        d2V = d2V[x, y]
        d2F = np.linalg.solve(self.V, d2E - d2V @ F - fx['dV'] @ fy['dF']
                              - fy['dV'] @ fx['dF'])
        d2B = (d2F * d[None, :] + fx['dF'] * fy['dd'][None, :]
               + fy['dF'] * fx['dd'][None, :] + F * d2d[None, :])
        rhs = d2B - fx['dY'] @ fy['dG'] - fy['dY'] @ fx['dG'] - Y @ d2G
        d2Y = scipy.linalg.cho_solve(self.cho, rhs.T).T
        d2M = (d2Y * d[None, :] + fx['dY'] * fy['dd'][None, :]
               + fy['dY'] * fx['dd'][None, :] + Y * d2d[None, :])
        f2, Ex, Ey = self.f2, fx['Ek'], fy['Ek']
        T = -f2 * ((Ex * f2) @ (Ey * f2) + (Ey * f2) @ (Ex * f2))
        T += f2 * (self.Uk.T @ d2V @ self.Uk)
        d2R = self.Uk @ T @ self.Uk.T
        d2D = (d2M.T @ self.root + fx['dM'].T @ fy['dR']
               + fy['dM'].T @ fx['dR'] + self.M.T @ d2R)
        return d2X, d2D

    def second_contract(self, X_bar, D_bar):
        """(natm, natm, 3, 3): <X_bar, d^2 X> + <D_bar, d^2 D> over every
        pair of coordinates, each pair formed once."""
        natm = self.mol.natm
        out = np.zeros((natm * 3, natm * 3))
        coords = [(a, x) for a in range(natm) for x in range(3)]
        for i, (a, x) in enumerate(coords):
            for j in range(i, len(coords)):
                b, y = coords[j]
                d2X, d2D = self.second(a, x, b, y)
                out[i, j] = out[j, i] = (np.sum(X_bar * d2X)
                                         + np.sum(D_bar * d2D))
        return out.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
