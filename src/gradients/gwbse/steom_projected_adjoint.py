"""Reverse mode of STEOM-type G0W0 on projected bosons: the derivative of one
singles root on the boson factors, at N^4.

Same quantities and steps as `steom_adjoint.steom_backward` (its docstring),
for bosons whose couplings are factored, W^S_pq = sqrt(2) sum_K B^K_pq
rho^S_K (`steom_window.ProjectedBosons` with coeff_df and rho). The adjoint
on W is never formed as an (n, n, n_S) array; each place W enters hands its
share on to

    rho-bar^S_K = sqrt(2) sum_pq B^K_pq W-bar^S_pq,
    B-bar^K_pq  = sqrt(2) sum_S rho^S_K W-bar^S_pq     (on the array element pq),

where W-bar is the adjoint on the array element W^S_pq:

  line couplings   W_(p,(k S)) of each line, streamed over blocks of k as the
                   forward streams them (two passes: the first gives mu-bar,
                   the window's theta and the gap-denominator terms, the
                   second, after the Bloch multipliers, the couplings' adjoint);
                   n_line^2 n_S per block of k, n^3 n_S in all;
  kernel           the zero-energy-transfer part of the screened terms and of
                   the outside amplitudes through G^K_ij = sum_ab l_ia B^K_ab r_jb
                   and G'^K_ab = sum_ij l_ia B^K_ij r_jb (n_aux o v (o + v)),
                   closed with rho on the n_aux^2 metric (n_aux^2 (o^2 + v^2));
                   the window differences D = S - S^0 through n_aux o v n_S;
  h^T              on the (v, o, n_S) couplings, as the forward;
  Coulomb          kappa (ia|jb) - (ij|ab) straight onto B.

The result's 'Bbar' is the adjoint on the array elements B^K_pq, both index
orders counted where they are read; a caller that holds B as symmetric adds
the transpose.

`STEOMProjectedForce` closes the chain on grid-subspace RPA bosons: this
reverse, the bosons' own (`subspace_rpa_adjoint`, on a subspace frozen at the
reference geometry, its points moving with the atoms), and the density-fitted
assembly (`df_factorization.df_nuclear_gradient`); `STEOMProjectedSurface` is
the potential-energy surface of one root on it, E_0 the mean field's energy.
"""
import numpy as np

from src.Base.utils.parallel.mpi_grid import lockstep
from src.gradients.gwbse.steom_adjoint import bloch_multipliers, soft_mu_weight
from src.gradients.surface import PotentialEnergySurface
from src.SingleReference.ADC.eeADC.ee_follow import (FollowedRoot, pick_followed,
                                                     transition_amplitudes)
from src.SingleReference.GW import steom_singles as ss
from src.SingleReference.GW import steom_window as sw


def steom_backward_projected(line, l, r, spin='singlet', k_block=sw.FBAR_K_BLOCK):
    """d omega / d (F, eps, Omega, rho, B) of the singles root with left and
    right vectors l, r (o, v), l . r = 1, on factored bosons (module
    docstring). Returns a dict: 'Fbar' (n, n; oo and vv blocks), 'epsbar'
    (n,; including the weights' slope), 'Ombar' (n_S,), 'rhobar' (n_aux,
    n_S), 'Bbar' (n_aux, n, n), 'mubar', 'wbar' (n,; on the orbitals of
    nonzero weight, zero elsewhere), 'adj_residual'."""
    bos = line.bosons
    if bos.wnu is not None:
        raise ValueError('steom_backward_projected needs factored bosons (coeff_df and rho)')
    B, rho, Om, eps, mu = bos.coeff_df, bos.rho, bos.omega, bos.eps, line.mu
    no, n, nb, naux = bos.nocc, bos.norb, bos.nbos, B.shape[0]
    nv = n - no
    o, v = slice(0, no), slice(no, n)
    s2 = np.sqrt(2.0)
    kappa = ss.SPIN_KAPPA[spin]
    l, r = np.asarray(l, float).reshape(no, nv), np.asarray(r, float).reshape(no, nv)
    rhobar = np.zeros((naux, nb))
    Bbar = np.zeros((naux, n, n))
    epsbar, Ombar, Fbar = np.zeros(n), np.zeros(nb), np.zeros((n, n))

    def acc_W(rows, cols, Wb):
        """W-bar on the array block W[rows, cols] (slices), (r, c, n_S)."""
        nr, nc = Wb.shape[:2]
        Wf = Wb.reshape(nr * nc, nb)
        rhobar[:] += s2 * (B[:, rows, cols].reshape(naux, -1) @ Wf)
        Bbar[:, rows, cols] += s2 * (rho @ Wf.T).reshape(naux, nr, nc)

    Boo, Bvv, Bov = B[:, o, o], B[:, v, v], B[:, o, v]
    LB = np.einsum('ia,Kab->Kib', l, Bvv, optimize=True)            # sum_a l_ia B_ab
    G = np.einsum('Kib,jb->Kij', LB, r, optimize=True)               # sum_ab l_ia B_ab r_jb
    BR = np.einsum('Kij,jb->Kib', Boo, r, optimize=True)             # sum_j B_ij r_jb
    Gp = np.einsum('ia,Kib->Kab', l, BR, optimize=True)              # sum_ij l_ia B_ij r_jb
    Pm = (rho / Om) @ rho.T                                          # rho Omega^-1 rho^T

    # the lines: Gamma, the weights, the Bloch block
    lines = {}
    for sector, rows, Gam, sign in (('hole', o, -(l @ r.T), -1.0),
                                    ('particle', v, l.T @ r, 1.0)):
        bl = line.bloch[sector]
        orbs = sw.sector_orbitals(bos, sector)
        act = np.searchsorted(orbs, np.asarray(bl.P))
        w = line.weights[orbs]
        wa = w[act]
        d = bos.satellites(orbs).ravel()
        lines[sector] = dict(
            rows=rows, orbs=orbs, n=orbs.size, sign=sign, act=act, w=w, wa=wa, Gam=Gam, d=d,
            den=mu - d, Omq=np.tile(Om, orbs.size),
            M=np.where(np.eye(act.size, dtype=bool), 1.0, wa[:, None] * np.ones(act.size)),
            SP=np.asarray(bl.S, complex).real.reshape(-1, act.size),
            HP=np.asarray(bl.H, complex).real,
            WP=bos.couplings(orbs[act], orbs).reshape(act.size, -1))

    def blocks(X):
        for k0 in range(0, X['n'], k_block):
            k1 = min(k0 + k_block, X['n'])
            Wk = bos.couplings(X['orbs'], X['orbs'][k0:k1])            # (n_line, kb, S)
            thF = np.einsum('pkn,pq->knq', Wk, X['Gam'], optimize=True)  # (kb, S, n_line)
            den = X['den'][k0 * nb:k1 * nb].reshape(k1 - k0, nb)
            yield k0, k1, Wk, thF, den

    # pass 1: mu-bar, theta of the Bloch columns from Fbar, the s^mu terms of d-bar
    mubar = 0.0
    for X in lines.values():
        act, wo = X['act'], 1.0 - X['w']
        X['thF_act'] = np.zeros((X['n'] * nb, act.size))
        X['db'] = np.zeros(X['n'] * nb)
        for k0, k1, Wk, thF, den in blocks(X):
            Smu = Wk.transpose(1, 2, 0) / den[:, :, None]               # (kb, S, n_line)
            t = np.sum(thF * Smu * wo, axis=2) / den                     # (kb, S)
            mubar -= t.sum()
            X['db'][k0 * nb:k1 * nb] += t.ravel()
            X['thF_act'][k0 * nb:k1 * nb] = thF[:, :, act].reshape(-1, act.size)
    # the kernel's screened terms on the Bloch columns
    h, p = lines['hole'], lines['particle']
    h['thX_act'] = s2 * np.einsum('Kij,Kn->inj', G[:, :, h['act']], rho,
                                  optimize=True).reshape(no * nb, -1)
    p['thX_act'] = -s2 * np.einsum('Kab,Kn->anb', Gp[:, :, p['act']], rho,
                                   optimize=True).reshape(nv * nb, -1)
    # the Bloch multipliers, d-bar, f-bar, w-bar
    wbar = np.zeros(n)
    f = np.asarray(bos.F, float) + line.hT
    res = 0.0
    for name, X in lines.items():
        act, M, SP, WP, HP = X['act'], X['M'], X['SP'], X['WP'], X['HP']
        orbs_a = X['orbs'][act]
        thF, thX = X['thF_act'], X['thX_act']
        theta = X['wa'] * (thF + thX)
        # d omega / d w_q on a Bloch column: S = w S_B + (1 - w) s^mu, SK = w S_B + (1 - w) s^0
        wbar[orbs_a] += np.sum((thF + thX) * SP - thF * WP.T / X['den'][:, None]
                               + X['sign'] * thX * WP.T / X['Omq'][:, None], axis=0)
        xbar = 0.5 * mubar * soft_mu_weight(HP, -X['sign'], line.tau)
        X['Lam'], Delta, rr = bloch_multipliers(theta, xbar, WP, SP, HP, X['d'], M)
        res = max(res, rr)
        X['MD'] = M * Delta
        db = (X['db'] - np.sum(X['Lam'] * SP, axis=1)).reshape(X['n'], nb)
        epsbar[X['rows']] += db.sum(axis=1)
        Ombar += X['sign'] * db.sum(axis=0)
        fb = X['Gam'].copy()
        fb[np.ix_(act, act)] -= X['MD']
        Fbar[X['rows'], X['rows']] = fb
        Mbar = -Delta * (f[np.ix_(orbs_a, orbs_a)] + WP @ SP)
        np.fill_diagonal(Mbar, 0.0)
        wbar[orbs_a] += Mbar.sum(axis=1)
    # pass 2: the line couplings' adjoint
    for X in lines.values():
        act, wo, SP, Lam = X['act'], 1.0 - X['w'], X['SP'], X['Lam']
        for k0, k1, Wk, thF, den in blocks(X):
            kb = k1 - k0
            Sk = wo * (Wk.transpose(1, 2, 0) / den[:, :, None])         # (kb, S, n_line)
            SPk = SP[k0 * nb:k1 * nb]                                    # (kb S, nP)
            Sk[:, :, act] += X['wa'] * SPk.reshape(kb, nb, act.size)
            Wb = np.einsum('pq,knq->pkn', X['Gam'], Sk, optimize=True)
            Wb += (wo * thF / den[:, :, None]).transpose(2, 0, 1)
            Wb[act] -= (Lam[k0 * nb:k1 * nb].T + X['MD'] @ SPk.T).reshape(act.size, kb, nb)
            rows = X['rows']
            acc_W(rows, slice(rows.start + k0, rows.start + k1), Wb)

    # kernel: the zero-energy-transfer part s^0 of every column (weight 1 - w in
    # the amplitudes, 1 in the explicit W of the screened terms)
    cv = 2.0 - p['w']
    co = 2.0 - h['w']
    rhobar += 2.0 * (np.einsum('Lab,Kab,b->LK', Bvv, Gp, cv, optimize=True)
                     + np.einsum('Lij,Kij,j->LK', Boo, G, co, optimize=True)) @ (rho / Om)
    Bbar[:, v, v] += 2.0 * np.einsum('LK,Kab,b->Lab', Pm, Gp, cv, optimize=True)
    Bbar[:, o, o] += 2.0 * np.einsum('LK,Kij,j->Lij', Pm, G, co, optimize=True)
    # Omega in s^0 = W / (+-Omega)
    Nh = np.einsum('Kkq,Lkq,q->KL', G, Boo, 1.0 - h['w'], optimize=True)
    Np = np.einsum('Kcq,Lcq,q->KL', Gp, Bvv, 1.0 - p['w'], optimize=True)
    Ombar -= 2.0 * np.einsum('Kn,KL,Ln->n', rho, Nh + Np, rho, optimize=True) / Om ** 2
    # kernel: window differences D = S - S^0 on each line's window columns
    for sector, X in lines.items():
        ks, P = X['orbs'], X['orbs'][X['act']]
        sign = 1.0 if sector == 'hole' else -1.0
        s0 = (bos.couplings(ks, P) / (sign * Om)[None, None, :]).transpose(0, 2, 1)
        D = line.amplitudes(ks, P) - s0                                  # (k, S, nP)
        loc = X['act']
        if sector == 'hole':
            Y = np.einsum('inp,pb->inb', D, r[loc], optimize=True)       # (o, S, v)
            rhobar += s2 * np.einsum('Kib,inb->Kn', LB, Y, optimize=True)
            Z = np.einsum('Kn,inb->Kib', rho, Y, optimize=True)
            Bbar[:, v, v] += s2 * np.einsum('ia,Kib->Kab', l, Z, optimize=True)
        else:
            Y = np.einsum('anp,jp->anj', D, r[:, loc], optimize=True)    # (v, S, o)
            LBo = np.einsum('ia,Kij->Kaj', l, Boo, optimize=True)
            rhobar -= s2 * np.einsum('Kaj,anj->Kn', LBo, Y, optimize=True)
            Z = np.einsum('Kn,anj->Kaj', rho, Y, optimize=True)
            Bbar[:, o, o] -= s2 * np.einsum('ia,Kaj->Kij', l, Z, optimize=True)

    # h^T
    fv, fo = Fbar[v, v], Fbar[o, o]
    Wov = bos.couplings(np.arange(no), np.arange(no, n))                 # (o, v, S)
    Wvo = Wov.transpose(1, 0, 2)
    Dak = eps[v][:, None, None] - eps[o][None, :, None] + Om[None, None, :]
    Dic = Dak.transpose(1, 0, 2)
    g_ak = np.einsum('ab,kbn->akn', fv, Wov, optimize=True) / Dak
    g_ic = -np.einsum('ij,cjn->icn', fo, Wvo, optimize=True) / Dic
    acc_W(v, o, g_ak + np.einsum('ba,bkn->akn', fv, Wvo / Dak, optimize=True))
    acc_W(o, v, g_ic - np.einsum('ji,jcn->icn', fo, Wov / Dic, optimize=True))
    x_ak, x_ic = g_ak * Wvo / Dak, g_ic * Wov / Dic
    epsbar[v] += -x_ak.sum(axis=(1, 2)) - x_ic.sum(axis=(0, 2))
    epsbar[o] += x_ic.sum(axis=(1, 2)) + x_ak.sum(axis=(0, 2))
    Ombar += -x_ak.sum(axis=(0, 1)) - x_ic.sum(axis=(0, 1))

    # Coulomb blocks
    Bbar[:, o, v] += kappa * (np.einsum('Kjb,jb->K', Bov, r)[:, None, None] * l[None]
                              + np.einsum('Kjb,jb->K', Bov, l)[:, None, None] * r[None])
    Bbar[:, o, o] -= G
    Bbar[:, v, v] -= Gp
    # the weights' slope: x = eps_H - eps_i (holes), eps_a - eps_L (particles)
    xb = wbar * line.slopes
    epsbar[o] -= xb[o]
    epsbar[no - 1] += xb[o].sum()
    epsbar[v] += xb[v]
    epsbar[no] -= xb[v].sum()
    return dict(Fbar=Fbar, epsbar=epsbar, Ombar=Ombar, rhobar=rhobar, Bbar=Bbar, mubar=mubar,
                wbar=wbar, adj_residual=res)


# --------------------------------------------------------------------- the surface
#: The pivoted-Cholesky cut of the subspace metric a STEOM force is taken on
#: (`steom_numerics`). It sets the energy: S1 against the exact RPA bosons on
#: PBE0/def2-TZVPP, 40 vectors per orbital, for formaldehyde, acrolein, SiCl2,
#: thiophosgene and 2-cyclopentenone:
#:   1e-8   omega +29 to +56 meV
#:   1e-9         +12 to +24
#:   1e-10         +4 to +7
#:   1e-12        +0.1 to +0.7
#: The force is the energy's derivative at each of them (`subspace_rpa_adjoint`,
#: BASIS). A walk takes 1e-10; the energy at its end is taken once more at the
#: library default ST_SUBSPACE_PRUNE_TOL (1e-12). More vectors per orbital do
#: not replace a tighter cut. The metric's eigenvalue cut (metric_tol) stays a
#: guard: a cut there can fall between two nearly equal eigenvalues, where the
#: frozen dimension makes the surface nearly non-smooth.
STEOM_SUBSPACE_PRUNE_TOL = 1e-10


def window_identity(window):
    """The record of a window: core, buffer, tau (Ha) of a SmoothWindow, the
    orbitals of an index window."""
    if isinstance(window, sw.SmoothWindow):
        return dict(core=window.core, buffer=window.buffer, tau=window.tau)
    return [int(p) for p in window]


def steom_numerics(**sections):
    """The run's `Numerics` for a STEOM force on projected bosons:
    Numerics(**sections), with the grid subspace's pivoted-Cholesky cut at
    STEOM_SUBSPACE_PRUNE_TOL where `sections` do not name one
    (isdf={'subspace': {'prune_tol': ...}}); a cut they name is kept."""
    from src.Base.numerics.numerics import Numerics
    isdf = dict(sections.pop('isdf', None) or {})
    sub = dict(isdf.get('subspace') or {})
    sub.setdefault('prune_tol', STEOM_SUBSPACE_PRUNE_TOL)
    isdf['subspace'] = sub
    return Numerics(isdf=isdf, **sections)


def frozen_subspace(path, mol, mf, nocc, isdf):
    """The `subspace_rpa_adjoint.FrozenSubspace` held in `path` (.npz), or
    decided at `mol` and written there (path None: decided, not kept). A file
    of another basis, geometry or grid setting (the cut and the ratio among
    them) is refused: its choices would stand under numerics that name others."""
    import os
    from src.Base.factorization.isdf_jk import FrozenFrames
    from src.Base.factorization.subspace_points import file_geometry, vector_settings
    from src.Base.numerics.constants import SUBSPACE_FILE_GEOMETRY_TOL_BOHR
    from src.gradients.gwbse.subspace_rpa_adjoint import FrozenSubspace, freeze_subspace
    basis, charges, coords = file_geometry(mol)
    settings = vector_settings(isdf)
    if path is not None and os.path.exists(path):
        with np.load(path) as z:
            held = {k: z[k] for k in ('basis', 'charges', 'coords', 'isdf') if k in z.files}
        where = f'the subspace file {path}'
        if len(held) < 4:
            raise ValueError(f'{where} does not say which geometry and settings it was decided '
                             'for: remove it, and it is written again')
        if str(held['basis']) != basis or not np.array_equal(held['charges'], charges):
            raise ValueError(f'{where} was written for another molecule or basis')
        if np.abs(held['coords'] - coords).max() > SUBSPACE_FILE_GEOMETRY_TOL_BOHR:
            raise ValueError(f'{where} was decided at another geometry')
        if str(held['isdf']) != settings:
            raise ValueError(f'{where} was written with other grid settings ({held["isdf"]}); '
                             f'this run has {settings}')
        # the choices were decided at the reference `mol`, on the frames
        # frozen there, which are derived again from it
        with np.load(path) as z:
            sel = None if z['sel'].size == 0 else z['sel']
            return FrozenSubspace(sel, z['keep'], int(z['dim']), dict(zip(z['keys'], z['counts'])),
                                  FrozenFrames(mol))
    fr = freeze_subspace(mol, mf.mo_coeff, mf.mo_energy, nocc, isdf)
    if path is not None:
        keys = sorted(fr.record)
        np.savez(path, sel=np.array([], int) if fr.sel is None else fr.sel, keep=fr.keep,
                 dim=fr.dim, keys=np.array(keys), counts=np.array([fr.record[k] for k in keys]),
                 basis=basis, charges=charges, coords=coords, isdf=settings)
    return fr


class STEOMProjectedForce:
    """One STEOM singles root on grid-subspace RPA bosons and its excitation
    force: the singles reverse on the factored bosons
    (`steom_backward_projected`), the subspace RPA reverse
    (`subspace_rpa_adjoint.SubspaceRPA.backward`) and the density-fitted
    assembly (`df_factorization.df_nuclear_gradient`), the static
    <p|Sigma_x - v_xc|q> of a Kohn-Sham reference with its own derivative.

    The factors are `df_factors`' (B = V^-1/2 J); the bosons and the root read
    them only through B^T B, so another gauge of the same fit gives the same
    numbers.

    root: an index, lowest first, or a function of the right vectors
    (n_roots, o, v) that returns one; `root` then holds the index taken."""

    def __init__(self, mol, mf, window, spin, root, frozen, numerics):
        from src.gradients.gwbse.subspace_rpa_adjoint import SubspaceRPA
        from src.gradients.rpa.df_factorization import df_auxbasis, df_factors
        from src.SingleReference.GW.qp_solve import static_exchange_mean_field_matrix
        self.mol, self.mf, self.spin, self.numerics = mol, mf, spin, numerics
        self.nocc = nocc = mol.nelectron // 2
        eps = np.asarray(mf.mo_energy, float)
        self.factors = df_factors(mol, mf, df_auxbasis(mol, numerics))
        B = self.factors.B
        self.static = static_exchange_mean_field_matrix(mf, mol)
        self.sub = SubspaceRPA(mol, mf.mo_coeff, eps, nocc, B, numerics.isdf, frozen)
        bos = sw.ProjectedBosons(eps, nocc, np.diag(eps) + self.static, self.sub.omega,
                                 rho=self.sub.rho, coeff_df=B,
                                 record=dict(source='subspace', **frozen.record))
        self.line = sw.line_hamiltonian(bos, window)
        right, left = ss.left_right(ss.SinglesKernel(self.line, spin), numerics)
        self.root = root = int(root(right.vectors) if callable(root) else root)
        if root >= right.energies.size:
            raise ValueError(f'root {root}: only {right.energies.size} roots were solved '
                             f'(numerics.bse.nroots)')
        self.omega = float(right.energies[root])
        self.r, self.l = right.vectors[root], left[root]

    def gradient(self):
        """(natm, 3) d omega / dR, with diagnostics."""
        from src.gradients.gwbse.static_correction import (qp_xc_correction_Y,
                                                           qp_xc_correction_skeleton)
        from src.gradients.rpa.df_factorization import df_nuclear_gradient
        mf, nocc, n = self.mf, self.nocc, self.static.shape[0]
        adj = steom_backward_projected(self.line, self.l, self.r, self.spin)
        bos = self.sub.backward(adj['rhobar'], adj['Ombar'])
        fbar = 0.5 * (adj['Fbar'] + adj['Fbar'].T)
        fock_bar = fbar.copy()
        fock_bar[np.diag_indices(n)] += adj['epsbar'] + bos['eps_bar']
        y, g_grid = self.sub.grid_gradient(bos['x_bar'], self.numerics.isdf)
        y_extra = y + qp_xc_correction_Y(mf, fbar, nocc)
        g_extra = g_grid + qp_xc_correction_skeleton(mf, fbar, nocc, numerics=self.numerics)
        grad, diags = df_nuclear_gradient(self.mol, mf, self.factors, fock_bar,
                                          adj['Bbar'] + bos['B_bar'], numerics=self.numerics,
                                          y_extra=y_extra, g_extra=g_extra)
        return grad, dict(diags, omega=self.omega, adj_residual=float(adj['adj_residual']),
                          branch_grid=float(np.abs(g_grid).max()))


class STEOMProjectedSurface(PotentialEnergySurface):
    """E_0 + omega of one STEOM singles root (TDA, RPA screening) on the
    grid-subspace bosons numerics.isdf names, with E_0 the mean field's own
    energy, and its force (`STEOMProjectedForce` plus the mean field's).
    spin: 'singlet' or 'triplet'; root: by index, lowest first
    (numerics.bse.nroots roots are solved), at every geometry or up to the
    first accepted one (follow); window: a
    `steom_window.SmoothWindow` (default: the method's) or an index window (a
    check of the reverse). The numerics are used as given; `steom_numerics`
    builds them with the subspace cut a STEOM force needs
    (STEOM_SUBSPACE_PRUNE_TOL).

    The subspace's discrete choices are decided at the reference `mol` and
    held (`subspace_rpa_adjoint`, FROZEN SELECTION): points_file keeps them
    (.npz, read where it exists, written otherwise), so a resumed walk is on
    the same surface; `refreeze` decides them again.

    The mean field at every geometry is the one `MeanFieldSurface` holds for
    the reference: an ISDF-K fit on the reference's frames turned with the
    molecule and on its pair layout (`surface_frames`, `pair_layout`), so
    E_KS is one smooth function of the nuclei and the mean field's force its
    derivative. On each geometry's own covariant frames the clouds turn at
    the inverse gap of an atom's neighbour tensor, and E_KS jitters along a
    walk (trifluoronitrosomethane PBE0/def2-TZVPP: 5e-6 Ha over 4e-3 Bohr).
    `refreeze` takes them again at the new reference.

    follow: 'index' (default) takes root number `root` at every geometry, the
    adiabatic state. 'overlap' takes the root whose singles, as AO transition
    amplitudes C_o r C_v^T, overlap most those of the last geometry a walk
    accepted (`commit`; `ee_follow.FollowedRoot`, `pick_followed`, flagged
    'root_following_lost' / 'root_following_mixed' in the force's
    diagnostics), so a walk keeps one character through a crossing. Before
    the first accepted geometry it takes root number `root`; a trial step or
    any other evaluation never moves the reference. On a symmetry-degenerate
    pair the two members are an arbitrary mixture and no overlap chooses
    between them: start a walk where they are split. `follow_log` and
    `follow_coords` hold the index, overlap and geometry of each evaluation;
    a walk's checkpoint keeps the reference (`to_record`, `restore`) and the
    geometry the discrete choices were decided at. Setting `root` asks for
    that number again and drops the followed state, so the states of a
    `StateManifold` are their own roots."""

    ROOT_ATTR = 'root'
    #: The ingredients this surface provides (`surface.INGREDIENT_DOCS`).
    #: `to_record` is there with follow='overlap' only.
    INGREDIENTS = frozenset({'mean_field', 'excitation', 'spin', 'to_record'})
    #: E_0 is the mean field's own energy
    ground = 'dft'

    def __init__(self, mol, spin='singlet', root=0, scf=None, numerics=None,
                 points_file=None, window=None, follow='index'):
        from src.gradients.gwbse.dense_surfaces import tight_rhf
        from src.Base.numerics.numerics import (refuse_surface_self_energy,
                                                required_numerics)
        self.numerics = required_numerics(numerics, 'STEOMProjectedSurface')
        refuse_surface_self_energy(
            numerics, 'STEOMProjectedSurface',
            'the STEOM lines come from the RPA poles of the grid subspace.')
        self.mol0, self.spin = mol, spin
        if follow not in ('index', 'overlap'):
            raise ValueError(f"follow must be 'index' or 'overlap', not {follow!r}")
        self.follow = follow
        # the root of the last accepted geometry, and the one taken at each
        # evaluation since (FollowedRoot each), both reset by `root`
        self.root = root
        self.follow_log, self.follow_coords = [], []
        self.window = sw.SmoothWindow() if window is None else window
        from src.gradients.mean_field_surface import MeanFieldSurface
        self._scf = scf or tight_rhf
        self.points_file = points_file
        mf = self._scf(mol)
        # the mean fields of every geometry, on the reference's ISDF-K frames
        # and pair layout (the class docstring)
        self.ground_surface = MeanFieldSurface(mol, self._scf, mf=mf, own=True,
                                               numerics=self.numerics)
        mf = self.ground_surface.mean_field(mol)[1]
        # frozen here, before any force: the reference's own force then turns
        # its clouds with the body frame too, as every other geometry's does
        self.ground_surface.frozen_frames()
        self.ground_surface.pair_layout()
        self.frozen = frozen_subspace(points_file, mol, mf, mol.nelectron // 2,
                                      self.numerics.isdf)

    @property
    def root(self):
        return self._root

    @root.setter
    def root(self, n):
        self._root = int(n)
        self.followed, self._matched = None, []

    def mean_field(self, mol=None, mf=None):
        return self.ground_surface.mean_field(mol, mf)

    def scf_factory(self, mol):
        return self._scf(mol)

    def force(self, mol=None, mf=None):
        mol, mf = self.mean_field(mol, mf)
        if self.follow == 'index':
            return STEOMProjectedForce(mol, mf, self.window, self.spin, self.root, self.frozen,
                                       self.numerics)
        flags = []
        f = STEOMProjectedForce(mol, mf, self.window, self.spin,
                                lambda vectors: self._overlapping_root(mol, mf, vectors, flags),
                                self.frozen, self.numerics)
        f.follow_flags = flags
        return f

    def _overlapping_root(self, mol, mf, vectors, flags):
        """The index of the followed root among the right vectors at `mol`
        (the class docstring, follow), kept for a `commit` of `mol`."""
        T = transition_amplitudes(mf, 0, vectors.reshape(len(vectors), -1).T)
        k, entry = self.root, {}
        if self.followed is not None:
            w = self.followed.weights(mol, T)
            k = pick_followed(w, f'{self.label()} (overlap following)', flags)
            entry = {'weight': float(w[k]), 'overlaps': [float(x) for x in w]}
        if k < len(T):
            # new lists: a shallow copy of the surface keeps its own
            self._matched = self._matched + [FollowedRoot(mol, T[k])]
            self.follow_log = self.follow_log + [dict(entry, index=int(k))]
            self.follow_coords = self.follow_coords + [np.array(mol.atom_coords(), float)]
        return k

    def commit(self, mol):
        """A walk accepted `mol`: the root taken there is the one later
        geometries are compared with. Refused where `mol` was not evaluated
        since the last accepted geometry and is not that geometry."""
        if self.follow == 'index':
            return
        here = np.asarray(mol.atom_coords(), float)
        for matched in reversed(self._matched):
            if np.array_equal(np.asarray(matched.mol.atom_coords(), float), here):
                self.followed, self._matched = matched, []
                return
        if self.followed is None or not np.array_equal(
                np.asarray(self.followed.mol.atom_coords(), float), here):
            raise RuntimeError(f'{self.label()}: no root was taken at this geometry since the last '
                               'accepted one; evaluate it before it is committed')

    @property
    def to_record(self):
        """The writer of the surface's record; absent with follow='index'."""
        if self.follow == 'index':
            raise AttributeError("a surface with follow='index' writes no record")
        return self._follow_record

    def _follow_record(self):
        """What a walk's checkpoint keeps to go on on the same state and the
        same frozen choices: the nuclei (Bohr) the choices were decided at,
        and the followed root's amplitude with the nuclei it stands on."""
        y = self.followed
        return {'class': f'{type(self).__module__}:{type(self).__qualname__}',
                'reference': np.array(self.mol0.atom_coords(), float),
                'followed': None if y is None else {
                    'coords': np.array(y.mol.atom_coords(), float), 'T': np.array(y.T, float)}}

    def restore(self, record):
        """The surface `record` (`to_record`) was written by: this one, or
        where a refreeze had decided the choices at another geometry, the
        surface refrozen there; with the record's followed root."""
        def at(coords):
            return self.mol0.set_geom_(np.array(coords, float), unit='Bohr', inplace=False)

        reference = np.asarray(record['reference'], float)
        out = self
        if not np.array_equal(reference, self.mol0.atom_coords()):
            out = self.refreeze(at(reference))
        y = record['followed']
        out.followed, out._matched = None, []
        if y is not None:
            out.followed = FollowedRoot.kept(at(y['coords']), y['T'])
        return out

    def _with_following(self, diags, f):
        """The force's diagnostics with the root taken and its flags."""
        if self.follow == 'index':
            return diags
        return dict(diags, followed_root=f.root,
                    flags=list(diags.get('flags') or []) + f.follow_flags)

    def excitation(self, mol=None, mf=None):
        return lockstep(self.force(mol, mf).omega)

    def excitation_gradient(self, mol=None, mf=None):
        f = self.force(mol, mf)
        g, diags = f.gradient()
        return lockstep((g, f.omega, self._with_following(diags, f)))

    def total_energy(self, mol=None, mf=None):
        mol, mf = self.mean_field(mol, mf)
        return lockstep(float(mf.e_tot) + self.force(mol, mf).omega)

    def total_gradient(self, mol=None, mf=None):
        from src.gradients.isdf_mean_field import mean_field_skeleton_force
        mol, mf = self.mean_field(mol, mf)
        f = self.force(mol, mf)
        g, diags = f.gradient()
        return lockstep((mean_field_skeleton_force(mf) + g, float(mf.e_tot) + f.omega,
                         dict(self._with_following(diags, f), e0=float(mf.e_tot))))

    def refreeze(self, mol, mf=None):
        new = STEOMProjectedSurface(mol, self.spin, self.root, scf=self._scf,
                                    numerics=self.numerics, window=self.window,
                                    follow=self.follow)
        new.followed = self.followed
        return new

    def identity(self):
        out = {'class': f'{type(self).__module__}:{type(self).__qualname__}',
               'window': window_identity(self.window), 'spin': self.spin, 'root': self.root,
               'numerics': self.numerics.identity(),
               'subspace': {k: int(v) for k, v in self.frozen.record.items()}}
        return out if self.follow == 'index' else dict(out, follow=self.follow)

    def label(self):
        return f'STEOM-GW[{self.spin[0].upper()}{self.root + 1}]'
