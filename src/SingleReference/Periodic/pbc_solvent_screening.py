"""Dielectric environment around a SLAB: v -> v + vtilde for periodic GW-BSE.

The periodic counterpart of src/environments/solvent_screening.py. Same one-line
physics -- fold the environment's reducible polarizability into the Coulomb
kernel seen inside the cavity, then do an ordinary gas-phase calculation
(Duchemin, Jacquemin and Blase, J. Chem. Phys. 144, 164106 (2016)) -- but the
cavity is a slab: periodic in-plane, with the environment filling the two
half-spaces |z| > z0.

Why a slab and not bulk
-----------------------
A 3D crystal has no outside, so there is no cavity and nothing to embed. The
meaningful periodic cases are a monolayer in a solvent, a molecule or 2D
material on a dielectric substrate, and 1D wires -- all of which are slabs in
the sense used here: the environment occupies the vacuum region.

The kernel
----------
For a cavity -z0 < z < z0 between semi-infinite dielectrics eps_top (above)
and eps_bot (below), solving Poisson's equation in the in-plane Fourier
representation gives the reaction part of the interaction in closed form. With
k = |q_par + G_par|, s = exp(-2 k z0), and the interface reflection
coefficients b_i = (eps_i - 1)/(eps_i + 1),

    vtilde(k; z, z') = -(2pi/k) (s/D) [ b_top e^{k(z+z')} + b_bot e^{-k(z+z')}
                                        - 2 b_top b_bot s cosh(k(z-z')) ]
    D = 1 - b_top b_bot s^2 .

Limits, all checked in tests/test_pbc_solvent_screening.py:
  * b_bot = 0 collapses to the single image charge at the mirror point
    2 z0 - z, as it must;
  * z = z' = z0 = 0 gives v + vtilde = (2pi/k) 2/(eps_top + eps_bot), the
    textbook effective interaction of a 2D sheet between two dielectrics;
  * eps = 1 gives exactly zero.

Rank two, exactly
-----------------
Every term above factorizes: e^{k(z+z')} = e^{kz} e^{kz'} and the cosh splits
into e^{kz}e^{-kz'} + e^{-kz}e^{kz'}. So in the two-function basis

    u_+(z) = e^{k(z-z0)},   u_-(z) = e^{-k(z+z0)},   |z| < z0

(rescaled by e^{-k z0} so nothing overflows -- the raw exponentials are always
multiplied by s, and s e^{2 k z0} = 1), the kernel is EXACTLY a 2x2 form

    vtilde(k; z, z') = sum_{mn} M_{mn}(k) u_m(z) u_n(z') ,
    M(k) = -(2pi/k)/D [[b_top, -b_top b_bot s], [-b_top b_bot s, b_bot]] .

That is the same V Q V^T shape the molecular kernel has, so it drops into the
periodic RI-V metric as a rank-2 update of J(q) and B(q):

    J~(q) = J(q) + dJ(q),   B~(q) = B(q) + dB(q),   L~ = J~^{-1/2} B~

with, writing Y_{P,m}(G_par) = sum_{G_z} chi_P(q+G)^* w(G) ubar_m(k, G_z),

    dJ_PQ = A sum_{G_par} sum_{mn} M_mn(k) Y_{P,m} Y_{Q,n}^*

and dB the same with the MO pair density in place of chi_Q. One kws per side
is the correct measure: for a translationally invariant kernel it collapses
back to the code's own `chi_P^* v(G) kws chi_Q` (see the derivation note in
`_planar_grid`). Cost is the same order as the existing J build.

Because the whole periodic pipeline reads only PBCDFIntegrals.L, replacing L
by L~ gives screened RPA, screened W^Q, screened BSE A/B blocks, screened
Sigma_c and screened vertex corrections at once -- exactly the property the
molecular version has through the two integral chokepoints.

What this does NOT do
---------------------
  * No ground state. pyscf has no periodic PCM, so the static-eps half of the
    paper's non-equilibrium split has no counterpart here; the orbitals are
    gas-phase (or whatever the mean field was). Only the optical response of
    the environment to the added electron or hole is modelled.
  * Charge leaking out of the cavity. u_+/u_- are truncated at |z| = z0, i.e.
    density outside the cavity is dropped from the reaction field rather than
    being treated as sitting inside the dielectric (which is what the paper's
    Appendix modified IEF-PCM does for the molecular case).
    `leaked_density_fraction` reports how much that is; keep it small.

Zero in-plane momentum
----------------------
The image-charge shift of a level comes mostly from small k: the point k = 0 of the
mesh stands for the disc k < R, which holds the share 1 - exp(-2 R d) of the shift
of a charge at distance d from one interface. There

    v + vtilde -> (2pi/k) 2/(eps_top + eps_bot) >= 0 ,

while vtilde alone tends to -(2pi/k) c, c = 1 - 2/(eps_top + eps_bot), so v and
vtilde have to be treated alike or the metric J + dJ turns indefinite.
`pbc_slab_limit.SlabInteraction` gives both what the sum over the k-mesh misses. The
builder therefore makes the bare kernel itself. It refuses a damped one: its finite
range leaves the field of the image charge without the field of the charge.
"""
from functools import partial

import numpy as np
from pyscf import lib
from pyscf.pbc.df import ft_ao

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (PBC_CAVITY_LEAK_MAX, PBC_CAVITY_LEAK_WARN,
                                         PBC_K_HEAD_TOL)
from src.Base.pyscf.kpoint_mean_field import without_placeholders
from src.environments.solvent_screening import resolve_optical_eps
from src.SingleReference.Periodic.pbc_damped_integrals import exchange_factors_at_zero, fit_record, flag_cost
from src.SingleReference.Periodic.pbc_rpa import (EVEN_TEMPERED, coulomb_metric_inv_sqrt,
                                                  gspace_ri_factors,
                                                  kernel_cell, make_auxcell)
from src.SingleReference.Periodic.pbc_rpa_damping import points_per_axis, vdw_radii
from src.SingleReference.Periodic.pbc_slab_limit import (SlabInteraction, make_coulG_slab,
                                                         refuse_other_cell)
from src.SingleReference.Periodic.pbc_smallq import inplane_cell_area
from src.SingleReference.Periodic.pbc_integrals import (
    PBCDFIntegrals, get_momentum_transfer_map)

einsum = lib.einsum


class DensityOutsideCavity(RuntimeWarning):
    """Part of the electron density lies outside the cavity, where the reaction field leaves it out."""


class SlabDielectricEnvironment:
    """Semi-infinite dielectrics above and below a slab cavity |z| < z0.

    eps / solvent: the OPTICAL dielectric constant of the environment (n^2),
    same rule and the same guard as the molecular SolventScreening -- an added
    electron or hole is too fast for anything but the environment's electrons.
    Give `eps_top`/`eps_bot` instead for an asymmetric setup (a 2D material on
    a substrate with solvent above, say); either may be 1.0 for vacuum.

    z_center / z_half_width define the cavity. Both default from the geometry:
    the centre is the mean atomic z, and the half width is
    max_i (|z_i - z_c| + vdw_scale * R_vdw(Z_i)) -- the same van der Waals
    cavity rule pyscf's PCM uses, projected onto z.
    """

    def __init__(self, cell, eps=None, solvent=None, eps_top=None, eps_bot=None,
                 z_center=None, z_half_width=None, vdw_scale=1.2,
                 allow_static_eps=False):
        if eps_top is None or eps_bot is None:
            eps_sym, eps_static = resolve_optical_eps(eps, solvent, allow_static_eps)
            eps_top = eps_sym if eps_top is None else eps_top
            eps_bot = eps_sym if eps_bot is None else eps_bot
        elif eps is not None or solvent is not None:
            raise ValueError("give either eps/solvent (symmetric) or both "
                             "eps_top and eps_bot, not both forms")
        else:
            eps_static = None
        for name, value in (('eps_top', eps_top), ('eps_bot', eps_bot)):
            if value < 1.0:
                raise ValueError(f"{name} = {value} < 1 is not a dielectric constant")
        # Two facing near-perfect conductors make D = 1 - b_top b_bot s^2 vanish
        # as k -> 0. The physical vtilde stays finite there (v + vtilde -> 0,
        # complete screening), but the individual rank-2 entries diverge like
        # 1/k^2 and cancel only afterwards, so the factorization loses all
        # precision. One metallic side -- the electrode-plus-electrolyte case --
        # keeps D >= 1 - b > 0 and is fine.
        b_top, b_bot = _reflection(eps_top), _reflection(eps_bot)
        if b_top * b_bot > 1 - 1e-6:
            raise ValueError(
                f"eps_top = {eps_top} and eps_bot = {eps_bot} are both "
                f"essentially perfect conductors. The rank-2 factorization is "
                f"numerically unusable there (its two terms diverge as 1/k^2 "
                f"and cancel). Model one side as the metal and the other as "
                f"the electrolyte, which is the physical electrode geometry.")

        self.cell = cell
        self.eps_top = eps_top
        self.eps_bot = eps_bot
        self.eps_static = eps_static
        self.solvent = solvent
        self.vdw_scale = vdw_scale

        coords = cell.atom_coords()          # bohr
        self.z_center = float(np.mean(coords[:, 2])) if z_center is None else float(z_center)
        if z_half_width is None:
            self.z_half_width = float(np.max(np.abs(coords[:, 2] - self.z_center)
                                             + vdw_scale * vdw_radii(cell)))
        else:
            self.z_half_width = float(z_half_width)

        lz = float(np.linalg.norm(cell.lattice_vectors()[2]))
        if 2 * self.z_half_width >= lz:
            raise ValueError(
                f"cavity half width {self.z_half_width:.2f} bohr does not fit "
                f"in the {lz:.2f} bohr cell: the dielectric would have zero "
                f"thickness (or wrap onto the slab's own image). Add vacuum, "
                f"or set z_half_width explicitly.")

    # ---- reflection coefficients and the rank-2 kernel --------------------

    @property
    def beta(self):
        """(b_top, b_bot), the interface reflection coefficients seen from
        inside the cavity. Zero for a vacuum side, exactly 1 for a perfect
        conductor (eps = inf) -- the image-charge model of a metal electrode,
        which is the substrate side of a Li/graphite-plus-electrolyte cell."""
        return (_reflection(self.eps_top), _reflection(self.eps_bot))

    def rank2_matrix(self, kpar):
        """M(k), k > 0, shape (nk, 2, 2) real symmetric, in the RESCALED u_+/u_- basis."""
        kpar = np.asarray(kpar, dtype=float)
        b_top, b_bot = self.beta
        s = np.exp(-2.0 * kpar * self.z_half_width)
        denom = 1.0 - b_top * b_bot * s ** 2

        M = np.empty(kpar.shape + (2, 2))
        pref = -2.0 * np.pi / kpar / denom
        M[..., 0, 0] = pref * b_top
        M[..., 1, 1] = pref * b_bot
        M[..., 0, 1] = M[..., 1, 0] = pref * (-b_top * b_bot * s)
        return M

    def field_at(self, kpar, z):
        """vtilde(k; z, z), k > 0, at one height z (absolute) in the cavity: `reaction_kernel_mixed`
        in decaying exponentials alone, for any k."""
        (b_top, b_bot), z0, zeta = self.beta, self.z_half_width, z - self.z_center
        twice = np.exp(-4.0 * kpar * z0)
        return -(2.0 * np.pi / kpar) / (1.0 - b_top * b_bot * twice) * (
            b_top * np.exp(-2.0 * kpar * (z0 - zeta)) + b_bot * np.exp(-2.0 * kpar * (z0 + zeta)) - 2.0 * b_top * b_bot * twice)

    def z_factors(self, kpar, gz):
        """(ubar_+, ubar_-), each (nk, nGz) complex: the 1D Fourier transforms

            ubar_m(k, G_z) = int_{-z0}^{z0} u_m(z) e^{-i G_z z} dz

        of the rescaled, cavity-truncated exponentials, taken about z_center.
        Bounded by 2 z0 in magnitude for every k -- the e^{-k z0} rescaling is
        what keeps this finite where the raw image series would overflow.
        """
        kpar = np.asarray(kpar, dtype=float)[:, None]
        gz = np.asarray(gz, dtype=float)[None, :]
        z0 = self.z_half_width
        phase = np.exp(-1j * gz * self.z_center)      # shift the cavity centre
        s = np.exp(-2.0 * kpar * z0)

        # int e^{k(z-z0)} e^{-i Gz z} dz = [e^{-i Gz z0} - s e^{i Gz z0}]/(k - i Gz),
        # with the removable singularity at k = Gz = 0 (value 2 z0) patched.
        out = []
        for sign in (+1, -1):
            denom = kpar - 1j * sign * gz
            degenerate = np.abs(denom) < PBC_K_HEAD_TOL
            num = np.exp(-1j * sign * gz * z0) - s * np.exp(1j * sign * gz * z0)
            out.append(np.where(degenerate, 2.0 * z0 + 0j,
                                num / np.where(degenerate, 1.0, denom)) * phase)
        return tuple(out)

    def leaked_density_fraction(self, mf):
        """Fraction of the electron density lying outside the cavity, where the
        truncated u_+/u_- drop it from the reaction field. Keep it well under a
        percent; `build_dfintegrals_screened` flags more than PBC_CAVITY_LEAK_WARN and
        refuses more than PBC_CAVITY_LEAK_MAX.

        From the atoms, orbitals and occupations of `mf`, each k-point with its own, of both spins
        if it has two: the atoms may have moved since the environment was made. The
        average of the density over the plane is a Fourier series in z, from its
        transforms at G = (0, 0, G_z), and the part of each term in the cavity is
        known in closed form. Being periodic along z like the reaction field, it does
        not depend on which image of the slab the cavity is around."""
        cell = mf.cell
        lz = abs(cell.lattice_vectors()[2, 2])
        points = 4 * cell.mesh[2]              # the sharp edge needs more than the integrals
        gz = 2.0 * np.pi / lz * np.fft.fftfreq(points, 1.0 / points)
        Gv = np.zeros((len(gz), 3))
        Gv[:, 2] = gz
        kpts, nao = np.asarray(mf.kpts), cell.nao_nr()
        spins = [(mf.mo_coeff, mf.mo_occ)] if np.ndim(mf.mo_occ[0][0]) == 0 else list(zip(mf.mo_coeff, mf.mo_occ))
        density = np.zeros(len(gz), dtype=complex)
        for k, kpt in enumerate(kpts):
            pair = ft_ao.ft_aopair(cell, Gv, aosym='s1', kpti_kptj=(kpt, kpt), q=np.zeros(3)).reshape(-1, nao, nao)
            for coeff, occ in spins:
                c = np.asarray(coeff[k])
                density += einsum('gpq,pq->g', pair, (c.conj() * np.asarray(occ[k])) @ c.T)
        inside = 2.0 * self.z_half_width / lz * np.sinc(gz * self.z_half_width / np.pi)
        return 1.0 - float((density * np.exp(1j * gz * self.z_center) @ inside).real / density[0].real)

    def __repr__(self):
        label = f"solvent={self.solvent!r}, " if self.solvent else ""
        return (f"SlabDielectricEnvironment({label}eps_top={self.eps_top:.4f}, "
                f"eps_bot={self.eps_bot:.4f} (optical), "
                f"cavity z = {self.z_center:.2f} +/- {self.z_half_width:.2f} bohr)")


def _reflection(eps):
    """(eps - 1)/(eps + 1), with the perfect-conductor limit eps = inf -> 1."""
    return 1.0 if np.isinf(eps) else (eps - 1.0) / (eps + 1.0)


def reaction_kernel_mixed(env, kpar, z, zp):
    """vtilde(k; z, z'), k > 0, in closed form, (nk, nz, nz'), for validation and for
    anyone who wants the kernel itself rather than its matrix elements.

    z, z' are absolute coordinates (the cavity centre is subtracted here).
    """
    kpar = np.asarray(kpar, dtype=float)[:, None, None]
    zeta = np.asarray(z, dtype=float)[None, :, None] - env.z_center
    zetap = np.asarray(zp, dtype=float)[None, None, :] - env.z_center
    b_top, b_bot = env.beta
    z0 = env.z_half_width
    s = np.exp(-2.0 * kpar * z0)
    denom = 1.0 - b_top * b_bot * s ** 2
    return -(2.0 * np.pi / kpar) * (s / denom) * (
        b_top * np.exp(kpar * (zeta + zetap))
        + b_bot * np.exp(-kpar * (zeta + zetap))
        - 2.0 * b_top * b_bot * s * np.cosh(kpar * (zeta - zetap)))


def reaction_field_form(env, chi_a, chi_b, qtrue, gpar, gz, wz, area, line):
    """A sum_{Gpar} sum_mn M_mn(k) Y^a_m Y^b_n * -- the reaction-field bilinear
    form <a| vtilde |b> between two sets of G-space coefficients.

    chi_a, chi_b: (nG, n) plane-wave coefficients chi(q+G) in the SAME grid
    order as gpar/gz (in-plane index slowest). line: (nGz, nGz), the kernel where
    q + G_par = 0 (`SlabInteraction.reaction_line`). Returns (n_a, n_b).
    """
    n_par, n_z = len(gpar), len(gz)
    kpar = np.linalg.norm(qtrue[None, :2] + gpar[:, :2], axis=1)
    zero = kpar < PBC_K_HEAD_TOL
    M = env.rank2_matrix(np.where(zero, 1.0, kpar))
    M[zero] = 0.0
    u_plus, u_minus = env.z_factors(kpar, gz)
    wu = np.stack([u_plus, u_minus], axis=1) * wz[None, None, :]   # (nGpar,2,nGz)

    a3 = chi_a.reshape(n_par, n_z, -1)
    b3 = chi_b.reshape(n_par, n_z, -1)
    Ya = einsum('gza,gmz->gma', a3.conj(), wu)
    Yb = einsum('gzb,gmz->gmb', b3, wu.conj())
    out = area * einsum('gmn,gma,gnb->ab', M, Ya, Yb)
    for g in np.flatnonzero(zero):
        out += area * (a3[g].conj().T * wz) @ line @ (wz[:, None] * b3[g])
    return out


def _planar_grid(cell, mesh):
    """Split the plane-wave grid into (in-plane, z) axes.

    Returns (gpar, gz, weights_z, shape) with gpar (nGpar, 3) the in-plane part
    of each G, gz (nGz,) the z components, and weights_z (nGz,) the G-space
    quadrature weight (pyscf's kws, which for a slab depends on G_z only).

    Measure note. The periodic builders evaluate a translationally invariant
    kernel as `sum_G chi_P(G)^* v(G) kws(G) chi_Q(G)`, i.e. kws is the Parseval
    measure of this discretization (kws = w_quad(G_z)/(2 pi A) for
    dimension=2 / inf_vacuum). A two-point kernel therefore carries one kws per
    side, and that convention collapses back to the diagonal one exactly:
    a translationally invariant kernel has double transform
    A delta_{GparGpar'} delta_{GzGz'} 2 pi v(G)/w_quad, and
    kws^2 * A * 2 pi / w_quad = kws.
    """
    Gv, Gvbase, kws = cell.get_Gv_weights(mesh)
    shape = tuple(len(g) for g in Gvbase)
    if int(np.prod(shape)) != len(Gv):
        raise RuntimeError(f"plane-wave grid {shape} does not match nG={len(Gv)}")
    G3 = Gv.reshape(shape + (3,))
    w3 = np.broadcast_to(np.asarray(kws, dtype=float).reshape(-1), (len(Gv),)).reshape(shape)

    # The slab construction needs the LAST grid axis to be the vacuum (z)
    # direction and the other two to be strictly in-plane, so that the kernel
    # -- diagonal in G_par, a matrix in G_z -- separates. pyscf orders the
    # non-periodic direction last for dimension < 3, but a tilted cell would
    # break it silently, so check rather than assume.
    if np.abs(G3[:, :, :, :2] - G3[:, :, :1, :2]).max() > 1e-10:
        raise ValueError("the in-plane part of G varies along the third grid "
                         "axis: the cell's third lattice vector is not "
                         "perpendicular to the other two. Use an orthogonal "
                         "slab cell with the vacuum along a3.")
    if np.abs(G3[:, :, :, 2] - G3[:1, :1, :, 2]).max() > 1e-10:
        raise ValueError("G_z varies with the in-plane grid indices; the slab "
                         "kernel needs a separable (G_par, G_z) grid.")
    if np.abs(w3 - w3[:1, :1, :]).max() > 1e-14 * max(w3.max(), 1.0):
        raise ValueError("the G-space quadrature weight is not a function of "
                         "G_z alone; the slab kernel assumes it is.")

    gpar = G3[:, :, 0, :].reshape(-1, 3).copy()
    gpar[:, 2] = 0.0
    return gpar, G3[0, 0, :, 2].copy(), w3[0, 0, :].copy(), shape


def build_dfintegrals_screened(mf, env, coulG_fn=None, auxbasis=EVEN_TEMPERED,
                              mesh=None):
    """PBCDFIntegrals whose interaction is v + vtilde: the periodic twin of
    attach_solvent_screening.

    Structurally identical to build_dfintegrals_coulG (same L^q convention,
    same J^{-1/2} whitening), with the environment's rank-2 reaction field
    added to BOTH the auxiliary metric J(q) and the three-center B(q), so the
    RI-V fit is consistent in the screened kernel.

    A cavity that leaves more than PBC_CAVITY_LEAK_MAX of the electron density outside is
    refused before anything is built, and one that leaves more than PBC_CAVITY_LEAK_WARN is
    flagged 'slab_density_outside_cavity' (`SlabDielectricEnvironment.leaked_density_fraction`),
    unless eps = 1 on both sides, where there is no reaction field. An environment may be kept
    while the atoms move, with the cavity it was made with; one made for another lattice is refused.

    The bare part is the kernel of `pbc_slab_limit.make_coulG_slab(cell, kmesh)`, which
    the integrals without the environment need too where the two are compared
    (`solvent_cohsex_kpts`). `coulG_fn` may name it; any other is refused (module
    docstring).

    The factors for the electron-hole exchange at zero total momentum, `zero_exchange`, have
    no reaction field where q + G_par = 0: its limit does not act between products of
    orbitals without a charge (`pbc_slab_limit`).

    The result says which kernel it holds, as that of build_dfintegrals_coulG
    does: `coulG_fn`, None where the environment adds a reaction field, and
    `environment` and `slab_kernel`, the bare part, for the q -> 0 head of the screened
    interaction (`pbc_head`). `auxbasis` and `fit` are those of build_dfintegrals_coulG.
    """
    mf = without_placeholders(mf)
    kpts = np.asarray(mf.kpts)
    cell = kernel_cell(mf.cell, kpts, mesh=mesh)[0]
    made, here = env.cell.lattice_vectors(), cell.lattice_vectors()
    if not np.allclose(made, here, rtol=1e-8, atol=1e-6):
        raise ValueError(f"the environment was made for a cell with the lattice vectors {np.round(made, 4).tolist()} bohr, "
                         f"and the mean field has {np.round(here, 4).tolist()} bohr. Make it with the cell of the mean field.")
    if env.cell.nao_nr() != cell.nao_nr():
        raise ValueError("the environment was built for a different cell")
    # without a dielectric there is no reaction field to leave anything out
    leaked = env.leaked_density_fraction(mf) if np.any(env.beta) else 0.0
    if leaked > PBC_CAVITY_LEAK_WARN:
        text = (f"{leaked:.1%} of the electron density lies outside the cavity of the environment, "
                f"z = {env.z_center:.2f} +/- {env.z_half_width:.2f} bohr, and the reaction field leaves "
                f"it out. Widen z_half_width, or move z_center to the middle of the slab, until "
                f"env.leaked_density_fraction(mf) is well under a percent.")
        if leaked > PBC_CAVITY_LEAK_MAX:
            raise ValueError(f"{text} More than {PBC_CAVITY_LEAK_MAX:.0%} is refused.")
        flag('slab_density_outside_cavity', f"{text} The shifts of the levels are too small, those of "
             "empty levels most.", DensityOutsideCavity)
    mo = np.asarray(mf.mo_coeff)
    nmo = mo.shape[-1]
    aux = make_auxcell(cell, auxbasis)
    naux = aux.nao_nr()
    kscaled = cell.get_scaled_kpts(kpts)
    if np.abs(kscaled[:, 2] - kscaled[0, 2]).max() > 1e-8:
        raise ValueError("the slab kernel needs a single k-point along the "
                         "vacuum direction (k_z = 0 for every k-point).")
    nG = len(cell.get_Gv_weights(cell.mesh)[0])

    gpar, gz, wz, shape = _planar_grid(cell, cell.mesh)
    area = inplane_cell_area(cell)
    kconserv_pair = get_momentum_transfer_map(cell, kpts)
    kmesh = points_per_axis(cell, kpts)
    kernel = make_coulG_slab(cell, kmesh)
    if coulG_fn is not None and getattr(coulG_fn, 'slab_constant', None) is None:
        raise ValueError(
            "the reaction field of a slab needs the undamped Coulomb kernel of the same slab and "
            "k-mesh beside it: a damped one has a finite range, and the field of a charge would end "
            "where that of its image goes on. Leave coulG_fn out, and build the integrals without "
            "the environment with pbc_slab_limit.make_coulG_slab(cell, kmesh).")
    refuse_other_cell(coulG_fn, cell, kpts)
    line = SlabInteraction(cell, kmesh, env).reaction_line(gz)
    flag_cost(cell, aux, len(kpts), reaction_field=True)

    def reaction_field(auxG, rho, qtrue, line=line):
        """The reaction field, rank 2 per in-plane momentum, in J and B."""
        dJ = reaction_field_form(env, auxG, auxG, qtrue, gpar, gz, wz, area,
                                 line)
        dB = reaction_field_form(env, auxG, rho.reshape(nG, nmo * nmo), qtrue,
                                 gpar, gz, wz, area,
                                 line).reshape(naux, nmo, nmo)
        return dJ, dB

    dropped = []

    def inv_sqrt(J, iq):
        try:
            return coulomb_metric_inv_sqrt(J, dropped=dropped)
        except ValueError as err:
            # v + vtilde is a positive kernel, so this is the cavity truncation:
            # fitting functions that reach beyond the cavity, which u_+/u_- cut off there, or a
            # G_z grid too coarse to resolve the cut at |z - z_center| = z_half_width. Whether
            # it shows depends on the fitting basis, so this is no check of the cavity: that is
            # made at the start, from the density.
            raise ValueError(
                f"the screened auxiliary metric at momentum transfer q={iq} is "
                f"not positive definite. For the slab kernel that means the "
                f"cavity (z = {env.z_center:.2f} +/- {env.z_half_width:.2f} "
                f"bohr) is too tight for the density, or the vacuum/mesh along "
                f"a3 (L = {np.linalg.norm(cell.lattice_vectors()[2]):.1f} bohr, "
                f"{cell.mesh[2]} points) does not resolve its edge. Check "
                f"env.leaked_density_fraction(mf) -- keep it well under a "
                f"percent -- then widen z_half_width or refine mesh[2]. A k-mesh whose "
                f"supercell is much longer than wide can do the same: here it is "
                f"{kmesh[0]}x{kmesh[1]}.\n"
                f"Underlying: {err}") from err

    L = [np.ascontiguousarray(Lhalf.transpose(1, 0, 2, 3))
         for _, Lhalf in gspace_ri_factors(cell, aux, mo, kpts, kernel,
                                           extra=reaction_field,
                                           inv_sqrt=inv_sqrt)]

    dfints = PBCDFIntegrals(L, kconserv_pair, mf.mo_energy, mf.mo_occ, kpts,
                            cell=cell, mf=mf)
    # with a reaction field no single kernel v(q+G) describes the factors
    dfints.coulG_fn = None if np.any(env.beta) else kernel
    dfints.fit = fit_record(auxbasis, aux, dropped)
    dfints.zero_exchange = exchange_factors_at_zero(
        cell, aux, mo, kpts, kernel, extra=partial(reaction_field, line=np.zeros_like(line)), inv_sqrt=inv_sqrt)
    dfints.environment, dfints.slab_kernel = env, kernel
    return dfints


def _weighted_level_sum(L1, L2, weight):
    """sum_Pm L1_{P,pm} weight_m L2_{P,mq} over the span of levels with weight > 0."""
    levels = np.flatnonzero(weight > 0)
    span = slice(levels[0], levels[-1] + 1) if len(levels) else slice(0, 0)
    return einsum('Ppm,Pmq->pq', L1[:, :, span] * weight[span], L2[:, span, :])


def solvent_cohsex_kpts(dfints_bare, dfints_screened):
    """Static COHSEX reaction-field operator per k-point, (nkpts, nmo, nmo).

    The periodic form of SolventScreening.cohsex_correction, and needed for the
    same reason: the mean field underneath carries BARE exchange, so the
    first-order reaction field -- which is where essentially all of the
    polarization energy lives -- is not generated by the v -> v + vtilde
    substitution alone.

        Sigma^solv_{k,pq} = 1/2 (1/nk) sum_k'm [ (1 - f_m/2) - f_m/2 ]
                            (p_k m_k' | vtilde | m_k' q_k)

    with f_m in [0, 2] the occupation of level m at k': plus the virtual minus
    the occupied levels in a gapped system, and nothing from a half-filled one.
    The occupations are those of `dfints_bare`.

    The vtilde-only four-index object is the difference of the two
    factorizations, (..|v+vtilde|..) - (..|v|..) = L~^T L~ - L^T L, so no new
    integral machinery is needed. Pass the SAME auxbasis/mesh/coulG_fn to both
    builders or the difference is contaminated by the RI error.

    Add the diagonal to `exchange_minus_vxc` in qp_energy_g0w0. Rows and columns of places
    without an orbital are NaN, as the levels there.

    The result is symmetrized explicitly. vtilde is a real symmetric kernel, so
    Sigma^solv is Hermitian by construction; what symmetrizing removes is the
    plane-wave mesh error of the G-space RI-V build underneath, which breaks
    L^{k2,k1}_{qp} = conj(L^{k1,k2}_{pq}) at the same level in the bare and the
    screened factors alike (measured on a slab: 4.8e-4 relative at mesh
    [13,13,72], 5.0e-6 at [19,19,108], 2.4e-7 at [25,25,144] -- clean
    convergence, and 8e-14 for the non-G-space PBCDFIntegrals.from_scf route).
    Symmetrizing is not a substitute for converging that mesh.
    """
    if dfints_bare.nkpts != dfints_screened.nkpts:
        raise ValueError("the two integral sets have different k-meshes")
    nkpts, nmo = dfints_bare.nkpts, dfints_bare.nmo
    filled = dfints_bare.mo_occ / 2
    sigma = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)
    for kn in range(nkpts):
        for kp in range(nkpts):
            for dfints, sign in ((dfints_screened, 1.0), (dfints_bare, -1.0)):
                L1 = dfints.Lblock(kn, kp)          # (naux, nmo, nmo)
                L2 = dfints.Lblock(kp, kn)
                term = (_weighted_level_sum(L1, L2, 1.0 - filled[kp])
                        - _weighted_level_sum(L1, L2, filled[kp]))
                sigma[kn] += sign * 0.5 * term / nkpts
    sigma = 0.5 * (sigma + sigma.conj().transpose(0, 2, 1))
    for operator, none in zip(sigma, np.isnan(dfints_bare.mo_energy)):       # places without an orbital
        operator[none, :] = operator[:, none] = np.nan
    return sigma
