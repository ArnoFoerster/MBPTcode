"""How fast the levels of a metal slab move in the plane, and the Drude weight of its electrons.

The velocity of a level is the gradient of its energy. With H(k) and S(k), the Kohn-Sham and the overlap matrix in Bloch
sums of the atomic orbitals, C the orbitals at k and X = d/dq int e^{-iqr} phi_k^* phi_{k+q} at q = 0,

    v_mn = C_m^+ [ dH/dk - (e_m + e_n)/2 dS/dk - (e_m - e_n) (X - dS/dk / 2) ] C_n ,                       (1)

the derivatives from k + d and k - d. H holds the pseudopotential, so its nonlocal part is in v. A pair of levels has the density
rho_mn(q) = -q v_mn/(e_m - e_n) in a long wave; the term with X, the dipoles within and between the orbitals, vanishes for equal energies.
A multiplet, levels closer than PBC_VELOCITY_MULTIPLET widths or than PBC_VELOCITY_MULTIPLET_SPLIT, has a matrix v. The orbitals returned diagonalize v_x^2 + v_y^2 in it, so its
trace and with it the small response to a long wave are right, whatever mixture of the levels the mean field gave. The mean field
splits a true multiplet a little, by up to 4e-5 Ha in a film of Al on the coarser of pyscf's grids: these do not have the symmetry of the crystal.
That splitting does not shrink with the width, hence the second bound.

The Drude weight per cell is what a long wave of frequency nu = 2 pi T, the first of the bosonic ones after zero, finds: a
response of -q^2 D/nu^2. Averaged over the plane it is a sum over all pairs of levels,

    D = 1/(2 N) sum_k sum_mn g_mn |v_mn|^2 nu^2/(nu^2 + (e_m - e_n)^2) ,    g_mn = -(f_m - f_n)/(e_m - e_n) ,       (2)

g_nn = -df/de. Pairs of two bands that a small gap separates at the Fermi level count as far as they follow this frequency. On a coarse mesh
(2) depends on the few levels that happen to lie at the Fermi level, and is off by a factor of two or more. What it has too much there is known:
the grand potential of a k-point, W(k) = -2 T sum_n ln(1 + e^{(mu - e_n)/T}), is periodic, so its second derivative has no integral, and

    W'' = - sum_mn g_mn |v_mn|^2 + a function that is smooth in k .

D is (2) plus the mean of W''/2 over the mesh and the two directions. The eigenvalues at k + d and k - d are enough for W'', in any order.
"""
import copy
import tempfile
from dataclasses import dataclass

import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.pbc.df import GDF
from scipy.special import expit

from src.Base.numerics.constants import (PBC_VELOCITY_LEVEL_TOL, PBC_VELOCITY_MULTIPLET, PBC_VELOCITY_MULTIPLET_SPLIT,
                                         PBC_VELOCITY_STEP)
from src.Base.pyscf.kpoint_mean_field import without_placeholders
from src.Base.utils.grids.matsubara import beta_from_mf
from src.SingleReference.Periodic.pbc_head import exact_exchange_share
from src.SingleReference.Periodic.pbc_head_limit import plane_wave_pairs
from src.SingleReference.Periodic.pbc_isdf_rpa import chemical_potential_from_mf
from src.SingleReference.Periodic.pbc_occupations import static_level_response
from src.SingleReference.Periodic.pbc_self_energy import fresh_rsjk


@dataclass(frozen=True)
class FermiSurfaceMotion:
    """mo_coeff: the orbitals per k-point, in each degenerate multiplet those the speeds belong to. speed2: (nk, nmo), v_x^2 + v_y^2.
    response: (nk, nmo), g = -df/de of the two electrons of a level (1/Ha). static: the same at zero frequency, where the screened
    interaction takes another filling (`pbc_occupations.screening_occupation`). drude: D per cell, with W''; drude_levels: the sum of
    g v^2/2 alone, which the levels at the Fermi surface of this mesh have. Electrons per cell for free electrons of mass one.
    A place without an orbital (`Base.pyscf.kpoint_mean_field`) has a zero in each array."""
    mo_coeff: list
    speed2: np.ndarray
    response: np.ndarray
    static: np.ndarray
    drude: float
    drude_levels: float


def mean_field_matrices(mf):
    """(matrices, waves) of the density of the converged `mf`: matrices(kpts) gives (H, S), each (n, nao, nao), at any k-points
    (n, 3), and waves(kpts, q) the integrals of e^{-iqr} phi_k^* phi_{k+q}. All k-points of one call share one fit. `mf` and its integrals stay as they are.

    A functional with exact exchange is refused: its matrix at a shifted k-point holds the diverging q -> 0 term at another place."""
    if exact_exchange_share(mf) != 0.0:
        raise NotImplementedError('the velocities at the Fermi surface need a functional without exact exchange')
    dm = mf.make_rdm1()

    def matrices(kpts):
        own, kpts = copy.copy(mf), np.reshape(kpts, (-1, 3))
        fit = own.with_df = copy.copy(mf.with_df)
        if isinstance(fit, GDF):
            fit._cderi, fit._rsh_df, fit.kpts_band = None, {}, None
            fit._cderi_to_save = tempfile.NamedTemporaryFile(dir=lib.param.TMPDIR)
        with fresh_rsjk(own):
            potential = own.get_veff(mf.cell, dm, kpts=mf.kpts, kpts_band=kpts)
        return np.asarray(own.get_hcore(mf.cell, kpts)) + np.asarray(potential), np.asarray(own.get_ovlp(mf.cell, kpts))

    return matrices, lambda kpts, q: plane_wave_pairs(mf.cell, kpts + q, q)


def motion_of_mean_field(mf):
    """`fermi_surface_motion` of a Kohn-Sham mean field with Fermi smearing."""
    beta = beta_from_mf(mf)
    if beta is None:
        raise ValueError('the levels at the Fermi surface need a mean field with Fermi smearing (pyscf.pbc.scf.addons.smearing_)')
    mf = without_placeholders(mf)
    return fermi_surface_motion(*mean_field_matrices(mf), mf.kpts, mf.mo_energy, mf.mo_coeff, chemical_potential_from_mf(mf, beta), 1.0 / beta)


def fermi_surface_motion(matrices, waves, kpts, mo_energy, mo_coeff, mu, width):
    """`FermiSurfaceMotion` of the levels mo_energy (nk, nmo), whose occupations are the Fermi function of mu and `width` (Ha).

    matrices, waves: as `mean_field_matrices` gives them. The first is called once, with every k-point of the mesh and its four neighbours at
    PBC_VELOCITY_STEP times the width. Refused where its eigenvalues are not the levels.

    A k-point can have fewer orbitals than basis functions; a level that is NaN is a place without one. That k-point and its four neighbours are
    then taken in the space of the orbitals that it has: the combination of basis functions that the mean field dropped has next to no norm, and H and S have no stable level for it."""
    kpts, step = np.reshape(kpts, (-1, 3)), PBC_VELOCITY_STEP * width
    shifts = step * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=float)
    H, S = (np.asarray(x) for x in matrices((kpts[:, None] + shifts).reshape(-1, 3)))
    H, S = (x.reshape((len(kpts), 5) + x.shape[1:]) for x in (H, S))

    X = [(waves(kpts, up) - waves(kpts, down)) / (2.0 * step) for up, down in (shifts[1:3], shifts[3:5])]

    speed2, g, orbitals, total = [], [], [], 0.0
    for e, C, h, s, x in zip(mo_energy, mo_coeff, H, S, zip(*X)):
        e, C, there, kept = np.asarray(e, dtype=float), np.asarray(C), ~np.isnan(e), None
        if there.sum() < len(C):                        # fewer orbitals than basis functions
            kept = C[:, there]
            h, s, x = (kept.conj().T @ np.asarray(y) @ kept for y in (h, s, x))
            e, C = e[there], np.eye(kept.shape[1])
        potential = np.array([_grand_potential(scipy.linalg.eigh(a, b, eigvals_only=True), mu, width) for a, b in zip(h, s)])
        _refuse_other_levels(e, scipy.linalg.eigh(h[0], s[0], eigvals_only=True), mu, width)
        v = _velocities(e, C, h, s, x, step)
        total += 0.5 * (potential[1:].sum() - 4.0 * potential[0]) / step ** 2 + _long_wave(e, v, mu, width)
        C, v2 = _in_multiplets(e, C, v, max(PBC_VELOCITY_MULTIPLET * width, PBC_VELOCITY_MULTIPLET_SPLIT))
        response = 0.5 / width / np.cosh(np.clip(0.5 * (e - mu) / width, -300.0, 300.0)) ** 2
        if kept is not None:
            C, v2, response = (_in_places(y, there) for y in (kept @ C, v2, response))
        orbitals.append(C)
        speed2.append(v2)
        g.append(response)
    speed2, g = np.array(speed2), np.array(g)
    levels = 0.5 * float((g * speed2).sum()) / len(kpts)
    levels_or_inf = np.where(np.isnan(np.asarray(mo_energy, dtype=float)), np.inf, mo_energy)
    static = static_level_response(expit((mu - levels_or_inf) / width), width)
    return FermiSurfaceMotion(orbitals, speed2, g, static, float(total) / len(kpts), levels)


def _in_places(values, there):
    """`values` of the orbitals that are `there`, on the last axis, with zeros in the other places."""
    out = np.zeros(values.shape[:-1] + there.shape, dtype=values.dtype)
    out[..., there] = values
    return out


def _grand_potential(levels, mu, width):
    return -2.0 * width * np.logaddexp(0.0, (mu - levels) / width).sum()


def _velocities(e, C, h, s, x, step):
    """[v_x, v_y] of equation (1), (nmo, nmo) each, at one k-point. h, s: the matrices at k and its neighbours; x: X for the two directions."""
    out = []
    for (up, down), dq in zip(((1, 2), (3, 4)), x):
        dh, ds, dq = (C.conj().T @ y @ C for y in ((h[up] - h[down]) / (2.0 * step), (s[up] - s[down]) / (2.0 * step), dq))
        v = dh - 0.5 * (e[:, None] + e) * ds - (e[:, None] - e) * (dq - 0.5 * ds)
        out.append(0.5 * (v + v.conj().T))
    return out


def _long_wave(e, v, mu, width):
    """The sum of equation (2) over the pairs of one k-point, 1/2 included."""
    nu, D = 2.0 * np.pi * width, e[:, None] - e
    f = 2.0 * expit((mu - e) / width)
    near, middle = np.abs(D) < 1e-5 * width, expit((mu - 0.5 * (e[:, None] + e)) / width)
    g = np.where(near, 2.0 * middle * (1.0 - middle) / width, -(f[:, None] - f) / np.where(near, 1.0, D))
    return 0.5 * float((g * sum(np.abs(x) ** 2 for x in v) * nu ** 2 / (nu ** 2 + D ** 2)).sum())


def _in_multiplets(e, C, v, apart):
    """(C, v_x^2 + v_y^2), C turned within each group of levels whose neighbours are closer than `apart` (Ha)."""
    C, v2 = C.astype(np.complex128), np.empty(len(e))
    first = np.flatnonzero(np.diff(e, prepend=-np.inf) > apart)
    for a, b in zip(first, np.append(first[1:], len(e))):
        at = slice(a, b)
        v2[at], turn = np.linalg.eigh(sum(x[at, at] @ x[at, at] for x in v))
        C[:, at] = C[:, at] @ turn
    return C, np.maximum(v2, 0.0)


def _refuse_other_levels(e, found, mu, width):
    """Compares the levels below and at the Fermi level."""
    n = int((e < mu + 5.0 * width).sum())
    off = np.abs(found[:n] - e[:n]).max() if n else 0.0
    if off > PBC_VELOCITY_LEVEL_TOL:
        raise ValueError(f'the levels of the mean field differ by up to {off:.2e} Ha from those of the Kohn-Sham matrix of its own density: '
                         'it is not converged, or its levels were changed afterwards')
