"""Small-q limits of the screened interaction for a SLAB.

`pbc_slab_limit`, the Coulomb kernel of a slab, takes its bare constant from here; the
forms for a metal have no driver yet.

The long-wavelength limit is where a two-dimensional system stops resembling a
three-dimensional one, and it is the accuracy-limiting step for a metallic
slab. This module owns the analytic forms and the Brillouin-zone measure that
the q->0 channel needs; it computes no integrals of its own, so every function
here is cheap and separately testable against a published limit.

Why 2D is qualitatively different
---------------------------------
For a two-dimensional electron gas the bare interaction is v(q) = 2pi/q, not
4pi/q^2. Stern's static polarizability (Phys. Rev. Lett. 18, 546 (1967)) is a
CONSTANT -N(0) = -m/(pi hbar^2) below q = 2 k_F, so

    eps(q)  = 1 - v(q) Pi(q) = 1 + kappa/q ,     kappa = 2 pi N(0) ,
    W(q)    = v(q)/eps(q)    = 2pi/(q + kappa) ,

i.e. the DIELECTRIC HEAD diverges as 1/q (not 1/q^2) and the SCREENED
interaction head is FINITE at q = 0, saturating at 2pi/kappa. In a.u. the free
electron gas gives kappa = 2 exactly, independent of density, because the 2D
density of states is. The dynamic counterpart is the sqrt(q) plasmon
omega_p = sqrt(2 pi n q / m) rather than the 3D constant, and it is that
non-analyticity at the origin -- not the metallicity as such -- that no
three-dimensional expression can be Taylor-expanded into.

Consequence for this code: a metallic slab's small-q form is NOT the textbook
3D Drude expression, and porting the 3D one gives numbers that look reasonable
and are wrong.

The Brillouin-zone measure, and the one that must NOT be used
------------------------------------------------------------
The momentum-transfer sum sum_q w_q F(q) with w_q = 1/N_k stands for the BZ
average (1/A_BZ) int F(q) d^2q, so the q = Gamma term stands for the average of
F over the MINI-BZ CELL around the origin, not for F(0). For an in-plane cell
of area A the mini-BZ has area A_mBZ = (2 pi)^2/(A N_par); replacing it by the
disc of equal area, radius R = sqrt(A_mBZ/pi), gives in closed form

    <2pi/(q+kappa)>_disc = (4 pi / R^2) [ R - kappa ln(1 + R/kappa) ] ,
    <2pi/q>_disc         = 4 pi / R                     (the kappa -> 0 limit).

Both integrals converge because d^2q = q dq d(phi) kills one power of 1/q --
which is exactly the property a 3D construction does not have. The Gaussian
basis periodic-GW literature obtains its finite-size head and wing corrections
by integrating the long-wavelength contribution over a SPHERE of radius q0
around the origin; that is intrinsically three-dimensional, because it rests on
a 3D volume element. For a slab the domain is this 2D disc and the divergence
structure differs, so the spherical expression must not be ported: it would
look like a principled correction and be wrong. `sphere_average_3d` is provided
only so a test can pin that the two differ.

Scope
-----
These are the q -> 0 forms and the measure to apply them with. They do not by
themselves make a metal computable: with integer occupations there is no
intraband response at all, so kappa cannot be measured from an
integer-occupation polarizability and must be supplied (or taken from the
free-electron value); the intraband response is the occupation-weighted one of
`pbc_occupations`. What this module does supply is the head law that response
has to be checked against, the mini-BZ measure any neighbourhood-valued scheme needs, and
the constant-approximation kernel that gives the Gamma-convergence study a
defensible baseline.
"""
import numpy as np
from pyscf.pbc import tools

#: Thomas-Fermi screening wavevector of a free 2D electron gas, in a.u.
#: kappa = 2 pi N(0) with N(0) = m/(pi hbar^2); density-independent because the
#: 2D density of states is. Stern, PRL 18, 546 (1967).
KAPPA_2DEG_FREE_ELECTRON = 2.0

#: Small-q scaling exponents of the inverse-dielectric wings for a 2D metal,
#: tabulated by Sesti et al. and reproduced here only as the classification an
#: interpolant must respect: in-plane G and ODD out-of-plane G_z carry sqrt(q),
#: even G_z carry q. The sqrt(q) branch is non-analytic at the origin, which is
#: the formal reason a 3D expression cannot be expanded into this regime.
WING_EXPONENTS_2D_METAL = {'in_plane': 0.5, 'gz_odd': 0.5, 'gz_even': 1.0}


def inplane_cell_area(cell):
    """Area of the in-plane unit cell, |a1 x a2|, in bohr^2."""
    a = cell.lattice_vectors()
    return float(np.linalg.norm(np.cross(a[0], a[1])))


def minibz_disc_radius(cell, kmesh):
    """Radius R of the disc with the same area as one mini-BZ cell, in bohr^-1.

    The in-plane BZ has area (2 pi)^2/A; an N1 x N2 in-plane mesh divides it
    into N1*N2 mini-BZ cells. Replacing that cell by an equal-area disc is what
    makes the head average isotropic and analytic; see the module docstring for
    why the anisotropic case matters and this does not cover it.
    """
    n_par = int(kmesh[0]) * int(kmesh[1])
    if n_par < 1:
        raise ValueError(f"in-plane k-mesh must be at least 1x1, got {kmesh}")
    area_mbz = (2.0 * np.pi) ** 2 / (inplane_cell_area(cell) * n_par)
    return float(np.sqrt(area_mbz / np.pi))


def head_average_2d(radius, kappa=0.0):
    """<2pi/(q + kappa)> over a disc of radius `radius`, in the 2D measure.

    The mini-BZ average of the screened 2D head -- the value the Gamma term of
    the momentum-transfer sum actually stands for. kappa = 0 gives the bare
    head's average, 4 pi / radius. Exact, from

        (1/(pi R^2)) int_0^R [2pi/(q+k)] 2 pi q dq
            = (4 pi / R^2) [ R - k ln(1 + R/k) ] .
    """
    R = float(radius)
    if R <= 0:
        raise ValueError(f"disc radius must be positive, got {R}")
    k = float(kappa)
    if k < 0:
        raise ValueError(f"kappa must be non-negative, got {k}")
    if k == 0.0:
        return 4.0 * np.pi / R
    return (4.0 * np.pi / R ** 2) * (R - k * np.log1p(R / k))


def minibz_polygon(cell, kmesh, nmax=None):
    """Vertices of the in-plane mini-BZ, counter-clockwise, in bohr^-1.

    The Wigner-Seitz cell of the momentum-transfer lattice (primitive vectors
    b1/N1, b2/N2), built by intersecting the perpendicular-bisector half-planes
    of its near neighbours. This is the EXACT domain the Gamma term of the
    q-sum stands for; `minibz_disc_radius` replaces it by an equal-area disc,
    which is isotropic and therefore cannot carry a direction dependence.

    Only the in-plane components are used, so the cell's third lattice vector
    must be perpendicular to the other two -- the same requirement the slab
    kernel already imposes.

    How many neighbour shells are needed depends on how reduced the basis is:
    the same lattice written as (4,0),(0,8) closes at one shell and as
    (4,0),(12,8) does not. `nmax=None` escalates until the cell tiles, which is
    checked exactly; pass an integer to pin it.
    """
    b = cell.reciprocal_vectors()
    a = cell.lattice_vectors()
    if (abs(np.dot(a[2], a[0])) > 1e-8 * np.linalg.norm(a[2]) * np.linalg.norm(a[0])
            or abs(np.dot(a[2], a[1])) > 1e-8 * np.linalg.norm(a[2]) * np.linalg.norm(a[1])):
        raise ValueError("the mini-BZ polygon needs a3 perpendicular to the "
                         "in-plane lattice vectors")
    c1 = b[0][:2] / int(kmesh[0])
    c2 = b[1][:2] / int(kmesh[1])
    want = abs(float(np.cross(c1, c2)))

    shells = [nmax] if nmax is not None else [2, 3, 5, 8, 12]
    got = None
    for shell in shells:
        out = _wigner_seitz_2d(c1, c2, shell)
        got = polygon_area(out)
        # A Wigner-Seitz cell tiles its lattice, so its area is EXACTLY one
        # mini-BZ. Under-clipping leaves a too-large domain and hence a
        # too-small head, silently, so check rather than trust the range.
        if abs(got - want) <= 1e-9 * want:
            return out
    raise RuntimeError(
        f"mini-BZ construction is not a Wigner-Seitz cell after {shells[-1]} "
        f"neighbour shells: area {got:.8g} vs the lattice's {want:.8g}. The "
        f"in-plane basis is far from reduced; reduce it, or pass a larger "
        f"nmax.")


def _wigner_seitz_2d(c1, c2, nmax):
    """Clip a bounding box by the perpendicular bisectors of the neighbours
    within +/- nmax of the origin in each lattice direction."""
    scale = 4.0 * max(np.linalg.norm(c1), np.linalg.norm(c2)) * nmax
    poly = [np.array([-scale, -scale]), np.array([scale, -scale]),
            np.array([scale, scale]), np.array([-scale, scale])]
    for i in range(-nmax, nmax + 1):
        for j in range(-nmax, nmax + 1):
            if i == 0 and j == 0:
                continue
            R = i * c1 + j * c2
            poly = clip_halfplane(poly, R, 0.5 * float(R @ R))
            if len(poly) < 3:
                raise RuntimeError("mini-BZ construction collapsed")
    return _sort_ccw(np.array(poly))


def clip_halfplane(poly, normal, offset):
    """Sutherland-Hodgman clip of a convex polygon to {x : x . normal <= offset}."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        dp = float(p @ normal) - offset
        dq = float(q @ normal) - offset
        if dp <= 0:
            out.append(p)
        if dp < 0 < dq or dq < 0 < dp:
            out.append(p + (q - p) * (dp / (dp - dq)))
    return out


def _sort_ccw(vertices):
    """Order polygon vertices counter-clockwise about their centroid, dropping
    duplicates left behind by successive clips."""
    keep = [vertices[0]]
    for v in vertices[1:]:
        if min(np.linalg.norm(v - k) for k in keep) > 1e-10:
            keep.append(v)
    keep = np.array(keep)
    ang = np.arctan2(keep[:, 1] - keep[:, 1].mean(), keep[:, 0] - keep[:, 0].mean())
    return keep[np.argsort(ang)]


def polygon_area(vertices):
    """Shoelace area of a simple polygon."""
    v = np.asarray(vertices, dtype=float)
    x, y = v[:, 0], v[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


def head_average_polygon(vertices, kappa=0.0, nquad=64):
    """<2pi/(q + kappa)> over a convex polygon containing the origin.

    The exact counterpart of `head_average_2d`, for the real mini-BZ rather
    than an equal-area disc, and the hook for ANISOTROPY: `kappa` may be a
    scalar or a callable kappa(phi) taking the in-plane angle in radians. A
    lithiated-graphite slab with a lithium superstructure has reduced in-plane
    symmetry, so its small-q response is genuinely direction-dependent, and an
    isotropic form there is the right scaling law with the wrong coefficient.

    In polar coordinates about the origin the 2D measure kills one power of
    1/q, leaving a single angular integral over the polygon's support:

        int f d^2q = 2 pi int dphi [ rho(phi) - k ln(1 + rho(phi)/k) ] ,

    with rho(phi) the boundary distance (rho itself for k -> 0). Each edge
    contributes a smooth angular range, so Gauss-Legendre per edge is exact to
    machine precision rather than merely convergent -- a uniform grid would
    have a kink at every vertex.
    """
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3:
        raise ValueError("need at least three 2D vertices")
    kappa_fn = kappa if callable(kappa) else (lambda _phi, k=float(kappa): k)
    nodes, weights = np.polynomial.legendre.leggauss(int(nquad))

    total = 0.0
    for i in range(len(v)):
        p, q = v[i], v[(i + 1) % len(v)]
        edge = q - p
        normal = np.array([edge[1], -edge[0]])
        norm = np.linalg.norm(normal)
        if norm < 1e-14:
            continue
        normal = normal / norm
        d = float(p @ normal)
        if d <= 0:                       # normal points inward: flip
            normal, d = -normal, -d
        if d <= 1e-14:
            raise ValueError("the polygon does not contain the origin strictly")
        phi_n = np.arctan2(normal[1], normal[0])
        phi_p = np.arctan2(p[1], p[0])
        phi_q = np.arctan2(q[1], q[0])
        sweep = (phi_q - phi_p) % (2 * np.pi)
        if sweep > np.pi:                # vertices given clockwise
            raise ValueError("polygon vertices must be counter-clockwise")
        lo, hi = phi_p, phi_p + sweep
        phi = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
        rho = d / np.cos(phi - phi_n)
        k = np.asarray([kappa_fn(float(x)) for x in phi], dtype=float)
        inner = np.where(k > 0, rho - k * np.log1p(rho / np.where(k > 0, k, 1.0)), rho)
        total += 0.5 * (hi - lo) * float(np.dot(weights, inner))
    return 2.0 * np.pi * total / polygon_area(v)


def sphere_average_3d(radius):
    """<4pi/q^2> over a BALL of radius `radius` -- the THREE-dimensional head
    average, provided so a test can pin that it is a different object.

    (1/(4/3 pi R^3)) int_0^R (4pi/q^2) 4 pi q^2 dq = 12 pi / R^2.

    Do not use this for a slab. It integrates over a 3D volume element, which
    is what makes the published Gaussian-basis finite-size correction
    inapplicable here; the slab's domain is the 2D disc of `head_average_2d`.
    """
    R = float(radius)
    if R <= 0:
        raise ValueError(f"ball radius must be positive, got {R}")
    return 12.0 * np.pi / R ** 2


def triangulate(vertices):
    """Fan-triangulate a convex polygon from its centroid.

    The centroid fan (rather than a fan from vertex 0) keeps every triangle
    well-shaped, which matters because the quadrature below is mapped through a
    Duffy transform whose accuracy degrades on slivers.
    """
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3:
        raise ValueError("need at least three 2D vertices")
    c = v.mean(axis=0)
    return [(c, v[i], v[(i + 1) % len(v)]) for i in range(len(v))]


def polygon_quadrature(vertices, order=8):
    """(points, weights) integrating any smooth function over a convex polygon.

    Each triangle is mapped from the unit square by the Duffy transform
        x(s,t) = p0 + s (p1 - p0) + s t (p2 - p1),   |J| = 2 A s ,
    so a tensor-product Gauss-Legendre rule in (s, t) converges spectrally for a
    smooth integrand instead of at the fixed order a symmetric triangle rule
    would give. `order` is the number of Gauss points per direction per
    triangle; the weights sum to the polygon's area.
    """
    nodes, gw = np.polynomial.legendre.leggauss(int(order))
    s = 0.5 * (nodes + 1.0)
    ws = 0.5 * gw
    S, T = np.meshgrid(s, s, indexing='ij')
    W = np.outer(ws, ws)

    pts, wts = [], []
    for p0, p1, p2 in triangulate(vertices):
        area2 = float(np.cross(p1 - p0, p2 - p0))          # 2 * signed area
        xy = (p0[None, None, :] + S[..., None] * (p1 - p0)[None, None, :]
              + (S * T)[..., None] * (p2 - p1)[None, None, :])
        pts.append(xy.reshape(-1, 2))
        wts.append((W * S * abs(area2)).ravel())
    return np.concatenate(pts), np.concatenate(wts)


def minibz_quadrature(cell, kmesh, order=8):
    """(offsets, weights) averaging over one mini-BZ cell; weights sum to 1.

    The offsets are in-plane displacements about the cell centre, so the same
    set applies around EVERY grid point -- which is the property that keeps the
    grid uniform and introduces no region-dependent parameter.
    """
    poly = minibz_polygon(cell, kmesh)
    centre = poly.mean(axis=0)
    pts, wts = polygon_quadrature(poly, order=order)
    return pts - centre, wts / wts.sum()


def thomas_fermi_kappa_2d(dos_ef):
    """kappa = 2 pi N(0) from the 2D density of states at the Fermi level.

    N(0) is per unit area and per unit energy, both spins included. The free
    electron gas has N(0) = m/(pi hbar^2) = 1/pi in a.u., giving
    KAPPA_2DEG_FREE_ELECTRON.
    """
    if dos_ef < 0:
        raise ValueError(f"density of states must be non-negative, got {dos_ef}")
    return 2.0 * np.pi * float(dos_ef)


def polarizability_2deg(q, kf):
    """Stern's static polarizability Pi(q, omega=0) of a 2D electron gas, a.u.

    Phys. Rev. Lett. 18, 546 (1967):

        Pi(q) = -N(0) [ 1 - theta(q - 2k_F) sqrt(1 - (2 k_F/q)^2) ] ,

    with N(0) = 1/pi in a.u. Constant below 2 k_F -- which is what makes the
    dielectric head exactly 1 + kappa/q there -- and falling as 1/q^2 above it.
    Negative by convention (a density response). This is the reference limit an
    occupation-weighted response (`pbc_occupations`) has to reproduce for a
    free 2D metal.
    """
    q = np.asarray(q, dtype=float)
    kf = float(kf)
    if kf <= 0:
        raise ValueError(f"Fermi wavevector must be positive, got {kf}")
    dos = 1.0 / np.pi
    above = q > 2.0 * kf
    safe_q = np.where(above, q, 1.0)
    reduction = np.where(above, np.sqrt(np.maximum(1.0 - (2.0 * kf / safe_q) ** 2, 0.0)), 0.0)
    out = -dos * (1.0 - reduction)
    return out if out.ndim else float(out)


def density_2deg(kf):
    """Areal density n = k_F^2/(2 pi) of a 2D electron gas (both spins), a.u."""
    return float(kf) ** 2 / (2.0 * np.pi)


def dielectric_head_2d(q, kappa=KAPPA_2DEG_FREE_ELECTRON):
    """eps(q) = 1 + kappa/q, the 2D-metal static dielectric head.

    Diverges as 1/q, NOT as the 3D 1/q^2. Undefined at q = 0; use
    `head_average_2d` for the Gamma channel.
    """
    q = np.asarray(q, dtype=float)
    if np.any(q <= 0):
        raise ValueError("eps(q) has a pole at q = 0; use head_average_2d for "
                         "the Gamma channel of the momentum-transfer sum.")
    return 1.0 + float(kappa) / q


def w_head_2d(q, kappa=KAPPA_2DEG_FREE_ELECTRON):
    """W(q) = 2pi/(q + kappa), the 2D-metal screened interaction head.

    FINITE at q = 0, saturating at 2pi/kappa -- the whole reason a metallic
    slab's head is treatable at all. Equals v(q)/eps(q) with v = 2pi/q and
    `dielectric_head_2d`.
    """
    q = np.asarray(q, dtype=float)
    k = float(kappa)
    if k <= 0:
        raise ValueError(f"kappa must be positive for the screened head, got {k}")
    if np.any(q < 0):
        raise ValueError("q must be non-negative")
    return 2.0 * np.pi / (q + k)


def plasmon_frequency_2d(q, n2d, mass=1.0):
    """omega_p(q) = sqrt(2 pi n q / m), the sqrt(q) 2D plasmon dispersion, a.u.

    The dynamic counterpart of the 1/q dielectric head, and the dispersion a
    plasmon-pole model cannot represent for a doped layered material: it tends
    to ZERO at q -> 0 rather than to the 3D constant sqrt(4 pi n/m).
    """
    q = np.asarray(q, dtype=float)
    if np.any(q < 0):
        raise ValueError("q must be non-negative")
    if n2d < 0 or mass <= 0:
        raise ValueError("need n2d >= 0 and mass > 0")
    return np.sqrt(2.0 * np.pi * float(n2d) * q / float(mass))


def slab_head_value(cell, kmesh, kappa=None, shape='cell'):
    """The mini-BZ average of the 2D head 2pi/(q + kappa).

    `kappa=None` gives the BARE average. kappa screens a head by the slab's own
    electrons: it belongs to a screened interaction, and in a Coulomb kernel or a
    reaction field it would count a response that the polarizability holds
    already. It may be a callable kappa(phi) when `shape='cell'`.

    shape='cell' (default) averages over the true mini-BZ polygon; 'disc' uses
    the equal-area disc, which is isotropic and has a closed form. Measured
    difference in the bare head: 0.09% for a hexagonal cell (graphite), 0.55%
    for a square one, but 4.2% for a 2:1 rectangle -- small where the cell is
    round, not small where it is not, which is the same reason the response's
    own anisotropy cannot be ignored either.

    shape='lattice', bare head only: the value with which the momentum-transfer
    SUM of 2pi/q equals its integral over all q, `lattice_head`. The averages
    above are right for the cell at the origin alone and leave the error of
    all the others, about a tenth of the head at every mesh.
    """
    k = 0.0 if kappa is None else kappa
    if shape == 'lattice':
        if callable(k) or k != 0.0:
            raise ValueError("shape='lattice' is the bare head; a screened one "
                             "needs shape='cell' or 'disc'")
        return lattice_head(cell, kmesh)
    if shape == 'cell':
        return head_average_polygon(minibz_polygon(cell, kmesh), k)
    if shape == 'disc':
        if callable(k):
            raise ValueError("an angle-dependent kappa needs shape='cell'; "
                             "the equal-area disc is isotropic by construction")
        return head_average_2d(minibz_disc_radius(cell, kmesh), k)
    raise ValueError(f"unknown shape {shape!r}, expected 'cell', 'disc' or "
                     f"'lattice'")


def lattice_head(cell, kmesh):
    """N A chi0, the bare 2pi/q at q = 0 that makes the transfer sum exact.

    With N in-plane k-points and the cell area A, a constant chi0 added to the
    interaction of every orbital with itself has to make up for

        chi0 = 1/(2 pi)^2 int d^2q (2 pi/q) - 1/(N A) sum'_q (2 pi/q)
             = M / sqrt(N A) ,

    the sum running over all transfers but q = 0. M = 3.900 for a square lattice
    and 3.921 for a hexagonal one; the average over the mini-BZ cell at the
    origin gives 3.525 for the square. chi0 is the Madelung constant of the
    k-mesh's supercell with the truncated 2D kernel, so an exchange matrix built
    by pyscf with exxdiv='ewald' holds the same constant. Exchange and the
    electron-hole attraction must take it together: neutral excitations then
    do not see it, and shift by the difference otherwise.
    """
    if cell.dimension != 2 or cell.low_dim_ft_type == 'inf_vacuum':
        raise ValueError("the lattice head belongs to the truncated kernel of a "
                         "cell with dimension=2")
    kmesh = [int(kmesh[0]), int(kmesh[1]), 1]
    madelung = float(tools.madelung(cell, cell.make_kpts(kmesh)))
    return kmesh[0] * kmesh[1] * inplane_cell_area(cell) * madelung


def sa_head_normalization(cell):
    """(L, finite_part) for the Sundararaman-Arias G -> 0 limit, in bohr.

    THE NORMALIZATION, derived rather than guessed, because it is the one
    place the head substitution goes wrong. pyscf's `dimension=2` kernel is

        v_SA(G) = 4 pi / |G|^2 [ 1 - cos(G_z L/2) exp(-G_par L/2) ]

    and it has two DIFFERENT G -> 0 limits:

        along G_z  (G_par = 0):  + pi L^2 / 2                     finite
        along G_par (G_z = 0):   2 pi L / G_par  -  pi L^2 / 2    divergent

    pyscf takes the G_par branch and keeps only its finite part, so
    `coulG[G=0] = -pi L^2 / 2 = -2 pi (L/2)^2` -- verified here to a ratio of
    1.000000 at L = 24, 30 and 40 A, and it is the ONLY negative entry in the
    whole kernel. The discarded divergence is `L * (2 pi / q)`: the 2D head
    `2 pi / q` that `head_average_2d` integrates over the mini-BZ in closed
    form, carrying ONE factor of the cell height because a 2D density in a 3D
    cell of height L has its 3D Fourier coefficient scaled by 1/L. Measured:
    `[v_SA(q) + pi L^2/2] * q / (2 pi L) -> 1.0000000086` at q = 1e-5.

    `pbc_slab_limit` puts the head back, with the elements G_z != 0 that belong to it.
    """
    a = cell.lattice_vectors()
    if abs(a[2, 0]) > 1e-10 or abs(a[2, 1]) > 1e-10:
        raise ValueError("the vacuum axis a3 must be along z for the 2D head; "
                         f"got a3 = {a[2]}.")
    L = float(a[2, 2])
    return L, -np.pi * L ** 2 / 2.0


def make_coulG_constant_head(coulG_fn, q_ref):
    """Leon's constant approximation: v(q=0) := v(|q_ref|), everything else kept.

    The cheap, parameter-free baseline of the three published routes through the
    long-wavelength limit (Leon et al.): set the head at zero momentum equal to
    its value at the smallest momentum the grid actually represents, instead of
    evaluating the kernel at q = 0. It has no parameters and costs nothing.

    For the AUTO-damped kernel this matters because v(0) = 4 pi int r theta(r) dr
    grows as r0^2 with the k-grid -- a Gamma over-screening -- while v(|q_ref|)
    does not. Substituting at the
    single G = 0 point is a POINT-valued fix and therefore cannot represent the
    sqrt(q) wings of a 2D metal (that needs a neighbourhood-valued scheme); its
    role is to give the Gamma-convergence study a defensible baseline.

    The substitution value is read off the base kernel along +x, so it assumes
    the kernel is ISOTROPIC in |q+G| -- true of both the damped kernel and
    pyscf's get_coulG, and checked for the damped one by the mesh-invariance
    test. An anisotropic kernel would need a direction-resolved reference.

    The returned kernel carries over any `damping` tag, so the damping-support
    check (`pbc_rpa_damping.assert_damping_fits`) still reaches it.
    """
    q_ref = float(q_ref)
    if q_ref <= 0:
        raise ValueError(f"reference momentum must be positive, got {q_ref}")
    cache = {}

    def coulG_constant_head(cell, q, Gv):
        Gv = np.asarray(Gv)
        v = np.array(coulG_fn(cell, q, Gv), dtype=float, copy=True)
        kabs = np.linalg.norm(Gv + np.asarray(q), axis=1)
        head = kabs < 1e-8
        if head.any():
            key = id(cell)
            if key not in cache:
                probe = np.zeros((1, 3))
                probe[0, 0] = q_ref
                cache[key] = float(coulG_fn(cell, np.zeros(3), probe)[0])
            v[head] = cache[key]
        return v

    damping = getattr(coulG_fn, 'damping', None)
    if damping is not None:
        coulG_constant_head.damping = damping
    coulG_constant_head.constant_head_q = q_ref
    return coulG_constant_head


def smallest_transfer(cell, kmesh):
    """|q| of the smallest non-zero in-plane momentum transfer on `kmesh`.

    The reference momentum for `make_coulG_constant_head`. Uses the minimum
    image convention, so it is the true shortest transfer rather than the
    shortest fractional coordinate.
    """
    b = cell.reciprocal_vectors()
    grids = [np.arange(n) / n for n in kmesh]
    frac = np.array(np.meshgrid(*grids, indexing='ij')).reshape(3, -1).T
    frac = (frac + 0.5) % 1.0 - 0.5
    qabs = np.linalg.norm(frac.dot(b), axis=1)
    nonzero = qabs[qabs > 1e-8]
    if not len(nonzero):
        raise ValueError("a Gamma-only k-mesh has no non-zero momentum "
                         "transfer to take the constant approximation from.")
    return float(nonzero.min())
