"""The interaction of a slab at zero momentum transfer, alone or between dielectrics.

A mesh of N in-plane k-points replaces the integral over the transfer q by a sum. In a
slab the interaction diverges as 2 pi/q, and its value at q = 0 has to stand for what
the sum misses. For a function f(k) of the in-plane momentum k = |q + G_par| that value
is

    f0 = N A int d^2k/(2 pi)^2 f(k)  -  sum'_{q + G_par} f(|q + G_par|) ,         (1)

A the area of the cell, the sum over all in-plane momenta of the mesh but zero. With it
the mesh gives the integral exactly: in real space, the interaction without that of the
periodic images of the N cells. f0 is the average of f over the Brillouin-zone cell
around q = 0, plus the errors that the sum makes in all the other cells.

Here (1) is applied to the whole kernel at G_par = 0, for every pair of heights z, z':

    bare       (2 pi/k) e^{-k|z - z'|}
    reaction   the field of dielectrics above and below, `SlabDielectricEnvironment`.

For z = z' the bare one gives M sqrt(N A), M = 3.900 for a square lattice: the constant
of pyscf's exxdiv='ewald' (`pbc_smallq.lattice_head`). For z != z' it is this less
2 pi|z - z'|, and terms that vanish as 1/sqrt(N A).

Both kernels need (1) together. The reaction field alone tends to -(2 pi/k) c, with
c = 1 - 2/(eps_top + eps_bot) up to 1, and only a bare interaction with the matching
value at k = 0 outweighs it. A damped kernel has a finite range and does not.

What is left out: the orbital products are those at q = 0, an error of order
(N A)^{-3/2} in a level. The screening by the electrons of the slab is no part of this
kernel; the polarizability holds it.

ONE TRANSFER ALONE. (1) belongs to sums over the transfer. The exchange 2v between electron
and hole in the Bethe-Salpeter equation is one term, at the total momentum, and at zero
total momentum it takes the limit of the kernel itself, -2 pi|z - z'|; the diverging
constant does not act on products of an occupied and a virtual orbital, which have no
charge. The reaction field has the limit zero between such products: what is left of it at
k -> 0 is a constant and terms linear in one of the heights. (1) would lower a singlet
exciton of dipole mu_z along the normal by

    2 S mu_z^2 / (A sqrt(N A)) ,     S = 9.03 for a square lattice (Ha, bohr),

since the N^2 pairs of k-points add up: an error that falls as 1/sqrt(N) only.
`make_coulG_slab(...).exchange` is the kernel for that term. The excitations of the random
phase approximation at q = 0 are made with (1), as the screened interaction, a sum over q,
wants them: there it is an error of order N^{-3/2}. They are no excitation energies.

THE SCREENED INTERACTION of a slab with a gap (`SlabHeadLimit`). At q = 0 the
polarizability P of the slab does not act on a function that is constant along z, |1>,
so an interaction W made there passes the diverging part of the bare one, u, through as it is.
At small q it is screened. With u = F(q) |1><1| + (the rest),

    <1|W|1> = F / (1 + F q^2 a) + ... ,     q^2 a = -<1|P~|1> ,                  (2)

P~ the response to the rest of u alone, a (bohr) the polarizability of the layer, finite
at q -> 0. Alone in vacuum F = 2 pi/q, and 1 + 2 pi a q is the dielectric function of a
two-dimensional insulator. The transfers of the mesh give a, a fit takes it to q -> 0,
and what W lacks is (1) for the difference of the two heads,

    h = 1/(N A) { F / (1 + F k^2 a) - F }_0 ,                                    (3)

a number at each frequency, zero without polarizability and minus `SlabInteraction.constant`
where the slab screens completely.

One F stands in (2), in (3) and in what is taken off. Any function that takes the
divergence out of u may be it: F + d for F moves the part d from the rest into the head.
What (3) leaves out is the rest of u between |1> and the charge that the slab polarizes,
so F is u between two points at the height of the atoms. At another height, say the
middle of a cavity that they do not fill, (3) would be off by more, though by the same
order, (N A)^{-3/2}. And the averages in (3) are both over (1): the average over the first cell for one of
them would leave a tenth of the constant.
"""
import numpy as np
from pyscf.pbc import tools

from src.Base.numerics.constants import PBC_K_HEAD_TOL, PBC_SLAB_SUM_CUT
from src.SingleReference.Periodic.pbc_head_limit import (crystal_rotations, fit_weights,
                                                         minimal_transfers)
from src.SingleReference.Periodic.pbc_rpa_damping import empty_height, points_per_axis
from src.SingleReference.Periodic.pbc_smallq import (inplane_cell_area, lattice_head,
                                                     sa_head_normalization)


def zero_momentum_rule(cell, kmesh):
    """(k, w) with f0 = sum_j w_j f(k_j) for equation (1) of the module docstring.

    Integral and sum both end with (1 + x) exp(-x), x = (k/cut)^2 and cut = PBC_SLAB_SUM_CUT / sqrt(N A).
    It takes from f0 only what the function f (1 - (1 + x) exp(-x)) contributes, which starts
    as f x^2/2: 2.4e-7 of f0 for f = 2 pi/k on a square mesh, and no more for one that decays with k.
    With exp(-x) alone it would be 5e-4, and another number for every pair of heights. The integral runs
    over panels that halve towards k = 0, so it resolves any length up to 10^6 / cut."""
    k, w, cut = _integral_nodes(cell, kmesh)
    kmax = 5.0 * cut
    points = np.linalg.norm(_mesh_transfers(cell, kmesh, kmax), axis=1)
    shell, count = np.unique(np.round(points / kmax, 11), return_counts=True)

    k = np.concatenate([k, shell * kmax])
    return k, np.concatenate([w, -count.astype(float)]) * _ending(k, cut)


def zero_momentum_points(cell, kmesh):
    """(k, w), k of shape (n, 2): `zero_momentum_rule` for a function that depends on the
    direction of k as well, smoothly, by its even harmonics: 48 angles."""
    radius, w, cut = _integral_nodes(cell, kmesh)
    angle = 2.0 * np.pi / 48 * np.arange(48)
    ring = (radius[:, None, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)).reshape(-1, 2)
    points = _mesh_transfers(cell, kmesh, 5.0 * cut)
    k = np.concatenate([ring, points])
    w = np.concatenate([np.repeat(w / 48, 48), -np.ones(len(points))])
    return k, w * _ending(np.linalg.norm(k, axis=1), cut)


def _ending(k, cut):
    x = (k / cut) ** 2
    return (1.0 + x) * np.exp(-x)


def _integral_nodes(cell, kmesh):
    """(k, w, cut) of `zero_momentum_rule`: the radial integral alone, without its cut."""
    size = inplane_cell_area(cell) * int(kmesh[0]) * int(kmesh[1])
    cut = PBC_SLAB_SUM_CUT / np.sqrt(size)
    kmax = 5.0 * cut
    x, wx = np.polynomial.legendre.leggauss(12)
    edges = np.concatenate([[0.0], kmax * 0.5 ** np.arange(20.0, -1.0, -1.0)])
    half = 0.5 * np.diff(edges)
    k = (edges[:-1, None] + half[:, None] * (1.0 + x)).ravel()
    w = size / (2.0 * np.pi) * (half[:, None] * wx).ravel() * k
    return k, w, cut


def _mesh_transfers(cell, kmesh, kmax):
    """(n, 2) the in-plane momenta q + G_par of the mesh, zero left out, below kmax."""
    lengths = np.linalg.norm(cell.lattice_vectors()[:2], axis=1) * np.asarray(kmesh[:2])
    n1, n2 = (np.arange(-m, m + 1) for m in np.ceil(kmax * lengths / (2.0 * np.pi)).astype(int))
    b = cell.reciprocal_vectors()[:2, :2] / np.asarray(kmesh[:2], dtype=float)[:, None]
    points = (n1[:, None, None] * b[0] + n2[None, :, None] * b[1]).reshape(-1, 2)
    k = np.linalg.norm(points, axis=1)
    return points[(k > PBC_K_HEAD_TOL) & (k < kmax)]


def _refuse_thick_slab(cell):
    height = sa_head_normalization(cell)[0]
    filled = height - empty_height(cell, 2)
    if filled > 0.5 * height:
        raise ValueError(
            f"the slab is {filled:.1f} bohr thick, van der Waals spheres included, more than "
            f"half of the cell height of {height:.1f} bohr: the truncated Coulomb kernel "
            f"would let it interact with its own image. Add vacuum.")


def _height_in_cavity(cell, env):
    """The mean height of the atoms (bohr), each at its image along the normal that is nearest to the
    middle of the cavity of `env`: a slab may lie across the border of the cell. Refused where an
    atom is outside the cavity, in the dielectric."""
    height = sa_head_normalization(cell)[0]
    z = np.mod(cell.atom_coords()[:, 2] - env.z_center + 0.5 * height, height) - 0.5 * height
    if np.abs(z).max() > env.z_half_width:
        out = int(np.argmax(np.abs(z)))
        raise ValueError(
            f"atom {out} ({cell.atom_symbol(out)}) is {abs(z[out]):.2f} bohr from the middle of the cavity, outside it: "
            f"the cavity is z = {env.z_center:.2f} +/- {env.z_half_width:.2f} bohr, and beyond it is the dielectric. "
            f"Set z_center and z_half_width so that the slab lies inside.")
    return env.z_center + float(np.mean(z))


class SlabInteraction:
    """The kernel of a slab at zero in-plane momentum, on the plane waves along z.

    cell: dimension = 2 with the default low_dim_ft_type, the vacuum along a3 = z. kmesh:
    the in-plane mesh, one point along z. env: a `SlabDielectricEnvironment` or None.

    pyscf's kernel for such a cell is that of an isolated slab as long as no two charges
    are further apart than half the cell height; a thicker slab is refused. So is a k-mesh whose
    supercell is several times longer than wide: what the sum misses is then negative.
    An atom outside the cavity of env is refused as well.

    constant: what the bare kernel adds to the interaction of a charge with itself over
    pyscf's with exxdiv=None (Ha), the Madelung constant of exxdiv='ewald'."""

    def __init__(self, cell, kmesh, env=None):
        head = lattice_head(cell, kmesh)                   # refuses other cells
        if int(kmesh[2]) != 1:
            raise ValueError(f"a slab has one k-point along its normal, got {list(kmesh)}")
        self.height = sa_head_normalization(cell)[0]
        _refuse_thick_slab(cell)
        self.env = env
        # the height of the atoms, where the reaction field stands for that of the slab
        self.atoms = None if env is None else _height_in_cavity(cell, env)
        self.size = inplane_cell_area(cell) * int(kmesh[0]) * int(kmesh[1])
        self.k, self.w = zero_momentum_rule(cell, kmesh)
        self.constant = head / self.size
        # what the cut of the rule takes from f = 2 pi/k
        self.rest = head - self.w @ (2.0 * np.pi / self.k)
        if self.bare_line(2.0 * np.pi / self.height * np.arange(cell.mesh[2] // 2 + 1)).min() <= 0.0:
            sides = np.linalg.norm(cell.lattice_vectors()[:2], axis=1) * np.asarray(kmesh[:2])
            raise ValueError(
                f"the {kmesh[0]}x{kmesh[1]} k-mesh stands for a supercell of {sides[0]:.1f} x {sides[1]:.1f} "
                f"bohr. That is so elongated that the Coulomb kernel of the slab is negative at zero "
                f"momentum. Take more k-points along the short side.")

    def head(self, k):
        """F(k) of the module docstring at the momenta k > 0 (bohr^2): the interaction between
        two points at the mean height of the atoms."""
        F = 2.0 * np.pi / k
        return F if self.env is None else F + self.env.field_at(k, self.atoms)

    def bare_line(self, gz):
        """(nGz,) the bare kernel at q + G_par = 0 (bohr^2), as pyscf's get_coulG."""
        gz, k, half = np.asarray(gz, dtype=float), self.k[:, None], 0.5 * self.height
        decay = np.exp(-k * half)
        v = 4.0 * np.pi / (k ** 2 + gz ** 2) * (-np.expm1(-k * half) + decay * (1.0 - np.cos(gz * half)))
        line = self.w @ v
        line[np.abs(gz) < PBC_K_HEAD_TOL] += self.height * self.rest
        return line

    def reaction_line(self, gz):
        """(nGz, nGz) the reaction field at q + G_par = 0: its double transform
        int dz dz' e^{-i G_z z} v(z, z') e^{i G_z' z'} over the cavity (bohr^3)."""
        env, gz = self.env, np.asarray(gz, dtype=float)
        u = np.stack(env.z_factors(self.k, gz), axis=1)                 # (nk, 2, nGz)
        weighted = np.einsum('k,kmn,knh->kmh', self.w, env.rank2_matrix(self.k), u.conj(), optimize=True)
        return np.tensordot(u, weighted, axes=((0, 1), (0, 1)))


def make_coulG_slab(cell, kmesh):
    """coulG_fn(cell, q, Gv) of a slab without surroundings: pyscf's kernel, and at
    q + G_par = 0 that of `SlabInteraction`, for the k-mesh `kmesh`.

    It is positive, or refused where the supercell of the mesh is too elongated, at every cell
    height. So the Coulomb metric needs no damping, and the height does not have to grow with the
    mesh. Its tag `slab_constant` is `SlabInteraction.constant`: the exchange of this kernel
    holds the constant of exxdiv='ewald'. Its tag `exchange` is the kernel for the
    electron-hole exchange at zero total momentum (module docstring): pyscf's for
    G_z != 0, and at G = 0, where products without a charge have no element, the same as here."""
    slab = SlabInteraction(cell, kmesh)

    def coulG_slab(cell_, q, Gv):
        q, Gv = np.asarray(q), np.asarray(Gv)
        v = np.array(tools.get_coulG(cell_, k=q, Gv=Gv), dtype=float)
        on_line = np.linalg.norm((q + Gv)[:, :2], axis=1) < PBC_K_HEAD_TOL
        if on_line.any():
            v[on_line] = slab.bare_line((q + Gv)[on_line, 2])
        return v

    at_zero = slab.bare_line(np.zeros(1))[0]

    def exchange(cell_, q, Gv):
        q, Gv = np.asarray(q), np.asarray(Gv)
        v = np.array(tools.get_coulG(cell_, k=q, Gv=Gv), dtype=float)
        v[np.linalg.norm(q + Gv, axis=1) < PBC_K_HEAD_TOL] = at_zero
        return v

    coulG_slab.slab_constant, coulG_slab.slab_kmesh = slab.constant, tuple(int(n) for n in kmesh)
    coulG_slab.slab_lattice = np.array(cell.lattice_vectors())
    coulG_slab.exchange = exchange
    return coulG_slab


def refuse_other_cell(coulG_fn, cell, kpts):
    """Refuses a kernel of `make_coulG_slab` that was made for another k-mesh or another lattice than these, the
    height of the cell included, or a slab too thick for it. Its value at zero momentum, and the constant in every
    occupied level, would be those of the other. No-op for any other kernel."""
    held = getattr(coulG_fn, 'slab_constant', None)
    if held is None:
        return
    kmesh, a = points_per_axis(cell, kpts), cell.lattice_vectors()
    if coulG_fn.slab_kmesh != kmesh or not np.allclose(coulG_fn.slab_lattice, a, rtol=1e-8, atol=1e-6):
        (made, its), (here, own) = (
            ('x'.join(str(n) for n in mesh), ' x '.join(f'{x:.2f}' for x in np.linalg.norm(vectors, axis=1)))
            for mesh, vectors in ((coulG_fn.slab_kmesh, coulG_fn.slab_lattice), (kmesh, a)))
        raise ValueError(f"the Coulomb kernel of the slab was made for a {made} k-mesh and a cell of {its} bohr; here are "
                         f"{here} k-points and a cell of {own} bohr. A kernel belongs to one mesh and one cell, its height "
                         f"included. Make it with make_coulG_slab(cell, {list(kmesh)}).")
    _refuse_thick_slab(cell)


class SlabHeadLimit:
    """What the screened interaction of a slab with a gap lacks at zero momentum transfer, h
    of equation (3) of the module docstring, from its values at the small transfers of the mesh.

    a(q) = a_0 + sum_m a_m n.E_m.n + b |q|^2, n = q/|q|, is fitted at each frequency, E_m
    the traceless symmetric tensors in the plane that the crystal leaves unchanged: none with
    an axis of order three or more (`pbc_head_limit.fit_weights`, `shells` as there). The
    inverse dielectric function itself is linear in |q| in two dimensions, and no such fit
    would do for it. The term b enters h only at the order that is left out.

    Coefficients of a, here and below: (1 + m, ...), a_0 and the a_m (bohr).

    qvec, used: the image of each transfer that its values are taken at, and the transfers that
    have a weight in the fit. coulomb[q]: F(q)/A, the interaction of the plane wave."""

    def __init__(self, cell, kpts, shells, env=None):
        if len(kpts) < 2:
            raise ValueError('the q -> 0 head is extrapolated from nonzero transfers; one k-point has none')
        kmesh = points_per_axis(cell, kpts)
        self.slab = SlabInteraction(cell, kmesh, env)
        rotations = crystal_rotations(cell)
        self.qvec = minimal_transfers(cell, kpts, rotations)
        self.tensors = in_plane_tensors(rotations)
        self.weights = fit_weights(self.qvec, shells, self.tensors)
        self.used = np.flatnonzero(np.abs(self.weights).sum(axis=0) > 1e-12)
        self.qnorm = np.linalg.norm(self.qvec, axis=1)
        self.coulomb = {q: self.slab.head(self.qnorm[q]) / inplane_cell_area(cell) for q in self.used}
        points, self.w = zero_momentum_points(cell, kmesh)
        self.k = np.linalg.norm(points, axis=1)
        n = points / self.k[:, None]
        self.directions = np.concatenate([np.ones((1, len(n))), np.einsum('ki,mij,kj->mk', n, self.tensors[:, :2, :2], n)])

    def share(self, q, change):
        """The part of transfer q in the coefficients of a, from change = eps^-1_00(q) - 1, F
        times the full response <1|P + P W P|1>, at any frequencies."""
        length = -change / (1.0 + change) / (self.slab.head(self.qnorm[q]) * self.qnorm[q] ** 2)
        return np.multiply.outer(self.weights[:, q], length)

    def head(self, a):
        """h (Ha) at the frequencies of the coefficients a (1 + m, n). a is positive along every direction and at every
        imaginary frequency; a negative one, which would put a pole into the average, is refused as in `static`, and
        one within rounding of the largest a_0 counts as zero."""
        a = np.asarray(a, dtype=float)
        least = self._least(a)
        if not np.all(least >= -1e-10 * np.abs(a[0]).max()):
            self._refuse_mesh(least.min())
        F = self.slab.head(self.k)[:, None]
        x = F * self.k[:, None] ** 2 * np.maximum(self.directions.T @ a, 0.0)
        return self.w @ (-F * x / (1.0 + x)) / self.slab.size

    def static(self, a):
        """(eps^-1, h) at zero frequency from the coefficients a (1 + m,): 1 + h over the constant of
        the bare interaction, between 0 and 1, and h (Ha). Refused where the layer has no
        positive polarizability along some direction: the transfers are too long for the fit."""
        a = np.asarray(a, dtype=float)[:, None]
        least = self._least(a)[0]
        if not least > 0.0:
            self._refuse_mesh(least)
        h = float(self.head(a)[0])
        return 1.0 + h / self.slab.constant, h

    def _least(self, a):
        """The smallest a over the directions at each frequency, (n,)."""
        return a[0] + np.linalg.eigvalsh(np.tensordot(a[1:], self.tensors[:, :2, :2], axes=(0, 0)))[:, 0]

    @staticmethod
    def _refuse_mesh(least):
        raise RuntimeError(f'the polarizability of the slab extrapolated to q -> 0 is {least:.4g} bohr along one direction at '
                           'one frequency; the mesh is too coarse')


def in_plane_tensors(rotations):
    """(m, 3, 3) orthonormal basis of the traceless symmetric tensors in the plane that all of the
    Cartesian rotations, which leave the normal alone, do not change: two, one or none."""
    E = np.zeros((2, 3, 3))
    E[0, 0, 1] = E[0, 1, 0] = np.sqrt(0.5)
    E[1] = np.diag([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    average = np.einsum('aij,sik,bkl,sjl->ab', E, rotations, E, rotations, optimize=True) / len(rotations)
    value, vec = np.linalg.eigh(0.5 * (average + average.T))
    return np.einsum('am,aij->mij', vec[:, value > 0.5], E)
