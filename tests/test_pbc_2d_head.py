"""The 2D head, as an alternative to damping on a slab.

pyscf's `dimension=2` kernel puts `coulG[G=0] = -pi L_z^2 / 2`, the only
negative entry in the whole kernel, and that single value is what makes the
RI-V metric indefinite -- which is the entire reason the AUTO spherical damped
kernel was adopted for slabs.

THAT VALUE IS A DISCARDED DIVERGENCE, NOT THE KERNEL. The Sundararaman-Arias
form has two different G -> 0 limits (+pi L^2/2 along G_z, and
2 pi L/q - pi L^2/2 along G_par); pyscf takes the G_par branch and keeps only
its finite part. The dropped `L * (2 pi / q)` is the 2D head,
which is integrable, so it can be put back.

WHY IT MATTERS: the damped kernel's real-space support must fit inside half the
cell height, so refining the in-plane k-mesh forces a taller vacuum. MoS2 needs
24.6 A of cell height at 12x12 and 61.6 A at 30x30 (this repo's `nyquist_params`
and `damping_support`). The z FFT mesh grows with L_z at fixed cutoff, so every
grid-touching step (the ISDF fit, `coulomb_matrix_q`) then goes as N_k^3 in-plane
instead of N_k^2. With the head in the kernel (`pbc_slab_limit`, whose numbers
`test_pbc_slab_limit` checks) there is no such coupling.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import lib
from pyscf.pbc import gto, tools
from pyscf.pbc.df import ft_ao

from src.SingleReference.Periodic.pbc_rpa import (coulomb_metric_inv_sqrt,
                                                  make_auxcell)
from src.SingleReference.Periodic.pbc_rpa_damping import (damping_support,
                                                          nyquist_params)
from src.SingleReference.Periodic.pbc_slab_limit import make_coulG_slab
from src.SingleReference.Periodic.pbc_smallq import sa_head_normalization


def _slab(a_ang=4.0, Lz=16.0, mesh=(13, 13, 48)):
    cell = gto.Cell()
    cell.atom = 'H 0 0 -0.37; H 0 0 0.37'
    cell.a = np.diag([a_ang, a_ang, Lz])
    cell.basis, cell.pseudo = 'gth-dzvp', 'gth-pade'
    cell.dimension, cell.verbose = 2, 0
    cell.mesh = list(mesh)
    cell.build()
    return cell


def _metric(cell, coulG):
    """The RI-V Coulomb metric J this kernel produces."""
    Gv = cell.get_Gv(cell.mesh)
    _, _, kws = cell.get_Gv_weights(cell.mesh)
    aux = make_auxcell(cell)
    auxG = ft_ao.ft_ao(aux, Gv, kpt=np.zeros(3))
    vG = np.asarray(coulG) * np.asarray(kws)
    return lib.einsum('gP,gQ->PQ', auxG.conj() * vG[:, None], auxG)


# --- the premise ------------------------------------------------------------

def test_pyscf_2d_head_is_exactly_minus_pi_L2_over_2():
    """And it is the ONLY negative entry, which is what makes this fixable."""
    for Lz in (16.0, 24.0, 30.0):
        cell = _slab(Lz=Lz)
        L, finite = sa_head_normalization(cell)
        Gv = cell.get_Gv(cell.mesh)
        cg = tools.get_coulG(cell, k=np.zeros(3), mesh=cell.mesh, Gv=Gv)
        i0 = int(np.argmin(np.einsum('gx,gx->g', Gv, Gv)))
        assert cg[i0] == pytest.approx(finite, rel=1e-10), (Lz, cg[i0], finite)
        assert int((cg < 0).sum()) == 1, (Lz, int((cg < 0).sum()))


def test_the_normalization_carries_exactly_one_factor_of_L():
    """THE trap: the 3D-convention kernel takes L * (2 pi / q), not 2 pi / q.

    Derived rather than guessed, because a plausible wrong normalization here
    gives a plausible wrong head. The Sundararaman-Arias form along G_par is
    4 pi/q^2 [1 - exp(-q L/2)] = 2 pi L/q - pi L^2/2 + O(q), so subtracting the
    finite part and multiplying by q/(2 pi L) must tend to 1.
    """
    L = 45.35
    for q in (1e-3, 1e-4, 1e-5):
        v_sa = 4 * np.pi / q ** 2 * (1 - np.exp(-q * L / 2))
        ratio = (v_sa + np.pi * L ** 2 / 2) * q / (2 * np.pi * L)
        assert abs(ratio - 1.0) < 2e-4 * (q / 1e-4 + 1), (q, ratio)
    # and the tightest point is essentially exact
    q = 1e-5
    v_sa = 4 * np.pi / q ** 2 * (1 - np.exp(-q * L / 2))
    assert abs((v_sa + np.pi * L ** 2 / 2) * q / (2 * np.pi * L) - 1) < 1e-7


# --- the head ---------------------------------------------------------------

@pytest.mark.parametrize('height, kmesh', [(16.0, [4, 4, 1]), (24.0, [2, 2, 1]), (40.0, [2, 2, 1])])
def test_the_slab_kernel_makes_the_metric_positive_without_damping(height, kmesh):
    """Also on a coarse mesh in a tall cell, where the average of 2 pi/q over the first
    Brillouin-zone cell does not outweigh the finite part."""
    cell = _slab(Lz=height, mesh=(13, 13, int(3 * height)))
    Gv = cell.get_Gv(cell.mesh)
    bare = tools.get_coulG(cell, k=np.zeros(3), mesh=cell.mesh, Gv=Gv)
    with pytest.raises(ValueError, match='not positive definite'):
        coulomb_metric_inv_sqrt(_metric(cell, bare))
    v = make_coulG_slab(cell, kmesh)(cell, np.zeros(3), Gv)
    assert v.min() > 0.0, v.min()
    coulomb_metric_inv_sqrt(_metric(cell, v))              # must not raise


def test_damping_needs_more_vacuum_on_a_finer_mesh_and_the_slab_kernel_does_not():
    cell = _slab(Lz=24.0)
    needed = []
    for nk in (4, 6, 12, 18):
        r0, beta, _ = nyquist_params(cell, [nk, nk, 1])
        needed.append(2 * damping_support(r0, beta))
        make_coulG_slab(cell, [nk, nk, 1])                 # must not raise
    assert needed == sorted(needed) and needed[0] < needed[-1]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
