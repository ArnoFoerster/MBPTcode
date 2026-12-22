"""`low_modes` and `hybrid_hessian`: the soft end of a Hessian from products
with a few directions.

On a spring model of formaldehyde's size and larger, with a cheap Hessian off
by ten percent, the converged modes are the full diagonalization's with fewer
products than coordinates; the hybrid is exact on the soft modes it was given
and is the whole Hessian where it was given all. On water the dRPA ground
state's soft mode comes out of its own `hessian_vectors`, the mean field's
Hessian the cheap one.
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import HARTREE_TO_CM
from src.Base.numerics.numerics import Numerics
from src.gradients.mean_field_surface import MeanFieldSurface
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.properties.hessian import surface_hessian
from src.properties.low_modes import (LowModesNotConverged, hybrid_hessian,
                                      low_modes)
from src.properties.optimize import cartesian_hessian
from src.properties.vibronic import normal_modes
from tests.test_df_drpa_hessian import RI
from tests.test_drpa_hessian import kohn_sham, water


def springs(mol, scale=0.0):
    """(3N, 3N): a spring between every pair of atoms, its constant falling
    as exp(-d) and changed at random by the relative `scale`."""
    rng = np.random.default_rng(7)
    x = mol.atom_coords()
    n = len(x)
    h = np.zeros((n, 3, n, 3))
    for a in range(n):
        for b in range(a):
            d = x[a] - x[b]
            r = np.linalg.norm(d)
            k = np.exp(-r) * (1 + scale * rng.normal()) * np.outer(d, d) / r**2
            h[a, :, a] += k
            h[b, :, b] += k
            h[a, :, b] -= k
            h[b, :, a] -= k
    return h.reshape(3 * n, 3 * n)


@pytest.fixture(scope='module')
def model():
    rng = np.random.default_rng(3)
    grid = np.array([[i, j, k] for i in range(4) for j in range(2)
                     for k in range(2)], float)
    x = 2.4 * grid + 0.3 * rng.normal(size=grid.shape)
    mol = gto.M(atom=[('C' if i % 3 else 'N', p) for i, p in enumerate(x)],
                unit='Bohr', basis='sto-3g', verbose=0, spin=None)
    return mol, springs(mol), springs(mol, 0.1)


def test_soft_modes_with_few_products(model):
    mol, exact, cheap = model
    info = {}
    omega, modes, _ = low_modes(lambda v: exact @ v, mol, cheap, 4, info=info)
    full, vectors, _, _ = normal_modes(None, mol, hess=exact)
    error = np.abs(omega - full[:4]).max() * HARTREE_TO_CM
    print(f'\n4 modes of {len(full)}: {info["directions"]} directions, '
          f'{info["iterations"]} iterations, error {error:.1e} cm^-1')
    assert error < 0.1
    assert np.abs(np.abs(np.diag(vectors[:, :4].T @ modes)) - 1).max() < 1e-3
    assert info['directions'] < len(full)
    with pytest.warns(LowModesNotConverged):
        low_modes(lambda v: exact @ v, mol, cheap, 4, maxiter=1)


def test_the_hybrid_is_exact_on_its_soft_modes(model):
    mol, exact, cheap = model
    _, modes, masses, _ = normal_modes(None, mol, hess=cheap)
    directions = modes[:, :5] / np.repeat(masses, 3)[:, None] ** 0.5
    h = cartesian_hessian(hybrid_hessian(lambda v: exact @ v, mol, cheap, 5),
                          mol.natm)
    assert np.abs(h - h.T).max() < 1e-14
    assert np.abs(h @ directions - exact @ directions).max() < 1e-14
    whole = hybrid_hessian(lambda v: exact @ v, mol, cheap, modes.shape[1])
    assert np.abs(normal_modes(None, mol, hess=whole)[0]
                  - normal_modes(None, mol, hess=exact)[0]).max() < 1e-10
    with pytest.raises(ValueError, match='vibrational modes'):
        hybrid_hessian(lambda v: exact @ v, mol, cheap, 0)


def test_on_the_drpa_ground_state():
    mol, factory = water(), kohn_sham('pbe0', fitted=True)
    chain = DFRPAGroundStateChain(mol, factory,
                                  numerics=Numerics(isdf={'auxbasis': RI}))
    cheap = surface_hessian(MeanFieldSurface(mol, factory, numerics=Numerics()),
                            mol, route='analytic')
    full = normal_modes(None, mol, hess=surface_hessian(
        chain, mol, route='analytic'))[0]

    def products(v):
        return chain.hessian_vectors(v, mol)[0]
    omega = low_modes(products, mol, cheap, 1)[0]
    assert abs(omega[0] - full[0]) * HARTREE_TO_CM < 0.1
    hybrid = normal_modes(None, mol, hess=hybrid_hessian(
        products, mol, cheap, 3))[0]
    assert np.abs(hybrid - full).max() * HARTREE_TO_CM < 1e-2
