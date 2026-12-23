"""`low_modes` and `hybrid_hessian`: the soft end of a Hessian from products
with a few directions.

Where symmetry keeps the softest mode uncoupled from the cheap Hessian's
softest ones (ethylene's torsion) it is found all the same.

On a spring model of formaldehyde's size and larger, with a cheap Hessian off
by ten percent, the converged modes are the full diagonalization's with fewer
products than coordinates; the hybrid is exact on the soft modes it was given
and is the whole Hessian where it was given all. On formaldehyde the dRPA
ground state's soft modes come out of its own `hessian_vectors`, the mean
field's Hessian the cheap one, in fewer directions than it has modes.
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import HARTREE_TO_CM
from src.Base.numerics.numerics import Numerics
from src.gradients.mean_field_surface import MeanFieldSurface
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.properties.hessian import surface_hessian
from src.properties.low_modes import (LowModesNotConverged, hybrid_hessian,
                                      low_modes,
                                      species_leads)
from src.properties.optimize import cartesian_hessian
from src.properties.vibronic import normal_modes
from tests.test_df_drpa_hessian import RI
from tests.test_drpa_hessian import kohn_sham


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


ETHYLENE = ('C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; '
            'H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321')


def test_the_softest_mode_of_a_species_the_start_lacks():
    """The exact Hessian is the cheap one with one mode beyond the n + 2
    softest made imaginary, as a planar molecule's torsion is in a pi-pi*
    state: no residual leads there."""
    mol = gto.M(atom=ETHYLENE, basis='sto-3g', verbose=0)
    cheap = scf.RHF(mol).run(conv_tol=1e-11).Hessian().kernel()
    omega, modes, masses, h = normal_modes(None, mol, hess=cheap)
    n, k = 1, 3
    v = np.repeat(masses, 3) ** 0.5 * modes[:, k]
    exact = h - 2.0 * omega[k] ** 2 * np.outer(v, v)
    full = normal_modes(None, mol, hess=exact)[0]
    assert full[0] < 0.0
    info = {}
    got = low_modes(lambda x: exact @ x, mol, cheap, n, info=info)[0]
    print(f'\nethylene: {info["directions"]} directions of {len(full)}')
    assert abs(got[0] - full[0]) * HARTREE_TO_CM < 0.1
    assert info['directions'] < len(full)


def another_field(mol, modes, masses):
    """The matrix over `modes` of springs falling as d^-5, along and across
    every pair of atoms: a second force field of the molecule's symmetry."""
    x, n = mol.atom_coords(), mol.natm
    h = np.zeros((n, 3, n, 3))
    for a in range(n):
        for b in range(a):
            d = x[a] - x[b]
            r = np.linalg.norm(d)
            k = r ** -5 * (np.outer(d, d) / r ** 2 + 0.2 * np.eye(3))
            h[a, :, a] += k
            h[b, :, b] += k
            h[a, :, b] -= k
            h[b, :, a] -= k
    weighted = modes / np.repeat(masses, 3)[:, None] ** 0.5
    out = weighted.T @ h.reshape(3 * n, 3 * n) @ weighted
    return out / np.abs(out).max()


def reached(block, leads):
    """How many modes products with `block` reach from `leads`."""
    for _ in range(len(block)):
        u, s, _ = np.linalg.svd(np.hstack([leads, block @ leads]),
                                full_matrices=False)
        leads = u[:, s > 1e-8]
    return leads.shape[1]


def test_a_mode_behind_its_species_softest_one():
    """The exact Hessian couples the mode a species is started on to a
    higher one of the species that has turned imaginary."""
    mol = gto.M(atom=ETHYLENE, basis='sto-3g', verbose=0)
    cheap = scf.RHF(mol).run(conv_tol=1e-11).Hessian().kernel()
    omega, modes, masses, h = normal_modes(None, mol, hess=cheap)
    n = 1
    same = np.abs(another_field(mol, modes, masses)) > 1e-3
    lead = next(k for k in range(n + 2, len(omega))
                if not same[k, :k].any() and same[k, k + 1:].any())
    mate = lead + 1 + int(np.argmax(same[lead, lead + 1:]))
    p, q = (np.repeat(masses, 3) ** 0.5 * modes[:, k] for k in (lead, mate))
    a = omega[lead] ** 2
    exact = (h + 0.3 * a * (np.outer(p, q) + np.outer(q, p))
             - (omega[mate] ** 2 + 0.05 * a) * np.outer(q, q))
    full = normal_modes(None, mol, hess=exact)[0]
    assert full[0] < 0.0
    got = low_modes(lambda x: exact @ x, mol, cheap, n)[0]
    assert abs(got[0] - full[0]) * HARTREE_TO_CM < 0.1


def test_species_leads_reach_every_mode():
    """The vibrations of ethylene fall into seven species, benzene's into ten
    with pairs among them: from the leads alone, products of another field of
    the same symmetry reach every mode. So they do where noise has mixed two
    modes of different species that lie at one frequency."""
    t = np.arange(6) * np.pi / 3
    benzene = [(z, (r * np.cos(a), r * np.sin(a), 0.0))
               for z, r in (('C', 1.39), ('H', 2.47)) for a in t]
    for atom, count in ((ETHYLENE, 7), (benzene, 10)):
        mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
        # modes of neither field: a field leaves its own modes uncoupled
        hess = scf.RHF(mol).run(conv_tol=1e-11).Hessian().kernel()
        omega, modes, masses, _ = normal_modes(None, mol, hess=hess)
        curvature = omega * np.abs(omega)
        leads = species_leads(mol, modes, masses, curvature)
        found = reached(another_field(mol, modes, masses), leads)
        print(f'\n{leads.shape[1]} leads reach {found} of {len(omega)} modes')
        assert found == len(omega)
        # one of every species, more where modes far apart hardly couple
        assert count <= leads.shape[1] < len(omega)
        if atom is benzene:
            continue
        same = np.abs(another_field(mol, modes, masses)) > 1e-3
        for k in range(len(omega) - 1):
            if same[k, k + 1]:
                continue
            mixed, near = modes.copy(), curvature.copy()
            near[k + 1] = near[k] * (1 + 1e-5)
            c, s = np.cos(0.05), np.sin(0.05)
            mixed[:, k] = c * modes[:, k] + s * modes[:, k + 1]
            mixed[:, k + 1] = c * modes[:, k + 1] - s * modes[:, k]
            leads = species_leads(mol, mixed, masses, near)
            assert reached(another_field(mol, mixed, masses),
                           leads) == len(omega)
            assert count <= leads.shape[1] < len(omega)


def test_on_the_drpa_ground_state():
    mol = gto.M(atom='O 0 0 1.205; C 0 0 0; H 0 0.94 -0.587; H 0 -0.94 -0.587',
                basis='6-31g', verbose=0)
    factory = kohn_sham('pbe0', fitted=True)
    chain = DFRPAGroundStateChain(mol, factory,
                                  numerics=Numerics(isdf={'auxbasis': RI}))
    cheap = surface_hessian(MeanFieldSurface(mol, factory, numerics=Numerics()),
                            mol, route='analytic')
    full = normal_modes(None, mol, hess=surface_hessian(
        chain, mol, route='analytic'))[0]

    def products(v):
        return chain.hessian_vectors(v, mol)[0]
    info = {}
    omega = low_modes(products, mol, cheap, 1, info=info)[0]
    assert info['directions'] < len(full)
    assert abs(omega[0] - full[0]) * HARTREE_TO_CM < 0.1

    # four of the six modes exact, the two CH stretches the cheap ones
    def miss(hess):
        found = normal_modes(None, mol, hess=hess)[0]
        return np.abs(found - full)[:4].max() * HARTREE_TO_CM
    hybrid, plain = miss(hybrid_hessian(products, mol, cheap, 4)), miss(cheap)
    print(f'\nformaldehyde: softest mode in {info["directions"]} directions of '
          f'{len(full)}; four softest off by {hybrid:.2f} cm^-1 with the '
          f'hybrid, {plain:.2f} with the cheap Hessian')
    assert hybrid < 0.1 * plain
