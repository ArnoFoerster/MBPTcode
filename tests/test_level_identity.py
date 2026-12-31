"""Which orbital's level a quasiparticle surface stands on where orbitals change
their order, on water/cc-pVDZ Hartree-Fock with an explicit set of HOMO and LUMO
and crossings planted by swapping orbital columns:

  * a tracked surface of an orbital outside the set keeps its level where the
    orbital swaps its place with another of the same unit, and past a refreeze;
  * a level that passes, after an accepted step, to an orbital never solved
    before is solved also where other orbitals hold each other's slot;
  * a level carried over to a rebuilt surface is read on the orbitals of the
    mean field the first evaluation stands on (water/STO-3G, a model block).

Run: python -m pytest -q tests/test_level_identity.py
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.gradients.evaluation import geometry_hash
from src.gradients.gwbse.conventions import FrozenConventions
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.qp_set import QPHamiltonian
from src.gradients.gwbse.rpa_bse_surface import MeanFieldQPSurface
from src.gradients.rpa.chain_settings import with_setting
from tests.isdf_test_grid import g1_numerics
from tests.molecules import WATER_ROUNDED, WATER_ROUNDED_LOW


def factory(mol):
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    return mf


def water():
    return gto.M(atom=WATER_ROUNDED_LOW, basis='cc-pvdz', verbose=0)


def moved(mol, scale=1.0):
    out = mol.copy()
    out.set_geom_(mol.atom_coords() + scale * np.array(
        [[0, 0, 0.02], [0, 0.01, 0], [0, 0, 0]]), unit='Bohr')
    out.build(False, False)
    return out


def swapped(mf, *pairs):
    """`mf` with the orbitals of each pair under each other's index."""
    order = np.arange(mf.mo_energy.size)
    for p, q in pairs:
        order[[p, q]] = order[[q, p]]
    out = mf.copy()
    out.mo_coeff, out.mo_energy = mf.mo_coeff[:, order], mf.mo_energy[order]
    return out


def frontier_set(mol):
    nocc = mol.nelectron // 2
    return with_setting(g1_numerics(mol), 'qp.window', (nocc - 1, nocc))


def unit_of(chain, slot):
    return next(u for u in chain.conventions.units() if slot in u.slots)


def test_a_tracked_surface_keeps_its_orbital_inside_one_unit():
    mol = water()
    nocc = mol.nelectron // 2
    p, q = nocc + 1, nocc + 2

    def surface(orbital, **kw):
        out = MeanFieldQPSurface(mol, factory, state=orbital - (nocc - 1),
                                 numerics=frontier_set(mol), **kw)
        out.total_energy(mol)
        return out
    plain, other = surface(p), surface(q)
    assert unit_of(plain.excited, p) == unit_of(plain.excited, q)
    there = moved(mol)
    mf = factory(there)
    right = plain.total_energy(there, mf)
    apart = abs(other.total_energy(there, mf) - right)
    assert apart > 1e-2
    tracked = surface(p, track=True)
    got = tracked.total_energy(there, swapped(mf, (p, q)))
    print(f'\noff by {got - right:.1e} Ha, the levels are {apart:.3f} Ha apart')
    assert tracked.follow_log[-1]['orbital'] == q
    assert abs(got - right) < 1e-3 * apart
    # the rebuilt surface stands on quadratures and fits of its own
    again = tracked.refreeze(there).total_energy(there)
    print(f'after the refreeze off by {again - right:.1e} Ha')
    assert abs(again - right) < 0.1 * apart


def test_a_level_passes_to_an_unsolved_orbital_after_a_step():
    mol = water()
    nocc = mol.nelectron // 2
    p, q = nocc + 1, nocc + 2
    offset, below = p - (nocc - 1), (nocc - 2, nocc - 1)

    def walked(*planted):
        """The level of p at the second geometry of a walk whose first step
        was accepted where HOMO-1 and HOMO hold each other's index."""
        chain = ExcitedStateChain(mol, factory, mf=factory(mol),
                                  numerics=frontier_set(mol))
        chain.quasiparticle(offset)
        first, second = moved(mol), moved(mol, 2.0)
        chain.quasiparticle(offset, first, swapped(factory(first), below))
        chain.commit(first)
        assert chain.conventions.commits == 1
        mf = swapped(factory(second), below, *planted)
        assert chain.resolve_at(second, mf).perm is not None
        assert q not in chain.conventions.qp_seeds
        return chain.quasiparticle(offset, second, mf), mf
    right, mf = walked()
    got, _ = walked((p, q))
    print(f'\noff by {got - right:.1e} Ha')
    assert abs(got - right) < 1e-3 * abs(mf.mo_energy[q] - mf.mo_energy[p])


def test_a_carried_level_is_read_on_the_mean_field_evaluated():
    mol = gto.M(atom=WATER_ROUNDED, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    mo = mf.mo_coeff.copy()
    n, coupling = mo.shape[1], 0.01
    # two orbitals at one energy, coupled: levels (1, +-1) / sqrt(2)
    eps = np.array([-20.0, -1.2, -0.6, -0.5, -0.4, 0.3, 0.3])

    def hamiltonian(sign):
        h = np.zeros((n, n))
        h[5, 6] = h[6, 5] = sign * coupling
        return QPHamiltonian(h, [(0, 1, 5, 6)], [])
    members, value, v = hamiltonian(1.0).level(5, eps, 5)
    vector = np.zeros(n)
    vector[members] = v
    held = FrozenConventions(key_mol=mol, key_mo=mo.copy(), nocc=5)
    held.set_up(level_reference={5: {
        'vector': vector, 'chosen_at': geometry_hash(mol), 'carried': True}})
    # the same mean field with the other sign on orbital 6
    other = scf.RHF(mol).run()
    other.mo_coeff = mo * np.array([1, 1, 1, 1, 1, 1, -1.0])
    held.at(mol, other)
    here = held.level_vector(5, mol, other.mo_coeff)
    (_, got, _), _ = hamiltonian(-1.0).level_like(5, eps, 5, here)
    assert np.abs(other.mo_coeff @ here - mo @ vector).max() < 1e-8
    assert got == pytest.approx(value, abs=1e-10)
