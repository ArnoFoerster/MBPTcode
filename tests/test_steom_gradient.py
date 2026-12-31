"""The derivative of a STEOM singles root (`gradients.gwbse.steom_adjoint`).

Water cc-pVDZ, HF, RPA screening, TDA, dense bosons, on the method's smooth
window (`SmoothWindow()`), on one with a buffer of 0.3 Ha, whose edge holds
HOMO-2, HOMO-1 and LUMO+1 (the only one here with a sizeable weight slope), and
on the index window HOMO-2..LUMO+2 (weights 0 and 1, mu at the extreme window
energies):
- model level, at fixed integrals: d omega along one random direction of
  each input block (F oo and vv, the couplings W, Omega, eps (with the
  weights' slope), (ia|jb), (ij|ab)) from `steom_backward` equals the
  central difference (Richardson, 8e-3 and 4e-3) to 1e-7 relative, for the
  singlet and the triplet; the Bloch multipliers solve their equations to
  1e-12;
- projected bosons (grid subspace, ratio 5): the N^4 reverse gives the dense
  reverse's F, eps, Omega and weight (times its slope) adjoints on the same
  bosons to 1e-14, and its
  rho-bar is sqrt(2) B . W-bar; along random directions of rho and of B it
  equals the central difference to 1e-7 relative;
- nuclear: two components of d omega_S1 / dR through the dense chain
  (`STEOMSurface.excitation_gradient`, smooth window) equal the central
  difference of `excitation` (Richardson, 1e-3 and 5e-4 bohr) to 1e-8
  Ha/bohr.

Run: python tests/test_steom_gradient.py
"""
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse import steom_adjoint as sa
from src.gradients.gwbse import steom_projected_adjoint as spa
from src.SingleReference.LinearResponse.space_time_subspace import subspace_solution
from src.SingleReference.GW import steom_singles as ss
from src.SingleReference.GW import steom_window as sw
from src.SingleReference.GW.quasi_boson import QPqb
from tests.molecules import WATER

NOCC = 5
P = np.arange(NOCC - 3, NOCC + 3)
WINDOWS = {'smooth': sw.SmoothWindow(), 'edge': sw.SmoothWindow(buffer=0.3), 'index': P}


@pytest.fixture(scope='module')
def inputs():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-12)
    B = get_density_fitting_coefficients(mol, mf)
    eri = np.einsum('Kpq,Krs->pqrs', B, B, optimize=True)
    qp = QPqb(mf.mo_energy, eri, NOCC, screening='rpa')
    o, v = slice(0, NOCC), slice(NOCC, None)
    spec = subspace_solution(mol, mf.mo_coeff, mf.mo_energy, NOCC, B, None,
                             Numerics(isdf={'level': 'G2', 'subspace': {'ratio': 5.0}}))
    return dict(B=B, rho=spec.hartree @ (spec.xi + spec.eta), Om_sub=np.asarray(spec.omega),
                F=sw.static_fock(mf, mol), W=qp.Wnu, Om=qp.omega, eps=np.asarray(mf.mo_energy),
                Vovov=eri[o, v, o, v], Voovv=eri[o, o, v, v])


def omega(x, spin, window):
    bos = sw.ProjectedBosons(x['eps'], NOCC, x['F'], x['Om'], wnu=x['W'])
    line = sw.line_hamiltonian(bos, window)
    w, l, r = sa.singles_root(ss.singles_matrix(line, x['Vovov'], x['Voovv'], spin), 0)
    return w, line, l, r


def directions(x, rng):
    """One random direction per input block, each a dict of the inputs it moves."""
    n, nb = x['W'].shape[1], x['Om'].size
    F = np.zeros_like(x['F'])
    F[:NOCC, :NOCC] = rng.standard_normal((NOCC, NOCC))
    F[NOCC:, NOCC:] = rng.standard_normal((n - NOCC,) * 2)
    W = rng.standard_normal(x['W'].shape)
    W = 0.5 * (W + W.transpose(1, 0, 2))
    Vo = rng.standard_normal(x['Vovov'].shape)
    Vo = 0.5 * (Vo + Vo.transpose(2, 3, 0, 1))
    return {'F': {'F': 1e-2 * F}, 'W': {'W': 1e-2 * W}, 'Om': {'Om': 1e-2 * rng.random(nb)},
            'eps': {'eps': 1e-2 * rng.standard_normal(n)},
            'Vovov': {'Vovov': 1e-2 * Vo}, 'Voovv': {'Voovv': 1e-2 * rng.standard_normal(x['Voovv'].shape)}}


def contract(adj, block, dx):
    if block == 'F':
        return np.sum(adj['Fbar'] * dx['F'])
    if block == 'W':
        iu = np.triu_indices(dx['W'].shape[0])
        return np.sum(adj['Wbar'][iu] * dx['W'][iu])
    if block == 'Om':
        return adj['Ombar'] @ dx['Om']
    if block == 'eps':
        return adj['epsbar'] @ dx['eps']
    return np.sum(adj[block + '_bar'] * dx[block])


@pytest.mark.parametrize('window', list(WINDOWS))
@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_model_level_adjoints(inputs, spin, window):
    name, window = window, WINDOWS[window]
    _, line, l, r = omega(inputs, spin, window)
    if name == 'edge':
        assert np.count_nonzero(np.abs(line.slopes) > 1.0) >= 2
    adj = sa.steom_backward(line, l, r, spin)
    assert adj['adj_residual'] < 1e-12
    # The difference's error here is rounding, about 1e-14 / h: the largest miss
    # over all blocks, spins and windows is 1.8e-12 with a larger step of 8e-3,
    # 3.3e-12 with 4e-3, 1.7e-11 with 1e-3 and 4.3e-11 with 2.5e-4, against a
    # bar of 1e-11 for the smallest derivatives.
    for block, dx in directions(inputs, np.random.default_rng(7)).items():
        def at(t):
            return omega({k: (inputs[k] + t * dx[k] if k in dx else inputs[k]) for k in inputs},
                         spin, window)[0]
        d = {h: (at(h) - at(-h)) / (2 * h) for h in (8e-3, 4e-3)}
        fd = (4 * d[4e-3] - d[8e-3]) / 3
        an = contract(adj, block, dx)
        assert abs(an - fd) <= 1e-7 * max(abs(fd), 1e-4), (block, an, fd)


def projected(x, rho, B, spin, window):
    bos = sw.ProjectedBosons(x['eps'], NOCC, x['F'], x['Om_sub'], rho=rho, coeff_df=B)
    line = sw.line_hamiltonian(bos, window)
    o, v = slice(0, NOCC), slice(NOCC, None)
    A = ss.singles_matrix(line, np.einsum('Kia,Kjb->iajb', B[:, o, v], B[:, o, v]),
                          np.einsum('Kij,Kab->ijab', B[:, o, o], B[:, v, v]), spin)
    return sa.singles_root(A, 0), line


@pytest.mark.parametrize('window', list(WINDOWS))
@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_projected_reverse(inputs, spin, window):
    x = inputs
    window = WINDOWS[window]
    (w, l, r), line = projected(x, x['rho'], x['B'], spin, window)
    ap = spa.steom_backward_projected(line, l, r, spin)
    bos = line.bosons
    explicit = sw.ProjectedBosons(bos.eps, NOCC, bos.F, bos.omega, wnu=bos.couplings(np.arange(bos.norb)))
    ad = sa.steom_backward(replace(line, bosons=explicit), l, r, spin)
    for k in ('Fbar', 'epsbar', 'Ombar'):
        assert np.abs(ap[k] - ad[k]).max() < 1e-14
    # the weights' adjoint where it reaches eps (the projected reverse forms it
    # only on the orbitals of nonzero weight)
    assert np.abs((ap['wbar'] - ad['wbar']) * line.slopes).max() < 1e-14
    iu = np.triu_indices(bos.norb)
    assert np.abs(ap['rhobar'] - np.sqrt(2.0) * x['B'][:, iu[0], iu[1]] @ ad['Wbar'][iu]).max() < 1e-14
    rng = np.random.default_rng(3)
    drho = 1e-2 * rng.standard_normal(x['rho'].shape)
    dB = 1e-2 * rng.standard_normal(x['B'].shape)
    dB = dB + dB.transpose(0, 2, 1)
    for an, at in ((np.sum(ap['rhobar'] * drho), lambda t: projected(x, x['rho'] + t * drho, x['B'], spin, window)[0][0]),
                   (np.sum(ap['Bbar'] * dB), lambda t: projected(x, x['rho'], x['B'] + t * dB, spin, window)[0][0])):
        d = {h: (at(h) - at(-h)) / (2 * h) for h in (1e-3, 5e-4)}
        fd = (4 * d[5e-4] - d[1e-3]) / 3
        assert abs(an - fd) <= 1e-7 * max(abs(fd), 1e-4), (an, fd)


def test_nuclear_gradient(inputs):
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0, symmetry=False)
    surf = sa.STEOMSurface(mol, 'singlet')
    g, w, diag = surf.excitation_gradient(mol)
    assert diag['stationarity'] < 1e-9
    c0 = mol.atom_coords()
    for atom, xyz in ((0, 2), (1, 1)):
        def at(s):
            c = c0.copy()
            c[atom, xyz] += s
            m = mol.copy()
            m.set_geom_(c, unit='Bohr')
            return surf.excitation(m)
        d = {h: (at(h) - at(-h)) / (2 * h) for h in (1e-3, 5e-4)}
        fd = (4 * d[5e-4] - d[1e-3]) / 3
        assert abs(g[atom, xyz] - fd) < 1e-8, (atom, xyz, g[atom, xyz], fd)


@pytest.mark.parametrize('setting', [{'continued_points': 16},
                                     {'exact_poles': True}],
                         ids=lambda s: next(iter(s)))
@pytest.mark.parametrize('surface', [sa.STEOMSurface, spa.STEOMProjectedSurface])
def test_a_self_energy_of_the_gw_bse_surfaces_is_refused(surface, setting):
    """Before any mean field: the factory is never called."""
    def scf_factory(mol):
        raise AssertionError('a mean field was asked for')

    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match=f'{surface.__name__} does not read.*'
                                         f'{next(iter(setting))}'):
        surface(mol, scf=scf_factory, numerics=Numerics(qp=setting))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
