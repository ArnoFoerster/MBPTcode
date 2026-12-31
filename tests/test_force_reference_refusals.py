"""References a force would misread are refused before a number comes back, and two STEOM surfaces that differ are told
apart.

- The density-fitted correlation forces (MP2, ADC(2), CC2, CC3: `df_correlation_force.jk_fit`) refuse an open shell and
  a mean field wrapped in pyscf's PCM; a held external operator in the core Hamiltonian passes.
- The dRPA and GW-BSE surfaces, on the factor chains and on the dense route, refuse an open shell and fractional
  occupations, of their reference and of a mean field handed in later.
- `STEOMSurface`: the root and the window are part of its identity, a refreeze keeps both and hands the followed state
  on, it offers no analytic Hessian, and an attached environment that dresses the interaction is refused.
- The CC2 plug-in refuses the linear-response solvent arm when it is made.

Run: python tests/test_force_reference_refusals.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.environment_seam import attach_environment
from src.Base.numerics.numerics import Numerics
from src.gradients import df_correlation_force as dcf
from src.gradients.gwbse import steom_adjoint as sa
from src.gradients.gwbse import steom_projected_adjoint as spa
from src.gradients.gwbse.dense_surfaces import DenseRPASurface
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.surface import root_attribute
from src.photophysics.method_plugins import CC2Plugin
from src.SingleReference.GW import steom_window as sw
from tests.molecules import WATER

FIT = 'def2-universal-jkfit'


def water(spin=0, basis='sto-3g'):
    return gto.M(atom=WATER, basis=basis, spin=spin, verbose=0)


def restricted(mol):
    """RHF, or ROHF for an open shell: one set of orbitals either way."""
    return scf.RHF(mol).density_fit(auxbasis=FIT).run(conv_tol=1e-11, conv_tol_grad=1e-8)


@pytest.mark.parametrize('kind', [scf.ROHF, scf.UHF])
def test_correlation_force_refuses_an_open_shell(kind):
    mf = kind(water(spin=2)).density_fit(auxbasis=FIT)
    with pytest.raises(NotImplementedError, match='restricted-spin only|closed-shell aufbau'):
        dcf.jk_fit(mf)


def fractional(mf):
    """A copy of the closed-shell `mf` with a tenth of an electron pair above the gap."""
    out = mf.copy()
    occ = np.array(mf.mo_occ, float)
    homo = mf.mol.nelectron // 2 - 1
    occ[homo], occ[homo + 1] = 1.8, 0.2
    out.mo_occ = occ
    return out


def test_fractional_occupations_are_refused():
    """A spin-0 mean field, so the occupations alone decide."""
    mol = water(basis='cc-pvdz')
    good = restricted(mol)
    bad = fractional(good)
    with pytest.raises(NotImplementedError, match='2 occupations off'):
        dcf.jk_fit(bad)
    chain = RPAGroundStateChain(mol, restricted, numerics=Numerics(isdf={'level': 'G2'}), mf=good)
    dense = DenseRPASurface(mol, restricted)
    for surface in (chain, dense):
        with pytest.raises(NotImplementedError, match='2 occupations off'):
            surface.total_energy(mol, bad)
    with pytest.raises(NotImplementedError, match='2 occupations off'):
        RPAGroundStateChain(mol, restricted, numerics=Numerics(isdf={'level': 'G2'}), mf=bad)


@pytest.mark.parametrize('chain, entry', [
    (RPAGroundStateChain, 'correlation_gradient'), (ExcitedStateChain, 'excitation'),
    (ExcitedStateChain, 'total_energy'), (ExcitedStateChain, 'excitation_density')])
def test_a_chain_refuses_a_smeared_mean_field_handed_in(chain, entry):
    """Entries that measure the SCF's residual only, which a smeared SCF meets."""
    mol = water(basis='cc-pvdz')
    smeared = scf.addons.smearing(scf.RHF(mol).density_fit(auxbasis=FIT), sigma=0.05, method='fermi')
    smeared.run(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=200)
    built = chain(mol, restricted, numerics=Numerics(isdf={'level': 'G2'}, bse={'nroots': 3}))
    with pytest.raises(NotImplementedError, match='closed-shell aufbau'):
        getattr(built, entry)(mol, smeared)


def test_correlation_force_refuses_a_pcm_mean_field():
    mf = scf.RHF(water()).density_fit(auxbasis=FIT).PCM()
    with pytest.raises(ValueError, match='solvent loop'):
        dcf.jk_fit(mf)


def test_correlation_force_takes_a_held_operator():
    mol = water()
    mf = scf.RHF(mol).density_fit(auxbasis=FIT)
    h = mf.get_hcore() + 1e-3 * mol.intor('int1e_r')[2]
    mf.get_hcore = lambda *a, **k: h
    mf.kernel()
    assert dcf.jk_fit(mf) == FIT


@pytest.mark.parametrize('surface', [RPAGroundStateChain, DenseRPASurface])
def test_rpa_surfaces_refuse_an_open_shell(surface):
    # cc-pVDZ has an interpolation grid, which the chain asks for
    mol = water(spin=2, basis='cc-pvdz')
    with pytest.raises(NotImplementedError, match='closed-shell aufbau'):
        surface(mol, restricted, numerics=Numerics(isdf={'level': 'G2'})).total_energy(mol)


def test_steom_surfaces_are_told_apart():
    mol = water()
    first, second = (sa.STEOMSurface(mol, 'triplet', root=k, scf=restricted) for k in (0, 1))
    assert first.identity() != second.identity()
    narrow = sa.STEOMSurface(mol, 'triplet', root=1, scf=restricted, window=sw.SmoothWindow(buffer=0.3))
    assert narrow.identity() != second.identity()
    again = narrow.refreeze(mol)
    assert type(again) is sa.STEOMSurface
    assert again.identity() == narrow.identity()
    assert again.excitation(mol) == pytest.approx(narrow.excitation(mol), abs=1e-10)
    assert 'hessian' not in narrow.INGREDIENTS
    assert root_attribute(narrow) == 'root'


def test_a_refrozen_steom_surface_follows_the_same_state():
    mol = water()
    surface = sa.STEOMSurface(mol, scf=restricted, numerics=Numerics(bse={'track': 'overlap'}))
    surface.excitation(mol)
    surface.commit(mol)
    assert surface.following() is not None
    assert surface.refreeze(mol).following() is not None


class Dressing:
    """An environment that dresses the interaction."""
    screens = True


@pytest.mark.parametrize('surface', ['STEOMSurface', 'STEOMProjectedSurface'])
def test_steom_refuses_an_environment_that_dresses(surface):
    mf = attach_environment(restricted(water()), Dressing())
    with pytest.raises(ValueError, match=f'{surface} reads the bare interaction'):
        if surface == 'STEOMSurface':
            sa.STEOMSurface(water(), scf=restricted).excitation(mf.mol, mf)
        else:
            made = object.__new__(spa.STEOMProjectedSurface)
            made.mean_field = lambda mol, mf: (mol, mf)
            made.force(mf.mol, mf)


def test_cc2_refuses_the_linear_response_arm_when_made():
    options = dict(basis='sto-3g', auxbasis='cc-pvdz-ri', jk_auxbasis=FIT, frozen=1, numerics=Numerics())
    assert CC2Plugin(**options).solvent_arm == 'ss'
    with pytest.raises(ValueError, match='ss arm only'):
        CC2Plugin(solvent_arm='ss+lr', **options)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
