"""A full-basis run keeps one orbital count along a walk where an overlap
eigenvalue crosses the cut pyscf would take inside every SCF.

pyscf >= 2.13 drops the overlap eigenvectors below
`scf.hf.overlap_zero_eigenvalue_threshold` (1e-6) in every SCF, at that SCF's
own geometry; an eigenvalue crossing it along a walk changes the number of
orbitals, and the chain refused the second surface (2CzPN and TPAPh2CN
aug-cc-pVDZ died at their first S1 step). MBPTcode turns pyscf's cut off and
takes it itself, counted once at the run's input geometry
(`chain.span_choice`, {'by': 'mbpt'}; `test_overlap_cut_owned`), and every
geometry keeps the count, on the span the chain froze at its reference.

Pinned on water aug-cc-pVDZ (ISDF-K G3, LRC-wPBEh, gas, TDA BSE on the
admitted set), with the cut put at 2.73e-3, between the smallest overlap
eigenvalue at the input geometry (2.67e-3) and the one 0.05 Bohr along H y
(2.81e-3), where it crosses 0.0207 Bohr out:
  - the S1 chain at the input geometry keeps 40 of 41 orbitals, and so does
    every geometry across the crossing;
  - its S1 energy is smooth there: the central difference over +-1e-3 Bohr
    about the crossing is the analytic force within FD_TOL;
  - a chain on a factory that cuts its basis at every geometry by itself
    (pyscf >= 2.13's rule, emulated with the same cut on any pyscf) freezes
    its reference's span and solves every other geometry in it: no refusal,
    40 orbitals across the crossing, the S1 energy smooth there;
  - the record names who cut: the factory (its cut its own) or pyscf (at
    its threshold), and every held geometry carries its reference's;
  - a count whose smallest kept eigenvalue lies more than SPAN_COUNT_STRAIN
    under its cut is warned about and flagged, one within it is not;
  - on pyscf >= 2.13, with pyscf's own cut at the same value: an MBPTcode SCF
    in the full basis keeps every orbital (pyscf's cut is off), the run
    counts the cut itself, and the chain holds it across the crossing.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto
from pyscf.scf import hf as scf_hf

from pyscf import dft

from src.Base.factorization import isdf_jk
from src.Base.numerics.constants import (SCF_DIFFERENTIABLE_CONV_TOL,
                                         SCF_DIFFERENTIABLE_GRAD_TOL)
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.excited_state import ExcitedStateChain
from tests.isdf_test_grid import g1_numerics
from src.Base.numerics.constants import SPAN_COUNT_STRAIN
from src.gradients.gwbse.surface_factory import reference_mean_field
from src.gradients.surface import evaluate
from src.photophysics import chain
from tests.photophysics_cases import WATER_AUG, run_of

#: between water aug-cc-pVDZ's smallest overlap eigenvalue at the input
#: geometry and 0.05 Bohr along H y
CUT = 2.73e-3
#: (atom, axis) and the distance (Bohr) where the eigenvalue crosses CUT
ALONG = (1, 1)
CROSSING = 0.0207
FD_STEP = 1e-3
FD_TOL = 1e-6
#: the ISDF-K mean field's grid: water aug-cc-pVDZ has none at GH
G3 = ('--scf-grid', 'G3')
NEWER_PYSCF = hasattr(scf_hf, 'overlap_zero_eigenvalue_threshold')


def displaced(mol, s):
    m = mol.copy()
    coords = mol.atom_coords().copy()
    coords[ALONG] += s
    m.set_geom_(coords, unit='Bohr')
    m.build(False, False)
    return m


def run_of_mol():
    """Water aug-cc-pVDZ at the photophysics runs' input geometry."""
    return gto.M(atom=WATER_AUG[WATER_AUG.index('--atom') + 1],
                 basis='aug-cc-pvdz', verbose=0)


def smallest_overlap_eigenvalue(mol):
    return float(np.linalg.eigvalsh(mol.intor('int1e_ovlp'))[0])


def s1_chain(run):
    mol0 = run.mol_in
    mf0 = reference_mean_field(mol0, run.factory, run.spec.environment,
                               run.declaration.numerics)
    return run.excited_at(run.spec, mol0, mf0)


def check_held(run):
    assert run.span == {'cut': CUT, 'n_kept': 40, 'nao': 41, 'by': 'mbpt'}
    check_smooth(s1_chain(run), run.mol_in)


def check_smooth(surface, mol0):
    lo, hi = (displaced(mol0, CROSSING + k * FD_STEP) for k in (-1, 1))
    assert smallest_overlap_eigenvalue(lo) < CUT < smallest_overlap_eigenvalue(hi)
    g, e, _ = evaluate(surface, displaced(mol0, CROSSING))
    energies = [evaluate(surface, m)[1] for m in (lo, hi)]
    fd = (energies[1] - energies[0]) / (2 * FD_STEP)
    assert abs(fd - np.asarray(g)[ALONG]) < FD_TOL, (fd, np.asarray(g)[ALONG])
    for m in (lo, hi):
        mf = surface.mean_field(m)[1]
        assert mf.mo_coeff.shape[-1] == 40 and mf.span['n_kept'] == 40
        # held at the reference's count, by whoever cut the reference
        assert (mf.span['by'], mf.span['cut']) == (
            surface.mf0.span['by'], surface.mf0.span['cut'])


def test_the_count_is_held_across_the_crossing(tmp_path, monkeypatch):
    warnings.simplefilter('ignore')
    monkeypatch.setattr(chain, 'mbpt_overlap_cut', lambda: CUT)
    check_held(run_of(tmp_path, *WATER_AUG, *G3, qp_states='admitted'))


def self_cutting(mol):
    """LRC-wPBEh/aug-cc-pVDZ (DF) with its basis cut at CUT at its own
    geometry, as pyscf >= 2.13 cuts inside every SCF."""
    mf = dft.RKS(mol, xc='lrc-wpbeh').density_fit(auxbasis='aug-cc-pvdz-jkfit')
    mf.grids.level = 4
    mf.conv_tol = SCF_DIFFERENTIABLE_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    isdf_jk.solve_in_span(mf, isdf_jk.canonical_basis(
        mol.intor('int1e_ovlp'), CUT))
    mf.kernel()
    assert mf.converged
    return mf


def test_a_chain_holds_a_cut_its_factory_takes_by_itself():
    warnings.simplefilter('ignore')
    mol0 = run_of_mol()
    surface = ExcitedStateChain(
        mol0, self_cutting, spin='singlet', bse_tda=True,
        numerics=g1_numerics(mol0, Numerics(bse={'solver': 'dense'})))
    assert surface.mf0.mo_coeff.shape[-1] == 40
    assert (surface.mf0.span['by'], surface.mf0.span['cut']) == ('factory',
                                                                  None)
    check_smooth(surface, mol0)


def test_the_record_names_who_cut(monkeypatch):
    """A factory's own cut is recorded as the factory's (its threshold is its
    own); a cut pyscf's SCF took by its class's rule as pyscf's, at
    `overlap_zero_eigenvalue_threshold`."""
    mol = run_of_mol()
    basis = isdf_jk.canonical_basis(mol.intor('int1e_ovlp'), CUT)
    monkeypatch.setattr(scf_hf, 'remove_overlap_zero_eigenvalue', True,
                        raising=False)
    monkeypatch.setattr(scf_hf, 'overlap_zero_eigenvalue_threshold', CUT,
                        raising=False)
    by_pyscf = scf_hf.RHF(mol)
    by_factory = isdf_jk.solve_in_span(scf_hf.RHF(mol), basis)
    for mf in (by_pyscf, by_factory):
        mf.mo_coeff = basis       # 40 orbitals, as either SCF leaves them
        isdf_jk.own_cut_span(mf)
        assert mf.span['n_kept'] == 40
    assert (by_pyscf.span['by'], by_pyscf.span['cut']) == ('pyscf', CUT)
    assert (by_factory.span['by'], by_factory.span['cut']) == ('factory',
                                                                None)


def test_a_strained_count_is_flagged():
    mol = run_of_mol()
    w = np.linalg.eigvalsh(mol.intor('int1e_ovlp'))
    # 40 kept: the smallest kept (w[1]) a factor 11 under the cut
    mf = scf_hf.RHF(mol)
    with pytest.warns(RuntimeWarning, match='no longer fits'):
        isdf_jk.span_confined(mf, 40, cut=1.1 * SPAN_COUNT_STRAIN * w[1])
    assert mf.span['strained']
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        isdf_jk.span_confined(scf_hf.RHF(mol), 40, cut=CUT)


@pytest.mark.skipif(not NEWER_PYSCF, reason='pyscf < 2.13 cuts nothing in '
                    'its SCF')
def test_pyscf_s_own_cut_is_counted_once(tmp_path, monkeypatch):
    warnings.simplefilter('ignore')
    monkeypatch.setattr(scf_hf, 'remove_overlap_zero_eigenvalue', True)
    monkeypatch.setattr(scf_hf, 'overlap_zero_eigenvalue_threshold', CUT)
    monkeypatch.setattr(chain, 'mbpt_overlap_cut', lambda: CUT)
    run = run_of(tmp_path, *WATER_AUG, *G3, qp_states='admitted')
    # an MBPTcode SCF in the full basis does not take pyscf's own cut, and
    # leaves pyscf's setting as it found it
    own = run.mean_field_factory(run.declaration.numerics,
                                 span=(None, None))(run.mol_in)
    assert own.mo_coeff.shape[-1] == 41
    assert scf_hf.overlap_zero_eigenvalue_threshold == CUT
    assert run.factory(run.mol_in).mo_coeff.shape[-1] == 40
    check_held(run)
