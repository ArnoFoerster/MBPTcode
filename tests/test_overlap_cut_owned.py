"""MBPTcode takes the overlap cut once; pyscf never takes its own.

pyscf >= 2.13 drops the overlap eigenvectors below
`scf.hf.overlap_zero_eigenvalue_threshold` (1e-6) inside every SCF, at that
SCF's own geometry: an eigenvalue crossing it along a walk would change the
number of orbitals, and the surface would step. MBPTcode's SCFs never take
that cut (`isdf_jk.keep_every_direction`: pyscf's threshold at zero only
inside each one's own orthogonalizer, `isdf_jk.pyscf_cut_off`, so a pyscf SCF
elsewhere in the process keeps pyscf's cut) and MBPTcode takes the same cut
itself, counted once at
the run's input geometry (`chain.span_choice`, {'by': 'mbpt'}); every
geometry holds that count, and one where a fresh cut would keep another is
flagged 'orbital_count_changed'.

On a pyscf that cuts by itself the fixture `pyscf_213` only switches the cut
on; on an older one it emulates it as pyscf >= 2.13 takes it: the switch and
threshold in scf.hf, read only by `SCF.check_linear_dependency`, whose
orthogonalizer the eigensolver solves in. H2 aug-cc-pVQZ (92 functions), RHF: the
smallest overlap eigenvalue crosses 1e-6 at a bond of about 0.325 Angstrom
(1.48e-6 at 0.34, 6.6e-7 at 0.31). Gated here:

  * an MBPTcode SCF keeps every direction below the crossing, and pyscf's
    setting is left as it was: a plain pyscf SCF in the same process after
    it still takes pyscf's cut, also after an MBPTcode SCF that failed;
  * a run counted above the crossing (nothing cut, the full basis held)
    keeps 92 orbitals at 0.31 Angstrom, flags the count a fresh cut would
    take there, and its force is the finite difference of its energy to
    1e-8 Ha/Bohr at 0.34, 0.31 and at the crossing itself (no step);
  * a run counted below it (91 kept) keeps 91 at 0.34, with the span's
    turning in its force, to the same bar;
  * the ground-state surface holds its reference's count where a factory
    cuts its basis by itself at every geometry: the energy is the held
    one's;
  * a stamp written while pyscf took the cut ({'by': 'pyscf'}) reads as
    MBPTcode's, and the cut is the same with a pyscf that cuts nothing by
    itself.
"""
import types
import warnings

import numpy as np
import pytest
import scipy.linalg
from pyscf import gto, scf
from pyscf.scf import hf as scf_hf

from src.Base.factorization import isdf_jk
from src.Base.numerics.constants import OVERLAP_NULL_CUT
from src.Base.numerics.numerics import Numerics
from src.gradients.mean_field_surface import MeanFieldSurface
from src.photophysics import chain
from src.photophysics.store import stamp_as_read

BASIS = 'aug-cc-pvqz'
ABOVE, BELOW, CROSSING = 0.34, 0.31, 0.325     # Angstrom
ANGSTROM = 1.0 / 0.52917721092
BAR = 1e-8
STEP = 1e-3                                     # Bohr
# pyscf >= 2.13 cuts in its SCF by itself; an older one is emulated
CUTS_BY_ITSELF = hasattr(scf_hf, 'overlap_zero_eigenvalue_threshold')


@pytest.fixture
def pyscf_213(monkeypatch):
    """pyscf's own cut on: while its switch is on and its threshold above
    zero, every SCF solves in the overlap eigenvectors above the threshold
    at its own geometry. Emulated on a pyscf older than 2.13 where, as in
    pyscf >= 2.13, only `check_linear_dependency` reads the threshold and
    the eigensolver solves in its orthogonalizer."""
    monkeypatch.setattr(scf_hf, 'remove_overlap_zero_eigenvalue', True,
                        raising=False)
    monkeypatch.setattr(scf_hf, 'overlap_zero_eigenvalue_threshold',
                        OVERLAP_NULL_CUT, raising=False)
    if CUTS_BY_ITSELF:
        return

    def check_linear_dependency(self, s, *_ignored):
        w, U = np.linalg.eigh(s)
        keep = (w > scf_hf.overlap_zero_eigenvalue_threshold
                if scf_hf.remove_overlap_zero_eigenvalue else w > -np.inf)
        return U[:, keep] / np.sqrt(w[keep])

    def solved_in_it(self, h, s):
        X = self.check_linear_dependency(s)
        e, c = scipy.linalg.eigh(X.T @ h @ X)
        return e, X @ c

    monkeypatch.setattr(scf_hf.SCF, 'check_linear_dependency',
                        check_linear_dependency, raising=False)
    monkeypatch.setattr(scf_hf.SCF, '_eigh', solved_in_it)


def h2(bond):
    return gto.M(atom=f'H 0 0 0; H 0 0 {bond}', basis=BASIS, verbose=0)


def stretched(mol, s):
    """`mol` with its second atom moved by `s` Bohr along the bond."""
    c = mol.atom_coords().copy()
    c[1, 2] += s
    return mol.set_geom_(c, unit='Bohr', inplace=False)


def declared(cut=None):
    return types.SimpleNamespace(
        numerics=types.SimpleNamespace(span=types.SimpleNamespace(cut=cut)),
        policies=types.SimpleNamespace(span_kept=None))


def factory_of(span):
    """The run's RHF factory in its span (n_kept, cut, by), as
    `chain.mean_field_factory` confines every SCF."""
    def build(mol):
        mf = isdf_jk.span_confined(scf.RHF(mol), *span)
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
        mf.kernel()
        return mf
    return build


def surface_counted_at(bond):
    mol0 = h2(bond)
    choice = chain.span_choice(declared(), mol0)
    span = (choice['n_kept'], choice['cut'], choice.get('by', 'declared'))
    return mol0, choice, MeanFieldSurface(mol0, factory_of(span),
                                          numerics=Numerics())


def miss_at(surface, mol):
    """analytic minus Richardson (STEP/4, STEP/2) along the bond."""
    g = surface.total_gradient(mol)[0][1, 2]
    d = {f: (surface.total_energy(stretched(mol, f * STEP))
             - surface.total_energy(stretched(mol, -f * STEP)))
         / (2 * f * STEP) for f in (0.25, 0.5)}
    return g - (4 * d[0.25] - d[0.5]) / 3


def orbitals(surface, mol):
    return surface.mean_field(mol)[1].mo_coeff.shape[-1]


def plain_rhf(mol):
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    return mf


def test_pyscf_s_own_cut_is_left_to_other_scfs(pyscf_213):
    below = h2(BELOW)
    assert plain_rhf(below).mo_coeff.shape[-1] == 91
    assert factory_of((None, None))(below).mo_coeff.shape[-1] == 92
    assert scf_hf.overlap_zero_eigenvalue_threshold == OVERLAP_NULL_CUT
    assert plain_rhf(below).mo_coeff.shape[-1] == 91
    # an MBPTcode SCF that fails inside its orthogonalizer leaves it too
    failing = isdf_jk.keep_every_direction(scf.RHF(below))
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        failing.check_linear_dependency(np.full((2, 3), np.nan))
    assert scf_hf.overlap_zero_eigenvalue_threshold == OVERLAP_NULL_CUT
    assert plain_rhf(below).mo_coeff.shape[-1] == 91


def test_a_run_counted_above_the_crossing_keeps_the_full_basis(pyscf_213):
    warnings.simplefilter('ignore')
    mol0, choice, surface = surface_counted_at(ABOVE)
    assert choice == {'cut': None, 'n_kept': None, 'nao': 92}
    below = stretched(mol0, (BELOW - ABOVE) * ANGSTROM)
    with pytest.warns(RuntimeWarning, match='would keep 91 of 92'):
        surface.total_energy(below)
    assert orbitals(surface, mol0) == orbitals(surface, below) == 92
    crossing = stretched(mol0, (CROSSING - ABOVE) * ANGSTROM)
    for mol in (mol0, crossing, below):
        assert abs(miss_at(surface, mol)) < BAR


def test_a_run_counted_below_the_crossing_holds_its_cut(pyscf_213):
    warnings.simplefilter('ignore')
    mol0, choice, surface = surface_counted_at(BELOW)
    assert (choice['n_kept'], choice['by']) == (91, 'mbpt')
    above = stretched(mol0, (ABOVE - BELOW) * ANGSTROM)
    with pytest.warns(RuntimeWarning, match='would keep 92 of 92'):
        surface.total_energy(above)
    assert orbitals(surface, mol0) == orbitals(surface, above) == 91
    crossing = stretched(mol0, (CROSSING - BELOW) * ANGSTROM)
    for mol in (mol0, crossing, above):
        assert abs(miss_at(surface, mol)) < BAR


def self_cutting(mol):
    """An RHF that cuts its basis at OVERLAP_NULL_CUT at its own geometry,
    by itself (its own eigensolver), as pyscf 2.13 did."""
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
    isdf_jk.solve_in_span(mf, isdf_jk.canonical_basis(
        mol.intor('int1e_ovlp'), OVERLAP_NULL_CUT))
    mf.kernel()
    return mf


def test_the_ground_surface_holds_its_reference_count():
    warnings.simplefilter('ignore')
    mol0 = h2(ABOVE)
    below = stretched(mol0, (BELOW - ABOVE) * ANGSTROM)
    assert self_cutting(below).mo_coeff.shape[-1] == 91
    surface = MeanFieldSurface(mol0, self_cutting, numerics=Numerics())
    surface.total_energy(mol0)
    with pytest.warns(RuntimeWarning, match='reference.s 92'):
        e = surface.total_energy(below)
    assert orbitals(surface, below) == 92
    full = factory_of((None, None))(below)
    assert abs(e - full.e_tot) < 1e-9


def test_a_stamp_of_pyscf_s_cut_reads_as_mbpt_s():
    held = {'s0': {'span': {'cut': 1e-6, 'n_kept': 40, 'nao': 41,
                            'by': 'pyscf'}, 'other': 1}}
    read = stamp_as_read(dict(held, identity='old'))
    assert read['s0']['span']['by'] == 'mbpt'
    assert read['s0']['other'] == 1 and read['identity'] != 'old'


def test_the_cut_does_not_depend_on_the_pyscf_version(monkeypatch):
    for cuts_by_itself in (True, False):
        monkeypatch.setattr(isdf_jk, 'pyscf_cuts_by_itself',
                            lambda: cuts_by_itself)
        assert chain.span_choice(declared(), h2(BELOW)) == {
            'cut': OVERLAP_NULL_CUT, 'n_kept': 91, 'nao': 92, 'by': 'mbpt'}
        assert chain.span_choice(declared(), h2(ABOVE)) == {
            'cut': None, 'n_kept': None, 'nao': 92}
