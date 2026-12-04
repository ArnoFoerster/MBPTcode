"""A scheme-B run's one quasiparticle set over its surfaces
(src.photophysics.chain.CarriedQPSet).

Water C1 cc-pVDZ, RHF; the set is the admitted set of the first mean field.

  * captured and matched at the same mean field it is the same indices, with
    no flag; at nuclei moved by 0.02 Bohr the same orbitals are found, and
    the set becomes keyed there;
  * an orbital outside the set mixed half and half with a member (a rotation
    of the two columns) is absorbed: the set grows by it, warned about
    (QPSetAbsorbed) and flagged 'qp_set_absorbed', the absorption recorded;
  * the record reads back to the same set (`from_record`), and `follow`
    re-keys it from a chain's frozen conventions;
  * a carried admitted set holding an orbital outside the pole condition on
    a new surface (water's oxygen 1s) is warned about (QPCarriedBeyondReach),
    flagged 'qp_carried_beyond_reach' and recorded with the surface and the
    fallback route; a valence set's is not (it is meant to reach beyond);
  * the run's first chain is held, not its set: the set is taken once the
    chain's reference has settled it (`settle`), or when the next chain asks,
    and is what the reference left;
  * END TO END (ethylene/cc-pVDZ, the admitted-set SOP S1 of
    `test_qp_low_weight_outside`, a planted Z = 0.3): the first surface's
    reference demotes orbital 17, the carried set is the set without it, and
    a surface at moved nuclei handed that set solves it as named -- with a
    member's root planted at Z = 0.3 there too, nothing is demoted a second
    time and the set stays the one carried.

Run: python -m pytest tests/test_qp_set_carried.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.declaration import QPStates
from src.Base.numerical_flags import collecting
from types import SimpleNamespace

from src.photophysics import chain as chain_module
from src.photophysics.chain import (CarriedQPSet, DeclaredChain,
                                    QPCarriedBeyondReach, QPSetAbsorbed)
from src.SingleReference.GW.qp_states import resolve_qp_states

ATOMS = 'O 0.02 -0.01 0.1173; H 0 0.7572 -0.4692; H 0.03 -0.7472 -0.4792'
MOVED = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.0, 0.0]])


def mean_field(shift=None):
    mol = gto.M(atom=ATOMS, basis='cc-pvdz', verbose=0)
    if shift is not None:
        mol = mol.set_geom_(mol.atom_coords() + shift, unit='Bohr',
                            inplace=False)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    return mol, mf


def admitted(mf):
    nocc = int((mf.mo_occ > 0).sum())
    return resolve_qp_states(QPStates(), mf.mo_energy, nocc,
                             degeneracy_tol=1e-5).explicit


class _Mixed:
    """`mf` with orbitals p and q rotated into each other by 45 degrees."""

    def __init__(self, mf, p, q):
        c = np.array(mf.mo_coeff, float)
        a, b = c[:, p].copy(), c[:, q].copy()
        c[:, p], c[:, q] = (a + b) / np.sqrt(2), (b - a) / np.sqrt(2)
        self.mo_coeff, self.mo_occ = c, mf.mo_occ


def test_the_set_is_carried_by_overlap():
    warnings.simplefilter('ignore')
    mol, mf = mean_field()
    explicit = admitted(mf)
    saved = []
    carried = CarriedQPSet(save=saved.append)
    assert carried.empty
    carried.capture(mol, mf, explicit)
    assert not carried.empty and len(saved) == 1
    flags = []
    with collecting(flags):
        assert carried.at(mol, mf) == tuple(explicit)
    assert flags == []
    mol2, mf2 = mean_field(MOVED)
    with collecting(flags):
        assert carried.at(mol2, mf2) == tuple(explicit)
    assert flags == [] and carried.absorbed == []
    assert np.allclose(carried.mol.atom_coords(), mol2.atom_coords())


def test_an_orbital_mixing_in_is_absorbed_and_flagged():
    warnings.simplefilter('ignore')
    mol, mf = mean_field()
    explicit = list(admitted(mf))
    nocc = int((mf.mo_occ > 0).sum())
    member = min(p for p in explicit if p >= nocc)
    outside = max(p for p in range(nocc, mf.mo_coeff.shape[1])
                  if p not in explicit)
    carried = CarriedQPSet()
    carried.capture(mol, mf, explicit)
    flags = []
    with collecting(flags), pytest.warns(QPSetAbsorbed):
        got = carried.at(mol, _Mixed(mf, member, outside))
    assert set(got) == set(explicit) | {outside}
    assert [f['flag'] for f in flags] == ['qp_set_absorbed']
    # the member and the outside orbital hold half the span each: one is
    # kept, the other absorbed, and the set is both
    event = carried.absorbed[0]
    assert len(event['absorbed']) == 1
    assert set(event['members']) | set(event['absorbed']) == (
        {p for p in explicit if p >= nocc} | {outside})
    assert event['held'] == pytest.approx(0.5, abs=1e-6)


def test_the_record_reads_back_and_a_chain_rekeys_it():
    warnings.simplefilter('ignore')
    mol, mf = mean_field()
    explicit = admitted(mf)
    carried = CarriedQPSet()
    carried.capture(mol, mf, explicit)
    back = CarriedQPSet.from_record(carried.record(), mol)
    assert back.at(mol, mf) == tuple(explicit)

    mol2, mf2 = mean_field(MOVED)

    class Conventions:
        key_mol, key_mo, nocc = mol2, np.asarray(mf2.mo_coeff), int(
            (mf2.mo_occ > 0).sum())
        qp_set = np.asarray(explicit)

    class Chain:
        conventions = Conventions()

    back.follow(Chain())
    assert np.allclose(back.mol.atom_coords(), mol2.atom_coords())
    assert back.at(mol2, mf2) == tuple(explicit)


def _declared(kind):
    return SimpleNamespace(qp_states=QPStates(kind),
                           numerics=SimpleNamespace(qp=SimpleNamespace(
                               residue_route='sop')))


def test_a_carried_member_beyond_reach_is_flagged():
    warnings.simplefilter('ignore')
    mol, mf = mean_field()
    with_core = (0,) + tuple(admitted(mf))
    builder = object.__new__(DeclaredChain)
    builder.declaration, builder.carried = _declared('admitted'), CarriedQPSet()
    flags = []
    with collecting(flags), pytest.warns(QPCarriedBeyondReach):
        builder._beyond_reach(mol, mf, with_core, 'singlet', 0)
    assert [f['flag'] for f in flags] == ['qp_carried_beyond_reach']
    event = builder.carried.beyond_reach[0]
    assert [m['orbital'] for m in event['members']] == [0]
    assert event['members'][0]['reach'] >= 1.0
    assert event['route'] in ('explicit', 'laplace') and event['root'] == 1
    builder.declaration, builder.carried = _declared('valence'), CarriedQPSet()
    with collecting(flags):
        builder._beyond_reach(mol, mf, with_core, 'singlet', 0)
    assert len(flags) == 1 and builder.carried.beyond_reach == []


class _HeldChain:
    """A first chain whose reference has not solved its set yet."""

    def __init__(self, mol, mf, qp_set):
        self.mol0, self.mf0 = mol, mf
        self.resolved = SimpleNamespace(qp_set=np.asarray(qp_set))
        self.conventions = SimpleNamespace(qp_set_settled=False)

    def reference_demotes(self, p):
        self.resolved.qp_set = np.asarray([q for q in self.resolved.qp_set
                                           if q != p])
        self.conventions.qp_set_settled = True


def test_the_first_chain_is_held_until_its_reference_settles_the_set():
    warnings.simplefilter('ignore')
    mol, mf = mean_field()
    explicit = admitted(mf)
    demoted = max(explicit)
    saved = []
    carried = CarriedQPSet(save=saved.append)
    first = _HeldChain(mol, mf, explicit)
    carried.hold(first)
    assert not carried.empty
    carried.settle()
    assert saved == [] and carried.mo is None
    first.reference_demotes(demoted)
    carried.settle()
    assert len(saved) == 1
    assert carried.at(mol, mf) == tuple(p for p in explicit if p != demoted)
    # the next chain asks before the reference settled: taken as it stands
    early = CarriedQPSet()
    early.hold(_HeldChain(mol, mf, explicit))
    early.settle(now=True)
    assert early.at(mol, mf) == tuple(explicit)


def test_a_declared_chain_carries_what_its_first_reference_left(monkeypatch):
    warnings.simplefilter('ignore')
    mol, mf = mean_field()
    explicit = admitted(mf)
    handed = []

    def surface_of(spec, excitation, mol, factory, mf=None, qp_explicit=None):
        handed.append(qp_explicit)
        return SimpleNamespace(chain=_HeldChain(mol, mf, explicit))

    monkeypatch.setattr(chain_module, 'surface_of', surface_of)
    monkeypatch.setattr(chain_module, 'driven_chain', lambda s: s.chain)
    monkeypatch.setattr(chain_module, 'chain_spec', lambda d, env: None)
    monkeypatch.setattr(chain_module, 'replace', lambda spec, **kw: spec)
    from src.Base.numerics.numerics import Numerics
    declaration = SimpleNamespace(kernel='bse-tda', numerics=Numerics(),
                                  qp_states=QPStates('valence'), ground='dft')
    builder = DeclaredChain(declaration)
    first = builder(mol, mf, 'singlet', 0, True, None)
    first.reference_demotes(max(explicit))
    builder(mol, mf, 'triplet', 0, True, None)
    builder(mol, mf, 'singlet', 1, True, None)
    kept = tuple(p for p in explicit if p != max(explicit))
    assert handed == [None, kept, kept]


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_a_demotion_at_the_first_reference_is_the_only_one():
    import functools
    from src.Base.declaration import Excitation
    from src.SingleReference.GW import contour_deformation, sum_over_poles
    from src.properties.excitations import driven_chain, surface_of
    from tests.test_qp_root_demotion import FLAGGED, ethylene_case, factory

    def planted(orbital):
        def plant(real):
            @functools.wraps(real)
            def low(p, *args, **kwargs):
                w, z = real(p, *args, **kwargs)
                return (w, 0.3) if p == orbital else (w, z)
            return low
        patch = pytest.MonkeyPatch()
        for module in (sum_over_poles, contour_deformation):
            patch.setattr(module, 'qp_energy_sop',
                          plant(sum_over_poles.qp_energy_sop))
        return patch

    carried = CarriedQPSet()
    patch = planted(FLAGGED)
    try:
        mol, surface, first = ethylene_case()
        carried.hold(first)
        with pytest.warns(RuntimeWarning, match='no quasiparticle'):
            first.excitation(mol, first.mf0)
    finally:
        patch.undo()
    carried.settle()
    kept = tuple(sorted(int(p) for p in first.resolved.qp_set))
    assert FLAGGED not in kept and carried.at(mol, first.mf0) == kept

    crd = mol.atom_coords().copy()
    crd[0, 2] += 1e-2
    moved = mol.set_geom_(crd, unit='Bohr', inplace=False)
    mf = factory(moved)
    explicit = carried.at(moved, mf)
    assert explicit == kept
    member = max(p for p in kept)
    patch = planted(member)
    try:
        later = surface_of(surface_spec(), Excitation('singlet', root=1),
                           moved, factory, mf=mf, qp_explicit=explicit)
        chain = driven_chain(later)
        assert not chain.qp_low_weight_outside
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            chain.excitation(moved, chain.mf0)
    finally:
        patch.undo()
    assert not any('no quasiparticle (pole strength' in str(w.message)
                   for w in caught)
    assert tuple(sorted(int(p) for p in chain.resolved.qp_set)) == kept
    assert not chain.resolved.qp_low_weight


def surface_spec():
    """`test_qp_root_demotion.ethylene_case`'s declaration."""
    from src.Base.declaration import GroundState
    from src.Base.numerics.numerics import numerics_of
    from src.properties.excitations import SurfaceSpec
    from tests.test_qp_root_demotion import N_POLES, NFREQ_CD
    return SurfaceSpec(GroundState('rpa', 'hf'), chi0='space-time',
                       residues='sop', factorization='isdf',
                       qp_states=QPStates(),
                       numerics=numerics_of({'grid_accuracy': 'G3',
                                             'n_poles': N_POLES,
                                             'nfreq_cd': NFREQ_CD}))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
