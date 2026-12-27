"""Charges carried between geometries go to the cavity sites they were found
on (`solvation_loop.carried`, `ContinuumField.site_keys`,
`SolvatedSurface`).

A pyscf cavity keeps, of each atom's angular grid, the points whose switching
weight is not negligible, so its sites come and go along a walk. Two
geometries of 4-(dimethylamino)benzonitrile ten steps apart on a walk in
toluene have 628 sites each, but not the same 628: carried by position, the
charges of one land on other places of the other's surface (one of them
nearly switched off, where Q_s^-1 is huge), and the next loop's first cycle
reported G 150 Ha off. Carried by key, every charge stays on its site.

  * the keys name a site by its atom and its angular point: unique, the
    same for the same site at either geometry;
  * at the two geometries the count is the same and the sites are not;
    keyed, a charge that is a function of the site lands where that function
    gives it; by position it would not;
  * the same sites carry the charges bit for bit; gained sites start from
    the fill (S0's charges there) or zero; nothing shared carries nothing;
  * SolvatedSurface starts its next loop from the keyed charges, never from
    the charges by position; a model that freezes its surface starts the
    sites the cavity gained from S0's loop there, which stops early only
    where the surface is frozen already.

Run: python -m pytest -q tests/test_solvation_carry_by_site.py
"""
import os
import sys
import types

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import LOOP_FILL_Q
from src.Base.numerics.numerics import Numerics
from src.environments import solvation_loop as sl
from src.environments.medium import parse as parse_medium
from src.environments.reaction_field import ContinuumField, NoMedium
from src.gradients import solvated_surface
from src.gradients.solvated_surface import SolvatedSurface

#: Angstrom: two geometries of one walk, 628 cavity sites each in toluene
WALK_A = """
C -2.2764234902 -0.7524856477 -1.0598900451
N -1.5600130905 -0.0675818196 0.0040796671
C -2.3437767097 0.5452042664 1.0643711120
C -0.1862201279 0.0017858366 0.0009553306
C 0.5412395568 -0.6333924266 -1.0402674319
C 1.9723022896 -0.5763876823 -1.0400438338
C 2.6227398349 0.1204107014 0.0077162796
C 1.9031735510 0.7585653120 1.0453359270
C 0.4735764882 0.7001909786 1.0499724054
C 4.0491864005 0.1871020493 0.0174903013
N 5.2106506645 0.2434161337 0.0285594279
H -1.9772725671 -1.8069833639 -1.1027391901
H -3.3499121464 -0.6964362776 -0.8621868044
H -2.0665270682 -0.2779565661 -2.0264133008
H -3.4031081729 0.3539089705 0.8780724541
H -2.1758346325 1.6290599939 1.0875427652
H -2.0689000637 0.1161482129 2.0358819714
H 0.0321375160 -1.1742169959 -1.8328460777
H 2.5599494349 -1.0565291738 -1.8192160284
H 2.4441351749 1.2842333301 1.8290987755
H -0.0831939145 1.1933186748 1.8420401296
"""
WALK_B = """
C -2.2679250711 -0.7483480034 -1.0678799087
N -1.5597006949 -0.0721881805 0.0078917765
C -2.3390335398 0.5461142096 1.0684716973
C -0.1863973653 -0.0101307201 0.0133164328
C 0.5365565922 -0.6475248828 -1.0311781567
C 1.9646424679 -0.5827953625 -1.0364932647
C 2.6113329504 0.1260584986 0.0023538664
C 1.8977331465 0.7640592908 1.0449230876
C 0.4699677998 0.6947450023 1.0577930621
C 4.0379971987 0.1955942392 0.0061947632
N 5.1995400941 0.2527965998 0.0134669617
H -1.9706361771 -1.8034952889 -1.1117921256
H -3.3427283347 -0.6872351200 -0.8823163684
H -2.0406589577 -0.2683776473 -2.0278193405
H -3.3999794150 0.3681923677 0.8799302995
H -2.1554759352 1.6276227986 1.0930249827
H -2.0664773420 0.1117914045 2.0382163138
H 0.0256250506 -1.1955590362 -1.8168486533
H 2.5521546458 -1.0679387617 -1.8130445564
H 2.4400042438 1.2989153994 1.8214565838
H -0.0886324281 1.1890776998 1.8478463812
"""


def molecule(atoms):
    return gto.M(atom=atoms, basis='sto-3g', verbose=0)


def field(mol):
    return ContinuumField.from_environment(parse_medium('toluene').screening(mol))


@pytest.fixture(scope='module')
def walk():
    a, b = molecule(WALK_A), molecule(WALK_B)
    return a, b, field(a), field(b)


def on_sites(f):
    """A charge per site that is a function of the site alone (its atom and
    its normal), so a carried charge is on its own site exactly where it
    equals this function there."""
    s = f._pcm['static'].surface
    atom = np.concatenate([np.full(p1 - p0, i) for i, (p0, p1)
                           in enumerate(s['gslice_by_atom'])])
    return 1e-3 * (atom + s['norm_vec'] @ np.array([0.3, 0.5, 0.7]))


def test_site_keys_name_each_site_by_atom_and_angular_point(walk):
    _, _, fa, fb = walk
    for f in (fa, fb):
        keys = f.site_keys()
        assert keys.shape == (f.nsites,) and len(set(keys.tolist())) == f.nsites
    assert NoMedium(walk[0]).site_keys().size == 0


def test_same_count_other_sites_is_carried_by_site(walk):
    _, _, fa, fb = walk
    ka, kb = fa.site_keys(), fb.site_keys()
    # the case: the same count, not the same sites
    assert fa.nsites == fb.nsites
    assert not np.array_equal(ka, kb)
    qa, want = on_sites(fa), on_sites(fb)
    shared = np.isin(kb, ka)
    assert shared.sum() < fb.nsites
    q = sl.carried(qa, ka, fb)
    assert np.array_equal(q[shared], want[shared])
    assert np.all(q[~shared] == 0.0)
    # by position the charges are on other sites
    assert not np.allclose(qa[shared], want[shared])


def test_same_sites_carry_bit_for_bit_gained_sites_take_the_fill(walk):
    _, _, fa, fb = walk
    ka, kb = fa.site_keys(), fb.site_keys()
    q = np.random.default_rng(7).standard_normal(fa.nsites)
    assert np.array_equal(sl.carried(q, ka, fa), q)
    fill = np.full(fb.nsites, 0.25)
    got = sl.carried(q, ka, fb, fill=fill)
    gained = ~np.isin(kb, ka)
    assert gained.any() and np.all(got[gained] == 0.25)
    assert fill[0] == 0.25 and np.all(fill == 0.25)    # the fill is not written
    # nothing shared: nothing carried; no keys: the field's own sites only
    assert sl.carried(q, ka + 10 ** 9, fb) is None
    assert sl.carried(None, ka, fb) is None
    assert np.array_equal(sl.carried(q, None, fa), q)
    with pytest.raises(ValueError, match='no site keys'):
        sl.carried(q[:-1], None, fa)
    with pytest.raises(ValueError, match='site keys'):
        sl.carried(q, ka[:-1], fb)


class Stop(Exception):
    pass


def test_a_surface_starts_its_next_loop_from_the_keyed_charges(walk, monkeypatch):
    """The surface's charges of geometry A start the loop at geometry B on
    B's sites by key (no S0 loop: zero on the sites B gained), never by
    position, though both cavities have 628 sites."""
    a, b, fa, fb = walk
    fields = {id(a): fa, id(b): fb}
    state = types.SimpleNamespace(lr_environment=None, surface_key=None,
                                  numerics=None)
    surface = SolvatedSurface(a, lambda m: fields[id(m)], lambda m, f: state,
                              final_grad_max=3e-4, numerics=Numerics())
    surface._q, surface._q_keys = on_sites(fa), fa.site_keys()
    seen = []

    def equilibrate(state, field, q0=None, **kw):
        seen.append(q0)
        raise Stop
    monkeypatch.setattr(solvated_surface.sl, 'equilibrate', equilibrate)
    with pytest.raises(Stop):
        surface._solve(b)
    q0 = seen[0]
    shared = np.isin(fb.site_keys(), fa.site_keys())
    assert np.array_equal(q0[shared], on_sites(fb)[shared])
    assert np.all(q0[~shared] == 0.0)



def test_a_frozen_surface_starts_the_gained_sites_from_s0(walk, monkeypatch):
    """A model that freezes its surface: the sites B kept start from A's
    charges by key, the sites B gained from S0's loop at B."""
    a, b, fa, fb = walk
    fields = {id(a): fa, id(b): fb}
    ground = object()
    state = types.SimpleNamespace(lr_environment=None, surface_key=None,
                                  numerics=None, freezes_on_first_call=True)
    surface = SolvatedSurface(a, lambda m: fields[id(m)], lambda m, f: state,
                              final_grad_max=3e-4, numerics=Numerics(),
                              make_ground=lambda m, f: ground)
    surface._q, surface._q_keys = on_sites(fa), fa.site_keys()
    seed = np.full(fb.nsites, 0.125)
    seen = []

    def equilibrate(model, field, q0=None, **kw):
        if model is ground:
            return types.SimpleNamespace(q=seed, flags=[])
        seen.append(q0)
        raise Stop
    monkeypatch.setattr(solvated_surface.sl, 'equilibrate', equilibrate)
    with pytest.raises(Stop):
        surface._solve(b)
    q0 = seen[0]
    shared = np.isin(fb.site_keys(), fa.site_keys())
    assert np.array_equal(q0[shared], on_sites(fb)[shared])
    assert np.all(q0[~shared] == 0.125)
    # the same sites: no S0 loop, the charges bit for bit
    surface._q, surface._q_keys = on_sites(fb), fb.site_keys()
    seen.clear()

    def no_seed(model, field, q0=None, **kw):
        assert model is not ground, 'an S0 loop on the same sites'
        seen.append(q0)
        raise Stop
    monkeypatch.setattr(solvated_surface.sl, 'equilibrate', no_seed)
    with pytest.raises(Stop):
        surface._solve(b)
    assert np.array_equal(seen[0], on_sites(fb))


@pytest.mark.parametrize('case, early', [
    ('gained', True), ('unfrozen', False), ('checkpoint', False),
    ('untied', False), ('first', False)])
def test_s0_loop_stops_early_only_where_it_fills_sites(walk, tmp_path,
                                                       monkeypatch, case, early):
    """At LOOP_FILL_Q on a surface frozen before; to its tolerances where
    the state's first call still freezes the surface in these charges, where
    the loop keeps a checkpoint, on the twin a finite-difference Hessian takes
    its forces on, and at a surface's first geometry."""
    a, b, fa, fb = walk
    fields = {id(a): fa, id(b): fb}
    ground = object()
    state = types.SimpleNamespace(lr_environment=None, surface_key='chain',
                                  numerics=None,
                                  freezes_on_first_call=case == 'unfrozen')
    surface = SolvatedSurface(a, lambda m: fields[id(m)], lambda m, f: state,
                              final_grad_max=3e-4, numerics=Numerics(),
                              make_ground=lambda m, f: ground)
    surface._surface_key = 'chain'
    if case != 'first':
        surface._q, surface._q_keys = on_sites(fa), fa.site_keys()
    if case == 'checkpoint':
        surface._checkpoint = str(tmp_path / 'loop.json')
    if case == 'untied':
        surface = surface.untied()
    seen = []

    def equilibrate(model, field, stop=None, **kw):
        assert model is ground
        seen.append(stop)
        raise Stop
    monkeypatch.setattr(solvated_surface.sl, 'equilibrate', equilibrate)
    with pytest.raises(Stop):
        surface._solve(b)
    stop, = seen
    assert (stop is not None) == early
    if early:
        q = np.zeros(4)
        for change, ends in ((0.5, True), (1.0, True), (1.5, False)):
            q_new = q + np.array([0.0, -change * LOOP_FILL_Q, 0.0, 0.0])
            assert stop(1, q, q_new, None) is ends


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
