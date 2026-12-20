"""The dense QB reference: the largest-weight root is decided at the reference
geometry and followed from there, also where the coupled modes put the
couplings at mu beside each root.

`DenseBSESurface` must not take each orbital's root of largest pole strength
afresh at every geometry. For a continuum virtual no
root holds most of the weight, so that root changes branch between
geometries 1e-3 Bohr apart (formaldehyde/cc-pVDZ T1, orbital 22, Z 0.19:
+20 mHa), the energy steps and the saddle check's Hessian comes out
asymmetric. The largest-weight roots are decided at the surface's own
geometry (and again at each refreeze) and every geometry follows each from
its frozen root through the interval between the poles that bracket it
(`QPqb.solve_diag` with a seed, the one root rule of `find_qp_root`).

The diagonal mode keeps every orbital on its own root, and an orbital with
no quasiparticle at the reference on that root as a shift on its mean-field
energy (`qp_frozen_shift`). 'A_sw' keeps every root on the diagonal too and couples the near-degenerate pairs by
<a|Sigma_x - v_xc|b> + Sigma^c_ab(mu) through the switch, and the force
differentiates exactly that.

NH3/6-31g, HF, dense QB on every orbital, T1. Near C3v its E pairs are split
by 6e-6 to 3e-5 Ha and orbital 13 lies 4.7e-4 Ha from 12.
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import QP_SWITCH
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse import dense_surfaces
from src.gradients.gwbse.dense_surfaces import DenseBSESurface

NEAR_C3V = ('N 0 0 0.1173; H 0 0.9377 -0.2738; H 0.8121 -0.4689 -0.2738; '
            'H -0.8121 -0.4689 -0.2738')
DISTORTED = ('N 0 0 0.1173; H 0 0.9377 -0.2738; H 0.8521 -0.4689 -0.2738; '
             'H -0.8121 -0.4689 -0.2938')
#: Bohr, and twice it: small enough that the avoided crossings' curvature
#: leaves the h^2 truncation below FD_TOL. Orbital 13 sits 4.7e-4 Ha above the
#: block (11, 12) and keeps its own correction, so the surface bends on that
#: pair's avoided crossing: at 1e-4 Bohr the truncation is 8e-6 Ha/Bohr.
FD_STEP = 1e-5
FD_TOL = 1e-6
#: Ha: a root resolved by two solvers, each to QB_QP_ROOT_TOL.
ROOT_TOL = 1e-10


def surface(atom, qp_mode='diagonal'):
    mol = gto.M(atom=atom, basis='6-31g', verbose=0)
    return mol, DenseBSESurface(mol, spin='triplet',
                                qp_orbs=list(range(mol.nao)), filter_z=False,
                                numerics=Numerics(), qp_mode=qp_mode)


def displaced(mol, atom, axis, step):
    out = mol.copy()
    coords = out.atom_coords().copy()
    coords[atom, axis] += step
    out.set_geom_(coords, unit='Bohr')
    out.build(False, False)
    return out


@pytest.fixture
def spy(monkeypatch):
    """Every BSEqb the surface builds, with the seeds it followed."""
    calls = []

    class Spy(dense_surfaces.BSEqb):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            calls.append((kw.get('seeds'), self))

    monkeypatch.setattr(dense_surfaces, 'BSEqb', Spy)
    return calls


def test_the_largest_weight_root_is_decided_at_the_reference_only(spy):
    mol, surf = surface(DISTORTED)
    assert surf.qp_coupled == ()
    probe_seeds, probe = spy[0]
    # the set and its roots are decided once, unseeded, at the reference ...
    assert probe_seeds is None
    assert surf.seeds == probe.qp_roots
    for p in surf.qp_set:
        assert probe.qp_roots[p] == probe.qp.quasiparticle_root(p)[0]
    # ... and every evaluation follows them, the reference included
    surf.total_energy(mol)
    seeds, at_ref = spy[-1]
    assert seeds == surf.seeds
    for p in surf.qp_set:
        assert abs(at_ref.qp_roots[p] - surf.seeds[p]) < ROOT_TOL, p
    surf.total_energy(displaced(mol, 1, 2, 1e-3))
    seeds, there = spy[-1]
    assert seeds == surf.seeds
    for p in surf.qp_set:
        w, _ = there.qp.solve_diag(p, w0=surf.seeds[p])
        assert w == there.qp_roots[p]


def test_a_refreeze_decides_the_roots_again_at_its_geometry(spy):
    mol, surf = surface(DISTORTED)
    moved = displaced(mol, 1, 2, 2e-2)
    before = len(spy)
    again = surf.refreeze(moved)
    probe_seeds, probe = spy[before]
    assert probe_seeds is None
    assert again.seeds == probe.qp_roots
    assert set(again.seeds) == set(again.qp_set)
    again.total_energy(moved)
    seeds, at_ref = spy[-1]
    assert seeds == again.seeds
    for p in again.qp_set:
        assert abs(at_ref.qp_roots[p] - again.seeds[p]) < ROOT_TOL, p


def test_the_diagonal_mode_keeps_each_orbital_on_its_own_root():
    mol, surf = surface(NEAR_C3V)
    assert surf.qp_mode == 'diagonal' and surf.qp_coupled == ()
    mf = surf.scf_factory(mol)
    b, _, _, _, _ = surf._solve(mol, mf)
    assert set(b.qp_frozen) == set(surf.qp_frozen)
    for p in surf.qp_set:
        if p in surf.qp_frozen:
            assert p not in b.qp_roots
            assert b.eps_qp[p] == mf.mo_energy[p] + surf.qp_frozen[p]
        else:
            assert b.eps_qp[p] == b.qp_roots[p]


def test_near_degenerate_pairs_are_coupled_beside_their_roots():
    mol, surf = surface(NEAR_C3V, qp_mode='A_sw')
    assert surf.qp_coupled == tuple(surf.qp_set) and surf.qp_dropped == []
    b, _, _, _, _ = surf._solve(mol, surf.scf_factory(mol))
    record = surf.qp_hamiltonian_record
    assert record['offdiagonal_at'] == 'mu'
    h = b.qp_coupling.h
    # a frozen orbital's diagonal is its reference root moved with eps
    roots = {**b.qp_roots, **b.qp_frozen}
    pairs = [tuple(link['orbitals']) for link in record['links']]
    assert pairs
    for a, c in pairs:
        assert abs(roots[a] - roots[c]) < QP_SWITCH[1]
        assert h[a, c] != 0.0 and h[a, c] == h[c, a]
    # a Kohn-Sham near-degenerate pair takes the pair rule's correction on its
    # diagonal (`qp_ks_block`); every other orbital sits on its own root
    in_pair = {x for r in record['ks_block'] for x in r['pair']}
    assert in_pair and not in_pair & set(b.qp_frozen)
    for p in surf.qp_set:
        assert b.eps_qp[p] == h[p, p]
        if p not in in_pair:
            assert h[p, p] == roots[p]


def test_the_force_is_the_derivative_of_the_coupled_hamiltonian():
    mol, surf = surface(NEAR_C3V, qp_mode='A_sw')
    grad = surf.total_gradient(mol)[0]
    for atom, axis in ((3, 1), (1, 2)):
        err = []
        for h in (2 * FD_STEP, FD_STEP):
            ep = surf.total_energy(displaced(mol, atom, axis, h))
            em = surf.total_energy(displaced(mol, atom, axis, -h))
            err.append(abs((ep - em) / (2 * h) - grad[atom, axis]))
        assert max(err) < FD_TOL, (atom, axis, err)
