"""One policy for the finite-difference derivatives of the property layer.

- Every nuclear step reads `Numerics.walk.fd_step` (the Herzberg-Teller dipole
  step, a dimensionless normal coordinate, reads `properties.ht_step`): a run
  that changes the field changes its Hessian, its mode Hessian, its
  derivative couplings; no signature takes a step default from a constant.
- A step check that fails is a numerical event: the Hessian is kept and the
  flag 'hessian_step_scaling' is raised, nothing raises.
- `numerical_hessian` keeps each displaced force in `cache_dir` and a stopped
  run resumes where it stopped.
- The walker's BFGS update and trust factors are one function each.
Water/STO-3G Hartree-Fock: the policy does not care what the force is of.
"""
import ast
import inspect
import os

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import (ISDF_GRADIENT_FLOOR, NUCLEAR_FD_STEP,
                                         WALK_TRUST_CUT, WALK_TRUST_GROW)
from src.Base.numerics.numerics import Numerics
from src.properties import hessian as H
from src.properties import mode_hessian as MH
from src.properties import nonadiabatic as NA
from src.properties import optimize as OPT
from src.properties.duschinsky import HarmonicState
from src.properties.herzberg_teller import dipole_derivative
from src.properties.hessian import (HessianStepScaling, check_step_scaling,
                                    fd_step, numerical_hessian,
                                    surface_hessian)
from src.gradients.mean_field_surface import MeanFieldSurface
from tests.blas_bar import assert_same_within

BAR = ISDF_GRADIENT_FLOOR / (2 * NUCLEAR_FD_STEP)
HALF = 5e-4


def water():
    mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467',
                basis='sto-3g', verbose=0)

    def build(m):
        mf = scf.RHF(m)
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
        return mf.run()
    return mol, build


def numerics(**walk):
    return Numerics(walk=walk)


class Held:
    """A surface standing on `Numerics`, counting its forces."""

    def __init__(self, surface, settings):
        self.surface, self.settings, self.calls = surface, settings, 0
        self.mol0 = surface.mol0

    def total_gradient(self, mol=None, mf=None):
        self.calls += 1
        return self.surface.total_gradient(mol)

    def identity(self):
        return None


# ---- the step ------------------------------------------------------------

def test_the_default_step_is_the_one_every_derivative_had():
    assert fd_step() == NUCLEAR_FD_STEP
    assert fd_step(numerics=Numerics()) == NUCLEAR_FD_STEP
    assert Numerics().properties.ht_step == 0.05


def test_an_explicit_step_wins_over_the_numerics():
    assert fd_step(2e-3, numerics=numerics(fd_step=HALF)) == 2e-3


def test_surface_hessian_reads_the_fd_step_of_its_numerics():
    mol, build = water()
    surface = MeanFieldSurface(mol, build, numerics=numerics(fd_step=HALF))
    info = {}
    surface_hessian(Held(surface, numerics(fd_step=HALF)), mol, info=info)
    assert info['step'] == HALF


def test_numerical_hessian_reads_the_fd_step_of_its_numerics():
    mol, build = water()
    info = {}
    numerical_hessian(mol, build, numerics=numerics(fd_step=HALF), info=info)
    assert info['step'] == HALF
    info = {}
    numerical_hessian(mol, build, info=info)
    assert info['step'] == NUCLEAR_FD_STEP


def test_mode_hessian_reads_the_fd_step_of_its_numerics(monkeypatch):
    mol, build = water()
    seen = []
    monkeypatch.setattr(MH, 'mode_step',
                        lambda mode, masses, step: seen.append(step) or 1e-3)
    monkeypatch.setattr(MH, 'evaluate',
                        lambda surface, moved: (np.zeros((3, 3)), 0.0, None))
    modes = np.linalg.qr(np.random.default_rng(0).normal(size=(9, 3)))[0]
    held = Held(MeanFieldSurface(mol, build, numerics=Numerics()),
                numerics(fd_step=HALF))
    MH.mode_hessian(held, mol, np.ones(3), modes, np.ones(3), [0])
    assert seen == [HALF]
    # the default ladder is 4h, 2h, h of the same h
    seen.clear()
    MH.frequency_ladder(held, mol, np.ones(3), modes, np.ones(3), [0])
    assert seen == [4 * HALF, 2 * HALF, HALF]


class Stop(Exception):
    pass


def test_derivative_couplings_read_the_fd_step_of_their_numerics():
    mol, build = water()
    mf = build(mol)
    nov = int(mf.mo_occ.sum() // 2) * (mol.nao - int(mf.mo_occ.sum() // 2))
    start = np.asarray(mol.atom_coords())
    moved = []

    def solve(m):
        if not moved and m is mol:
            moved.append(None)
            return mf, np.ones(2), np.zeros((nov, 2)), np.zeros((nov, 2))
        raise Stop(float(np.abs(np.asarray(m.atom_coords()) - start).max()))

    with pytest.raises(Stop) as stopped:
        NA.derivative_couplings(solve, mol, numerics=numerics(fd_step=HALF))
    assert stopped.value.args[0] == pytest.approx(HALF, rel=1e-12)


def test_the_herzberg_teller_step_reads_ht_step():
    mol, _ = water()
    state = HarmonicState(
        mol, np.full(3, 0.01),
        np.linalg.qr(np.random.default_rng(1).normal(size=(9, 3)))[0],
        np.ones(3), 'test')
    reach = {}

    def run(**kw):
        def mapped(fn, mols):
            mols = list(mols)
            reach[kw.get('tag')] = float(np.abs(
                np.asarray(mols[1].atom_coords()
                           - mols[0].atom_coords())).max())
            return [np.zeros(3)] * len(mols)
        kw.pop('tag', None)
        return mapped

    for tag, kw in (('default', {}), ('own', {'numerics': Numerics(
            properties={'ht_step': 0.025})}), ('explicit', {'step': 0.1})):
        def mapped(fn, mols, tag=tag):
            mols = list(mols)
            reach[tag] = float(np.abs(np.asarray(
                mols[1].atom_coords() - mols[0].atom_coords())).max())
            return [np.zeros(3)] * len(mols)
        dipole_derivative(lambda m: np.zeros(3), state, 'ground',
                          map_fn=mapped, **kw)
    assert reach['own'] == pytest.approx(0.5 * reach['default'], rel=1e-12)
    assert reach['explicit'] == pytest.approx(2.0 * reach['default'],
                                              rel=1e-12)


def test_no_signature_takes_a_step_default_from_a_constant():
    names = {'NUCLEAR_FD_STEP', 'HT_FD_STEP'}
    for module in (H, MH, NA, inspect.getmodule(dipole_derivative)):
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                defaults = node.args.defaults + node.args.kw_defaults
                hit = {n.id for d in defaults if d is not None
                       for n in ast.walk(d) if isinstance(n, ast.Name)}
                assert not hit & names, (module.__name__, node.name, hit)


# ---- the step check flags -----------------------------------------------

def test_the_step_check_flags_a_surface_rough_on_the_step_scale():
    coarse = {'step': 1e-3, 'asymmetry': 1.365e-1, 'asymmetry_2h': 3.252e-1}
    with pytest.warns(HessianStepScaling, match='grows by 2.38'):
        check_step_scaling(coarse)
    assert coarse['hessian_step_scaling']
    assert [f['flag'] for f in coarse['flags']] == ['hessian_step_scaling']
    floor = {'step': 1e-3, 'asymmetry': 2.493e-5, 'asymmetry_2h': 9.600e-5}
    check_step_scaling(floor)
    assert not floor['hessian_step_scaling'] and 'flags' not in floor
    assert abs(floor['step_ratio'] - 3.85) < 0.01


def test_a_failed_step_check_keeps_the_hessian(monkeypatch):
    mol, build = water()
    monkeypatch.setattr(H, 'HESSIAN_FD_NOISE_REL', 0.0)
    monkeypatch.setattr(check_step_scaling, '__defaults__', ((1e3, 1e4),))
    info = {}
    with pytest.warns(HessianStepScaling):
        h = numerical_hessian(mol, build, info=info)
    assert h.shape == (3, 3, 3, 3) and np.isfinite(h).all()
    assert info['hessian_step_scaling']
    assert 'hessian_step_scaling' in [f['flag'] for f in info['flags']]
    assert info['gradients'] == 12 * mol.natm


# ---- numerical_hessian resumes --------------------------------------------

class Counting:
    """A factory counting its mean fields; stops after `limit` where given."""

    def __init__(self, build, limit=None):
        self.build, self.calls, self.limit = build, 0, limit

    def __call__(self, mol):
        if self.limit is not None and self.calls >= self.limit:
            raise Stop
        self.calls += 1
        return self.build(mol)


def test_numerical_hessian_needs_an_identity_to_keep_forces(tmp_path):
    mol, build = water()
    with pytest.raises(ValueError, match='identity'):
        numerical_hessian(mol, build, cache_dir=tmp_path)


def test_a_stopped_numerical_hessian_resumes_from_its_cache(tmp_path):
    mol, build = water()
    n = 6 * mol.natm
    ident = {'class': 'RHF', 'xc': None}
    whole = Counting(build)
    info = {}
    h = numerical_hessian(mol, whole, cache_dir=tmp_path, identity=ident,
                          info=info)
    assert len(list(tmp_path.glob('*.npz'))) == n
    assert info['forces_reused'] == 0
    # everything on disk: no displaced mean field is built (the one SCF is the
    # reference's, for the frozen pair layout) and the matrix is the same to
    # the bit
    again = Counting(build)
    info = {}
    h_again = numerical_hessian(mol, again, cache_dir=tmp_path,
                                identity=ident, info=info)
    assert again.calls == 1 and info['forces_reused'] == n
    assert np.array_equal(h_again, h)
    # a run stopped after five displaced forces (and the reference SCF) resumes
    # at the sixth
    fresh = tmp_path / 'stopped'
    first = Counting(build, limit=6)
    with pytest.raises(Stop):
        numerical_hessian(mol, first, cache_dir=fresh, identity=ident)
    assert len(list(fresh.glob('*.npz'))) == 5
    second = Counting(build)
    info = {}
    h_resumed = numerical_hessian(mol, second, cache_dir=fresh,
                                  identity=ident, info=info)
    assert info['forces_reused'] == 5 and second.calls == n - 5 + 1
    assert_same_within(h_resumed, h, BAR, label='resumed against whole')


def test_a_force_of_another_numerical_hessian_is_refused(tmp_path):
    mol, build = water()
    ident = {'class': 'RHF', 'xc': None}
    numerical_hessian(mol, build, cache_dir=tmp_path, identity=ident)
    with pytest.raises(RuntimeError, match='another Hessian.*step'):
        numerical_hessian(mol, build, step=2 * NUCLEAR_FD_STEP,
                          cache_dir=tmp_path, identity=ident)
    with pytest.raises(RuntimeError, match='another Hessian.*conventions'):
        numerical_hessian(mol, build, cache_dir=tmp_path,
                          identity={'class': 'RKS', 'xc': 'b3lyp'})


# ---- the optimizer's one update and one trust rule -------------------------

def old_update(h, dx, dg):
    sy = dg @ dx
    if sy > 1e-10 * np.linalg.norm(dx) * np.linalg.norm(dg):
        hdx = h @ dx
        h = h + (np.outer(dg, dg) / sy - np.outer(hdx, hdx) / (dx @ hdx))
    return h


def test_the_bfgs_update_is_the_walkers_bit_for_bit():
    rng = np.random.default_rng(3)
    h = np.eye(6) * 0.5
    for _ in range(4):
        dx, dg = rng.normal(size=6) * 0.1, rng.normal(size=6) * 0.1
        dg = dg + 2.0 * dx
        assert np.array_equal(OPT.bfgs_update(h, dx, dg),
                              old_update(h, dx, dg))
    # negative curvature: skipped, the matrix itself
    assert OPT.bfgs_update(h, dx, -dx) is h


def test_there_is_one_bfgs_update_and_one_trust_rule_in_the_optimizer():
    source = inspect.getsource(OPT)
    assert source.count('np.outer(dg, dg)') == 1
    for literal in ('trust * 1.3', 'ratio > 0.75', 'ratio < 0.25'):
        assert literal not in source


def test_the_trust_radius_grows_holds_and_is_cut():
    f = OPT.adapted_trust
    assert f(0.1, 0.9, 0.3, 1e-3) == 0.1 * WALK_TRUST_GROW
    assert f(0.25, 0.9, 0.3, 1e-3) == 0.3
    assert f(0.1, 0.5, 0.3, 1e-3) == 0.1
    assert f(0.1, 0.1, 0.3, 1e-3) == 0.1 * WALK_TRUST_CUT
    assert f(0.001, 0.1, 0.3, 1e-3) == 1e-3
