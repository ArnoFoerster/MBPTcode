"""The frozen excited-state surface is invariant to rigid motion.

The interpolation clouds of the ISDF factors are turned by frames frozen at
the reference geometry R0. The frames turn with the Kabsch rotation of the
geometry onto R0 (`src.Base.geometry.body_frame`), and the force carries that
rotation's derivative. Held in the lab frame, a rigid rotation would move the
molecule against its own clouds: the energy would change under the rotation
and the force would carry a net torque.

Gated on C1 water/cc-pVDZ, Hartree-Fock references (no exchange-correlation
grid, whose pyscf quadrature is itself lab-fixed), at a rotation of 25 degrees
about a generic axis plus a translation:
  - the Kabsch rotation follows a rigid motion, is the identity bit for bit
    at its reference, and its adjoint is its derivative;
  - on every route (the contour-deformation chain for S1 and T1; the
    production declaration with SOP residues, Davidson and the row fit
    sliced, on a DF and on an ISDF-K mean field, for S0, S1 and T1; the ISDF
    dRPA ground state; the dense DF route) the energy is invariant, the force
    rotates with the molecule and carries no net force or torque;
  - the force is the derivative of its energy at the rotated geometry,
    along a generic direction and along a rigid rotation;
  - at R0 the points and the energy are the lab-frame convention's to a few
    ulp (two chains built and solved apart);
  - negative control: with the frames held in the lab frame the energy moves
    under the rotation and the force carries a torque.
"""
import os
import sys
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.geometry import body_frame
from src.Base.geometry.body_frame import BodyFrame, aligned_displacement, kabsch_rotation
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import (BODY_FRAME_KABSCH_BEND,
                                         BODY_FRAME_LINEAR_BEND,
                                         SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.declaration import Excitation, GroundState, QPStates
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.Base.numerics.numerics import Numerics, numerics_of
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.gwbse.state_manifold import StateManifold
from src.properties.excitations import SurfaceSpec, surface_of
from src.properties.optimize import translation_rotation_basis
from src.gradients.gwbse.surface_factory import potential_energy_surface
from tests.isdf_test_grid import g1, g1_numerics
from tests.pins import assert_same, isdf_gradient_bar
from tests.molecules import WATER_C1

BASIS = 'cc-pvdz'
#: Water with no symmetry, so no component of a force vanishes by symmetry.
H2O_C1 = WATER_C1
KEYS = (('singlet', 0), ('triplet', 0))
AXIS, DEGREES = (1.0, 2.0, 3.0), 25.0
SHIFT = np.array([0.3, -0.2, 0.4])
#: Energy invariance, Ha: the rotated geometry repeats R0's arithmetic up to
#: the rotation of every integral, which moves the last bits only.
ENERGY_TOL = 1e-10
#: Net force and torque of an analytic force, Ha/Bohr: sums of the branches'
#: own rounding, far below the fit's floor.
RIGID_TOL = 1e-10
#: Step and five-point stencil of the finite differences, Bohr.
FD_STEP = 1e-4
#: Step of the finite difference along a rotation generator, Bohr: the energy
#: is flat there to within its noise, so the step is set by that noise and
#: not by the curvature.
RIGID_FD_STEP = 2e-4


def rhf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis=BASIS + '-ri')
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.max_cycle = 200
    mf.kernel()
    return mf


def isdf_rhf(mol):
    """An ISDF-K mean field converged past `rhf`: Omega is not variational in
    the orbitals, and at conv_tol_grad 1e-11 this SCF's residual puts 2e-8
    Ha/Bohr into the five-point difference of S1 along a rotation (9e-10 at
    1e-13)."""
    mf = isdf_jk_with_force(scf.RHF(mol), auxbasis=BASIS + '-ri', counts=g1(mol))
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-14, 1e-13, 400
    mf.kernel()
    assert mf.converged
    return mf


def water():
    return gto.M(atom=H2O_C1, basis=BASIS, verbose=0)


def rotation(axis=AXIS, degrees=DEGREES):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(degrees)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * kx @ kx


def at(mol, coords):
    m = mol.copy()
    m.set_geom_(coords, unit='Bohr')
    m.build(False, False)
    return m


def moved(mol, rot=None, shift=SHIFT):
    """`mol` turned by `rot` about its centroid and translated by `shift`."""
    x = mol.atom_coords()
    c = x.mean(axis=0)
    rot = rotation() if rot is None else rot
    return at(mol, (x - c) @ rot.T + c + shift)


def rigid_part(mol, g):
    """|net force| and |torque| of the force `g`."""
    tr = translation_rotation_basis(mol.atom_coords()) @ np.ravel(g)
    return float(np.linalg.norm(tr[:3])), float(np.linalg.norm(tr[3:]))


def five_point(energy, mol, direction, h=FD_STEP):
    """dE/dlambda along `direction` (normalized) at `mol`."""
    d = direction / np.linalg.norm(direction)
    v = [energy(at(mol, mol.atom_coords() + k * h * d)) for k in (-2, -1, 1, 2)]
    return (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * h), d


def lab_frames(monkeypatch):
    """Frames held in the lab frame, with no rotation term."""
    monkeypatch.setattr(body_frame.BodyFrame, 'rotation',
                        lambda self, coords: None)
    monkeypatch.setattr(body_frame.BodyFrame, 'rotation_adjoint',
                        lambda self, coords, q_bar: np.zeros_like(coords))


# ------------------------------------------------------------- the rotation
@pytest.mark.parametrize('planar', [False, True])
def test_the_kabsch_rotation_follows_a_rigid_motion(planar):
    rng = np.random.default_rng(3)
    ref = rng.normal(size=(5, 3))
    if planar:
        ref[:, 2] = 0.0
    frame = BodyFrame(ref)
    assert frame.rotation(ref) is None, 'the reference reads its own bits'
    rot = rotation()
    x = (ref - ref.mean(0)) @ rot.T + SHIFT
    q = frame.rotation(x)
    assert np.abs(q - rot.T).max() < 1e-13
    assert np.abs((ref - ref.mean(0)) @ q - (x - x.mean(0))).max() < 1e-13
    assert aligned_displacement(ref, x) < 1e-13


@pytest.mark.parametrize('planar', [False, True])
@pytest.mark.parametrize('where', ['reference', 'displaced'])
def test_the_rotation_adjoint_is_its_derivative(planar, where):
    rng = np.random.default_rng(5)
    ref = rng.normal(size=(5, 3))
    if planar:
        ref[:, 2] = 0.0
    x = ref if where == 'reference' else ref + 0.2 * rng.normal(size=ref.shape)
    q_bar = rng.normal(size=(3, 3))
    g = BodyFrame(ref).rotation_adjoint(x, q_bar)
    h, fd = 1e-6, np.zeros_like(x)
    for i in range(len(x)):
        for a in range(3):
            d = np.zeros_like(x)
            d[i, a] = h
            fd[i, a] = (np.sum(q_bar * kabsch_rotation(ref, x + d))
                        - np.sum(q_bar * kabsch_rotation(ref, x - d))) / (2 * h)
    assert np.abs(g - fd).max() < 1e-8


def test_a_linear_reference_turns_with_its_axis():
    """A linear reference turns its conventions by the smallest rotation of
    its axis onto the geometry's: the identity at the reference, the rigid
    rotation itself on the axis, smooth off the line, and its adjoint is its
    derivative there (a bent geometry, where the twist is determined)."""
    ref = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4], [0.0, 0.0, 2.9]])
    frame = BodyFrame(ref)
    assert frame.linear and not frame.fixed
    assert frame.rotation(ref) is None
    turned = ref @ rotation().T + SHIFT
    q = frame.rotation(turned)
    assert np.abs(q @ q.T - np.eye(3)).max() < 1e-14
    assert abs(np.linalg.det(q) - 1.0) < 1e-14
    assert np.abs(frame.axis @ q - frame.axis @ rotation().T).max() < 1e-14
    rng = np.random.default_rng(3)
    x = turned + 0.05 * rng.normal(size=ref.shape)
    q_bar = rng.normal(size=(3, 3))
    g = frame.rotation_adjoint(x, q_bar)
    # the twist is read from bends of a few thousandths of a Bohr, so its
    # third derivatives are large: a central difference at 1e-6 misses by its
    # h^2 term (about 1e-6 here); Richardson at 1e-6 and 5e-7 by 5e-10

    def central(h):
        fd = np.zeros_like(x)
        for i in range(len(x)):
            for a in range(3):
                d = np.zeros_like(x)
                d[i, a] = h
                fd[i, a] = (np.sum(q_bar * frame.rotation(x + d))
                            - np.sum(q_bar * frame.rotation(x - d))) / (2 * h)
        return fd

    fd = (4 * central(5e-7) - central(1e-6)) / 3
    assert np.abs(g - fd).max() < 1e-8
    assert np.abs(g.sum(axis=0)).max() < 1e-12


#: Four atoms on the z axis, Bohr.
CHAIN = np.array([[0.0, 0.0, -2.6], [0.0, 0.0, -1.3],
                  [0.0, 0.0, 1.3], [0.0, 0.0, 2.6]])


def bent_chain(ratio, plane=0.0):
    """CHAIN with its end atoms moved off the line so that its second
    principal spread is `ratio` of its first, bent in the plane turned by
    `plane` degrees about z from xz."""
    x = CHAIN.copy()
    a = np.radians(plane)
    x[[0, 3], :2] = 1e-3 * np.array([np.cos(a), np.sin(a)])
    s = body_frame.principal_spreads(x)
    x[[0, 3], :2] *= ratio * s[0] / s[1]
    return x


@pytest.mark.parametrize('ratio, mode', [
    (0.0, 'axial'), (1e-5, 'axial'), (2e-3, 'axial'), (3e-2, 'axial'),
    (0.999 * BODY_FRAME_LINEAR_BEND, 'axial'), (0.15, 'blend'),
    (BODY_FRAME_KABSCH_BEND, 'kabsch'), (0.3, 'kabsch')])
def test_a_reference_takes_its_frame_by_its_bend(ratio, mode):
    """A walk's minimum on a linear molecule is linear only to its
    convergence: a reference bent by at most BODY_FRAME_LINEAR_BEND of its
    length takes the axial frame, one bent by at least BODY_FRAME_KABSCH_BEND
    Kabsch, and the band between their blend; none is flagged, and each is
    the identity at its reference with a finite adjoint there."""
    ref = bent_chain(ratio)
    s = body_frame.principal_spreads(ref)
    assert s[1] == pytest.approx(ratio * s[0], rel=1e-2, abs=1e-14)
    flags = []
    with collecting(flags):
        frame = BodyFrame(ref)
    assert frame.mode == mode and frame.linear == (mode == 'axial')
    assert flags == []
    assert frame.rotation(ref) is None
    q_bar = np.random.default_rng(5).normal(size=(3, 3))
    g = frame.rotation_adjoint(ref, q_bar)
    assert np.all(np.isfinite(g))
    assert np.abs(g.sum(axis=0)).max() < 1e-12


def test_a_kabsch_reference_is_the_kabsch_rotation_bit_for_bit():
    """A reference bent by at least BODY_FRAME_KABSCH_BEND keeps the frame it
    had: kabsch_rotation itself, the same bits."""
    ref = bent_chain(0.3)
    x = ref @ rotation().T + SHIFT + 0.02 * np.random.default_rng(2).normal(size=ref.shape)
    assert np.array_equal(BodyFrame(ref).rotation(x), body_frame.kabsch_rotation(ref, x))


@pytest.mark.parametrize('ratio, plane', [(0.0, 45.0), (3e-2, 70.0), (0.15, 60.0)])
def test_the_twist_turns_with_a_rigid_motion_modulo_its_clouds(ratio, plane):
    """The axial frame turns with a rigid motion up to a twist about the
    axis by a multiple of 90 degrees (which its C4-closed clouds do not
    see) and by the untracked (1 - w) theta, w near 1 at a clear bend; the
    blend's winding twist turns with it outright, and both adjoints are the
    derivatives, across the 90-degree jump of the axial reading too."""
    frame = BodyFrame(bent_chain(ratio))
    x = bent_chain(3e-2, plane=plane) + 0.01 * np.random.default_rng(4).normal(size=CHAIN.shape)
    moved = x @ rotation().T + SHIFT
    u = body_frame.principal_axis(moved, toward=frame.axis)
    target = frame.rotation(x) @ rotation().T
    turns = range(4) if frame.mode == 'axial' else range(1)
    miss = min(np.abs(frame.rotation(moved) @ body_frame._twist(u, k * np.pi / 2) - target).max()
               for k in turns)
    assert miss < 2.0 * np.pi * (1.0 - frame.twist_weight(x)) + 1e-12
    q_bar = np.random.default_rng(6).normal(size=(3, 3))
    g = frame.rotation_adjoint(x, q_bar)
    h, fd = 1e-6, np.zeros_like(x)
    for i in range(len(x)):
        for a in range(3):
            d = np.zeros_like(x)
            d[i, a] = h
            fd[i, a] = (np.sum(q_bar * frame.rotation(x + d))
                        - np.sum(q_bar * frame.rotation(x - d))) / (2 * h)
    assert np.abs(g - fd).max() < 1e-8


@pytest.mark.parametrize('bend', [1e-3, 1e-4])
def test_a_nearly_linear_reference_differentiates_where_its_bend_turned(bend):
    """A reference bent 2e-3, a geometry bent `bend` with the bend plane
    turned by 90 degrees about the line (a walk's next steps toward a linear
    minimum): the Kabsch denominator there is about s_1 s_1', 2e-6 and 2e-7 of
    s_0^2, and refuses below BODY_FRAME_MIN_SPREAD; the axis frame's adjoint
    is its derivative at both."""
    ref, x = bent_chain(2e-3), bent_chain(bend, plane=90.0)
    if bend < 1e-3:
        with pytest.raises(ValueError, match='nearly. linear'):
            kabsch_frame(ref).rotation_adjoint(x, np.eye(3))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        frame = BodyFrame(ref)
    assert frame.linear
    q_bar = np.random.default_rng(5).normal(size=(3, 3))
    g = frame.rotation_adjoint(x, q_bar)
    # the twist is read from bends of a few thousandths of a Bohr, so its
    # third derivatives are large: a central difference at 1e-6 misses by its
    # h^2 term (about 1e-6 here); Richardson at 1e-6 and 5e-7 by 5e-10

    def central(h):
        fd = np.zeros_like(x)
        for i in range(len(x)):
            for a in range(3):
                d = np.zeros_like(x)
                d[i, a] = h
                fd[i, a] = (np.sum(q_bar * frame.rotation(x + d))
                            - np.sum(q_bar * frame.rotation(x - d))) / (2 * h)
        return fd

    fd = (4 * central(5e-7) - central(1e-6)) / 3
    assert np.abs(g - fd).max() < 1e-8
    assert np.abs(g.sum(axis=0)).max() < 1e-12


def kabsch_frame(ref):
    """A BodyFrame on `ref` held to the Kabsch rotation whatever its bend."""
    frame = BodyFrame.__new__(BodyFrame)
    frame.reference = np.array(ref, float)
    frame.fixed, frame.linear, frame.axis = False, False, None
    frame.mode = 'kabsch'
    return frame


def test_a_single_atom_keeps_the_lab_frame():
    frame = BodyFrame(np.zeros((1, 3)))
    assert frame.fixed
    assert frame.rotation(np.ones((1, 3))) is None
    assert not np.any(frame.rotation_adjoint(np.ones((1, 3)), np.ones((3, 3))))


# ------------------------------------------------------------ the surfaces
def cd_route(spin):
    """The contour-deformation chain, total energy and force at `mol`."""
    mol = water()
    chain = ExcitedStateChain(mol, rhf, spin=spin, bse_tda=spin == 'triplet', numerics=g1_numerics(mol))

    def energy(m):
        return chain.energy(m)[0]

    def gradient(m):
        return chain.total_gradient(m)[0]
    return mol, energy, gradient


def production_surface(factory):
    """The production declaration on a Hartree-Fock reference."""
    spec = SurfaceSpec(
        GroundState('dft', 'hf'), environment=None, chi0='space-time',
        residues='sop', solver='davidson', factorization='isdf',
        qp_states=QPStates('admitted'),
        numerics=numerics_of({'grid_accuracy': 'G1', 'bse_adjoint': 'grid', 'nroots': 4,
                  'sliced': True, 'fit': 'rows'}))
    mol = water()
    return mol, surface_of(spec, Excitation('singlet'), mol, factory)


def evaluated(surface, mol, gradients=KEYS):
    """One evaluation on `surface`'s frozen conventions, its own root
    following; {name: (energy, force)} for S0, S1 and T1."""
    ev = StateManifold(surface, states=KEYS).evaluate(mol, gradients=gradients)
    out = {'S0': (float(ev.mf.e_tot), ev.g0)}
    for name, k in zip(('S1', 'T1'), KEYS):
        out[name] = (float(ev.energy[k]),
                     None if k not in gradients else ev.gradient[k])
    return out


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_the_cd_chain_is_invariant_and_its_force_exact(spin):
    warnings.simplefilter('ignore')
    mol, energy, gradient = cd_route(spin)
    g0 = gradient(mol)
    e0 = energy(mol)
    force, torque = rigid_part(mol, g0)
    assert force < RIGID_TOL and torque < RIGID_TOL, (force, torque)
    m2 = moved(mol)
    assert abs(energy(m2) - e0) < ENERGY_TOL
    g2 = gradient(m2)
    assert np.abs(g2 - g0 @ rotation().T).max() < isdf_gradient_bar()
    rng = np.random.default_rng(0)
    for direction in (rng.normal(size=g2.shape),
                      translation_rotation_basis(m2.atom_coords())[4]
                      .reshape(-1, 3)):
        fd, d = five_point(energy, m2, direction)
        assert abs(fd - float((g2 * d).sum())) < isdf_gradient_bar()


@pytest.mark.parametrize('factory', [rhf, isdf_rhf], ids=['df', 'isdf-k'])
def test_the_production_surface_is_invariant(factory):
    """S0, S1 and T1 of the production declaration, on a DF and on an ISDF-K
    mean field. The force is invariant where its components along the six
    translation and rotation generators vanish (RIGID_TOL); the one finite
    difference along a rotation is taken at RIGID_FD_STEP, because at
    FD_STEP the five-point stencil amplifies the energies' 1e-12 Ha noise to
    about 1e-8 Ha/Bohr, the bar itself."""
    warnings.simplefilter('ignore')
    mol, surface = production_surface(factory)
    here = evaluated(surface, mol)
    m2 = moved(mol)
    there = evaluated(surface, m2)
    rot = rotation()
    for name in ('S0', 'S1', 'T1'):
        (e0, g0), (e2, g2) = here[name], there[name]
        force, torque = rigid_part(mol, g0)
        assert force < RIGID_TOL and torque < RIGID_TOL, (name, force, torque)
        assert abs(e2 - e0) < ENERGY_TOL, (name, e2 - e0)
        assert np.abs(g2 - g0 @ rot.T).max() < isdf_gradient_bar(), name
        generators = translation_rotation_basis(m2.atom_coords())
        along = generators @ np.ravel(g2)
        assert np.abs(along).max() < RIGID_TOL, (name, along)
    # the force at the rotated geometry is the derivative of its energy
    g2 = there['S1'][1]
    fd, d = five_point(
        lambda m: evaluated(surface, m, gradients=())['S1'][0], m2,
        translation_rotation_basis(m2.atom_coords())[5].reshape(-1, 3),
        h=RIGID_FD_STEP)
    assert abs(fd - float((g2 * d).sum())) < isdf_gradient_bar()


def test_the_drpa_ground_state_is_invariant():
    warnings.simplefilter('ignore')
    mol = water()
    chain = RPAGroundStateChain(mol, rhf, numerics=Numerics(isdf={'counts': g1(mol)}))
    e0, g0 = chain.total_energy(mol), chain.total_gradient(mol)[0]
    force, torque = rigid_part(mol, g0)
    assert force < RIGID_TOL and torque < RIGID_TOL, (force, torque)
    m2 = moved(mol)
    assert abs(chain.total_energy(m2) - e0) < ENERGY_TOL
    assert np.abs(chain.total_gradient(m2)[0] - g0 @ rotation().T).max() \
        < isdf_gradient_bar()


def test_the_dense_df_route_is_invariant():
    """No interpolation grid, so nothing was lab-fixed: the scope check. The
    post-SCF fit in the mean field's own auxiliary basis, so the force
    differentiates the energy's one functional."""
    warnings.simplefilter('ignore')
    mol = water()
    surface = potential_energy_surface(
        mol, rhf, ground_state=GroundState('rpa', 'hf'),
        excitation=Excitation('singlet'), chi0='dense-qb', factorization='df',
        numerics=numerics_of({'auxbasis': BASIS + '-ri'}))
    e0, g0 = surface.total_energy(mol), surface.total_gradient(mol)[0]
    force, torque = rigid_part(mol, g0)
    assert force < RIGID_TOL and torque < RIGID_TOL, (force, torque)
    m2 = moved(mol)
    assert abs(surface.total_energy(m2) - e0) < ENERGY_TOL


# ------------------------------------------- R0 and the lab-frame convention
def test_r0_is_the_lab_frame_convention_bit_for_bit(monkeypatch):
    warnings.simplefilter('ignore')
    mol, energy, _ = cd_route('singlet')
    chain_points = ExcitedStateChain(mol, rhf, numerics=g1_numerics(mol)).coords(mol)
    e_body = energy(mol)
    lab_frames(monkeypatch)
    mol2, energy2, _ = cd_route('singlet')
    # a second chain's grid, SCF and solve: the same to a few ulp
    assert_same(energy2(mol2), e_body, quantity='energy',
                label='R0 lab frames')
    assert_same(ExcitedStateChain(mol2, rhf, numerics=g1_numerics(mol2)).coords(mol2),
                chain_points, unit='1', quantity='root', label='R0 points')


def test_lab_frames_fail_the_invariance_gate(monkeypatch):
    """The negative control: lab-fixed frames move under a rotation."""
    warnings.simplefilter('ignore')
    lab_frames(monkeypatch)
    mol, energy, gradient = cd_route('singlet')
    e0 = energy(mol)
    _, torque = rigid_part(mol, gradient(mol))
    assert torque > 1e3 * RIGID_TOL, torque
    assert abs(energy(moved(mol)) - e0) > 1e3 * ENERGY_TOL


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))


def test_a_blended_frame_warns_where_its_twist_is_near_degenerate():
    """A moderately bent reference (blend) read at a geometry bent in a
    pattern nearly orthogonal to its own (the end atoms to opposite sides, the
    reference's to the same side, mixed with 1e-4 of the reference's) has
    |Z| about 9 Z_0, below BODY_FRAME_NEAR_DEGENERATE Z_0: its force warns
    (BodyFrameNearDegenerate) and stays finite (below about 5 Z_0 the Kabsch
    half refuses first); at its own bend turned by 90 degrees about the axis
    the twist is clear and it does not warn."""
    frame = BodyFrame(bent_chain(0.15))
    assert frame.mode == 'blend'
    a = bent_chain(0.15)
    x = a.copy()
    x[3, :2] *= -1.0
    x += 1e-4 * (a - x)
    q_bar = np.random.default_rng(7).normal(size=(3, 3))
    with pytest.warns(body_frame.BodyFrameNearDegenerate, match='force bound'):
        g = frame.rotation_adjoint(x, q_bar)
    assert np.isfinite(g).all()
    with warnings.catch_warnings():
        warnings.simplefilter('error', body_frame.BodyFrameNearDegenerate)
        frame.rotation_adjoint(bent_chain(0.15, plane=90.0), q_bar)
