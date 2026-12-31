"""The analytic BSE@G0W0 Hessian on the density-fitted factor
(`DFExcitedStateChain.hessian`, `RPABSESurface.hessian`) and the target it
stands on (`df_omega_tangent.DFOmegaTarget`).

Gates, on water / 6-31G (cc-pVDZ where the outside curve is probed: its
analytic continuation reads a tabulated basis) with cc-pVDZ-JKFIT for the mean
field and cc-pVDZ-RI for the factor, over the quasiparticle schemes of the
density-fitted surface:
  * the target's adjoints against the ones the force's reverse pass folds;
  * the target's tangent against a Richardson central difference of its own
    adjoints in (eps, B, <p|Sigma_x - v_xc|q>), the Casida problem solved again
    at every displaced point;
  * the Hessian against the Richardson difference of the same chain's force,
    its symmetry and translational invariance, its product with vectors;
  * the matrix-free solve's Hessian against the dense solve's;
  * the Hessian without the multiplier's own solves against the one with them;
  * E_0^dRPA + Omega against the difference of its own force;
  * the outside curve's second derivative;
  * the refusal of explicit residues;
  * the dense plasmon-pole route's Hessian on the same fit, to the pole
    model's error.
"""
import copy

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import (BSE_HESSIAN_DEGENERATE_ROOT_TOL,
                                         BSE_HESSIAN_NEAR_DEGENERATE_ROOT_TOL)
from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.qp_states import OutsideCurve
from src.gradients.dual import lift
from src.gradients.gwbse import quasi_boson_hamiltonian_tangent
from src.gradients.gwbse.dense_surfaces import DenseBSESurface
from src.gradients.gwbse.df_excited_state import DFExcitedStateChain
from src.gradients.gwbse.df_omega_tangent import CasidaKernel
from src.gradients.gwbse.rpa_bse_surface import RPABSESurface
from src.gradients.orbital_tangents import MOTangents
from src.gradients.rpa.df_factorization import DFFactorization
from tests.test_df_drpa_hessian import MO_STEP, RI, richardson
from tests.test_drpa_hessian import (AUX, STEP, central, df_rhf, kohn_sham,
                                     water)

PBE0 = kohn_sham('pbe0', fitted=True)
#: Wide enough that the switched pairs are on for water. The Kohn-Sham pair
#: rule reads `ks_block`, whose default range (a few mHa) holds no pair of
#: water's; PAIR_RULE is wide enough that it does.
WIDE = (0.2, 0.9)
PAIR_RULE = (0.05, 0.2)
DIAGONAL = {'hamiltonian': False, 'switch': None}
A_SW = {'hamiltonian': True, 'switch': WIDE, 'outside_scissor': 'curve'}
F1 = {'hamiltonian': True, 'switch': None, 'offdiagonal': True,
      'outside_scissor': 'curve'}
A_SW_PAIRS = dict(A_SW, ks_block=PAIR_RULE)

#: name: (mean field, qp settings, chi0, spin, Tamm-Dancoff)
CASES = {
    'hf-diagonal-full': (df_rhf, DIAGONAL, 'frequency', 'singlet', False),
    'pbe0-diagonal-tda': (PBE0, DIAGONAL, 'frequency', 'singlet', True),
    'lrcwpbeh-diagonal-full': (kohn_sham('lrc-wpbeh', fitted=True), DIAGONAL,
                               'frequency', 'singlet', False),
    'pbe0-asw-full': (PBE0, A_SW, 'frequency', 'singlet', False),
    'pbe0-asw-triplet-time': (PBE0, A_SW, 'time_grid', 'triplet', True),
    'pbe0-asw-pair-rule': (PBE0, A_SW_PAIRS, 'frequency', 'singlet', True),
    'pbe0-f1-full': (PBE0, F1, 'frequency', 'singlet', False),
}


def numerics(qp, **more):
    return Numerics(isdf={'auxbasis': RI}, qp=dict(qp, residue_route='sop'),
                    bse=dict({'solver': 'dense'}, **more))


def molecule(qp):
    mol = water()
    if qp.get('outside_scissor') == 'curve':
        mol = gto.M(atom=mol.atom, unit='Bohr', basis='cc-pvdz', verbose=0)
    return mol


def chain(name, **more):
    factory, qp, chi0, spin, tda = CASES[name]
    return DFExcitedStateChain(molecule(qp), factory, spin=spin, bse_tda=tda,
                               numerics=numerics(qp, **more), chi0=chi0)


@pytest.fixture(scope='module', params=sorted(CASES))
def case(request):
    c = chain(request.param)
    hess, energy, record = c.hessian()
    return request.param, c, hess, energy, record


def target_of(c):
    mol, mf = c.mean_field(None, None)
    return c.hessian_target(mol, mf, 'test')[0]


def moved(t, eps, B, O):
    """The target at other (eps, B, O), its roots and its Casida vector
    solved again, on every frozen convention of `t`."""
    m = copy.copy(t)
    m.eps, m.B, m.O = eps, B, O
    m._held_kernel = m._partials = None
    m._screen()
    m._settle_roots(t.roots)
    h = m._one_body(lift(eps), lift(O), m.wc)[0]
    k = CasidaKernel(h, B, m.W, m.nocc, m.kappa, m.tda)
    no, nv = m.nocc, m.norb - m.nocc
    n = no * nv
    unit, zero = np.eye(n).reshape(n, no, nv), np.zeros((no, nv))
    A = np.array([k.action(e, zero)[0].v.ravel() for e in unit]).T
    if m.tda:
        om, z = np.linalg.eigh(A)
        X, Y = z.T, np.zeros_like(z.T)
    else:
        Bm = np.array([k.action(zero, e)[0].v.ravel() for e in unit]).T
        s, u = np.linalg.eigh(A - Bm)
        half = (u * np.sqrt(s)) @ u.T
        w2, z = np.linalg.eigh(half @ (A + Bm) @ half)
        om = np.sqrt(w2)
        plus = half @ z / np.sqrt(om)
        minus = np.linalg.solve(half, z) * np.sqrt(om)
        X, Y = 0.5 * (plus + minus).T, 0.5 * (plus - minus).T
    m.om, m.omega = om, float(om[t.root])
    m.X, m.Y = X.reshape(-1, no, nv), Y.reshape(-1, no, nv)
    return m


def test_partials_are_the_forces_adjoints(case):
    c = case[1]
    mol, mf = c.mean_field(None, None)
    root, shared, solution = c.follower.tracked(mol, mf)
    e, b, _ = c.hessian_target(mol, mf, 'test')[0].partials()
    st = c.reverse.root_state(shared, solution, root, release_tape=False)

    def sym(x):
        return 0.5 * (x + x.transpose(0, 2, 1))
    assert np.abs(e - st.eps_bar).max() < 1e-8
    assert np.abs(sym(b) - sym(np.asarray(st.x_bar))).max() < 1e-8


def test_target_tangent_is_its_finite_difference(case):
    c = case[1]
    t = target_of(c)
    rng = np.random.default_rng(3)
    deps = 0.1 * rng.normal(size=t.eps.shape)
    dB = 0.1 * rng.normal(size=t.B.shape) * np.abs(t.B).max()
    dB = 0.5 * (dB + dB.transpose(0, 2, 1))
    dO = 0.1 * rng.normal(size=t.O.shape)
    dO = 0.5 * (dO + dO.T) * float(c.is_ks)

    def flat(e, b, w):
        w = np.zeros_like(t.O) if w is None else w
        return np.concatenate([e, 0.5 * (b + b.transpose(0, 2, 1)).ravel(),
                               w.ravel()])

    def at(s):
        return flat(*moved(t, t.eps + s * deps, t.B + s * dB,
                           t.O + s * dO).partials())
    assert np.abs(at(0.0) - flat(*t.partials())).max() < 1e-9
    got, fd = flat(*t.tangent(deps, dB, dO)), richardson(at, MO_STEP)
    print(f'\n{case[0]}: max |tangent - FD| {np.abs(got - fd).max():.2e} of '
          f'{np.abs(got).max():.2e}')
    assert np.abs(got - fd).max() < 1e-6 * np.abs(got).max()


def test_a_case_forms_the_pair_rules_blocks(monkeypatch):
    """The gates of this file reach the pair rule only where a coupled pair
    lies in its range and its pole gate lets the block through."""
    formed = []
    grouped = quasi_boson_hamiltonian_tangent.jet_components

    def recorded(pairs):
        groups = grouped(pairs)
        formed.append([[(pr['p'], pr['q'], round(pr['beta'].v, 3))
                        for pr in g] for g in groups])
        return groups
    monkeypatch.setattr(quasi_boson_hamiltonian_tangent, 'jet_components',
                        recorded)
    target_of(chain('pbe0-asw-pair-rule')).partials()
    print(f'\npairs taken at one energy, with their weights: {formed[0]}')
    assert formed[0]
    formed.clear()
    target_of(chain('pbe0-asw-full')).partials()
    assert not any(formed)


def test_hessian_is_the_derivative_of_the_gradient(case):
    name, c, hess, _, record = case
    mol, worst = c.mol0, 0.0
    on_knots = CASES[name][1].get('outside_scissor') == 'curve'
    # on this diagonal LRC-wPBEh surface the energy itself steps by 1.2e-7 Ha
    # between 1.5e-3 and 2e-3 Bohr along one of the coordinates below
    wide = STEP / 2 if name.startswith('lrcwpbeh') else STEP
    steps = (wide, wide / 2, wide / 4) if on_knots else (wide, wide / 2)
    plain = np.zeros(len(steps))
    for iatm, x in ((0, 0), (1, 1), (2, 2)):
        d = [central(c, mol, iatm, x, h) for h in steps]
        ref = hess[iatm, :, x, :]
        plain = np.maximum(plain, [np.abs(ref - k).max() for k in d])
        # the outside curve is C2 and its knots sit on orbital energies of
        # this geometry: a central difference there errs in h as well as h^2
        fd = ((8.0 * d[2] - 6.0 * d[1] + d[0]) / 3.0 if on_knots
              else (4.0 * d[1] - d[0]) / 3.0)
        worst = max(worst, np.abs(ref - fd).max())
    print(f'\n{name}: omega {record["omega"]:.6f}, root gap '
          f'{record["root_gap"]:.4f}, max |H - FD| {worst:.2e} Ha/Bohr^2; '
          'plain central differences at '
          + ', '.join(f'h={h:.1e}: {e:.2e}' for h, e in zip(steps, plain)))
    assert worst < 1e-6


def test_identities_and_products_with_vectors(case):
    _, c, hess, energy, _ = case
    n = 3 * c.mol0.natm
    flat = hess.transpose(0, 2, 1, 3).reshape(n, n)
    assert np.abs(flat - flat.T).max() < 1e-7
    assert np.abs(hess.sum(axis=1)).max() < 1e-7
    v = np.random.default_rng(1).normal(size=(n, 2))
    hv, e, _ = c.hessian_vectors(v)
    assert abs(e - energy) < 1e-10
    assert np.abs(hv - flat @ v).max() < 1e-8


@pytest.mark.parametrize('name', ['pbe0-asw-full', 'pbe0-diagonal-tda'])
def test_matrix_free_solve_gives_the_dense_hessian(name):
    v = np.random.default_rng(5).normal(size=(9, 2))
    ref = chain(name).hessian_vectors(v)[0]
    c = chain(name, solver='davidson', nroots=4, conv_tol=1e-9)
    assert not target_of(c).whole
    got = c.hessian_vectors(v)[0]
    print(f'\n{name}: matrix-free - dense {np.abs(got - ref).max():.2e}')
    assert np.abs(got - ref).max() < 1e-6


def two_hydrogens(**bse):
    """The lowest triplet's Hessian record on two H2 molecules 15 Angstrom
    apart, their bonds 1e-3 Angstrom different: two local triplets a
    fraction of a mHa apart."""
    mol = gto.M(atom='H 0 0 0; H 0 0 0.740; H 15 0 0; H 15 0 0.741',
                basis='6-31g', verbose=0)
    c = DFExcitedStateChain(mol, df_rhf, spin='triplet', bse_tda=True,
                            numerics=Numerics(
                                isdf={'auxbasis': RI}, bse=bse,
                                qp=dict(DIAGONAL, residue_route='sop')))
    record = c.hessian()[2]
    return (record['root_gap'],
            {f['flag'] for f in record['numerical_flags']})


def test_the_gap_to_the_root_above_the_last_one_asked_for():
    """A matrix-free solve for the followed root alone still reports how far
    the next one is, and flags it where it is close."""
    gap, flags = two_hydrogens(solver='dense')
    assert (BSE_HESSIAN_DEGENERATE_ROOT_TOL < gap
            < BSE_HESSIAN_NEAR_DEGENERATE_ROOT_TOL)
    assert 'hessian_near_degenerate_state' in flags
    got, flags = two_hydrogens(solver='davidson', nroots=1, conv_tol=1e-9)
    print(f'\nroot gap: dense {gap:.3e}, matrix-free {got:.3e} Ha')
    assert abs(got - gap) < 1e-6
    assert 'hessian_near_degenerate_state' in flags


def test_the_multipliers_tangent_needs_no_solve(monkeypatch):
    """In the canonical gauge the trace with the orbital rotations stands for
    the multiplier's tangent: the same Hessian as one solve per direction."""
    free = chain('pbe0-asw-full').hessian()[0]
    canonical = MOTangents.canonical

    def solved_for(self, what):
        out = canonical(self, what)
        out.is_canonical = False
        return out
    monkeypatch.setattr(MOTangents, 'canonical', solved_for)
    solved = chain('pbe0-asw-full').hessian()[0]
    miss = np.abs(free - solved).max()
    print(f'\nwithout and with the solve: {miss:.1e} Ha/Bohr^2')
    assert miss < 1e-8


def test_on_the_drpa_ground_state():
    mol = molecule(A_SW)
    settings = numerics(A_SW)
    s = RPABSESurface(mol, PBE0, numerics=settings,
                      factorization=DFFactorization.of(mol, settings,
                                                       'frequency'))
    hess, energy, _ = s.hessian()
    assert abs(energy - s.total_energy()) < 1e-10
    fd = (4.0 * central(s, mol, 1, 2, STEP / 2)
          - central(s, mol, 1, 2, STEP)) / 3.0
    assert np.abs(hess[1, :, 2, :] - fd).max() < 1e-6


def test_outside_curve_curvature():
    knots = ((-20.0, 0.4), (-2.0, 0.31), (-1.4, 0.25), (-0.9, 0.12),
             (-0.7, 0.1))
    curve = OutsideCurve('occupied', (0,), 4, knots)
    assert len(curve.clusters()) == 2
    e = np.array([-21.0, -19.9, -12.0, -5.0, -2.2, -1.9, -1.41, -1.0, -0.8,
                  -0.4])
    fd = richardson(lambda s: curve(e + s)[1], 1e-3)
    assert np.abs(curve.curvature(e) - fd).max() < 1e-7
    assert not np.any(OutsideCurve('occupied', (0,), 4,
                                   knots[:1]).curvature(e))


def test_explicit_residues_are_refused():
    settings = Numerics(isdf={'auxbasis': RI},
                        qp=dict(DIAGONAL, residue_route='explicit'))
    c = DFExcitedStateChain(water(), df_rhf, numerics=settings)
    with pytest.raises(NotImplementedError, match='residue route'):
        c.hessian()


def test_dense_route_on_the_same_fit():
    """The roots of the frontier orbitals on both routes, on one fit, every
    other orbital at its mean-field energy: the routes differ in the
    self-energy alone, the pole model against the plasmon poles, so the
    Hessians agree to that model's error, as energy and force do."""
    mol, solved = water(), [2, 3, 4, 5, 6]
    settings = Numerics(isdf={'auxbasis': AUX}, bse={'solver': 'dense'},
                        qp=dict(DIAGONAL, window=solved, residue_route='sop'))
    c = DFExcitedStateChain(mol, df_rhf, bse_tda=True, chi0='frequency',
                            numerics=settings)
    c.conventions.outside_probe = {}
    c.conventions.outside_shift = {p: 0.0 for p in range(mol.nao)
                                   if p not in solved}
    d = DenseBSESurface(mol, 'BSEtda@GW', 0, qp_orbs=solved, scf=df_rhf,
                        auxbasis=AUX, ground='dft', numerics=settings)
    (gc, ec), (gd, ed) = c.total_gradient(mol)[:2], d.total_gradient(mol)[:2]
    hc, hd = c.hessian()[0], d.hessian()[0]
    force, hess = np.abs(gc - gd).max(), np.abs(hc - hd).max()
    print(f'\ncubic - dense: E {ec - ed:+.2e} Ha, force {force:.2e} Ha/Bohr, '
          f'Hessian {hess:.2e} of {np.abs(hd).max():.2f} Ha/Bohr^2')
    assert abs(ec - ed) < 1e-4
    assert force < 1e-4
    assert hess < 1e-3
