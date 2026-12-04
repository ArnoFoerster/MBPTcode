"""The pieces of the complete nuclear derivative of a Tamm-Dancoff spin-orbit
element (`spin_vibronic.complete_derivatives`), each against what it must
equal:

- the element's weight and right-hand sides reproduce the element;
- the held roots' response is the spectral pseudo-inverse, and conjugate
  gradients on their complement complete it to the dense one;
- a root handed to the fold as a bra vector (`extra_bra`) gives the
  interstate numerator bit for bit, on the explicit and the grid adjoint,
  and a fold after it is bit for bit the one before (the seeds untouched);
- the response of a Davidson manifold (three roots held, the rest by
  conjugate gradients) folds to the dense manifold's (every root held);
- the weighted configuration term with the state-to-state weight is
  `configuration_coupling` (relative 1e-12), and the orbital rotation term of a
  fixed AO operator's MO element matches its finite difference;
- the operator's Richardson difference scatters below 1e-8 on the
  Breit-Pauli operator with RI-SOMF;
- the full BSE is refused by name;
- a rate table records a complete derivative's parts beside it, the path
  sums' paths.
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import (SCF_DIFFERENTIABLE_CONV_TOL,
                                         SCF_DIFFERENTIABLE_GRAD_TOL)
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.element_derivative import (ElementRequest,
                                                    conjugate_gradients,
                                                    extra_bra, fold_bra,
                                                    held_response)
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.state_following import CasidaSolution
from src.gradients.gwbse.state_manifold import StateManifold
from src.gradients.orbital_coupling import (configuration_coupling,
                                            rotation_contraction,
                                            weighted_configuration_coupling,
                                            _transition_weight)
from src.properties.spin_orbit import (element_rhs, element_weight,
                                       interstate_element,
                                       richardson_operator_derivative)
from src.properties.spin_vibronic import element_requests
from src.Base.numerics.constants import EXCITED_SPIN_FACTOR
from tests.isdf_test_grid import g1_numerics

WATER = 'O 0 0 0.11; H 0 0.76 -0.47; H 0.05 -0.74 -0.49'
S1, S2, T1 = ('singlet', 0), ('singlet', 1), ('triplet', 0)


def rhf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri')
    mf.conv_tol = SCF_DIFFERENTIABLE_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.max_cycle = 200
    mf.kernel()
    return mf


def chain_of(mol, solver, adjoint='grid', tda=True, nroots=3):
    bse = {'solver': solver, 'adjoint': adjoint}
    if solver == 'davidson':
        bse['nroots'] = nroots
    return ExcitedStateChain(mol, rhf, mf=rhf(mol), bse_tda=tda,
                             numerics=g1_numerics(mol, Numerics(bse=bse)))


@pytest.fixture(scope='module')
def water():
    return gto.M(atom=WATER, basis='cc-pvdz', verbose=0)


def antisymmetric(rng, n):
    a = rng.normal(size=(3, n, n))
    return a - a.transpose(0, 2, 1)


def test_weight_and_right_hand_sides_reproduce_the_element():
    rng = np.random.default_rng(3)
    nocc, nvir = 4, 7
    h = antisymmetric(rng, nocc + nvir)
    xs, xt = rng.normal(size=nocc * nvir), rng.normal(size=nocc * nvir)
    v = EXCITED_SPIN_FACTOR * interstate_element(h, nocc, xs, xt)
    g = element_weight(nocc, xs, xt)
    b_s, b_t = element_rhs(h, nocc, xs, xt)
    np.testing.assert_allclose(np.einsum('pq,xpq->x', g, h), v, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(b_s @ xs, v, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(b_t @ xt, v, rtol=1e-13, atol=1e-13)


def dense_case(n=40, k=6, seed=5):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    a = a + a.T + np.diag(np.linspace(2.0, 9.0, n))
    om, x = np.linalg.eigh(a)
    return a, om, x, rng.normal(size=(n, k))


def pseudo_inverse_response(a, om, x, root, b):
    keep = [j for j in range(len(om)) if j != root]
    q = x[:, keep]
    return -q @ ((q.T @ b) / (om[keep] - om[root])[:, None])


def test_held_response_is_the_spectral_pseudo_inverse():
    a, om, x, b = dense_case()
    sol = CasidaSolution(om, x, np.zeros_like(x), {})
    for root in (0, 2):
        z, _ = held_response(sol, root, b)
        np.testing.assert_allclose(z, pseudo_inverse_response(a, om, x, root, b),
                                   rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('root', (0, 1, 2))
def test_conjugate_gradients_complete_the_held_roots(root):
    a, om, x, b = dense_case()
    held = 3
    sol = CasidaSolution(om[:held], x[:, :held], np.zeros((len(om), held)), {})
    z_held, _ = held_response(sol, root, b)
    z_rest, info = conjugate_gradients(lambda v: a @ v, np.diag(a), x[:, :held],
                                       om[root], b)
    assert all(info['converged']) and info['curvature'] > 0
    ref = pseudo_inverse_response(a, om, x, root, b)
    np.testing.assert_allclose(z_held + z_rest, ref, rtol=1e-9,
                               atol=1e-9 * np.abs(ref).max())


def test_extra_bra_appends_columns_and_leaves_the_solution():
    _, om, x, _ = dense_case()
    sol = CasidaSolution(om.copy(), x.copy(), np.zeros_like(x), {'k': 1})
    z = np.arange(len(om), dtype=float)
    view, index = extra_bra(sol, z)
    assert index == x.shape[1]
    np.testing.assert_array_equal(view.x[:, :index], x)
    np.testing.assert_array_equal(view.x[:, index], z)
    assert np.isnan(view.omega[index]) and view.cache is sol.cache
    assert sol.x.shape == x.shape


@pytest.mark.parametrize('adjoint', ('grid', 'explicit'))
def test_a_root_as_bra_folds_bit_for_bit(water, adjoint):
    chain = chain_of(water, 'dense', adjoint=adjoint)
    mf = chain.mean_field(water, None)[1]
    shared, sol = chain.follower.forward(water, mf)
    try:
        ref, _ = chain.reverse.interstate_gradient_of(shared, sol, 1, 0, release_tape=False)
        got = fold_bra(chain.reverse, shared, sol, 0, sol.x[:, 1].copy())
        again, _ = chain.reverse.interstate_gradient_of(shared, sol, 1, 0, release_tape=False)
    finally:
        shared.release()
    np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(again, ref)


def element_sums(chain, pairs):
    man = StateManifold(chain, states=(S1, S2, T1))
    ev = man.evaluate(elements=lambda ev: [
        ElementRequest(('e', key, j), key, rhs)
        for key in (S1, T1) for j, rhs in enumerate(pairs[key][:, :2].T)])
    return {lab: got['held'] + got['rest'] for lab, got in ev.element_response.items()}, ev


def test_davidson_response_folds_to_the_dense_one(water):
    rng = np.random.default_rng(11)
    dense = chain_of(water, 'dense')
    n_ov = (water.nelectron // 2) * (dense.mean_field(water, None)[1].mo_coeff.shape[1]
                                     - water.nelectron // 2)
    rhs = {S1: rng.normal(size=(n_ov, 2)), T1: rng.normal(size=(n_ov, 2))}
    full, ev_d = element_sums(dense, rhs)
    held, ev_h = element_sums(chain_of(water, 'davidson', nroots=3), rhs)
    for lab, info in ((k, v['info']) for k, v in ev_h.element_response.items()):
        assert info['held'] == 3 and info['converged'], (lab, info)
        assert not np.any(ev_d.element_response[lab]['rest'])
    scale = max(np.abs(v).max() for v in full.values())
    for lab in full:
        np.testing.assert_allclose(held[lab], full[lab], rtol=0, atol=1e-6 * scale)


def test_full_bse_is_refused_by_name(water):
    man = StateManifold(chain_of(water, 'dense', tda=False), states=(S1, T1))
    with pytest.raises(ValueError, match='full BSE'):
        man.evaluate(elements=element_requests(
            {'two_electron': 'ri-somf', 'one_electron': 'breit-pauli', 'auxbasis': None},
            ((S1, T1),)))


@pytest.fixture(scope='module')
def water_rhf(water):
    mf = scf.RHF(water)
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
    return mf.run()


def test_weighted_configuration_is_configuration_coupling(water, water_rhf):
    rng = np.random.default_rng(2)
    nocc = water.nelectron // 2
    nvir = water_rhf.mo_coeff.shape[1] - nocc
    goo, gvv = rng.normal(size=(nocc, nocc)), rng.normal(size=(nvir, nvir))
    w = _transition_weight(goo, gvv, nocc, nocc + nvir)
    # Two calls each run their own Z-vector solve and integral derivatives,
    # which agree to the last few bits only on one BLAS: the bar is relative.
    np.testing.assert_allclose(
        weighted_configuration_coupling(water, water_rhf, nocc, w, Numerics()),
        configuration_coupling(water, water_rhf, nocc, goo, gvv, Numerics()),
        rtol=1e-12, atol=0)


def aligned_mo(mol, mf_ref, mf):
    """mf's coefficients with each orbital's sign set by its overlap with the
    reference's."""
    s = gto.intor_cross('int1e_ovlp', mf_ref.mol, mol)
    ov = np.einsum('mp,mn,np->p', mf_ref.mo_coeff, s, mf.mo_coeff)
    return mf.mo_coeff * np.sign(ov)


def test_rotation_term_matches_its_finite_difference(water, water_rhf):
    """V(R) = sum_pq G_pq (C^T M C)_pq for the AO dipole operator M (it moves
    with the basis): its orbital part is the full difference minus the one at
    the reference coefficients."""
    rng = np.random.default_rng(4)
    nocc = water.nelectron // 2
    norb = water_rhf.mo_coeff.shape[1]
    g = np.zeros((norb, norb))
    g[:nocc, :nocc] = rng.normal(size=(nocc, nocc))
    g[nocc:, nocc:] = rng.normal(size=(norb - nocc, norb - nocc))
    c0 = water_rhf.mo_coeff

    def at(dx):
        m = water.copy()
        m.set_geom_(water.atom_coords() + dx, unit='Bohr')
        m.build(False, False)
        mf = scf.RHF(m)
        mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
        mf.kernel(dm0=water_rhf.make_rdm1())
        op = m.intor('int1e_r', comp=3)[0]
        c = aligned_mo(m, water_rhf, mf)
        return float(np.sum(g * (c.T @ op @ c))), float(np.sum(g * (c0.T @ op @ c0)))

    op0 = c0.T @ water.intor('int1e_r', comp=3)[0] @ c0
    w = op0 @ g.T + op0.T @ g
    ana = rotation_contraction(water, water_rhf, nocc, w, Numerics())
    h = 1e-3
    for atom, x in ((0, 2), (1, 1), (2, 0)):
        dx = np.zeros((water.natm, 3))
        diffs = []
        for step in (2 * h, h):
            dx[atom, x] = step
            (fp, kp) = at(dx)
            dx[atom, x] = -step
            (fm, km) = at(dx)
            diffs.append(((fp - fm) - (kp - km)) / (2 * step))
        fd = (4 * diffs[1] - diffs[0]) / 3
        assert abs(ana[atom, x] - fd) < 1e-6 * max(1.0, abs(fd)), (atom, x, ana[atom, x], fd)


FORMALDEHYDE = 'C 0 0 0.0; O 0.05 -0.03 1.45; H 0.12 0.943 -0.588; H -0.20 -0.943 -0.588'


@pytest.fixture(scope='module')
def twisted_weight():
    mol = gto.M(atom=FORMALDEHYDE, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    rng = np.random.default_rng(9)
    nocc = mol.nelectron // 2
    g = element_weight(nocc, rng.normal(size=nocc * (mol.nao - nocc)),
                       rng.normal(size=nocc * (mol.nao - nocc)))
    return mol, mf.make_rdm1(), [mf.mo_coeff @ g @ mf.mo_coeff.T]


def operator_parts(case, term, **steps):
    mol, dm, weight = case
    numerics = Numerics(properties={'soc_one_electron': term['one_electron'],
                                    'soc_two_electron': term['two_electron'] or 'ri-somf',
                                    **steps})
    return richardson_operator_derivative(mol, dm, weight, term, numerics)


def test_operator_difference_scatters_below_1e8(twisted_weight):
    """Breit-Pauli with RI-SOMF: the Richardson difference at the default
    step and at half of it agree to 1e-8, term by term."""
    term = {'two_electron': 'ri-somf', 'one_electron': 'breit-pauli', 'auxbasis': None}
    default, record = operator_parts(twisted_weight, term)
    half, _ = operator_parts(twisted_weight, term, soc_operator_step=5e-3)
    for part in ('one_electron', 'two_electron'):
        assert record[part]['step_bohr'] == 1e-2
        assert record[part]['richardson_steps_bohr'] == [1e-2, 2e-2]
        assert record[part]['floor_relative'] == 2e-9
        a, b = half[part], default[part]
        assert np.linalg.norm(a - b) < 1e-8 * np.linalg.norm(b), part


def test_x2c_operator_difference_sits_on_its_plateau(twisted_weight):
    """The X2C one-electron term at its default 0.04 Bohr against 0.02 and
    0.08: within 1e-4 of itself both ways (its decoupling's noise falls as
    1/h and the O(h^4) error rises: 0.04 sits between)."""
    term = {'two_electron': None, 'one_electron': 'x2c', 'auxbasis': None}
    got = {h: operator_parts(twisted_weight, term, soc_operator_step_x2c=h)
           for h in (2e-2, 4e-2, 8e-2)}
    assert got[4e-2][1]['one_electron']['floor_relative'] == 3e-5
    assert got[2e-2][1]['one_electron']['floor_relative'] is None
    assert got[4e-2][1]['two_electron'] is None
    mid = got[4e-2][0]['one_electron']
    for h in (2e-2, 8e-2):
        assert np.linalg.norm(got[h][0]['one_electron'] - mid) <= 1e-4 * np.linalg.norm(mid), h


def test_an_operator_step_is_a_bohr_step():
    with pytest.raises(ValueError, match='soc_operator_step'):
        Numerics(properties={'soc_operator_step': 0.0})


def test_the_table_names_which_derivative_its_herzberg_teller_terms_took():
    from src.photophysics import rates
    assert rates.herzberg_teller_model('complete', 'complete') == rates.HT_MODEL_COMPLETE
    assert rates.herzberg_teller_model('complete', None) == rates.HT_MODEL
    assert rates.herzberg_teller_model(None, None) == rates.HT_MODEL
    assert rates.herzberg_teller_model() == rates.HT_MODEL


def test_a_complete_minimum_records_its_parts_not_paths():
    from types import SimpleNamespace
    from src.photophysics.rate_models import contributions
    from src.properties.spin_vibronic import COMPLETE_PARTS
    parts = {p: np.full((2, 3, 3), i, float) for i, p in enumerate(COMPLETE_PARTS)}
    paths = {'triplet2': np.ones((2, 3, 3)), 'singlet2': np.zeros((2, 3, 3))}
    complete = SimpleNamespace(soc_dv_model='complete', soc_dv_parts=parts,
                               soc_dv_up_parts=parts, soc_dv_paths=paths,
                               soc_dv_up_paths=paths)
    assert list(contributions(complete)) == list(COMPLETE_PARTS)
    assert list(contributions(complete, up=True)) == list(COMPLETE_PARTS)
    two_path = SimpleNamespace(soc_dv_model=None, soc_dv_parts=None,
                               soc_dv_up_parts=None, soc_dv_paths=paths,
                               soc_dv_up_paths=None)
    assert contributions(two_path) is paths
    assert contributions(two_path, up=True) == {}
