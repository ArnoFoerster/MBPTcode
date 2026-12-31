"""The curvature of the direct-RPA energy between nuclei and a magnetic
perturbation on the ground-state chains (`rpa.magnetic_curvature`,
`rpa.pair_curvature`) against the four-index one (`rpa.berry_curvature`), on a
twisted hydrogen peroxide.

  * the pair state's quantities along an imaginary direction against dense
    matrices over the pairs, on random factors: the densities, the partial on
    the factor and the curvature with a real direction;
  * the density-fitted chain, every nucleus, for the angular momentum and the
    gradient, on Hartree-Fock orbitals and on those of a quarter of the exact
    exchange;
  * the separable chain against the density-fitted one;
  * on PBE0, two exact relations: two magnetic perturbations answer each other,
    and a translation of the molecule gives the field's current.
"""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.linalg import solve_sylvester

from src.Base.numerics.numerics import Numerics
from src.Base.utils.grids.grids import gauss_legendre_grid
from src.gradients.df_second_derivative import FittedIntegrals
from src.gradients.orbital_tangents import MOTangents
from src.gradients.rpa.berry_curvature import DirectRPACurvature
from src.gradients.rpa.df_factorization import df_factors
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.rpa.magnetic_curvature import (MagneticGround,
                                                   magnetic_curvature)
from src.gradients.rpa.pair_curvature import PairCurvature
from tests.test_drpa_hessian import kohn_sham
from tests.test_isdf_hessian import BENT_HCN
from tests.test_space_time_hessian import g1

AUX = 'cc-pvdz-ri'
PEROXIDE = 'O 0 0.7 0.1; O 0.1 -0.7 0; H 0.8 0.9 0.4; H -0.5 -0.95 0.75'
O, V = slice(0, 2), slice(2, None)


def test_the_pair_state_is_the_dense_one():
    rng = np.random.default_rng(5)
    n = 6
    B = 0.25 * rng.normal(size=(5, n, n))
    B = B + B.transpose(0, 2, 1)
    eps = np.array([-1.2, -0.7, 0.3, 0.6, 1.1, 1.7])
    eri = np.einsum('Ppq,Prs->pqrs', B, B)
    static = (2.0 * np.einsum('pqkk->pq', eri[:, :, O, O])
              - np.einsum('pkkq->pq', eri[:, O, O, :]))
    dense = DirectRPACurvature(np.diag(eps) - static, eri, 2)
    omega, weights = gauss_legendre_grid(80, w0=1.0)
    pairs = PairCurvature(eps, B[:, O, V], omega, weights)

    def on_factor(Gamma, factor):
        return np.einsum('pqrs,Prs->Ppq', Gamma, factor)[:, V, O].transpose(
            0, 2, 1)
    assert np.abs(pairs.theta() - on_factor(dense.Gamma, B)).max() < 1e-12

    # i f without an occupied-virtual element and i b of a rotation i Q
    Q, f = np.zeros((n, n)), rng.normal(size=(n, n))
    Q[O, V] = 0.3 * rng.normal(size=(2, n - 2))
    Q, f = Q + Q.T, f - f.T
    f[O, V] = f[V, O] = 0.0
    b = B @ Q - Q @ B
    db = np.einsum('Ppq,Prs->pqrs', b, B) + np.einsum('Ppq,Prs->pqrs', B, b)
    got = pairs.magnetic(f, b[:, O, V])
    h = f - dense.fock_of(np.zeros((n, n)), db)
    ref = dense.tangent(Q, h, db, imaginary=True)
    for side in (O, V):
        assert np.abs((got.density - ref.density)[side, side]).max() < 1e-12

    # the curvature with d eps and dB, the amplitudes' equation solved
    deps, dB = rng.normal(size=n), rng.normal(size=B.shape)
    dB = dB + dB.transpose(0, 2, 1)
    real = np.einsum('Ppq,Prs->pqrs', dB, B)
    a, c = dense._blocks(np.diag(deps), real + real.transpose(2, 3, 0, 1))
    T, R = dense.T, dense.metric
    dT = solve_sylvester(dense.dressed.T, dense.dressed,
                         -(c + T @ c @ T) - (a @ T + T @ a))
    expected = 0.5 * np.trace(R @ dT @ R @ ref.amplitudes)
    found = got.eps_bar @ deps + np.sum(got.B_bar * dB[:, O, V])
    assert abs(expected) > 1e-3
    assert abs(found - expected) < 1e-12


def reference(exchange):
    def make(mol):
        mf = (scf.RHF(mol) if exchange == 1.0
              else dft.RKS(mol, xc=f'{exchange}*HF,'))
        mf = mf.density_fit(auxbasis=AUX)
        mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
        mf.kernel()
        return mf
    return make


def perturbations(mol):
    """-l / 2 and -grad / 2, (6, nao, nao)."""
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        angular = mol.intor('int1e_cg_irxp', comp=3)
    grad = mol.intor('int1e_ipovlp', comp=3).transpose(0, 2, 1)
    return -0.5 * np.concatenate([angular, grad])


def dense_curvature(mf, exchange, dh_ao, numerics):
    mol, C, nocc = mf.mol, mf.mo_coeff, mf.mol.nelectron // 2
    factors = df_factors(mol, mf, AUX)
    eri = np.einsum('Ppq,Prs->pqrs', factors.B, factors.B, optimize=True)
    tangents = MOTangents(mf, eri, numerics,
                          fit=FittedIntegrals(mol, factors.auxmol))
    dense = DirectRPACurvature(tangents.h_mo, eri, nocc, exchange=exchange)
    fields = []
    for dh in np.einsum('mp,xmn,nq->xpq', C, dh_ao, C):
        Q = dense.field_rotation(dh)
        fields.append(dense.tangent(
            Q, *dense.rotated(Q, dh, 0.0, imaginary=True), imaginary=True))
    ket = -mol.intor('int1e_ipovlp', comp=3).transpose(0, 2, 1)
    out = np.zeros((len(dh_ao), mol.natm, 3))
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        motion = np.einsum('mp,xmn,nq->xpq', C, ket[:, :, p0:p1], C[p0:p1])
        for x, (U, dh, deri, _) in enumerate(tangents.along(atom)):
            real = dense.tangent(U + motion[x], dh, deri)
            out[:, atom, x] = [dense.curvature(real, f) for f in fields]
    return out


@pytest.mark.parametrize('exchange', [1.0, 0.25])
def test_the_density_fitted_chain_is_the_four_index_curvature(exchange):
    mol = gto.M(atom=PEROXIDE, basis='6-31g', verbose=0)
    numerics = Numerics(isdf={'auxbasis': AUX})
    chain = DFRPAGroundStateChain(mol, reference(exchange), numerics=numerics)
    mol, mf = chain.mean_field(None, None)
    dh = perturbations(mol)
    ref = dense_curvature(mf, exchange, dh, numerics)
    got = magnetic_curvature(chain, dh, mol, mf)
    # what is left is the chain's own frequency quadrature
    assert np.abs(got - ref).max() < 2e-5 * np.abs(ref).max()


@pytest.mark.parametrize('atoms', [PEROXIDE, BENT_HCN],
                         ids=['peroxide', 'nearly linear'])
def test_the_separable_chain_is_the_density_fitted_one(atoms):
    """The second molecule's fit has no analytic tangent and is
    differenced."""
    mol = gto.M(atom=atoms, basis='cc-pvdz', verbose=0)
    chains = (RPAGroundStateChain(mol, reference(1.0), numerics=Numerics(
                  isdf={'counts': g1(mol), 'auxbasis': AUX})),
              DFRPAGroundStateChain(mol, reference(1.0), numerics=Numerics(
                  isdf={'auxbasis': AUX})))
    got, ref = (magnetic_curvature(c, perturbations(mol)[2:4])
                for c in chains)
    assert np.abs(got - ref).max() < 2e-4 * np.abs(ref).max()


@pytest.fixture(scope='module')
def pbe0():
    """(chain's `MagneticGround`, the operators over the orbitals)."""
    mol = gto.M(atom=PEROXIDE, basis='6-31g', verbose=0)
    chain = DFRPAGroundStateChain(mol, kohn_sham('pbe0', fitted=True),
                                  numerics=Numerics(isdf={'auxbasis': AUX}))
    mol, mf = chain.mean_field(None, None)
    return MagneticGround(chain, mol, mf,
                          chain.correlation_density(mol, mf)[0])


def whole_density(ground):
    n = np.diag(2.0 * (np.arange(len(ground.eps)) < ground.nocc))
    return n + ground.gamma


def test_two_fields_answer_each_other_on_a_semilocal_functional(pbe0):
    """The energy's second derivative with two magnetic perturbations, read
    from the density either one changes."""
    dh = perturbations(pbe0.mol)[[0, 4]]
    D, C = whole_density(pbe0), pbe0.C
    mo = [C.T @ h @ C for h in dh]
    along = [pbe0.along(h)[:2] for h in dh]

    def second(k, m):
        Q, change = along[k]
        return np.sum(change * mo[m]) + np.sum(D * (mo[m] @ Q - Q @ mo[m]))
    assert abs(second(0, 1)) > 1e-2
    assert abs(second(0, 1) - second(1, 0)) < 2e-5 * abs(second(0, 1))


def test_a_translation_gives_the_current_on_a_semilocal_functional(pbe0):
    """Moving every nucleus together moves the state and nothing else: the
    curvature summed over the nuclei is the field's change of the density on
    the orbitals' own gradient."""
    mol, C, D = pbe0.mol, pbe0.C, whole_density(pbe0)
    dh = perturbations(mol)[[1, 3]]
    grad = mol.intor('int1e_ipovlp', comp=3).transpose(0, 2, 1)
    K = -np.einsum('mp,xmn,nq->xpq', C, grad, C)
    got = pbe0.curvature(dh)[0].sum(axis=1)
    ref = []
    for h in dh:
        Q, change, _ = pbe0.along(h)
        ref.append([0.5 * np.sum(D * (Q @ k - k @ Q))
                    - 0.5 * np.sum(change * k) for k in K])
    assert np.abs(ref).max() > 1e-2
    assert np.abs(got - ref).max() < 1e-4 * np.abs(ref).max()
