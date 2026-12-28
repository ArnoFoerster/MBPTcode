"""The curvature of the direct-RPA action between a real and a magnetic
direction (`gradients.rpa.berry_curvature`), on a site model: a hopping matrix
and a density-density interaction, both changed by a parameter X.

On the orbitals of the whole exchange and of a quarter of it:

  * the relaxed density is the energy's derivative with a one-electron
    operator;
  * a uniform vector potential along x only turns the phases of the sites, so
    its curvature with X is exactly -1/2 d<x>/dX of the relaxed density;
  * for that field and for arbitrary phases on the hopping, the curvature does
    not depend on the rotation chosen inside the occupied and inside the
    virtual orbitals along either direction, while its terms do.
"""
import numpy as np
import pytest

from src.gradients.rpa.berry_curvature import DirectRPACurvature

N, NOCC, STEP = 6, 2, 1e-4


class SiteModel:
    def __init__(self, exchange):
        self.exchange = exchange
        rng = np.random.default_rng(3)
        self.x = rng.uniform(-2.0, 2.0, N)
        h = 0.4 * rng.normal(size=(N, N))
        self.h = 0.5 * (h + h.T) + np.diag(np.linspace(-2.0, 2.5, N))
        h = 0.3 * rng.normal(size=(N, N))
        self.dh = h + h.T
        r = rng.normal(size=(N, 3))
        d = np.linalg.norm(r[:, None] - r[None], axis=-1)
        self.v = 0.5 / np.sqrt(1.0 + d ** 2)
        v = 0.05 * rng.normal(size=(N, N))
        self.dv = v + v.T
        w, p, g = (rng.normal(size=(N, N)) for _ in range(3))
        self.probe, self.phases, self.turn = w + w.T, p - p.T, 0.3 * g

    def at(self, X=0.0, field=0.0):
        """(C, `DirectRPACurvature`, E_0) with h + X dh + field probe."""
        h = self.h + X * self.dh + field * self.probe
        v = self.v + X * self.dv
        D = np.zeros((N, N))
        for _ in range(3000):
            F = h + np.diag(v @ np.diag(D)) - 0.5 * self.exchange * v * D
            C = np.linalg.eigh(F)[1]
            new = 2.0 * C[:, :NOCC] @ C[:, :NOCC].T
            if np.abs(new - D).max() < 1e-14:
                break
            D = 0.5 * (D + new)
        F = h + np.diag(v @ np.diag(D)) - 0.5 * v * D
        energy = DirectRPACurvature(C.T @ h @ C, self.integrals(C, v), NOCC,
                                    exchange=self.exchange)
        return C, energy, 0.5 * np.sum(D * (h + F)) + energy.e_corr

    @staticmethod
    def integrals(C, v):
        return np.einsum('ip,iq,ij,jr,js->pqrs', C, C, v, C, C, optimize=True)


@pytest.fixture(scope='module', params=[1.0, 0.25])
def model(request):
    m = SiteModel(request.param)
    C, energy, _ = m.at()
    dh, deri = C.T @ m.dh @ C, m.integrals(C, m.dv)
    o, v = slice(0, NOCC), slice(NOCC, None)
    # the orbitals' response keeps the occupied-virtual Fock element at zero
    fock = energy.fock_of(dh, deri)[v, o].T
    u = -np.linalg.solve(energy.real, fock.ravel()).reshape(NOCC, -1)
    U = np.zeros((N, N))
    U[v, o], U[o, v] = u.T, -u
    return m, C, energy, (U, dh, deri)


def magnetic(model, phases):
    """(Q, dh, 0) of the hopping's phases (antisymmetric, radian)."""
    m, C, energy, _ = model
    dh = C.T @ (phases * m.h) @ C
    return energy.field_rotation(dh), dh, 0.0


def tangent(energy, direction, turn=0.0, imaginary=False):
    U, dh, deri = direction
    U = U + turn
    return energy.tangent(U, *energy.rotated(U, dh, deri, imaginary),
                          imaginary=imaginary)


def test_relaxed_density_is_the_derivative_of_the_energy(model):
    m, C, energy, _ = model
    fd = (m.at(field=STEP)[2] - m.at(field=-STEP)[2]) / (2.0 * STEP)
    assert abs(np.sum(energy.density * (C.T @ m.probe @ C)) - fd) < 1e-6


def test_uniform_vector_potential_gives_the_dipole_derivative(model):
    m, _, energy, real = model
    field = magnetic(model, -(m.x[:, None] - m.x[None]))

    def position(X):
        C, e, _ = m.at(X)
        return np.sum(np.diag(C @ e.density @ C.T) * m.x)
    expected = -(position(STEP) - position(-STEP)) / (4.0 * STEP)
    got = energy.curvature(tangent(energy, real),
                           tangent(energy, field, imaginary=True))
    assert abs(expected) > 0.05
    assert abs(got - expected) < 1e-7


@pytest.mark.parametrize('kind', ['uniform', 'arbitrary'])
def test_curvature_does_not_depend_on_the_frame(model, kind):
    m, _, energy, real = model
    phases = (m.phases if kind == 'arbitrary'
              else -(m.x[:, None] - m.x[None]))
    field = magnetic(model, phases)
    inside = np.equal.outer(np.arange(N) < NOCC, np.arange(N) < NOCC)
    odd, even = ((m.turn + s * m.turn.T) * inside for s in (-1.0, 1.0))
    ref = energy.curvature(tangent(energy, real),
                           tangent(energy, field, imaginary=True))
    turned = (tangent(energy, real, odd),
              tangent(energy, field, even, imaginary=True))
    assert np.abs(turned[1].density
                  - tangent(energy, field, imaginary=True).density).max() > 1e-3
    assert abs(energy.curvature(*turned) - ref) < 1e-12
