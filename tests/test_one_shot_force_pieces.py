"""The pieces of the one-shot state-specific force
(`gradients.gwbse.one_shot_force`, `element_derivative`), without a chain.

  * The adjoints of T = 1/2 a^T dW a on the density, on the bare screening and
    on the nuclei (metric and cavity) are the five-point differences of the
    energy route (`one_shot_solvation.screened_reaction_field`), water's
    cc-pVDZ-RI set in a strong continuum, random density and screening; the
    same with the potential l . p of the density p the medium answers.
  * That density: its potential's charges are the ones the term's derivative
    in the medium's response reads, and its force in given charges is the
    difference of their interaction, as an AO density's without the nuclei. An
    AO density's fit has that density's potential on the cavity, sign included.
  * The full BSE's amplitude response on random (A, B): three held roots and
    the conjugate gradients on the rest give the sum over every root, which
    solves (L - Omega D) z = -(t - (u.t) D u) with u^T D z = 0.
  * On a model of 15 pairs whose (A, B) depends on one parameter, the element
    (u + z)^T (dL) u is the derivative of Omega + T, Tamm-Dancoff and full,
    with every root held and with three.
  * The mixing of another root: its weight is |V_mn / gap|, flagged above
    ONE_SHOT_MIXING_MAX, refused as a failed step at a closed gap, the same
    where the solver held the followed root alone.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import df, scf

from src.Base.geometry.geometry import molecule_at
from src.Base.numerics.constants import COUPLING_GAP_MIN, ONE_SHOT_MIXING_MAX
from src.Base.step_failed import StepFailed
from src.gradients.gwbse import one_shot_force as osf
from src.gradients.gwbse import one_shot_solvation as oss
from src.gradients.gwbse.element_derivative import (full_conjugate_gradients,
                                                    held_response)
from src.gradients.gwbse.state_following import CasidaSolution
from tests.adc_common import five_point
from tests.one_shot_cases import continuum
from tests.test_gwbse_solvation_loop import molecule

NOCC, NVIR = 3, 5
N_OV = NOCC * NVIR


def energy_of(mol, a, w):
    """T of the density `a` and the bare screening `w` at the nuclei of
    `mol`, on the energy's own route."""
    t = oss.dressed_gauge(df.addons.make_auxmol(mol, 'cc-pvdz-ri'),
                          continuum(mol, 30.0, 2.0).interaction('static'))
    return 0.5 * float(oss.screened_reaction_field(a[:, None], w, t)[0, 0])


def answered(mol, a, w):
    """p, the density the medium of `energy_of` answers."""
    dressing = oss.StaticDressing(
        df.addons.make_auxmol(mol, 'cc-pvdz-ri'),
        continuum(mol, 30.0, 2.0).interaction('static'), w)
    return dressing.density(dressing.screened(a))


@pytest.mark.parametrize('with_source', [False, True])
def test_the_adjoints_of_the_term(with_source):
    mol = molecule()
    auxmol = df.addons.make_auxmol(mol, 'cc-pvdz-ri')
    rng = np.random.default_rng(4)
    n = auxmol.nao
    c = rng.standard_normal((n, 9)) * 0.1
    w = np.linalg.inv(np.eye(n) + c @ c.T)
    a = 0.1 * rng.standard_normal(n)
    source = 0.1 * rng.standard_normal(n) if with_source else None
    got = osf.dressing_adjoint(
        auxmol, continuum(mol, 30.0, 2.0).interaction('static'), w, a, source)
    assert abs(got.energy - energy_of(mol, a, w)) < 1e-10 * abs(got.energy)
    assert np.abs(got.density - answered(mol, a, w)).max() < 1e-10

    def value(m, a, w):
        out = energy_of(m, a, w)
        return out + float(source @ answered(m, a, w)) if with_source else out

    da = rng.standard_normal(n)
    da /= np.linalg.norm(da)
    dw = rng.standard_normal((n, n))
    dw = (dw + dw.T) / np.linalg.norm(dw + dw.T)
    dx = rng.standard_normal((mol.natm, 3))
    dx /= np.linalg.norm(dx)
    cases = {
        'density': (float(got.a_bar @ da), 1e-7,
                    five_point(lambda h: value(mol, a + h * da, w), 1e-3)),
        'screening': (float(np.sum(got.w_bar * dw)), 1e-7,
                      five_point(lambda h: value(mol, a, w + h * dw), 1e-3)),
        # every displaced point has a cavity of its own
        'nuclei': (float(np.sum(got.gradient * dx)), 1e-6,
                   five_point(lambda h: value(molecule_at(
                       mol, mol.atom_coords() + h * dx), a, w), 1e-3))}
    for name, (adjoint, bar, fd) in cases.items():
        print(f'\n{name}: {adjoint:.10f} against {fd:.10f}')
        assert abs(adjoint - fd) < bar * max(1.0, abs(fd)), name


def test_the_density_the_medium_answers():
    mol = molecule()
    field = continuum(mol, 30.0, 2.0)
    interaction = field.interaction('static')
    auxmol = df.addons.make_auxmol(mol, 'cc-pvdz-ri')
    rng = np.random.default_rng(5)
    n = auxmol.nao
    c = rng.standard_normal((n, 9)) * 0.1
    w = np.linalg.inv(np.eye(n) + c @ c.T)
    a = 0.1 * rng.standard_normal(n)
    p = answered(mol, a, w)
    v = interaction.aux_density_potential(auxmol, p)
    q = field.charges(v)
    assert np.abs(oss.moved_charges(field, auxmol, w, a) - q).max() < 1e-12
    # scaling the response: dT = 1/2 V[p] . dQ V[p]
    kernel = interaction.aux_kernel(auxmol)

    def scaled(h):
        t = oss.dressed_gauge(auxmol, SimpleNamespace(
            vanishes=False, aux_kernel=lambda _: (1.0 + h) * kernel))
        return 0.5 * float(oss.screened_reaction_field(a[:, None], w, t)[0, 0])
    assert abs(five_point(scaled, 1e-3) - 0.5 * float(v @ q)) < 1e-9
    source = interaction.aux_charge_potential(auxmol, q)
    assert abs(source @ p - q @ v) < 1e-12

    dm = scf.RHF(mol).get_init_guess(key='minao')
    fit = np.linalg.solve(auxmol.intor('int2c2e'), np.einsum(
        'mnP,mn->P', df.incore.aux_e2(mol, auxmol, 'int3c2e'), dm))
    exact = field.electronic_potential(dm)
    fitted = interaction.aux_density_potential(auxmol, fit)
    assert np.all(exact < 0)
    assert np.linalg.norm(fitted - exact) < 0.02 * np.linalg.norm(exact)
    dx = rng.standard_normal((mol.natm, 3))
    dx /= np.linalg.norm(dx)

    def at(h):
        m = molecule_at(mol, mol.atom_coords() + h * dx)
        medium = continuum(m, 30.0, 2.0)
        aux = df.addons.make_auxmol(m, 'cc-pvdz-ri')
        return np.array([
            q @ medium.interaction('static').aux_density_potential(aux, p),
            q @ medium.electronic_potential(dm)])
    fd = five_point(at, 1e-3)
    for force, reference in zip(
            (interaction.aux_charge_force(auxmol, p, q),
             field.charge_force(dm, q, nuclei=False)), fd):
        assert abs(float(np.sum(force * dx)) - reference) < 1e-8


def casida(a, b):
    """Every root of the dense problem, normalized to |X|^2 - |Y|^2 = 1."""
    lam, vec = np.linalg.eigh(a - b)
    root = (vec * np.sqrt(lam)) @ vec.T
    w2, z = np.linalg.eigh(root @ (a + b) @ root)
    om = np.sqrt(w2)
    plus = root @ z / np.sqrt(om)
    minus = np.linalg.solve(root, z) * np.sqrt(om)
    return CasidaSolution(om, 0.5 * (plus + minus), 0.5 * (plus - minus), {})


def tamm_dancoff(a):
    om, x = np.linalg.eigh(a)
    return CasidaSolution(om, x, np.zeros_like(x), {})


def first_roots(solution, k):
    return CasidaSolution(solution.omega[:k], solution.x[:, :k],
                          solution.y[:, :k], {})


def random_blocks(n, seed=6):
    rng = np.random.default_rng(seed)
    a, b = (0.015 * rng.standard_normal((n, n)) for _ in range(2))
    return a + a.T + np.diag(np.linspace(0.4, 2.0, n)), 0.3 * (b + b.T)


@pytest.mark.parametrize('root', [0, 1, 2])
def test_the_full_response_completes_the_held_roots(root):
    n = 30
    a, b = random_blocks(n)
    every = casida(a, b)
    held = first_roots(every, 3)
    t = np.random.default_rng(8).standard_normal((2 * n, 2))
    z, _ = held_response(held, root, t)
    rest, info = full_conjugate_gradients(
        lambda x, y: (a @ x + b @ y, b @ x + a @ y), np.diag(a), held.x,
        held.y, held.omega[root], t)
    assert all(info['converged']) and info['curvature'] > 0
    z = z + rest
    spectral, _ = held_response(every, root, t)
    assert np.abs(z - spectral).max() < 1e-8 * np.abs(spectral).max()
    u = np.r_[every.x[:, root], every.y[:, root]]
    d = np.r_[np.ones(n), -np.ones(n)]
    shifted = np.block([[a, b], [b, a]]) - every.omega[root] * np.diag(d)
    left = shifted @ z + t - np.outer(d * u, u @ t)
    assert np.abs(left).max() < 1e-8 * np.abs(t).max()
    assert np.abs((d * u) @ z).max() < 1e-10


class Model:
    """Omega + T of a root of (A + s A1, B + s B1), T = 1/2 a^T M a with a the
    density sum_pq C_Ppq P_pq of its amplitudes; `chain` is what
    `responding_bra` reads of one."""

    def __init__(self, tda, held=N_OV):
        rng = np.random.default_rng(12)
        self.a, self.b = random_blocks(N_OV, 13)
        self.a1, self.b1 = random_blocks(N_OV, 14)
        n = NOCC + NVIR
        c = rng.standard_normal((6, n, n))
        self.c = c + c.transpose(0, 2, 1)
        g = rng.standard_normal((6, 6))
        self.m = -2e-4 * g @ g.T
        self.tda, self.held = tda, held
        self.chain = SimpleNamespace(
            bse_tda=tda, spin='singlet', follower=SimpleNamespace(
                pair_action=lambda _: (lambda v: self.a @ v, np.diag(self.a)),
                full_pair_action=lambda _: (
                    lambda x, y: (self.a @ x + self.b @ y,
                                  self.b @ x + self.a @ y), np.diag(self.a))))

    def solution(self, s=0.0):
        a = self.a + s * self.a1
        return (tamm_dancoff(a) if self.tda
                else casida(a, self.b + s * self.b1))

    def density(self, x, y):
        electron, hole = oss.amplitude_blocks(x, y, NOCC)
        p = np.zeros((NOCC + NVIR,) * 2)
        p[NOCC:, NOCC:], p[:NOCC, :NOCC] = electron, -hole
        return np.einsum('Ppq,pq->P', self.c, p)

    def energy(self, s, root):
        r = self.solution(s)
        a = self.density(r.x[:, root], r.y[:, root])
        return r.omega[root] + 0.5 * a @ self.m @ a

    def derivative(self, root):
        r = first_roots(self.solution(), self.held)
        x, y = r.x[:, root], r.y[:, root]
        v = np.einsum('Ppq,P->pq', self.c, self.m @ self.density(x, y))
        bra, info = osf.responding_bra(
            self.chain, SimpleNamespace(mol=None), r, root,
            osf.amplitude_derivative(v, x, y, NOCC))
        b1 = 0.0 * self.b1 if self.tda else self.b1
        out = bra[0] @ (self.a1 @ x + b1 @ y)
        return out if self.tda else out + bra[1] @ (b1 @ x + self.a1 @ y)


@pytest.mark.parametrize('held', [N_OV, 3])
@pytest.mark.parametrize('tda', [True, False])
def test_the_responding_element_is_the_derivative(tda, held):
    model = Model(tda, held)
    for root in (0, 2):
        fd = five_point(lambda s: model.energy(s, root), 1e-3)
        got = model.derivative(root)
        assert abs(got - fd) < 1e-8 * max(1.0, abs(fd)), (root, got, fd)


@pytest.mark.parametrize('held, neighbour, name', [
    (6, 1, 'root 1'), (1, None, 'the roots beyond the solved ones')])
def test_another_state_mixed_in_is_named_or_refused(held, neighbour, name):
    n = 6
    x = np.eye(n)

    def bra(gap, coupling, flags):
        omega = np.r_[0.3, 0.3 + gap, 0.6 + 0.1 * np.arange(4)]
        chain = SimpleNamespace(bse_tda=True, spin='singlet',
                                follower=SimpleNamespace(pair_action=lambda _: (
                                    lambda v: omega[:, None] * v, omega)))
        t = 2.0 * coupling * x[:, 1]
        return osf.responding_bra(
            chain, SimpleNamespace(mol=None), first_roots(
                CasidaSolution(omega, x, np.zeros_like(x), {}), held), 0,
            (t, np.zeros(n)), flags)
    flags = []
    (got, _), info = bra(1e-2, 1e-4, flags)
    assert info['mixing'] == pytest.approx(1e-2)
    assert info['neighbour'] == neighbour
    assert got[1] == pytest.approx(-2e-2) and not flags
    with pytest.warns(RuntimeWarning, match=f'mixes {name} into root 0'):
        _, info = bra(1e-2, 2e-2 * ONE_SHOT_MIXING_MAX, flags)
    assert info['mixing'] == pytest.approx(2 * ONE_SHOT_MIXING_MAX)
    assert [f['flag'] for f in flags] == ['one_shot_state_mixing']
    gap = 0.5 * COUPLING_GAP_MIN
    with pytest.raises(StepFailed, match='not defined'):
        bra(gap, gap, flags)
    # a closed gap the medium does not couple across is no trouble
    _, info = bra(gap, 1e-3 * gap, flags)
    assert info['mixing'] == pytest.approx(1e-3)
    # no term, no response
    none, info = bra(gap, 0.0, flags)
    assert none is None and info['mixing'] == 0.0
