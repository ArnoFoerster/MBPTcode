"""The one-shot state-specific term (`gradients.gwbse.one_shot_solvation`) on
water/cc-pVDZ, Hartree-Fock.

  * The dressing is the closed form W[v + u] - W[v] =
    (1 + W chi0) u (1 - chi u)^-1 (1 + chi0 W), chi = chi0 + chi0 W chi0, on
    random matrices, to round-off.
  * In a continuum of eps = 1 at both frequencies the term, its parts and the
    diagnostics are zero to round-off (1e-10 Ha: differences of screened
    self-energies of densities, of order 1 Ha, through one metric root and
    its inverse).
  * With chi0 = 0 the term is the bare reaction-field energy of the FITTED
    unrelaxed density, to round-off. c2 takes the exact potential of the same
    density on the same cavity: with the exact density on both sides the two
    routes agree to round-off, so what separates them is the auxiliary basis
    alone. It has to vanish as that basis grows: from cc-pVDZ-RI to cc-pVQZ-RI
    at least four times smaller, and below 2 % there.
  * One pure amplitude i -> a gives the Eq. (18) shifts of the two levels plus
    the dressed-minus-bare direct term, both built here from
    `reaction_field.dressed_factors` and an explicit sum over the pairs. Same
    integrals and same fit, so 1e-9 Ha.
  * A record: Omega and G_0 are those of the loop's first cycle (1e-9 Ha, two
    SCFs), the energy-only pass gives the numbers of the pass with the relaxed
    density, the self-polarization parts are negative and the electron-hole
    part positive, and it holds numbers a JSON file takes.
  * Refused: charges of a dRPA ground state, an open shell, a chain whose levels carry
    Eq. (18), c1 and c3 on an unrelaxed loop density, and the relaxed density of
    a density-fitted singlet with its linear response. A declared run takes the
    scheme for its walks and refuses the stages it does not have.
"""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import df, gto

from src.SingleReference.GW.reaction_field import (dressed_factors,
                                                   projected_quasiparticle_shift)
from src.environments import solvation_loop as sl
from src.environments.solvent_vocabulary import ONE_SHOT, SOLVENT_SCHEMES
from src.gradients.gwbse import one_shot_solvation as oss
from src.gradients.gwbse.state_model import GWBSEState
from src.gradients.rpa.chain_settings import with_setting
from src.photophysics.declaration import DeclarationRefused
from src.photophysics.stages import StageRefused, refuse_one_shot_stages
from tests.one_shot_cases import continuum, density_fitted, evaluated, excited
from tests.photophysics_cases import SCHEME_B_RUN, declaration
from tests.test_gwbse_solvation_loop import (ground_of, make_scf, molecule,
                                             numerics, screening)

AUX = 'cc-pvdz-ri'


@pytest.fixture(scope='module')
def mol():
    return molecule()


@pytest.fixture(scope='module')
def fitted(mol):
    """(field, state, shared, solution) of water's T1 in toluene on the
    density-fitted factor, chi0 summed over the pairs."""
    field = continuum(mol)
    state = excited(mol, field, 'triplet', density_fitted('frequency'))
    evaluated(state, field)
    _, shared, solution = state.chain.follower.tracked(mol, state.mf)
    return field, state, shared, solution


def densities(state, shared, x, y):
    """(electron, hole) of amplitudes on the auxiliary index."""
    nocc = state.chain.nocc
    electron, hole = oss.amplitude_blocks(x, y, nocc)
    x_mo, d, _ = oss.bare_kernel_factors(state.chain, shared)
    return (oss.auxiliary_density(x_mo, d, electron, slice(nocc, None)),
            oss.auxiliary_density(x_mo, d, hole, slice(0, nocc)))


def test_the_dressing_is_its_closed_form():
    rng = np.random.default_rng(2)
    n = 12
    root = rng.standard_normal((n, n))
    v = root @ root.T + n * np.eye(n)
    low = rng.standard_normal((n, 4))
    u = -0.05 * low @ low.T
    c = rng.standard_normal((n, 7)) * 0.1
    chi0 = -c @ c.T
    screened = lambda k: np.linalg.inv(np.linalg.inv(k) - chi0)
    w, one = screened(v), np.eye(n)
    chi = chi0 + chi0 @ w @ chi0
    closed = (one + w @ chi0) @ u @ np.linalg.inv(one - chi @ u) @ (one + chi0 @ w)
    assert np.abs(screened(v + u) - w - closed).max() < 1e-10

    lam, vec = np.linalg.eigh(v)
    half = (vec * np.sqrt(lam)) @ vec.T
    lam, vec = np.linalg.eigh(v + u)
    t = np.linalg.solve(half, (vec * np.sqrt(lam)) @ vec.T)
    w_bare = np.linalg.inv(one - half @ chi0 @ half)
    rho = rng.standard_normal((n, 3))
    got = oss.screened_reaction_field(half @ rho, w_bare, t)
    assert np.abs(got - rho.T @ closed @ rho).max() < 1e-10


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_no_medium_no_term(mol, spin):
    field = continuum(mol, eps_static=1.0, eps_inf=1.0)
    r = evaluated(excited(mol, field, spin), field)
    for name in ('equilibrium', 'vertical'):
        for part in ('term', 'hole_hole', 'particle_particle', 'hole_particle',
                     'c2', 'c2_fit'):
            assert abs(r[name][part]) < 1e-10, (name, part, r[name][part])


def test_without_screening_it_is_the_bare_reaction_field(mol, fitted):
    field, state, shared, solution = fitted
    e, h = densities(state, shared, solution.x[:, 0], solution.y[:, 0])
    density = state.chain.excitation_density(mol, state.mf, relaxed=False)
    dv = field.electronic_potential(density)
    for response in ('static', 'fast'):
        medium = field.interaction(response)
        got = oss.state_specific_parts(e, h, np.eye(len(e)),
                                       oss.dressed_gauge(shared.auxmol, medium))
        c = shared.x_mo.f.R @ (e - h)
        of_the_fit = 0.5 * c @ medium.aux_kernel(shared.auxmol) @ c
        assert abs(got['term'] - of_the_fit) < 1e-10, (got['term'], of_the_fit)
        assert abs(oss.fitted_energy(e - h, oss.dressed_gauge(
            shared.auxmol, medium)) - of_the_fit) < 1e-10
        c2 = oss.cavity_energy(field, dv, response)
        # the dressing's own cavity and response on the exact density
        exact = medium.state_specific_energy(mol, density)[0]
        assert c2 < 0 and abs(exact - c2) < 1e-10, (exact, c2)
        error = {}
        for aux in (AUX, 'cc-pvtz-ri', 'cc-pvqz-ri'):
            auxmol = df.addons.make_auxmol(mol, aux)
            integrals = df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s1')
            c = np.linalg.solve(auxmol.intor('int2c2e'),
                                np.einsum('mnP,mn->P', integrals, density))
            error[aux] = 0.5 * c @ medium.aux_kernel(auxmol) @ c - c2
            print(f'\n{response} {aux}: fitted {error[aux] + c2:.8f}, '
                  f'exact {c2:.8f} Ha')
        assert abs(error[AUX] + c2 - of_the_fit) < 1e-9
        assert abs(error['cc-pvqz-ri']) < 0.25 * abs(error[AUX]), error
        assert abs(error['cc-pvqz-ri']) < 0.02 * abs(c2), error


def test_a_pure_amplitude_is_eq18_and_the_direct_term(mol, fitted):
    field, state, shared, _ = fitted
    mf, nocc = state.mf, state.chain.nocc
    eps = np.asarray(mf.mo_energy)
    nvir = len(eps) - nocc
    _, _, w_chain = oss.bare_kernel_factors(state.chain, shared)
    for response in ('static', 'fast'):
        medium = field.interaction(response)
        (dressed,), back = dressed_factors(mf, mol, medium, AUX)
        bare = np.einsum('QP,Qpq->Ppq', back, dressed)

        def screening_of(b):
            pairs = b[:, :nocc, nocc:].reshape(len(b), -1)
            gaps = (eps[None, nocc:] - eps[:nocc, None]).ravel()
            return np.linalg.inv(np.eye(len(b)) + 4 * (pairs / gaps) @ pairs.T)
        w_d, w_b = screening_of(dressed), screening_of(bare)
        a_d, a_b = (np.einsum('Qpp->Qp', b) for b in (dressed, bare))
        shift = projected_quasiparticle_shift(a_d, w_d, a_b, w_b, nocc)
        for i, a in ((nocc - 1, 0), (nocc - 2, 1)):
            p = nocc + a
            direct = -(a_d[:, i] @ w_d @ a_d[:, p] - a_b[:, i] @ w_b @ a_b[:, p])
            x = np.zeros(nocc * nvir)
            x[i * nvir + a] = 1.0
            got = oss.state_specific_parts(
                *densities(state, shared, x, np.zeros_like(x)), w_chain,
                oss.dressed_gauge(shared.auxmol, medium))
            want = shift[p] - shift[i] + direct
            assert abs(got['term'] - want) < 1e-9, (i, a, got['term'], want)
            assert abs(got['particle_particle'] - shift[p]) < 1e-9
            assert abs(got['hole_hole'] + shift[i]) < 1e-9


def test_the_record(mol):
    field = continuum(mol)
    state = excited(mol, field, 'singlet')
    g0 = sl.equilibrate(ground_of(state), field, settle=True)
    full = evaluated(state, field, ground_loop=g0, relaxed_density=True)
    quick = evaluated(excited(mol, field, 'singlet'), field, ground_loop=g0)
    first = sl.equilibrate(state, field, q0=g0.q, settle=True).history[0][1]
    assert abs(first - full['G_0'] - full['omega']) < 1e-9
    # the medium's slow part gains the same energy on both sides
    assert full['emission'] == pytest.approx(
        full['omega'] + 2 * full['equilibrium']['term']
        - full['vertical']['term'], abs=1e-12)
    assert full['emission'] < full['equilibrium']['excitation'] \
        < full['vertical']['excitation']
    assert abs(quick['omega'] - full['omega']) < 1e-9
    for name in ('equilibrium', 'vertical'):
        got = full[name]
        assert abs(quick[name]['term'] - got['term']) < 1e-9
        assert got['hole_hole'] < 0 and got['particle_particle'] < 0
        assert got['hole_particle'] > 0 and got['term'] < 0
        assert all(got[c] < 0 for c in ('c1', 'c2', 'c2_fit', 'c3'))
        assert 'c1' not in quick[name]
    # the static response is the stronger one
    assert full['equilibrium']['term'] < full['vertical']['term']
    assert full['equilibrium']['G'] == pytest.approx(
        full['G_0'] + full['omega'] + full['equilibrium']['term'], abs=1e-12)
    # the full BSE moves 1 + 2 |Y|^2 electrons
    assert 1.0 < full['density']['electrons'] < 1.2
    assert full['density']['dv_difference'] > 0 and full['nearest_state'] > 0
    assert full['scheme'] == ONE_SHOT and full['linear_response']
    assert json.loads(json.dumps(full)) == full


def test_what_is_not_covered_is_refused(mol):
    field = continuum(mol)
    state = excited(mol, field, 'triplet')
    drpa = GWBSEState(mol, make_scf, 'triplet', numerics=numerics(mol),
                      ground='rpa')
    for wrong in (state, GWBSEState(mol, make_scf, numerics=numerics(mol),
                                    ground='rpa')):
        with pytest.raises(ValueError, match="the reference's own density"):
            oss.one_shot(wrong, drpa, field)
    with pytest.raises(ValueError, match="the reference's own energy"):
        oss.one_shot_ground(ground_of(state), ground_of(state), field)
    unrelaxed = excited(mol, field, 'triplet', num=with_setting(
        numerics(mol), 'solvent.loop_density', 'unrelaxed'))
    with pytest.raises(ValueError, match='c1 and c3'):
        oss.one_shot(ground_of(unrelaxed), unrelaxed, field,
                     relaxed_density=True)
    triplet_oxygen = gto.M(atom='O 0 0 0; O 0 0 1.2', basis='cc-pvdz', spin=2,
                           verbose=0)
    with pytest.raises(ValueError, match='open shell'):
        oss.refuse_not_covered(
            SimpleNamespace(spin=None, ground='dft'),
            SimpleNamespace(spin='triplet', ground='dft', mol=triplet_oxygen),
            False)


def test_a_chain_that_carries_eq18_is_refused(mol, fitted):
    _, _, shared, _ = fitted
    chain = SimpleNamespace(environment_at=lambda m: screening(m))
    with pytest.raises(ValueError, match='count the fast response twice'):
        oss.bare_kernel_factors(chain, shared)


def test_what_a_declared_run_takes_and_refuses():
    d = declaration(*SCHEME_B_RUN, '--solvent-scheme', ONE_SHOT)
    assert ONE_SHOT in SOLVENT_SCHEMES
    assert d.one_shot and d.scheme_b and not d.scheme_b_noneq
    assert not declaration(*SCHEME_B_RUN).one_shot
    assert declaration(*SCHEME_B_RUN, '--solvent-scheme', ONE_SHOT, '--ground',
                       'rpa', '--hessian', 'numerical', '--hessian-grid',
                       'G3').one_shot
    with pytest.raises(DeclarationRefused, match='in equilibrium'):
        declaration(*SCHEME_B_RUN, '--solvent-scheme', ONE_SHOT,
                    '--relaxed-solvation', 'nonequilibrium')
    # no stage of the scheme picks a singlet by its character
    with pytest.raises(DeclarationRefused, match='takes it by index'):
        replace(d, singlet_transition=((1, 0, 1.0),))
    refuse_one_shot_stages(d, ('s0', 's1', 't1'))
    refuse_one_shot_stages(declaration(*SCHEME_B_RUN), ('vert', 'rate'))
    with pytest.raises(StageRefused, match="'vert', 'rate'"):
        refuse_one_shot_stages(d, ('s0', 'vert', 's1', 'rate'))


def test_a_fitted_singlet_with_linear_response_has_no_relaxed_density(mol):
    field = continuum(mol)
    state = excited(mol, field, 'singlet', density_fitted('frequency'))
    with pytest.raises(NotImplementedError, match='linear-response dressing'):
        evaluated(state, field, relaxed_density=True)
