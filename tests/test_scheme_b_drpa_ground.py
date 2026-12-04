"""Scheme B on the dRPA ground state: `GWBSEState(ground='rpa')` in
the self-consistent state-specific loop, E_0 = E_HF + E_c^dRPA on the
orbitals converged in the charges held, E_c of the bare interaction.

Water (bent, non-symmetric), cc-pVDZ, Hartree-Fock reference (density fitted,
cc-pvdz-jkfit) unless stated, G0W0-BSE with the dense Casida solve on the G1
grid; toluene IEF-PCM unless stated.

E_HF of a Kohn-Sham density in fixed charges: test_reference_energy_fields.

  2. the contract: Tr(D_eff O) is the five-point finite-field derivative of
     the state's energy in h + lam O (h the operator of the converged
     charges), O = mu_z and a random symmetric matrix, S0 and S1, 1e-8; S0
     on a hybrid Kohn-Sham reference (PBE0), mu_z.
  3. fixed charges: d/dR E(R, q) = F_state + q . dV/dR|D_eff (the charges
     held on their cavity sites), central differences along one direction,
     S0 and S1, 1e-6 Ha/Bohr.
  4. the fixed point: at convergence q = Q V(D_eff), and the charges of the
     dRPA S0 differ from those of the reference's.
  5. forces of G_eq along one random direction against central differences
     of converged loops (each displaced point a whole loop on its own cavity,
     on the reference point's surface, `GWBSEState.at`), S0 and S1 in
     toluene, 1e-6 Ha/Bohr.
  6. no charges (`NoMedium`): G and the force of G_eq are the gas phase's
     `RPAGroundStateChain` (S0) and `RPABSESurface` (S1, T1) on the same
     mean field, to a few ulp.
  7. refusals: an unknown ground state; a dRPA S0 moved before its first
     call; a dRPA chain handed to an E_ref model.
     The E_ref model's identity carries no ground key (its checkpoints keep
     their key).
  9. the response of S0's loop (`GWBSEState.loop_response` on the
     dRPA ground state): Tr[h dD_0/dR] against five-point differences of
     Tr[h D_0] of converged S0 loops (h fixed, 1e-3 Bohr), within 5e-8
     (the reference scatters by 1.4e-8 between steps; |Tr[h dD_0/dR]| 0.063).
 10. the force of G_neq(S1 | S0) on the dRPA ground state
     (`SolvatedSurface(noneq=True)`) against central differences of G_neq
     along a random direction (5e-4 Bohr, every point both loops on its own
     cavity), 1e-6 Ha/Bohr; the response of S0's loop is larger than that bar,
     so it is needed.
 11. the lambda difference is method-general
     (`solvation_loop.loop_response_by_difference`): on the E_ref S0 it is
     the analytic loop response to 1e-8.
"""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.constants import BOHR_TO_ANGSTROM
from src.Base.numerics.numerics import QP_SCHEME_D, Numerics
from src.environments import solvation_loop as sl
from src.environments.reaction_field import ContinuumField, NoMedium
from src.environments.solvent_screening import SolventScreening
from src.gradients.gwbse.rpa_bse_surface import RPABSESurface
from src.gradients.gwbse.state_model import GWBSEState
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.mean_field_response import SummedMultiplier
from src.photophysics.state_specific import gwbse_states
from src.gradients.rpa.ground_state import RPAGroundStateChain
from tests.adc_common import FD_STEP_SOLVATION, central, five_point
from tests.isdf_test_grid import g1
from tests.pins import assert_same

ATOMS = [('O', (0.02, -0.01, 0.1173)), ('H', (0.0, 0.7672, -0.4592)),
         ('H', (0.01, -0.7472, -0.4792))]
JKFIT = 'cc-pvdz-jkfit'
#: The force on two summed held multipliers against one solve of their sum:
#: the multiplier solve's tolerance (tests/test_drpa_single_lagrangian.py).
SUMMED_FORCE_BAR = 1e-10


def molecule(shift=None):
    coords = np.array([xyz for _, xyz in ATOMS])
    if shift is not None:
        coords = coords + shift * BOHR_TO_ANGSTROM
    return gto.M(atom=[(s, tuple(c)) for (s, _), c in zip(ATOMS, coords)],
                 basis='cc-pvdz', verbose=0)


def numerics(mol):
    return Numerics(bse={'solver': 'dense'}, isdf={'counts': g1(mol)},
                    qp={**QP_SCHEME_D, 'residue_route': 'explicit'},
                    solvent={'loop_tol_q': 1e-10, 'loop_tol_energy': 1e-12})


def make_scf(mol, xc='hf'):
    mf = (scf.RHF(mol) if xc == 'hf' else dft.RKS(mol, xc=xc)).density_fit(JKFIT)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle, mf.verbose = 1e-15, 1e-12, 200, 0
    return mf


def toluene(mol):
    return ContinuumField.from_environment(SolventScreening(mol, solvent='toluene'))


def model(mol, kind, field, ground='rpa', xc='hf'):
    lr = field.transition_environment() if kind == 'singlet' else None
    return GWBSEState(mol, lambda m: make_scf(m, xc),
                      None if kind == 'ground' else kind, 0,
                      lr_environment=lr, numerics=numerics(mol), ground=ground)


def loop(state, field, **kw):
    """equilibrate at the test's tolerances; an excited model starts from the
    dRPA S0's equilibrium charges."""
    if ('q0' not in kw and field.nsites
            and getattr(state, 'freezes_on_first_call', False)):
        s0 = GWBSEState(state.mol, state.make_scf, numerics=state.numerics,
                        ground=state.ground)
        kw['q0'] = sl.equilibrate(s0, field, numerics=s0.numerics).q
    return sl.equilibrate(state, field, numerics=state.numerics, **kw)


@pytest.fixture(scope='module')
def mol():
    return molecule()


@pytest.fixture(scope='module')
def loops(mol):
    """{kind: (field, state, converged loop)} on the dRPA ground state in
    toluene."""
    out = {}
    for kind in ('ground', 'singlet'):
        field = toluene(mol)
        state = model(mol, kind, field)
        r = loop(state, field)
        assert r.converged, kind
        out[kind] = (field, state, r)
    return out


@pytest.mark.parametrize('kind', ['ground', 'singlet'])
def test_the_density_is_the_field_derivative(mol, loops, kind):
    field, state, r = loops[kind]
    h, e = field.operator(r.q)
    rng = np.random.default_rng(3)
    a = rng.standard_normal((mol.nao, mol.nao))
    ops = {'mu_z': mol.intor('int1e_r')[2], 'random': 0.05 * (a + a.T)}
    dm = state(h, e).dm_eff
    for name, op in ops.items():
        fd = five_point(lambda lam: state(h + lam * op, e).energy)
        an = float(np.einsum('mn,mn', dm, op))
        assert abs(fd - an) < 1e-8, (kind, name, an, fd)


def test_the_density_on_a_kohn_sham_reference(mol):
    field = toluene(mol)
    state = model(mol, 'ground', field, xc='pbe0')
    r = loop(state, field)
    assert r.converged
    h, e = field.operator(r.q)
    rz = mol.intor('int1e_r')[2]
    fd = five_point(lambda lam: state(h + lam * rz, e).energy)
    an = float(np.einsum('mn,mn', state(h, e).dm_eff, rz))
    assert abs(fd - an) < 1e-8, (an, fd)


def direction(mol, seed):
    d = np.random.default_rng(seed).standard_normal((mol.natm, 3))
    return d / np.linalg.norm(d)


@pytest.mark.parametrize('kind', ['ground', 'singlet'])
def test_the_force_in_fixed_charges(mol, loops, kind):
    field, state, r = loops[kind]
    F, info = state.force(*field.operator(r.q))
    F = F + field.charge_force(info['dm_eff'], r.q)
    d = direction(mol, 23)

    def E(shift):
        m = molecule(shift * d)
        f = toluene(m)
        lr = f.transition_environment() if kind == 'singlet' else None
        return state.at(m, make_scf, lr)(*f.operator(r.q)).energy
    fd = central(E, FD_STEP_SOLVATION)
    an = float(np.sum(F * d))
    assert abs(fd - an) < 1e-6, (kind, an, fd)


def test_the_fixed_point_is_the_drpa_density(mol, loops):
    field, state, r = loops['ground']
    q = field.charges(field.potential(r.dm_eff), 'static')
    assert np.abs(q - r.q).max() < 1e-8
    ref = loop(model(mol, 'ground', field, ground='dft'), field)
    assert np.abs(ref.q - r.q).max() > 1e-6


@pytest.mark.parametrize('kind', ['ground', 'singlet'])
def test_the_force_of_g_eq(mol, loops, kind):
    field, state, r = loops[kind]
    F = sl.force(state, field, r)
    d = direction(mol, 17)

    def G(shift):
        m = molecule(shift * d)
        f = toluene(m)
        lr = f.transition_environment() if kind == 'singlet' else None
        out = loop(state.at(m, make_scf, lr), f, q0=r.q)
        assert out.converged
        return out.energy
    fd = central(G, FD_STEP_SOLVATION)
    an = float(np.sum(F * d))
    assert abs(fd - an) < 1e-6, (kind, an, fd)


@pytest.mark.parametrize('kind', ['ground', 'singlet', 'triplet'])
def test_no_charges_is_the_gas_phase_surface(mol, kind, monkeypatch):
    """An excited model's force sums the two relaxed densities' held
    multipliers (`SummedMultiplier`), where the gas surface solves
    once: the two agree to the solve's tolerance (SUMMED_FORCE_BAR), and
    with the sum declined, on the same one solve, to a few ulp."""
    gas = NoMedium(mol)
    state = model(mol, kind, gas)
    r = loop(state, gas)
    F = sl.force(state, gas, r)
    num = numerics(mol)
    if kind == 'ground':
        ref = RPAGroundStateChain(mol, make_scf, numerics=num, mf=state.mf)
    else:
        ref = RPABSESurface(mol, make_scf, state=0, spin=kind, mf=state.mf,
                            numerics=num)
    g, e, _ = ref.total_gradient(mol, state.mf)
    assert_same(r.energy, e)
    if kind != 'ground':
        assert np.abs(np.asarray(F) - np.asarray(g)).max() < SUMMED_FORCE_BAR
        monkeypatch.setattr(SummedMultiplier, 'serves',
                            lambda self, mf, y_e: False)
        F = sl.force(state, gas, r)
    assert_same(F, g, quantity='gradient')


def test_refusals(mol, loops):
    with pytest.raises(ValueError, match='E_0'):
        GWBSEState(mol, make_scf, numerics=numerics(mol), ground='ccsd')
    field, state, _ = loops['ground']
    fresh = model(mol, 'ground', field)
    with pytest.raises(ValueError, match='first evaluation'):
        fresh.at(mol, make_scf)
    with pytest.raises(ValueError, match='dRPA ground chain'):
        GWBSEState(mol, make_scf, numerics=numerics(mol),
                   ground_chain=state.ground_chain)
    assert 'ground' not in model(mol, 'ground', field, ground='dft').identity()
    assert state.identity()['ground'] == 'rpa'


# ---------------------------------------------- the stage pipeline's models
def test_the_declared_models_stand_on_the_drpa_ground_state(tmp_path):
    """`Run.loop` of a scheme-b-eq declaration on ground 'rpa': S0's model
    takes its ground chain from the declared ground row in no environment
    (`DeclaredChain.build_ground`), its loop converges, a second model is
    the first moved (one surface), and the singlet in S0's charges is
    E_HF + E_c^dRPA + Omega of its own bare chain on the same mean field."""
    from tests.photophysics_cases import run_of
    from src.environments.environment import NoEnvironment
    run = run_of(tmp_path, '--environment', 'toluene', '--relaxed-solvation',
                 'equilibrium', '--solvent-scheme', 'scheme-b-eq', '--scf',
                 'df', '--qp-states', 'admitted', '--ground', 'rpa',
                 '--hessian', 'numerical', '--hessian-grid', 'G3')
    make_field, make_state, loop_kw = run.loop
    mol = run.mol_in
    field = make_field(mol)
    build = make_state('S0')
    s0 = build(mol, field)
    r = sl.equilibrate(s0, field, **loop_kw)
    assert r.converged
    g = s0.ground_chain
    assert isinstance(g, RPAGroundStateChain)
    assert isinstance(g.environment, NoEnvironment)
    assert s0.identity()['ground'] == 'rpa'
    assert build(mol, field).surface_key is g
    h, e = field.operator(r.q)
    s1 = make_state('singlet')(mol, field)
    got = s1(h, e)
    # two surfaces, two dRPA chains: each places its frequency and tau points
    # on the gap of its first mean field (S0's at no charges, the singlet's
    # in S0's), the counts the same; on one mean field their E_c differ by
    # 1.49e-9 Ha (formaldehyde cc-pVDZ, 14 tau, 40 frequencies), as the gas
    # path's surfaces do
    assert abs(got.info['e_0'] - s0(h, e).energy) < 1e-8
    assert_same(got.energy, got.info['e_0'] + got.info['omega'])


# ------------------------------------------------ the response of S0's loop
def test_the_loop_response_is_the_density_derivative(mol, loops):
    field, state, r = loops['ground']
    a = np.random.default_rng(5).standard_normal((mol.nao, mol.nao))
    h = 0.05 * (a + a.T)
    u = direction(mol, 6)
    g = state.loop_response(h, field, state.numerics)

    def trace(t):
        m = molecule(t * u)
        f = toluene(m)
        out = loop(state.at(m, make_scf), f, q0=r.q)
        assert out.converged
        return float(np.sum(h * out.dm_eff))
    step = 1e-3
    fd = five_point(trace, step)
    d = abs(float(np.sum(g * u)) - fd)
    # the reference's own scatter: 0.0630080694, 0.0630080693, 0.0630080836
    # at steps 2e-3, 1e-3, 5e-4 Bohr (whole loops at each point, the last
    # step below the loops' noise); the lambda difference 0.0630080801
    assert d < 5e-8, (float(np.sum(g * u)), fd)


def test_the_force_of_g_neq(mol):
    make_state = gwbse_states(make_scf, numerics(mol), False, ground='rpa')
    surf = SolvatedSurface(mol, toluene, make_state('singlet'),
                           make_ground=make_state('S0'), noneq=True,
                           numerics=numerics(mol))
    F = surf.total_gradient(mol)[0]
    assert surf.last['result'].converged
    assert surf.last_ground['result'].converged
    u = direction(mol, 29)
    fd = central(lambda t: surf.total_energy(molecule(t * u)), FD_STEP_SOLVATION)
    an = float(np.sum(F * u))
    assert abs(fd - an) < 1e-6, (an, fd)
    # the response of S0's loop is part of what that bar sees
    field = surf.last['field'] if 'field' in surf.last else toluene(mol)
    d0 = np.asarray(surf.last_ground['result'].dm_eff, float)
    dx = np.asarray(surf.last['result'].dm_eff, float)
    lam = field.electronic_potential(dx - d0)
    mu = field.charges(lam, 'static') - field.charges(lam, 'fast')
    term = surf.last_ground['state'].loop_response(field.operator(mu)[0], field,
                                                   numerics(mol))
    assert abs(float(np.sum(term * u))) > 1e-6


def test_the_difference_is_method_general(mol):
    """`solvation_loop.loop_response_by_difference` takes any ground-state
    model with a loop force: on the reference's own S0 (E_ref, HF) it is the
    analytic loop response (`HFState.loop_response`) to 1e-8."""
    field = toluene(mol)
    state = model(mol, 'ground', field, ground='dft')
    r = loop(state, field)
    a = np.random.default_rng(5).standard_normal((mol.nao, mol.nao))
    h = 0.05 * (a + a.T)
    want = state.loop_response(h, field, state.numerics)

    def fresh():
        moved = state.at(mol, make_scf)
        moved.reference.restore(state.reference.checkpoint())
        return moved
    got = sl.loop_response_by_difference(fresh, h, field, r.dm_eff,
                                         state.numerics)
    assert np.abs(got - want).max() < 1e-8, np.abs(got - want).max()
