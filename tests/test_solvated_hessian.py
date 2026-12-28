"""The analytic Hessian of a state equilibrated in a continuum
(`gradients.solvated_hessian`), on bent water.

  * Hartree-Fock: the whole matrix against pyscf's own Hessian of its
    PCM-SCF, on exact integrals;
  * the mean field, the dRPA ground state and a triplet on either, a singlet with
    its linear-response term (full BSE and Tamm-Dancoff) and without: columns against the extrapolated
    central difference of the loop's force, each displaced point a whole loop
    on its own cavity and the reference point's chain; symmetry;
  * a medium with eps = 1 gives the gas phase's Hessian;
  * the slow charges held, on the mean field, the dRPA ground state and both
    excited states on either: against the difference of the force of the
    functional with those charges, that force against its energy, no curvature
    below the equilibrium one, and the equilibrium Hessian where the medium
    has no slow part; a surface that holds them;
  * the dipole's derivative against the difference of the relaxed dipole,
    and its translational sum, the molecule's charge;
  * the dressed exchange metric alone: its tangent and the change of its force
    at a fixed adjoint, against differences;
  * the refusals.
"""
import numpy as np
import pytest
from pyscf import df, scf

from src.Base.numerics.numerics import Numerics
from src.environments import solvation_loop as sl
from src.environments.reaction_field import ContinuumField
from src.environments.solvent_screening import SolventScreening
from src.gradients.dual import Dual
from src.gradients.gwbse.state_model import GWBSEState
from src.gradients.rpa.dressed_exchange import DressedExchange
from src.gradients.solvated_hessian import (solvated_hessian,
                                           solvated_hessians)
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.state_models import HFState
from tests.isdf_test_grid import g1
from tests.test_df_bse_hessian import DIAGONAL
from tests.test_gwbse_solvation_loop import make_scf, molecule

STEP = 2e-3
#: Ha/Bohr, what two forces of one converged state may differ by, one at the
#: loop's charges and one in charges formed from its density. The charges are
#: known to loop_tol_q (1e-10 e) on about 120 sites and a site's field on an
#: atom is below 1 Ha/(Bohr e), which gives 1e-8; the mean field's and the
#: BSE's residuals (1e-9 and below) enter the excited states' relaxed density
#: through response equations and are given ten times that.
FORCE_BAR = 1e-7
#: Ha/Bohr^2, the bar of the gas-phase Hessians on the same factors
BAR = 3e-5
COLUMNS = ((0, 2), (1, 1))


def field_at(mol, eps=1.78, eps_static=78.36):
    return ContinuumField.from_environment(SolventScreening(
        mol, eps=eps, eps_static=eps_static, allow_static_eps=True))


def auxiliary(mol):
    return df.addons.make_auxmol(mol, 'cc-pvdz-ri')


def numerics(mol):
    return Numerics(bse={'solver': 'dense'}, isdf={'counts': g1(mol)},
                    qp=dict(DIAGONAL, residue_route='sop'),
                    solvent={'loop_tol_q': 1e-10, 'loop_tol_energy': 1e-12})


def model(mol, spin, ground, xc, num, lr=None, tda=True):
    return GWBSEState(mol, lambda m: make_scf(m, xc), spin, 0,
                      bse_tda=tda, numerics=num, ground=ground,
                      lr_environment=lr)


def loop(state, field, num, **kw):
    if field.nsites and getattr(state, 'freezes_on_first_call', False):
        s0 = GWBSEState(state.mol, state.make_scf, numerics=num)
        kw['q0'] = sl.equilibrate(s0, field, numerics=num).q
    r = sl.equilibrate(state, field, numerics=num, **kw)
    assert r.converged
    return r


def moved(mol, iatm, x, h):
    shift = np.zeros((mol.natm, 3))
    shift[iatm, x] = h
    return molecule(shift)


def extrapolated(f, h=STEP):
    d = [(f(s) - f(-s)) / (2.0 * s) for s in (h, 0.5 * h)]
    return (4.0 * d[1] - d[0]) / 3.0


CASES = {'pbe0': (None, 'dft', 'pbe0'),
         'drpa-pbe0': (None, 'rpa', 'pbe0'),
         'triplet-hf': ('triplet', 'dft', 'hf'),
         'triplet-drpa-pbe0': ('triplet', 'rpa', 'pbe0'),
         'singlet-field-only': ('singlet', 'dft', 'hf'),
         'singlet-hf-lr': ('singlet', 'dft', 'hf'),
         'singlet-hf-tda-lr': ('singlet', 'dft', 'hf'),
         'singlet-drpa-pbe0-lr': ('singlet', 'rpa', 'pbe0')}


@pytest.mark.parametrize('name', list(CASES))
def test_the_hessian_is_the_derivative_of_the_loops_force(name):
    spin, ground, xc = CASES[name]
    mol = molecule()
    # an excited state's loop does not settle to 1e-10 e in a water-like medium
    medium = dict(eps=2.0, eps_static=4.0) if spin else {}
    num, field = numerics(mol), field_at(mol, **medium)
    with_lr = name.endswith('-lr')

    def transition(field):
        return field.transition_environment() if with_lr else None
    state = model(mol, spin, ground, xc, num, transition(field),
                  tda=not with_lr or 'tda' in name)
    r = loop(state, field, num)
    hess, info = solvated_hessian(state, field, r, num)

    def force(iatm, x, h):
        at = moved(mol, iatm, x, h)
        there = field_at(at, **medium)
        assert there.nsites == field.nsites
        s = state.at(at, state.make_scf, lr_environment=transition(there))
        return sl.force(s, there, loop(s, there, num, q0=r.q))
    worst = max(np.abs(hess[a, :, x] - extrapolated(
        lambda h: force(a, x, h))).max() for a, x in COLUMNS)
    flat = hess.transpose(0, 2, 1, 3).reshape(3 * mol.natm, -1)
    asym = np.abs(flat - flat.T).max()
    drift = np.abs(info['dipole_derivative'].sum(axis=0)).max()
    print(f'\n{name}: max |H - FD| {worst:.2e}, asymmetry {asym:.2e}, '
          f'dipole sum {drift:.2e}')
    assert worst < BAR
    assert asym < BAR
    # the neutral molecule's dipole does not see a translation
    assert drift < 1e-4


@pytest.fixture(scope='module')
def hartree_fock():
    """(mol, Numerics, make_scf) on exact integrals."""
    def make(mol):
        mf = scf.RHF(mol)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-15, 1e-11, 200
        mf.verbose = 0
        return mf
    mol = molecule()
    return mol, numerics(mol), make


def solved(mol, make, num, **eps):
    field, state = field_at(mol, **eps), HFState(mol, make)
    return field, state, loop(state, field, num)


def test_hartree_fock_is_pyscfs_pcm_hessian(hartree_fock):
    mol, num, make = hartree_fock
    field, state, r = solved(mol, make, num)
    hess, _ = solvated_hessian(state, field, r, num)
    mf = make(mol).PCM(field.scf_continuum())
    mf.kernel()
    assert abs(mf.e_tot - r.energy) < 1e-9
    want = mf.Hessian().kernel()
    assert np.abs(hess - want).max() < 1e-5


def test_a_medium_without_response_is_the_gas_phase(hartree_fock):
    mol, num, make = hartree_fock
    field, state, r = solved(mol, make, num, eps=1.0, eps_static=1.0)
    hess, _ = solvated_hessian(state, field, r, num)
    mf = make(mol).run()
    assert np.abs(hess - mf.Hessian().kernel()).max() < 1e-5


#: States whose fast curvature is compared with differences of the force in
#: held slow charges, at the media of `CASES`.
HELD = ('pbe0', 'drpa-pbe0', 'triplet-hf', 'triplet-drpa-pbe0',
        'singlet-hf-lr', 'singlet-drpa-pbe0-lr')


@pytest.mark.parametrize('name', HELD)
def test_the_curvature_with_the_slow_charges_held(name):
    """Columns against extrapolated differences of `force_held_slow`, the slow
    charges those of the reference point; there the force is G_eq's, and the
    term of the slow charges among themselves is part of it."""
    spin, ground, xc = CASES[name]
    mol = molecule()
    medium = dict(eps=2.0, eps_static=4.0) if spin else {}
    num, field = numerics(mol), field_at(mol, **medium)
    with_lr = name.endswith('-lr')

    def transition(field):
        return field.transition_environment() if with_lr else None
    state = model(mol, spin, ground, xc, num, transition(field),
                  tda=not with_lr)
    r = loop(state, field, num)
    q_s = sl.slow_charges(field, r.dm_eff)[0]
    both = solvated_hessians(state, field, r, num, ('fast', 'equilibrium'))
    fast, whole = both['fast'][0], both['equilibrium'][0]

    def force(iatm, x, h):
        at = moved(mol, iatm, x, h)
        there = field_at(at, **medium)
        assert there.nsites == field.nsites
        s = state.at(at, state.make_scf, lr_environment=transition(there))
        out = loop(s, there, num, q0=r.q, slow=sl.held_slow(there, q_s))
        return sl.force_held_slow(s, there, out, q_s)
    here = force(0, 0, 0.0)
    apart = np.abs(here - sl.force(state, field, r)).max()
    assert apart < FORCE_BAR
    u = field.potential(r.dm_eff)
    alone = 0.5 * (field.response_force(u, u, 'static')
                   - field.response_force(u, u, 'fast'))
    # left out, the agreement above would fail, whatever its error
    assert np.abs(alone).max() > 2.0 * FORCE_BAR
    worst = max(np.abs(fast[a, :, x] - extrapolated(
        lambda h: force(a, x, h))).max() for a, x in COLUMNS)
    n = 3 * mol.natm
    gain = (fast - whole).transpose(0, 2, 1, 3).reshape(n, n)
    lowest = np.linalg.eigvalsh(0.5 * (gain + gain.T)).min()
    print(f'\n{name}: max |H_fast - FD| {worst:.2e}, lowest eigenvalue of '
          f'H_fast - H_eq {lowest:.1e}, largest element '
          f'{np.abs(gain).max():.1e}, force off the equilibrium one {apart:.1e}')
    assert worst < BAR
    # another curvature: the columns compared tell the two apart, each being
    # known to BAR
    assert max(np.abs((fast - whole)[a, :, x]).max()
               for a, x in COLUMNS) > 2.0 * BAR
    # and never the smaller one: zero for the translations, to the residual of
    # the coupled equations (1e-9) over the 3N columns
    assert lowest > -1e-7


def test_the_force_in_held_slow_charges_is_its_energys(hartree_fock):
    """Away from the geometry the charges were found at, against differences
    of G_fast; without the charges' own term it is not."""
    mol, num, make = hartree_fock
    field, _, r = solved(mol, make, num)
    q_s = sl.slow_charges(field, r.dm_eff)[0]
    shift = np.zeros((mol.natm, 3))
    shift[0, 2] = 0.01
    assert field_at(molecule(shift)).nsites == field.nsites

    def at(m):
        there, s = field_at(m), HFState(m, make)
        slow = sl.held_slow(there, q_s)
        return s, there, loop(s, there, num, slow=slow)
    s, there, out = at(molecule(shift))
    F = sl.force_held_slow(s, there, out, q_s)
    for a, x in COLUMNS:
        def energy(h):
            step = shift.copy()
            step[a, x] += h
            return at(molecule(step))[2].energy
        assert abs(F[a, x] - extrapolated(energy)) < 1e-7


def test_a_surface_in_held_slow_charges(hartree_fock):
    """Its first evaluation is the equilibrium's and fixes the charges; a
    surface built afresh takes them from its record; it holds them by site."""
    mol, num, make = hartree_fock

    def surface():
        return SolvatedSurface(mol, field_at, lambda m, f: HFState(m, make),
                               numerics=num)
    held = surface().held_slow()
    first, energy, _ = held.total_gradient(mol)
    plain = surface().total_gradient(mol)
    assert abs(energy - plain[1]) < 1e-10
    assert np.abs(first - plain[0]).max() < 1e-7
    at = moved(mol, 0, 2, 0.02)
    there = held.total_gradient(at)
    assert there[1] > surface().total_energy(at) + 1e-9
    again = surface().held_slow().restore(held.to_record())
    assert np.abs(again.total_gradient(at)[0] - there[0]).max() < 1e-7
    assert again.identity() == held.identity()
    assert held.identity() != surface().identity()
    with pytest.raises(ValueError, match='held slow charges'):
        surface().restore(held.to_record())
    with pytest.raises(NotImplementedError, match='has forces'):
        held.hessian(mol)


def test_a_charge_on_a_lost_site_is_flagged(hartree_fock):
    mol, _, _ = hartree_fock
    field = field_at(mol)
    keys = np.array(field.site_keys())
    q = np.full(keys.size, 1e-3)
    flags = []
    assert np.array_equal(sl.carried_slow(q, keys, field, flags), q)
    assert not flags
    foreign = np.array(keys)
    foreign[0] = keys.max() + 1
    with pytest.warns(sl.SolvationSitesLost):
        got = sl.carried_slow(q, foreign, field, flags)
    assert got[0] == 0.0 and np.array_equal(got[1:], q[1:])
    assert [f['flag'] for f in flags] == ['solvation_held_charge_lost']


def test_without_a_slow_part_both_curvatures_agree(hartree_fock):
    mol, num, make = hartree_fock
    field, state, r = solved(mol, make, num, eps=2.0, eps_static=2.0)
    fast, whole = (solvated_hessian(state, field, r, num, response=k)[0]
                   for k in ('fast', 'equilibrium'))
    assert np.abs(fast - whole).max() < 1e-8


def test_the_dipole_derivative(hartree_fock):
    mol, num, make = hartree_fock
    field, state, r = solved(mol, make, num)
    got = solvated_hessian(state, field, r, num)[1]['dipole_derivative']

    def dipole(iatm, x, h):
        at = moved(mol, iatm, x, h)
        dm = solved(at, make, num)[2].dm_eff
        with at.with_common_orig((0.0, 0.0, 0.0)):
            electrons = np.einsum('xmn,mn->x', at.intor('int1e_r'), dm)
        return at.atom_charges() @ at.atom_coords() - electrons
    for a, x in COLUMNS:
        fd = extrapolated(lambda h: dipole(a, x, h))
        assert np.abs(got[a, x] - fd).max() < 1e-5


def test_the_surface_provides_it(hartree_fock):
    mol, num, make = hartree_fock
    surface = SolvatedSurface(mol, field_at, lambda m, f: HFState(m, make),
                              numerics=num)
    hess, energy, info = surface.hessian()
    field, state, r = solved(mol, make, num)
    assert abs(energy - r.energy) < 1e-10
    assert np.abs(hess - solvated_hessian(state, field, r, num)[0]).max() < 1e-7
    assert info['response'] == 'equilibrium'


def test_the_dressed_exchange_metric(hartree_fock):
    mol, num, _ = hartree_fock
    environment = field_at(mol).transition_environment()

    def at(m):
        return DressedExchange(m, environment.for_geometry(m), auxiliary,
                               'here')
    exchange = at(mol)
    rng = np.random.default_rng(5)
    v = rng.standard_normal((mol.natm, 3))
    q = rng.standard_normal(len(exchange.E))
    E_bar = np.outer(q, q) / (q @ q)

    def along(h):
        return at(molecule(h * v))
    exchange.along(v)
    fd = extrapolated(lambda h: along(h).E)
    assert np.abs(exchange.moved.tangent - fd).max() < 1e-6

    def slope(h, iatm, x):
        """Tr[E_bar dE] along one coordinate, at the nuclei moved by h v."""
        there, unit = along(h), np.zeros((mol.natm, 3))
        unit[iatm, x] = 1.0
        there.along(unit)
        return np.sum(E_bar * there.moved.tangent)
    column = exchange.column(Dual(E_bar))
    for a, x in COLUMNS:
        fd = extrapolated(lambda h: slope(h, a, x))
        assert abs(column[a, x] - fd) < 1e-5


def test_a_state_converged_again_in_other_charges():
    """One model, one mean field object: the Hessian in the second medium is
    a fresh model's, on a range-separated hybrid whose long-range exchange
    derivatives are held with the mean field."""
    mol = molecule()
    num = numerics(mol)

    def make(m):
        return make_scf(m, 'lrc-wpbeh')

    def hessian(state, eps):
        field = field_at(mol, eps=eps, eps_static=eps)
        return solvated_hessian(state, field, loop(state, field, num), num)[0]
    state = HFState(mol, make)
    hessian(state, 1.0)
    again, fresh = hessian(state, 10.0), hessian(HFState(mol, make), 10.0)
    assert np.abs(again - fresh).max() < 1e-7


def test_what_is_refused(hartree_fock):
    mol, num, make = hartree_fock
    field, state, r = solved(mol, make, num)
    with pytest.raises(ValueError, match='one of'):
        solvated_hessian(state, field, r, num, response='slow')
    unrelaxed = GWBSEState(mol, make_scf, 'triplet', 0, numerics=Numerics(
        solvent={'loop_density': 'unrelaxed'}))
    with pytest.raises(ValueError, match='stationary'):
        unrelaxed.held_operator_response(num, 'here')
    with pytest.raises(NotImplementedError, match='no analytic Hessian'):
        solvated_hessian(object(), field, r, num)


def test_the_one_shot_scheme_is_refused():
    """Before any mean field: the factories are never called."""
    def never(*args):
        raise AssertionError('evaluated before the refusal')
    mol = molecule()
    surface = SolvatedSurface(mol, never, never, make_ground=never,
                              one_shot=True)
    for refused in (lambda: surface.hessian(mol),
                    lambda: surface.hessians(mol, ('fast', 'equilibrium')),
                    surface.held_slow):
        with pytest.raises(NotImplementedError, match='one-shot'):
            refused()
