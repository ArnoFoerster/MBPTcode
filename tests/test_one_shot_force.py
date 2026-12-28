"""The force of the one-shot state-specific free energy
(`gradients.gwbse.one_shot_force`), evaluated on `SolvatedSurface(one_shot=
True)`: water/cc-pVDZ on Hartree-Fock (density fitted), G1 factors.

  * S1 (with its linear-response term) and T1 in toluene, full and
    Tamm-Dancoff, on the pole model and on the self-energy continued from the
    imaginary axis, with the dense solve and with three roots held: the force
    along a random direction is the five-point difference of the surface's
    energy, every displaced point S0's converged loop on its own cavity. The
    same in a strongly polar continuum (eps_static 78.4), on LRC-wPBEh, and for
    a triplet on the density-fitted factor.
  * Two water molecules, stacked antiparallel, one bond 0.02 Angstrom longer:
    S2 lies close to S1 and the medium couples them. The force is the
    difference there too, and the flag stands where the weight says so.
  * Without a medium the surface is the gas phase's, energy and force to a few
    ulp; at eps = 1 the term, its adjoints and the response vanish.
  * A step on the continued self-energy builds it once, forward and reverse.
  * A state whose SCF would keep one orbital fewer than at the first geometry
    keeps the chain's count, in its force too: in one set of charges it is the
    force of the state whose SCF cuts nothing.
  * The rebuilt surface at another geometry is the scheme on a model built
    there; a record of the surface gives its energy back.
  * Refused: a surface without the ground state's model or out of
    equilibrium, and the charges of a dRPA ground state.

Run: python -m pytest tests/test_one_shot_force.py
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.factorization.isdf_jk import canonical_span_size, span_confined
from src.Base.geometry.geometry import molecule_at
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import ONE_SHOT_MIXING_MAX, QP_SWITCH
from src.environments.reaction_field import NoMedium
from src.environments.solvation_loop import equilibrate
from src.gradients.gwbse.one_shot_force import excitation_force
from src.gradients.gwbse.one_shot_solvation import one_shot
from src.gradients.gwbse.state_model import GWBSEState
from src.gradients.rpa.chain_settings import with_setting
from src.gradients.solvated_surface import SolvatedSurface
from tests.adc_common import five_point
from tests.one_shot_cases import continuum, density_fitted
from tests.pins import assert_same
from tests.test_chain_holds_orbital_count import R0, SHORT, smallest
from tests.test_gwbse_solvation_loop import (_offset, make_scf, molecule,
                                             numerics, with_qp)
from tests.test_qp_continued import counted

#: Bohr: the step of the five-point differences
STEP = 2e-3
#: Ha/Bohr, the pole model; the continuation carries the rounding of its
#: values into the energy (test_qp_continued)
FORCE_BAR, CONTINUED_BAR = 1e-7, 5e-6
SWITCHED = {'residue_route': 'sop', 'hamiltonian': True, 'switch': QP_SWITCH}
CONTINUED = {**SWITCHED, 'continued_points': 16}


def settings(mol, qp=None, held=None):
    """`test_gwbse_solvation_loop.numerics` with the quasiparticle fields `qp`,
    and the Davidson solve of `held` roots in place of the dense one."""
    num = with_qp(numerics(mol), qp or {})
    if held is not None:
        for name, value in (('solver', 'davidson'), ('nroots', held)):
            num = with_setting(num, f'bse.{name}', value)
    return num


def surface(mol, spin, tda, num=None, medium=None, xc='hf', build_chain=None,
            one_shot=True, ground='dft'):
    """`spin`'s lowest root (None: the ground state) on E_0 `ground` in
    `medium` (mol -> field; toluene) as the walks build it: one model made at
    the first geometry and moved."""
    num = settings(mol) if num is None else num
    reference = []

    def scf(m):
        return make_scf(m, xc)

    def make_state(m, field):
        lr = field.transition_environment() if spin == 'singlet' else None
        if reference:
            return reference[0].at(m, scf, lr)
        reference.append(GWBSEState(m, scf, spin, 0, tda, lr_environment=lr,
                                    numerics=num, build_chain=build_chain,
                                    ground=ground))
        return reference[0]
    return SolvatedSurface(
        mol, medium or continuum, make_state, label=f'one-shot {spin}',
        numerics=num, one_shot=one_shot,
        make_ground=lambda m, f: GWBSEState(m, scf, numerics=num))


def against_differences(mol, surf, bar, seed=17, step=STEP):
    """The surface's diagnostics at `mol`, its force there checked."""
    force, energy, diag = surf.total_gradient(mol)
    d = np.random.default_rng(seed).standard_normal((mol.natm, 3))
    d /= np.linalg.norm(d)
    fd = five_point(lambda h: surf.total_energy(
        molecule_at(mol, mol.atom_coords() + h * d)), step)
    got = float(np.sum(force * d))
    print(f'\n{surf.label()}: G {energy:.10f}, force {got:.10f}, differences '
          f'{fd:.10f}, |diff| {abs(got - fd):.1e} Ha/Bohr, mixing '
          f'{diag["state_mixing"]:.3f}')
    assert abs(got - fd) < bar
    return diag


@pytest.fixture(scope='module')
def mol():
    return molecule()


ARMS = [('singlet', False, None, None), ('triplet', False, None, None),
        ('singlet', True, None, None), ('triplet', True, None, None),
        ('singlet', True, SWITCHED, None), ('triplet', True, CONTINUED, None),
        ('singlet', True, CONTINUED, None), ('singlet', False, SWITCHED, 3),
        ('triplet', True, SWITCHED, 3)]


@pytest.mark.parametrize('spin, tda, qp, held', ARMS)
def test_the_force_is_the_derivative(mol, spin, tda, qp, held):
    against_differences(mol, surface(mol, spin, tda, settings(mol, qp, held)),
                        CONTINUED_BAR if qp is CONTINUED else FORCE_BAR)


def test_in_a_strongly_polar_continuum(mol):
    against_differences(mol, surface(
        mol, 'singlet', True, settings(mol, SWITCHED),
        medium=lambda m: continuum(m, 78.4, 1.78)), FORCE_BAR)


def test_on_a_kohn_sham_reference(mol):
    against_differences(mol, surface(mol, 'singlet', True,
                                     settings(mol, SWITCHED), xc='lrc-wpbeh'),
                        1e-6)


def test_a_triplet_on_the_fitted_factor(mol):
    against_differences(mol, surface(mol, 'triplet', False,
                                     build_chain=density_fitted('frequency')),
                        FORCE_BAR)


#: Angstrom: antiparallel, 3.2 apart, one bond 0.02 longer
STACKED = '''O 0 0 0; H 0.7572 0 0.5865; H -0.7730 0 0.5988;
             O 0.1 3.2 0.2; H 0.8572 3.2 -0.3865; H -0.6572 3.2 -0.3865'''


@pytest.mark.parametrize('held', [None, 4])
def test_with_another_state_close_by(held):
    pair = gto.M(atom=STACKED, basis='cc-pvdz', verbose=0)
    surf = surface(pair, 'singlet', True, settings(pair, SWITCHED, held),
                   medium=lambda m: continuum(m, 30.0, 2.0))
    with collecting([]) as flags:
        diag = against_differences(pair, surf, 1e-6, step=5e-4)
    surf.total_energy(pair)
    record = surf.last['result'].info
    print(f'nearest state {record["nearest_state"]:.5f} Ha away')
    assert record['nearest_state'] < 0.02 and diag['state_mixing'] > 1e-2
    assert (diag['state_mixing'] > ONE_SHOT_MIXING_MAX) == (
        'one_shot_state_mixing' in {f['flag'] for f in flags})


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_without_a_medium_it_is_the_gas_phase(mol, spin):
    got, want = (surface(mol, spin, True, medium=NoMedium, one_shot=on)
                 .total_gradient(mol) for on in (True, False))
    assert_same(got[1], want[1])
    assert_same(got[0], want[0], quantity='gradient')
    assert got[2]['state_mixing'] == 0.0


def test_at_eps_one_nothing_is_left(mol):
    ones = surface(mol, 'singlet', False,
                   medium=lambda m: continuum(m, 1.0, 1.0))
    got = ones.total_gradient(mol)
    want = surface(mol, 'singlet', False, medium=NoMedium).total_gradient(mol)
    assert abs(got[1] - want[1]) < 1e-9
    assert np.abs(got[0] - want[0]).max() < 1e-8


def test_a_step_builds_the_self_energy_once(mol, monkeypatch):
    surf = surface(mol, 'singlet', True, settings(mol, CONTINUED))
    surf.total_energy(mol)
    _, built, reverse = counted(
        monkeypatch, lambda: surf.total_gradient(molecule(_offset(31))))
    assert built and sorted(built) == list(range(len(built)))
    assert reverse == 1


def test_the_force_keeps_the_chains_orbital_count():
    start, short = (gto.M(atom=a, basis='aug-cc-pvdz', verbose=0)
                    for a in (R0, SHORT))
    cut = float(np.sqrt(smallest(start) * smallest(short)))
    num = settings(start)

    def cutting(m):
        mf = make_scf(m)
        kept = canonical_span_size(m, cut)
        return mf if kept is None else span_confined(mf, kept, cut=cut,
                                                     by='factory')

    def ground(m):
        model, field = GWBSEState(m, make_scf, numerics=num), continuum(m)
        return model, field, equilibrate(model, field)

    def force(factory):
        state = GWBSEState(start, factory, 'triplet', 0, True, numerics=num)
        one_shot(first[0], state, first[1], ground_loop=first[2])
        moved = state.at(short, factory)
        with collecting([]) as flags:
            one_shot(second[0], moved, second[1], ground_loop=second[2])
            out = excitation_force(moved, second[1])[0]
        return out, {f['flag'] for f in flags}
    first, second = ground(start), ground(short)
    whole, quiet = force(make_scf)
    held, told = force(cutting)
    assert 'orbital_count_changed' in told - quiet
    assert np.abs(held - whole).max() < 1e-6


@pytest.mark.parametrize('ground', ['dft', 'rpa'])
def test_a_rebuilt_and_a_restored_surface(mol, ground):
    surf = surface(mol, 'singlet', True, ground=ground)
    surf.total_gradient(mol)
    moved = molecule(_offset(31))
    here = surf.total_energy(moved)
    held = surface(mol, 'singlet', True, ground=ground).restore(
        surf.to_record())
    assert abs(held.total_energy(moved) - here) < 1e-9
    assert held.identity() == surf.identity()
    assert surf.identity()['one_shot'] is True
    rebuilt = surf.refreeze(moved)
    assert rebuilt.one_shot
    fresh = surface(moved, 'singlet', True, settings(mol), ground=ground)
    assert abs(rebuilt.total_energy(moved) - fresh.total_energy(moved)) < 1e-9


def test_what_has_no_such_surface_is_refused(mol):
    good = surface(mol, 'singlet', True)
    with pytest.raises(ValueError, match='equilibrium charges'):
        SolvatedSurface(mol, good.make_field, good.make_state, one_shot=True)
    with pytest.raises(ValueError, match='equilibrium charges'):
        SolvatedSurface(mol, good.make_field, good.make_state, one_shot=True,
                        noneq=True, make_ground=good.make_ground)
    ground, state = (GWBSEState(mol, make_scf, spin, numerics=numerics(mol),
                                ground='rpa') for spin in (None, 'triplet'))
    with pytest.raises(ValueError, match="the reference's own density"):
        state.one_shot_force(ground, continuum(mol), None)
