"""The Tamm-Dancoff BSE roots of a vertical spectrum are checked to be the lowest.

The matrix-free Tamm-Dancoff solve can converge past a root of another
symmetry block although that block had a start vector: with 6 singlet roots
in cc-pVDZ (PBE0 start, G0W0) benzene loses the E1u pair at 7.63 eV and
tetrazine a B3u root at 5.26 eV, every residual within the tolerance. One more
solve on the complement of the roots finds them (`run_davidson`'s
complete_lowest). It costs a good third of the solve, so it runs on the first
mean field of a vertical evaluation alone (`check_vertical_roots`).

Gated here:

  * benzene and tetrazine, 6 singlet roots: the dense spectrum of the same
    matrix;
  * a root dropped from the solve on water comes back on every route: both
    drivers from a mean field, an unrestricted reference, the chain of a
    vertical excitation;
  * roots that pass keep their bits, vectors included, and the products of
    the check are counted apart;
  * a check that ends without a certificate is never reported converged: the
    verdict, the warning and the record say so, and refuse_unconverged
    refuses;
  * one root, and the full problem, are not checked;
  * a vertical excitation and vertical states are checked, each spin once; a
    walk's surface, the next geometry and the next cycle of a loop are not,
    but for a state taken by its index, which every cycle picks again;
  * the vert stage checks its spectrum, both spins, and with the solvent's
    loops around it the first cycle of each state's as well;
  * a walk's launch of its own that starts at R0 picks the state the vertical
    reported, a root dropped from every solve: in the gas phase by its
    reference, with the solvent's loops by its first cycle;
  * the absorption in a solvent, its lowest root dropped from every solve, is
    the undisturbed one's: where the equilibrium loop rebuilt its surface, and
    where the state is taken by its index.
"""
import warnings

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.constants import (HARTREE_TO_EV,
                                         SCF_DIFFERENTIABLE_CONV_TOL,
                                         SCF_DIFFERENTIABLE_GRAD_TOL)
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.state_following import check_vertical_roots
from src.gradients.gwbse.state_model import GWBSEState
from src.photophysics import stages
from src.properties.excitations import (SurfaceSpec, calc_vertical_excitation,
                                        calc_vertical_states)
from src.SingleReference.BSE import solve as bse
from src.SingleReference.BSE.solve import solve_bse, solve_bse_df, solve_bse_isdf
from src.SingleReference.BSE.unrestricted import unrestricted_bse
from src.SingleReference.LinearResponse import davidson
from src.SingleReference.LinearResponse.davidson_shared import tracked_roots
from tests.isdf_test_grid import g1_numerics
from tests.molecules import WATER_CS
from tests.photophysics_cases import FORMALDEHYDE_B, declaration, run_at_r0
from tests.test_vert_loops_resume import watched

BASIS = 'cc-pvdz'
SIX = Numerics(bse={'nroots': 6})
BENZENE = '; '.join(
    f'{el} {r * np.cos(k * np.pi / 3):.8f} {r * np.sin(k * np.pi / 3):.8f} 0'
    for el, r in (('C', 1.3915), ('H', 2.4745)) for k in range(6))
TETRAZINE = ('C 0 0 1.2650; C 0 0 -1.2650; N 0 1.1950 .6600; '
             'N 0 -1.1950 .6600; N 0 1.1950 -.6600; N 0 -1.1950 -.6600; '
             'H 0 0 2.3400; H 0 0 -2.3400')
#: eV: the roots against the dense ones
ROOT_TOL_EV = 1e-5


def pbe0(atom):
    mol = gto.M(atom=atom, basis=BASIS, verbose=0)
    mf = dft.RKS(mol, xc='pbe0').density_fit()
    mf.conv_tol = 1e-10
    mf.kernel()
    return mol, mf


@pytest.mark.parametrize('atom, missed', [(BENZENE, 7.632), (TETRAZINE, 5.263)],
                         ids=['benzene', 'tetrazine'])
def test_six_singlet_roots_are_the_six_lowest(atom, missed):
    mol, mf = pbe0(atom)
    nocc = mol.nelectron // 2
    omega, X, Y, info = solve_bse_df(mf, mol, nocc, numerics=SIX, tda=True)
    dense = solve_bse(mf, mol, nocc, numerics=SIX, solver='dense',
                      integrals='df', qp=info['eps'], tda=True)[0]
    assert np.abs(dense[:6] * HARTREE_TO_EV - missed).min() < 2e-3
    assert np.abs(omega - dense[:6]).max() * HARTREE_TO_EV < ROOT_TOL_EV
    assert np.abs(X.T @ X - np.eye(6)).max() < 1e-8 and not Y.any()
    t = info['timings']
    assert t['davidson_verdict'] == 'converged' and not info['davidson_flags']
    assert t['davidson_lowest_check'] == 'completed'
    assert info['tracked']['X'].shape[1] == len(info['tracked']['omega'])


# ---------------------------------------------------------------- on water
def rhf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis=BASIS + '-ri')
    mf.conv_tol, mf.conv_tol_grad = (SCF_DIFFERENTIABLE_CONV_TOL,
                                     SCF_DIFFERENTIABLE_GRAD_TOL)
    mf.kernel()
    return mf


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER_CS, basis=BASIS, verbose=0)
    return mol, rhf(mol)


def solved(mf, mol, nroots=4, tda=True, driver=solve_bse_df, **kw):
    return driver(mf, mol, mol.nelectron // 2,
                  numerics=Numerics(bse={'nroots': nroots}), tda=tda,
                  qp=np.asarray(mf.mo_energy), **kw)


@pytest.fixture
def checks(monkeypatch):
    """The number of roots of each check that ran."""
    ran, check = [], davidson.completed_lowest

    def counted(op, diag, e, X, **kw):
        ran.append(len(e))
        return check(op, diag, e, X, **kw)

    monkeypatch.setattr(davidson, 'completed_lowest', counted)
    return ran


@pytest.mark.parametrize('driver', [solve_bse_df, solve_bse_isdf])
def test_roots_that_pass_keep_their_bits(water, checks, monkeypatch, driver):
    mol, mf = water
    kw = {'grid_accuracy': 'G1'} if driver is solve_bse_isdf else {}
    omega, X, _, info = solved(mf, mol, driver=driver, **kw)
    assert checks == [4]
    run = davidson.run_davidson

    def unchecked(*args, complete_lowest=False, **kwargs):
        return run(*args, **kwargs)

    for module in (davidson, bse):
        monkeypatch.setattr(module, 'run_davidson', unchecked)
    omega0, X0, _, info0 = solved(mf, mol, driver=driver, **kw)
    assert checks == [4]
    assert np.array_equal(omega, omega0) and np.array_equal(X, X0)
    t, t0 = info['timings'], info0['timings']
    assert t['davidson_lowest_check'] == 'passed'
    assert t0['davidson_lowest_check'] is None
    assert t['davidson_lowest_check_vectors'] > 0
    assert (t['davidson_vectors_applied']
            == t0['davidson_vectors_applied'] + t['davidson_lowest_check_vectors'])
    assert t['davidson_iterations'] == t0['davidson_iterations']


def drop_root(monkeypatch, k, asked=None):
    """From here on every Tamm-Dancoff solve, or every one for `asked` roots,
    passes over its root k (zero-based)."""
    solve = davidson.solve_symmetric

    def passing_over(op, diag, nroots, **kw):
        if asked is not None and nroots != tracked_roots(asked, np.size(diag)):
            return solve(op, diag, nroots=nroots, **kw)
        e, X, converged = solve(op, diag, nroots=nroots + 1, **kw)
        kept = np.delete(np.arange(nroots + 1), k)
        return e[kept], X[:, kept], converged[kept]
    monkeypatch.setattr(davidson, 'solve_symmetric', passing_over)


@pytest.fixture
def dropped(monkeypatch):
    return lambda: drop_root(monkeypatch, 1)


def uhf_roots(mf, mol):
    u = mf.to_uhf()
    u.converged = True
    omega, X, _, info = unrestricted_bse(
        u, mol, numerics=Numerics(bse={'nroots': 4}), tda=True,
        qp=np.asarray(u.mo_energy))
    return omega, X, info['timings']


def rhf_roots(driver, **kw):
    def roots(mf, mol):
        omega, X, _, info = solved(mf, mol, driver=driver, **kw)
        return omega, X, info['timings']
    return roots


@pytest.mark.parametrize('roots', [
    rhf_roots(solve_bse_df), rhf_roots(solve_bse_isdf, grid_accuracy='G1'),
    uhf_roots], ids=['df', 'isdf', 'unrestricted'])
def test_a_dropped_root_comes_back(water, dropped, roots):
    mol, mf = water
    omega, X, _ = roots(mf, mol)
    dropped()
    found, vectors, t = roots(mf, mol)
    assert t['davidson_lowest_check'] == 'completed'
    assert t['davidson_verdict'] == 'converged'
    assert np.abs(found - omega).max() < 1e-7
    assert np.abs(np.abs(np.sum(vectors * X, axis=0)) - 1).max() < 1e-5


def test_a_vertical_excitation_keeps_its_state(water, dropped):
    mol, _ = water
    second = Excitation('singlet', root=2, kernel='bse-tda')

    def energy():
        return calc_vertical_excitation(SPEC, second, mol, rhf,
                                        gradient=False)['en_hartree']
    kept = energy()
    dropped()
    assert abs(energy() - kept) < 1e-7


def test_a_check_without_a_certificate_is_not_converged(water, monkeypatch):
    mol, mf = water
    monkeypatch.setattr(davidson, 'completed_lowest',
                        lambda op, diag, e, X, **kw: (e, X, 'a planted reason'))
    with pytest.warns(RuntimeWarning, match='could not confirm that roots '
                      r'\[0, 1, 2, 3\] of 4 .*a planted reason'):
        info = solved(mf, mol)[3]
    t = info['timings']
    assert t['davidson_verdict'] == 'unconfirmed'
    assert t['davidson_converged'] == [False] * 4
    assert t['davidson_lowest_check'] == 'failed'
    assert info['davidson_flags'] == {'davidson_unconfirmed': {
        'roots': [0, 1, 2, 3], 'why': 'a planted reason'}}
    with pytest.raises(davidson.DavidsonRefusal, match='a planted reason'):
        solved(mf, mol, refuse_unconverged=True)


def test_one_root_and_the_full_problem_are_not_checked(water, checks):
    mol, mf = water
    assert solved(mf, mol, nroots=1)[3]['timings']['davidson_lowest_check'] is None
    solved(mf, mol, tda=False)
    assert checks == []
    with pytest.raises(ValueError, match='complete_lowest checks the roots'):
        davidson.run_davidson(None, np.ones((2, 2)), 2, 1e-6, 10, None,
                              complete_lowest=True)


SPEC = SurfaceSpec(GroundState('dft', 'hf'), environment=None,
                   solver='davidson', numerics=Numerics(bse={'nroots': 4}))
#: The same Davidson for a chain built without the declaration.
MATRIX_FREE = Numerics(bse={'nroots': 4, 'solver': 'davidson'})
S1, T1 = (Excitation(spin, root=1, kernel='bse-tda')
          for spin in ('singlet', 'triplet'))


def test_vertical_records_are_checked_once_per_spin(water, checks):
    mol, _ = water
    calc_vertical_excitation(SPEC, S1, mol, rhf, gradient=False)
    assert checks == [4]
    calc_vertical_states(SPEC, (S1, T1), mol, rhf, gradient=False)
    assert checks == [4] * 3


def test_a_failed_check_reaches_the_vertical_record(water, monkeypatch):
    mol, _ = water
    monkeypatch.setattr(davidson, 'completed_lowest',
                        lambda op, diag, e, X, **kw: (e, X, 'a planted reason'))
    with pytest.warns(RuntimeWarning, match='a planted reason'):
        record = calc_vertical_excitation(SPEC, S1, mol, rhf, gradient=False)
    assert [w['kind'] for w in record['casida_warnings']] == ['unconfirmed']


def test_a_walks_surface_is_not_checked(water, checks):
    """Unmarked, a chain checks nothing; marked, only on its first mean field."""
    mol, mf = water
    moved = mol.set_geom_(mol.atom_coords() + 0.01 * np.eye(3), unit='Bohr',
                          inplace=False)

    def chain():
        return ExcitedStateChain(mol, rhf, mf=mf, bse_tda=True,
                                 numerics=g1_numerics(mol, MATRIX_FREE))
    walk = chain()
    walk.excitation(mol, mf)
    assert checks == []
    vertical = chain()
    check_vertical_roots(vertical)
    vertical.excitation(mol, mf)
    assert checks == [4]
    vertical.excitation(moved)
    assert checks == [4]


@pytest.mark.parametrize('track, later', [('overlap', []), (None, [4])],
                         ids=['overlap', 'index'])
def test_a_loop_checks_the_cycles_that_pick_a_state(water, checks, track, later):
    """Two cycles of a solvent loop are two operators on one surface: a state
    followed by overlap is picked in the first, one taken by index in both."""
    mol, _ = water

    def configured(m):
        mf = scf.RHF(m).density_fit(auxbasis=BASIS + '-ri')
        mf.conv_tol, mf.conv_tol_grad = (SCF_DIFFERENTIABLE_CONV_TOL,
                                         SCF_DIFFERENTIABLE_GRAD_TOL)
        return mf

    with mol.with_common_orig((0.0, 0.0, 0.0)):
        z = mol.intor_symmetric('int1e_r')[2]
    num = Numerics(bse={'nroots': 4, 'solver': 'davidson', 'track': track})
    for marked, ran in ((False, []), (True, [4] + later)):
        model = GWBSEState(mol, configured, 'singlet', bse_tda=True,
                           numerics=g1_numerics(mol, num))
        model.vertical = marked
        model(0.0 * z, 0.0)
        model(1e-3 * z, 0.0)
        assert checks == ran


@pytest.mark.parametrize('solvated, ran', [(False, 2), (True, 4)],
                         ids=['gas', 'scheme B'])
def test_the_vert_stage_checks_its_spectrum(tmp_path, checks, solvated, ran):
    """Formaldehyde: the singlets and the triplets of the reported spectrum,
    and one cycle of the singlet's and of the triplet's loops."""
    extra = (*FORMALDEHYDE_B, '--r0', 'input') if solvated else ()
    run = run_at_r0(tmp_path, declaration(*extra, '--tda', '--properties',
                                          'energies'))
    record = stages.vertical(run)
    assert checks == [run.declaration.numerics.bse.nroots] * ran
    assert record['kernel'] == 'bse-tda'


class Reached(Exception):
    """The walk was about to start."""


@pytest.mark.parametrize('stage, spin', [(stages.s1_minimum, 'singlet'),
                                         (stages.t1_minimum, 'triplet')],
                         ids=['s1', 't1'])
def test_a_walk_starts_on_the_state_of_the_vertical(tmp_path, monkeypatch,
                                                    dropped, stage, spin):
    """The second root of each spin, dropped from every solve: the vertical
    and the walk, each in a launch of its own."""
    dropped()
    decl = declaration('--tda', '--singlet', '2', '--triplet', '2',
                       '--t1-start', 'r0', '--properties', 'energies')
    vert = stages.vertical(run_at_r0(tmp_path, decl))
    run = run_at_r0(tmp_path, decl)
    first = []
    reference = run.reference

    def kept(*args, **kw):
        first.append(reference(*args, **kw))
        return first[-1]
    monkeypatch.setattr(run, 'reference', kept)

    def walk(*args, **kw):
        raise Reached
    monkeypatch.setattr(stages, 'walked_minimum', walk)
    with pytest.raises(Reached):
        stage(run)
    (_, ev), = first
    key = run.s_key if spin == 'singlet' else run.t_key
    assert abs(ev.omega[key] - vert['props']['omega'][stages.label(key)]) < 1e-7


@pytest.mark.parametrize('kind', ['singlet', 'triplet'])
def test_a_solvated_walk_checks_the_cycle_that_picks_its_state(
        tmp_path, checks, kind):
    run = run_at_r0(tmp_path, declaration(*FORMALDEHYDE_B, '--r0', 'input',
                                          '--tda'))
    n = run.declaration.numerics.bse.nroots
    for asked, ran in ((False, []), (True, [n])):
        surface = run.loop_surface(kind, run.mol0, 'R0', check_roots=asked)
        surface.total_energy(run.mol0)
        assert checks == ran


@pytest.mark.parametrize('extra, force', [
    ((), ('vert_loop_singlet_eq_state', 2)), (('--track', 'index'), None)],
    ids=['rebuilt', 'index'])
def test_the_absorption_in_a_solvent_keeps_its_state(tmp_path, extra, force):
    """force: the singlet's equilibrium loop refuses once and rebuilds its
    surface, so the non-equilibrium loop stands on one of its own. A solve for
    another root count, the root following's wider one, is left alone."""
    decl = declaration(*FORMALDEHYDE_B, '--r0', 'input', '--tda',
                       '--properties', 'energies', *extra)

    def record(name, planted):
        run = run_at_r0(tmp_path / name, decl)
        with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if planted:
                drop_root(patch, 0, asked=decl.numerics.bse.nroots)
            watched(patch, force=force)
            return stages.scheme_b_vertical(run)
    kept, got = record('kept', False), record('planted', True)
    if force is not None:
        assert got['loop_refreezes']['S1']['eq_state']
    assert abs(got['absorption_eV']['S1'] - kept['absorption_eV']['S1']) < 1e-3
    for name in ('S1', 'S2', 'S3'):
        assert abs(got['props']['omega'][name]
                   - kept['props']['omega'][name]) * HARTREE_TO_EV < 1e-3
