"""The roots of a matrix-free BSE are checked to be the lowest.

The solve starts from the lowest orbital pairs. A root of a symmetry block
none of them lies in is never reached, and one of a block that had a start
vector can be passed over; every residual is within the tolerance either way.
Benzene in aug-cc-pVDZ (LRC-wPBEh start, linearized zero-frequency
Hamiltonian, density fitting, 3 roots) loses its lowest singlet and its four
lowest triplets: the first pair of their blocks is the eleventh by energy. A
solve without a warm start therefore checks its roots (`run_davidson`'s
complete_lowest).

Gated here:

  * benzene in aug-cc-pVDZ on the surface a walk drives, Tamm-Dancoff and
    full: S1 and T1 of the dense spectrum;
  * a planted block without a start pair, Tamm-Dancoff and full, one root and
    three; a block that B brings below the Tamm-Dancoff roots' own;
  * a full solve whose search did not finish, or that does not return the root
    the search found, is never reported converged;
  * benzene and tetrazine in cc-pVDZ, 6 singlet roots: the dense spectrum of
    the same matrix;
  * a root dropped from the solve on water comes back on every route: both
    drivers from a mean field, an unrestricted reference, the chain of a
    vertical excitation;
  * roots that pass keep their bits, vectors included, and the products of
    the check are counted apart;
  * a check that ends without a certificate is never reported converged: the
    verdict, the warning and the record say so, and refuse_unconverged
    refuses;
  * the singlets and the triplets of a spin-orbit table are both checked;
  * every chain checks where it solves without a warm start: each cycle of a
    solvent loop at a first geometry, each spin once, and a walk's next
    geometry not;
  * roots that a check left unconfirmed, or a saved chain without the mark
    that they were checked, start no solve;
  * a walk's launch of its own that starts at R0 picks the state the vertical
    reported, a root dropped from every solve;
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
from src.Base.numerics.numerics import QP_SCHEME_LINEARIZED, Numerics
from src.gradients.gwbse import state_following
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.state_model import GWBSEState
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.photophysics import stages
from src.properties.excitations import (SurfaceSpec, calc_vertical_excitation,
                                        calc_vertical_states)
from src.properties.spin_orbit import isdf_manifolds
from src.SingleReference.BSE import solve as bse
from src.SingleReference.BSE.solve import solve_bse, solve_bse_df, solve_bse_isdf
from src.SingleReference.BSE.unrestricted import unrestricted_bse
from src.SingleReference.LinearResponse import davidson
from src.SingleReference.LinearResponse.davidson import DavidsonWarmStart
from src.SingleReference.LinearResponse.davidson_shared import tracked_roots
from tests.chain_standin import chain_standin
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


# ------------------------------------------------------- planted symmetry blocks
def planted(coupled, shape=(8, 30)):
    """(action, diagonal, A, B) of nocc x nvir pairs (`shape`) in two blocks
    that do not couple: the 40 lowest pairs, and the others above them. A
    brings one root of the upper block to the bottom of the spectrum; with
    `coupled` it leaves it above the lower block's first roots and B brings
    it down."""
    n, low = shape[0] * shape[1], 40
    d = np.concatenate([np.linspace(0.30, 0.45, low),
                        np.linspace(0.50, 2.50, n - low)])
    v = np.zeros(n)
    v[low:] = 1.0 / (1.0 + 10.0 * (d[low:] - d[low]))
    v /= np.linalg.norm(v)
    A = np.diag(d) - (0.22 if coupled else 0.42) * np.outer(v, v)
    B = -(0.36 if coupled else 0.05) * np.outer(v, v)

    def action(z):
        z = np.asarray(z)
        return ((z.reshape(-1, n) @ A).reshape(z.shape),
                (z.reshape(-1, n) @ B).reshape(z.shape))
    return action, d.reshape(shape), A, B


def dense_roots(A, B, tda):
    if tda:
        return np.linalg.eigvalsh(A)
    L = np.linalg.cholesky(A - B)
    return np.sqrt(np.linalg.eigvalsh(L.T @ (A + B) @ L))


def davidson_roots(action, d, nroots, **kw):
    t = {}
    omega = davidson.run_davidson(action, d, nroots, 1e-8, 200, None,
                                  timings=t, preconditioner='bare', **kw)[0]
    return np.sort(omega), t


@pytest.mark.parametrize('nroots', [1, 3])
@pytest.mark.parametrize('tda, coupled', [(True, False), (False, False),
                                          (False, True)],
                         ids=['tda', 'full', 'full, brought down by B'])
def test_a_block_without_a_start_pair_is_found(nroots, tda, coupled):
    action, d, A, B = planted(coupled)
    exact = dense_roots(A, B, tda)[:nroots]
    if coupled:
        # the planted root is the lowest of the full problem alone
        assert np.linalg.eigvalsh(A)[0] == pytest.approx(d.min(), abs=1e-12)
        assert exact[0] < d.min() - 0.02
    missed, t = davidson_roots(action, d, nroots, tda=tda)
    assert t['davidson_verdict'] == 'converged' and missed[0] > exact[0] + 0.02
    omega, t = davidson_roots(action, d, nroots, tda=tda, complete_lowest=True)
    assert np.abs(omega - exact).max() < 1e-7
    assert t['davidson_verdict'] == 'converged'
    assert t['davidson_lowest_check'] == 'completed'
    assert t['davidson_lowest_check_vectors'] > 0


def test_a_full_solve_without_an_answer_is_not_converged(monkeypatch):
    action, d, _, _ = planted(False)
    monkeypatch.setattr(davidson, 'lowest_from_random',
                        lambda op, diag, *a, **kw: (0.1, diag, False))
    with pytest.warns(RuntimeWarning, match='did not converge'):
        t = davidson_roots(action, d, 3, complete_lowest=True)[1]
    assert t['davidson_verdict'] == 'unconfirmed'
    assert t['davidson_lowest_check'] == 'failed'


def test_a_root_found_and_not_returned_is_not_converged(monkeypatch):
    """The search names a direction and the solve comes back without it."""
    action, d, _, _ = planted(False)
    monkeypatch.setattr(davidson, 'lowest_from_random', lambda op, diag, *a, **kw: (
        -0.1, np.eye(diag.size)[0], True))
    with pytest.warns(RuntimeWarning, match='did not return it'):
        t = davidson_roots(action, d, 3, complete_lowest=True)[1]
    assert t['davidson_verdict'] == 'unconfirmed'


def test_full_roots_that_pass_keep_their_bits():
    action, d, A, B = planted(False)
    low = np.arange(40)

    def lower_block(z):
        z = np.asarray(z)
        return tuple((z.reshape(-1, 40) @ m[np.ix_(low, low)]).reshape(z.shape)
                     for m in (A, B))
    d = d.ravel()[:40].reshape(4, 10)
    a, t = davidson_roots(lower_block, d, 3)
    b, t2 = davidson_roots(lower_block, d, 3, complete_lowest=True)
    assert np.array_equal(a, b) and t2['davidson_lowest_check'] == 'passed'
    assert (t2['davidson_vectors_applied'] == t['davidson_vectors_applied']
            + t2['davidson_lowest_check_vectors'])


# ------------------------------------------ what starts a walk's next solve
class Orbitals:
    """What the warm start reads of a mean field: orthonormal orbitals."""

    def __init__(self, mol):
        s, u = np.linalg.eigh(mol.intor_symmetric('int1e_ovlp'))
        self.mo_coeff = u / np.sqrt(s)


@pytest.fixture(params=[True, False], ids=['tda', 'full'])
def planted_walk(request, monkeypatch):
    """(chain, solve, exact, unchecked, mol): a chain whose block action is
    the planted one on water's pair space; solve() is its Casida step at
    `mol`, (lowest root, whether a root was left unconfirmed, guess vectors
    kept); exact the lowest root of the dense matrix; unchecked() the warm
    start of a chain that never checked its roots, as a record holds it."""
    tda = request.param
    mol = gto.M(atom=WATER_CS, basis='cc-pvtz', verbose=0)
    mf, nocc = Orbitals(mol), mol.nelectron // 2
    nmo = mf.mo_coeff.shape[1]
    action, d, A, B = planted(False, (nocc, nmo - nocc))
    action.screened_diagonal = lambda: d
    monkeypatch.setattr(davidson, 'casida_action', lambda *a, **kw: (action, d))
    monkeypatch.setattr(state_following, 'paired_factors', lambda *a: None)
    chain = chain_standin(nocc=nocc, bse_tda=tda, settings=Numerics(bse={
        'nroots': 3, 'solver': 'davidson', 'probe': False}))
    seen, run = [], state_following.solve_casida_davidson

    def recorded(*a, **kw):
        seen.append(kw['timings'])
        return run(*a, **kw)
    monkeypatch.setattr(state_following, 'solve_casida_davidson', recorded)

    def solve():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            omega = chain.follower._casida(None, None, np.zeros(nmo), None,
                                           at=(mol, mf))[0]
        return (omega[0], any(seen[-1]['davidson_unconfirmed']),
                seen[-1]['davidson_warm_start'])

    def unchecked():
        omega, X, Y = davidson.run_davidson(action, d, 3, 1e-8, 200, None,
                                            tda=tda)
        assert omega.min() > exact + 0.02
        return {'max_shift': 0.5, 'held': {'singlet': (
            np.array(mol.atom_coords()), mf.mo_coeff, nocc, X, Y)}}
    exact = dense_roots(A, B, tda)[0]
    return chain, solve, exact, unchecked, mol


def test_unconfirmed_roots_do_not_start_the_next_solve(planted_walk,
                                                       monkeypatch):
    chain, solve, exact, _, mol = planted_walk
    with monkeypatch.context() as patch:
        # the first geometry's check ends without a certificate
        patch.setattr(davidson, 'completed_lowest',
                      lambda op, diag, e, X, **kw: (e, X, 'a planted reason'))
        patch.setattr(davidson, 'lowest_from_random',
                      lambda op, diag, *a, **kw: (0.1, diag, False))
        first, unconfirmed, _ = solve()
    assert first > exact + 0.02 and unconfirmed
    chain.commit(mol)
    root, unconfirmed, warm = solve()
    assert abs(root - exact) < 1e-6 and not unconfirmed and warm == 0
    # confirmed now: the walk's next solve starts from them
    chain.commit(mol)
    root, unconfirmed, warm = solve()
    assert abs(root - exact) < 1e-6 and not unconfirmed and warm > 0


def test_a_saved_walk_with_unchecked_roots_starts_cold(planted_walk):
    chain, solve, exact, unchecked, mol = planted_walk
    chain.davidson_warm_start = DavidsonWarmStart.from_record(unchecked(), mol)
    root, unconfirmed, warm = solve()
    assert abs(root - exact) < 1e-6 and not unconfirmed and warm == 0


def pbe0(atom):
    mol = gto.M(atom=atom, basis=BASIS, verbose=0)
    mf = dft.RKS(mol, xc='pbe0').density_fit()
    mf.conv_tol = 1e-10
    mf.kernel()
    return mol, mf


@pytest.mark.parametrize('atom', [BENZENE, TETRAZINE],
                         ids=['benzene', 'tetrazine'])
def test_six_singlet_roots_are_the_six_lowest(atom):
    mol, mf = pbe0(atom)
    nocc = mol.nelectron // 2
    omega, X, Y, info = solve_bse_df(mf, mol, nocc, numerics=SIX, tda=True)
    dense = solve_bse(mf, mol, nocc, numerics=SIX, solver='dense',
                      integrals='df', qp=info['eps'], tda=True)[0]
    assert np.abs(omega - dense[:6]).max() * HARTREE_TO_EV < ROOT_TOL_EV
    assert np.abs(X.T @ X - np.eye(6)).max() < 1e-8 and not Y.any()
    t = info['timings']
    assert t['davidson_verdict'] == 'converged' and not info['davidson_flags']
    # The solve itself passed over a root, so the case tests the check. No
    # energy is stored: levels without a quasiparticle enter the matrix, and
    # the rule that picks their root moves the pair benzene loses by 14 meV.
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


def test_one_root_and_the_full_problem_are_checked(water, checks):
    mol, mf = water
    assert solved(mf, mol, nroots=1)[3]['timings']['davidson_lowest_check'] == 'passed'
    assert checks == [1]
    t = solved(mf, mol, tda=False)[3]['timings']
    assert checks == [1]                        # the full problem has its own
    assert t['davidson_lowest_check'] == 'passed'


def test_both_manifolds_of_a_spin_orbit_table_are_checked(water, monkeypatch):
    mol, mf = water
    monkeypatch.setattr(davidson, 'lowest_from_random',
                        lambda op, diag, *a, **kw: (0.1, diag, False))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        manifolds = isdf_manifolds(mf, mol, mol.nelectron // 2,
                         numerics=Numerics(bse={'nroots': 3}),
                         qp=np.asarray(mf.mo_energy), grid_accuracy='G1')
    for manifold in manifolds:
        assert 'davidson_unconfirmed' in manifold.davidson_flags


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


def test_a_walk_checks_its_first_geometry(water, checks):
    """The next geometry starts from the roots the walk committed."""
    mol, mf = water
    moved = mol.set_geom_(mol.atom_coords() + 0.01 * np.eye(3), unit='Bohr',
                          inplace=False)
    walk = ExcitedStateChain(mol, rhf, mf=mf, bse_tda=True,
                             numerics=g1_numerics(mol, MATRIX_FREE))
    walk.excitation(mol, mf)
    assert checks == [4]
    walk.commit(mol)
    walk.excitation(moved)
    assert checks == [4]


@pytest.mark.parametrize('track', ['overlap', None], ids=['overlap', 'index'])
def test_every_cycle_of_a_first_loop_is_checked(water, checks, track):
    """Two cycles of a solvent loop are two operators on one surface."""
    mol, _ = water

    def configured(m):
        mf = scf.RHF(m).density_fit(auxbasis=BASIS + '-ri')
        mf.conv_tol, mf.conv_tol_grad = (SCF_DIFFERENTIABLE_CONV_TOL,
                                         SCF_DIFFERENTIABLE_GRAD_TOL)
        return mf

    with mol.with_common_orig((0.0, 0.0, 0.0)):
        z = mol.intor_symmetric('int1e_r')[2]
    num = Numerics(bse={'nroots': 4, 'solver': 'davidson', 'track': track})
    model = GWBSEState(mol, configured, 'singlet', bse_tda=True,
                       numerics=g1_numerics(mol, num))
    model(0.0 * z, 0.0)
    model(1e-3 * z, 0.0)
    assert checks == [4, 4]


def test_the_vert_stage_checks_its_spectrum(tmp_path, checks):
    """Formaldehyde: the singlets and the triplets of the reported spectrum."""
    run = run_at_r0(tmp_path, declaration('--tda', '--properties', 'energies'))
    record = stages.vertical(run)
    assert checks == [run.declaration.numerics.bse.nroots] * 2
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


#: The geometry the miss was found at.
BENZENE_D6H = """
C 0.0 1.3915 0.0; C 1.2051 0.6958 0.0; C 1.2051 -0.6958 0.0
C 0.0 -1.3915 0.0; C -1.2051 -0.6958 0.0; C -1.2051 0.6958 0.0
H 0.0 2.4715 0.0; H 2.1404 1.2358 0.0; H 2.1404 -1.2358 0.0
H 0.0 -2.4715 0.0; H -2.1404 -1.2358 0.0; H -2.1404 1.2358 0.0"""


@pytest.fixture(scope='module')
def benzene_aug():
    def mean_field(m):
        mf = dft.RKS(m, xc='HYB_GGA_XC_LRC_WPBEH').density_fit(
            auxbasis='aug-cc-pvdz-jkfit')
        mf.grids.level = 4
        mf.conv_tol, mf.conv_tol_grad = (SCF_DIFFERENTIABLE_CONV_TOL,
                                         SCF_DIFFERENTIABLE_GRAD_TOL)
        return mf
    mol = gto.M(atom=BENZENE_D6H, basis='aug-cc-pvdz', verbose=0)
    mf = mean_field(mol)
    mf.kernel()
    return mol, mf, mean_field


@pytest.mark.parametrize('kernel, spin, lowest', [
    ('bse-tda', 'singlet', 5.2749), ('bse-tda', 'triplet', 4.0173),
    ('bse', 'singlet', 5.2348), ('bse', 'triplet', 3.6494)])
def test_a_state_no_low_pair_has_the_symmetry_of(benzene_aug, kernel, spin,
                                                 lowest):
    """lowest: the dense spectrum's (eV); the solve from the low pairs alone
    ends 0.90, 2.08, 0.94 and 2.44 eV above it."""
    mol, mf, mean_field = benzene_aug
    surface = potential_energy_surface(
        mol, mean_field, mf=mf, excitation=Excitation(spin, kernel=kernel),
        ground_state=GroundState('dft', 'HYB_GGA_XC_LRC_WPBEH'),
        chi0='space-time', factorization='df', residues='linearized',
        solver='davidson',
        numerics=Numerics(qp=QP_SCHEME_LINEARIZED, bse={'nroots': 3}))
    omega = surface.excitation(mol, mf) * HARTREE_TO_EV
    assert abs(omega - lowest) < 1e-3
