"""The coupled-cluster solvers read every numerical setting from the one `Numerics`.

The Davidson spaces, fold orders, frequency tolerances and cycle caps of the density-fitted CC2/CCSD/CC3 family
(`Numerics.cc3`), the iterations and Davidsons of the CCSDT reference family (`Numerics.ccsdt`) and the remaining
UCC solver settings (`Numerics.ucc`) are fields: a run changes them by `derive`, and its record names them. Fields
added this way leave every identity, record and EE-CC3 checkpoint written before them as it was at their defaults.

Nothing heavy is solved: the settings are read off small H2O/STO-3G solves or off the objects themselves.
"""
import json

import pytest

from src.Base.numerics.numerics import CCSDTIteration, Numerics, NumericsMismatch, SECTIONS
from src.Base.utils.record_compat import NUMERICS_ADDED_AT_DEFAULT

#: An off-default value of each added field that its section accepts.
OTHER = {'fold_check_nu': (0.02, 50.0, 12), 'folded_range_low': 0.3, 'folded_pole_margin': 0.7,
         'ground_inner': 0.05, 'excited_inner': 0.05, 'inner_floor': 0.05, 'cc2_inner_fraction': 0.05,
         'mlcc3_counts': (6, 4)}


def _other(section, name):
    if name in OTHER:
        return OTHER[name]
    value = getattr(SECTIONS[section](), name)
    return value + 1 if isinstance(value, int) else value * 0.5


@pytest.mark.parametrize('section,name', [(s, n) for s, names in NUMERICS_ADDED_AT_DEFAULT.items()
                                          for n in names])
def test_an_added_field_is_in_the_identity_only_away_from_its_default(section, name):
    """At its default an added field leaves the identity of a record that lacks it; changed, it is another
    calculation, and the record round-trips through JSON to the same identity."""
    base = Numerics()
    old = base.to_record()
    del old[section][name]
    assert Numerics.from_record(old).identity() == base.identity()
    # a section that is already off its defaults keeps the identity it had too
    off = base.derive('an off-default section', cc3={'root_residual_tol': 1e-5}, ccsdt={'energy_tol': 1e-8},
                      ucc={'conv_tol': 1e-7})
    old = off.to_record()
    del old[section][name]
    assert Numerics.from_record(old).identity() == off.identity()
    changed = base.derive('test', **{section: {name: _other(section, name)}})
    assert changed.identity() != base.identity()
    back = Numerics.from_record(json.loads(json.dumps(changed.to_record())))
    assert back.identity() == changed.identity() and back.values() == changed.values()


def test_the_ccsdt_iterations_are_read_by_role():
    """Each entry point of the reference family has its own record, with today's defaults."""
    c = Numerics().ccsdt
    assert c.iteration('ground') == CCSDTIteration(1e-10, 200, 6, 2)
    assert c.iteration('restricted_ground') == CCSDTIteration(1e-10, 200, 8, 2)
    assert c.iteration('lambda') == CCSDTIteration(1e-9, 200, 15, 2)
    assert c.iteration('density_ground') == CCSDTIteration(1e-9, 300, 6, 2)
    assert c.iteration('density_restricted_ground') == CCSDTIteration(1e-9, 300, 8, 2)
    assert c.iteration('density_lambda') == CCSDTIteration(1e-8, 300, 15, 2)
    with pytest.raises(ValueError, match='role'):
        c.iteration('triples')
    d = Numerics().derive('tighter', ccsdt={'ref_tol': 1e-12, 'ref_diis_start': 0}).ccsdt
    assert d.iteration('restricted_ground') == CCSDTIteration(1e-12, 200, 8, 0)


@pytest.mark.parametrize('section,changes', [
    ('cc3', {'max_space': 0}), ('cc3', {'omega_tol': -1.0}), ('cc3', {'folded_range_low': 1.5}),
    ('cc3', {'root_buffer': -1}), ('ccsdt', {'eom_max_space': 0}), ('ccsdt', {'lambda_tol': 0.0}),
    ('ucc', {'fold_check_nu': (1.0, 0.5, 4)}), ('ucc', {'satellite_space_per_root': 0})])
def test_an_added_field_refuses_a_value_out_of_range(section, changes):
    with pytest.raises(ValueError):
        Numerics(**{section: changes})


def test_an_ee_checkpoint_names_an_added_setting_only_away_from_its_default(monkeypatch):
    """The EE-CC3 checkpoint's settings: a checkpoint written before the added fields resumes at their defaults,
    and a run that changes one cannot resume another's."""
    from src.SingleReference.CC.drivers import ee

    seen = {}

    class Stop(Exception):
        pass

    def checkpoint(path, meta, fp):
        seen['cc3'] = meta['cc3']
        raise Stop

    monkeypatch.setattr(ee, 'Checkpoint', checkpoint)
    monkeypatch.setattr(ee, 'fingerprint', lambda eps, b: None)
    import numpy as np
    for numerics, present in ((Numerics(), False),
                              (Numerics().derive('a wider space', cc3={'max_space': 50}), True)):
        run = ee._Run.__new__(ee._Run)
        run.cut, run.ckpt_path, run.nstates, run.relax, run.spins = numerics.cc3, None, 1, 0, ('singlet',)
        run.b, run.eps, run.no = np.zeros((2, 4, 4)), np.zeros(4), 2
        with pytest.raises(Stop):
            run.spaces()
        assert ('max_space' in seen['cc3']) is present
        assert not set(seen['cc3']) & (set(NUMERICS_ADDED_AT_DEFAULT['cc3']) - {'max_space'})
        assert 'root_residual_tol' in seen['cc3'] and 'cc2_root_residual' in seen['cc3']


# ---- the density-fitted CC2 / CCSD / CC3 models (`Numerics.cc3`) ---------------------------------------------------
WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'


class Stop(Exception):
    """Ends a solve once the setting it reads has been seen."""


@pytest.fixture(scope='module')
def water():
    import numpy as np
    from pyscf import gto, lib, scf
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    return dict(h1=c.T @ mf.get_hcore() @ c, b=b, no=no, eps=mf.mo_energy)


def _space(water, numerics, spin='singlet'):
    from src.SingleReference.CC.cc3.space import EESpace
    return EESpace(water['h1'], water['b'], water['eps'], water['no'], spin, numerics=numerics)


#: Off-default cc3 settings of the CC2 model, each distinguishable from its default.
CC2_CHANGES = dict(folded_nodes=4, folded_range_low=0.3, folded_pole_margin=0.7, root_buffer=1, fold_orders=2,
                   omega_max_iter=1, cc2_residual_tol=3e-6, degeneracy=2e-3)



def test_an_ee_run_records_the_cc3_settings_it_read(water):
    """The rows of an EE run hold every field of the cc3 section it ran with, as the IP/EA record does."""
    from dataclasses import asdict

    from src.SingleReference.CC.drivers.ee import excitation_energies
    numerics = Numerics().derive('a looser CC2 finish', cc3={'cc2_residual_tol': 1e-6})
    rows = excitation_energies(water['b'], water['eps'], water['no'], ('singlet',), 1, ('cc2',), numerics=numerics)
    assert rows['settings'] == asdict(numerics.cc3) and rows['settings']['cc2_residual_tol'] == 1e-6

def test_the_cc2_model_reads_its_root_settings(water, monkeypatch):
    """The folded Davidson's nodes and buffer, the Taylor order, the exact finish's residual and expansions are the
    cc3 section's."""
    from src.SingleReference.CC.cc2 import model as cc2_model
    numerics = Numerics().derive('other CC2 root settings', cc3=CC2_CHANGES)
    d = _space(water, numerics)
    cc2 = cc2_model.CC2(d)
    cc2.ground()
    seen = {}
    real_nodes, real_davidson = cc2_model.chebyshev_nodes, cc2_model.folded_davidson

    def nodes(lo, hi, p):
        seen['nodes'] = (lo, hi, p)
        return real_nodes(lo, hi, p)

    def davidson(images, nodes, diag, guess, nsolve, numerics):
        seen['nsolve'] = nsolve
        return real_davidson(images, nodes, diag, guess, nsolve, numerics)

    def model_root(images, wc, x0, diag, avoid, res_tol):
        seen['res_tol'] = res_tol
        seen['orders'] = len(images(x0)[1])
        raise Stop

    monkeypatch.setattr(cc2_model, 'chebyshev_nodes', nodes)
    monkeypatch.setattr(cc2_model, 'folded_davidson', davidson)
    monkeypatch.setattr(d, 'model_root', model_root)
    with pytest.raises(Stop):
        cc2.roots(2, left=False)
    gaps = sorted(cc2.diagonal())
    assert seen['nodes'][2] == 4 and seen['nodes'][0] == pytest.approx(0.3 * gaps[0])
    assert seen['nsolve'] == 3 and seen['res_tol'] == 3e-6 and seen['orders'] == 2


def test_the_cc2_finish_stops_at_omega_max_iter(water):
    """One expansion and an unreachable frequency tolerance: the finish flags the root as not converged."""
    from src.Base.numerical_flags import collecting
    from src.SingleReference.CC.cc2.model import CC2
    numerics = Numerics().derive('one expansion', cc3={'omega_max_iter': 1, 'omega_tol': 1e-300})
    d = _space(water, numerics)
    CC2(d).ground()
    flags = []
    with pytest.warns(RuntimeWarning), collecting(flags):
        CC2(d).roots(1, left=False)
    assert 'ee_cc3_root_not_converged' in {f['flag'] for f in flags}


def test_the_ccsd_start_of_cc3_reads_ground_start_tol(water):
    """The CCSD start converges to the cc3 section's ground_start_tol: a looser one stops earlier, at another
    energy; the full CCSD ground state ignores it."""
    from src.SingleReference.CC.ccsd.model import CCSD
    loose = Numerics().derive('a loose CCSD start', cc3={'ground_start_tol': 1e-2})
    e = {name: CCSD(_space(water, n)).ground(start=True) for name, n in (('default', Numerics()), ('loose', loose))}
    assert e['loose'] != e['default']
    assert CCSD(_space(water, loose)).ground() == CCSD(_space(water, Numerics())).ground()


def test_the_cc3_solver_spaces_and_rows_read_the_section():
    """The multimodel root solver's outer and inner spaces and its rows per outer vector are the cc3 section's."""
    from src.SingleReference.CC.cc3 import model as mm
    n = Numerics().derive('other spaces', cc3={'max_space': 30, 'inner_max_space': 50, 'fold_orders': 2})
    assert mm.outer_rows(n) == 4 and mm.outer_rows(None) == 2 + Numerics().cc3.fold_orders
    assert mm.solver_spaces(10 ** 3, n)[:2] == (30, 50)
    assert mm.solver_spaces(10 ** 3)[:2] == (Numerics().cc3.max_space, Numerics().cc3.inner_max_space)


def _fixed_operator(n=30):
    import numpy as np
    rng = np.random.default_rng(3)
    a = np.diag(np.arange(1.0, n + 1)) + 0.05 * rng.standard_normal((n, n))
    return a, (lambda v: (a @ v, [])), np.diag(a).copy()


def test_the_folded_davidson_reads_cycles_and_space():
    """model_root on a fixed operator: one cycle leaves the root above its tolerance, the default converges; a
    space of 4 restarts thick and still converges to the same root."""
    import numpy as np
    from src.Solvers.folded_davidson import model_root
    a, images, diag = _fixed_operator()
    x0 = np.eye(1, len(diag), 0).ravel()
    w, x, res = model_root(images, 1.0, x0, diag, [], 1e-10)
    assert res < 1e-10
    one = Numerics().derive('one cycle', cc3={'max_cycle': 1})
    assert model_root(images, 1.0, x0, diag, [], 1e-10, None, one)[2] > 1e-10
    small = Numerics().derive('a space of 4', cc3={'max_space': 4})
    w4, _, res4 = model_root(images, 1.0, x0, diag, [], 1e-10, None, small)
    assert res4 < 1e-10 and abs(w4 - w) < 1e-9


def test_the_triples_corrected_frequency_reads_omega_settings():
    """The Newton steps on w = e_sd + f(w): one step and an unreachable tolerance flag the frequency."""
    from types import SimpleNamespace
    from src.Base.numerical_flags import collecting
    from src.SingleReference.CC.cc3.corrections import result
    job = dict(e_sd=0.3, l2=None, w0=0.3)
    moments = [1e-3, 2e-2, 1e-1]
    d = SimpleNamespace(numerics=Numerics(), spin='singlet')
    assert result(d, dict(job), moments, None)['omega'] != 0.3
    d.numerics = Numerics().derive('one Newton step', cc3={'omega_max_iter': 1, 'omega_tol': 1e-300})
    flags = []
    with pytest.warns(RuntimeWarning), collecting(flags):
        result(d, dict(job), moments, None)
    assert 'ee_cc3_root_not_converged' in {f['flag'] for f in flags}


def test_the_triples_correction_reads_triples_moments():
    import numpy as np
    from src.SingleReference.CC.cc3.triples import TriplesCorrection
    n = Numerics().derive('four moments', cc3={'triples_moments': 4})
    assert TriplesCorrection(2, 3, np.arange(5.0), numerics=n).nmom == 4
    assert TriplesCorrection(2, 3, np.arange(5.0)).nmom == Numerics().cc3.triples_moments


# ---- the CCSDT reference family: Numerics.ccsdt

@pytest.fixture(scope='module')
def h2():
    from pyscf import gto, scf
    return scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='6-31g', verbose=0)).run(conv_tol=1e-12)


def test_eomcc_reads_its_ground_lambda_and_davidson_settings(h2, monkeypatch):
    """EOMCC's ground state, Lambda and both Davidsons (spin-orbital 'ee', restricted 'ip') take the iterations
    and eom_* fields of its Numerics; a kernel handed other numerics is refused, the object's equal ones
    go on."""
    from src.SingleReference.CC.ccsdt.eom import eom as eom_module
    num = Numerics().derive('test', ccsdt={'ref_tol': 1e-7, 'ref_diis_space': 3, 'lambda_tol': 1e-6,
                                           'lambda_max_cycle': 50, 'eom_tol': 1e-6, 'eom_max_cycle': 7,
                                           'eom_max_space': 9, 'eom_extra_roots': 1,
                                           'sector_residual_tol': 1e-5})
    seen = {'davidson': []}
    kernel, lam, davidson = (eom_module.amplitudes.kernel, eom_module._lambda_solver.solve_lambda_ccsdt,
                             eom_module.lib.davidson_nosym1)

    def spy_kernel(*a, **k):
        seen['ground'] = a[-1]
        return kernel(*a, **k)

    def spy_lambda(*a, **k):
        seen['lambda'] = a[-1]
        return lam(*a, **k)

    def spy_davidson(aop, x0, *a, **k):
        seen['davidson'].append((len(x0), k))
        return davidson(aop, x0, *a, **k)

    monkeypatch.setattr(eom_module.amplitudes, 'kernel', spy_kernel)
    monkeypatch.setattr(eom_module._lambda_solver, 'solve_lambda_ccsdt', spy_lambda)
    monkeypatch.setattr(eom_module.lib, 'davidson_nosym1', spy_davidson)
    eom = eom_module.EOMCC(h2, numerics=num)
    eom.e_cc                                            # the ground state is solved on first use
    assert seen['ground'] == CCSDTIteration(1e-7, 200, 3, 2)
    eom.lambda_amplitudes()
    assert seen['lambda'] == CCSDTIteration(1e-6, 50, 15, 2)
    eom.kernel('ee', nroots=1)
    _, k = seen['davidson'][-1]
    assert (k['tol'], k['max_cycle'], k['max_space']) == (1e-6, 7, 9)
    eom.kernel('ip', nroots=1)
    n, k = seen['davidson'][-1]
    assert n == 2 and (k['tol'], k['max_cycle'], k['max_space'], k['tol_residual']) == (1e-6, 7, 9, 1e-5)
    with pytest.raises(NumericsMismatch, match='construct'):
        eom.kernel('ee', nroots=1, numerics=Numerics().derive('test', ccsdt={'eom_max_cycle': 5}))
    eom.kernel('ee', nroots=1, numerics=num)
    assert seen['davidson'][-1][1]['max_cycle'] == 7


class Stop(Exception):
    pass


def _stop(seen, key):
    def spy(*a, **k):
        seen[key] = next(x for x in reversed(a) if isinstance(x, CCSDTIteration))
        raise Stop
    return spy


def test_the_restricted_ground_states_read_their_iterations(h2, monkeypatch):
    """The restricted sectors' ground state reads 'restricted_ground'; the restricted density
    'density_restricted_ground' and 'density_lambda'; the spin-orbital density pipeline 'density_ground' and
    'density_lambda'."""
    from src.SingleReference.CC.ccsdt.density import pipeline
    from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import RestrictedGroundState
    from src.SingleReference.CC.ccsdt.ground import restricted
    from src.SingleReference.CC.ccsdt.integrals import build_restricted_integrals_from_mf
    num = Numerics().derive('test', ccsdt={'ref_tol': 1e-6, 'ref_max_cycle': 40, 'ref_restricted_diis_space': 4,
                                           'density_ref_tol': 1e-5, 'density_lambda_tol': 1e-4,
                                           'density_max_cycle': 30})
    seen = {}
    monkeypatch.setattr(restricted, 'kernel_t_restricted', _stop(seen, 't'))
    with pytest.raises(Stop):
        RestrictedGroundState.from_mf(h2, num)
    assert seen['t'] == CCSDTIteration(1e-6, 40, 4, 2)
    ints = build_restricted_integrals_from_mf(h2)
    with pytest.raises(Stop):
        restricted.solve_ccsdt_1rdm_restricted_from_ints(ints, numerics=num, verbose=False)
    assert seen['t'] == CCSDTIteration(1e-5, 30, 4, 2)
    monkeypatch.setattr(restricted, 'kernel_t_restricted', lambda *a, **k: [None] * 6)
    monkeypatch.setattr(restricted, 'solve_lambda_ccsdt_restricted', _stop(seen, 'l'))
    with pytest.raises(Stop):
        restricted.solve_ccsdt_1rdm_restricted_from_ints(ints, numerics=num, verbose=False)
    assert seen['l'] == CCSDTIteration(1e-4, 30, 15, 2)
    monkeypatch.setattr(pipeline.amplitudes, 'kernel', _stop(seen, 'g'))
    with pytest.raises(Stop):
        pipeline.compute_ccsdt_density_matrix(h2, numerics=num, verbose=False)
    assert seen['g'] == CCSDTIteration(1e-5, 30, 6, 2)
    monkeypatch.setattr(pipeline.amplitudes, 'kernel', lambda *a, **k: [None] * 3)
    monkeypatch.setattr(pipeline.solver, 'solve_lambda_ccsdt', _stop(seen, 'gl'))
    with pytest.raises(Stop):
        pipeline.compute_ccsdt_density_matrix(h2, numerics=num, verbose=False)
    assert seen['gl'] == CCSDTIteration(1e-4, 30, 15, 2)


def test_a_restricted_sector_reads_its_davidson_fields(h2, monkeypatch):
    """Without a caller's settings the restricted principal-root Davidson takes the sector_* fields; the residual
    norm binds at sector_residual_tol."""
    from src.SingleReference.CC.ccsdt.eom import ip_ea_restricted
    gs = ip_ea_restricted.RestrictedGroundState.from_mf(h2)
    sector = ip_ea_restricted.RestrictedEOMSector(
        'ip', gs.ham, gs.amplitudes, gs.e_cc,
        Numerics().derive('test', ccsdt={'sector_residual_tol': 1e-6, 'sector_eig_tol': 1e-9,
                                         'sector_max_cycle': 11, 'sector_max_space': 13}))
    seen = []
    davidson = ip_ea_restricted.lib.davidson_nosym1

    def spy(*a, **k):
        seen.append(k)
        return davidson(*a, **k)

    monkeypatch.setattr(ip_ea_restricted.lib, 'davidson_nosym1', spy)
    sector.principal(0)
    assert (seen[-1]['tol'], seen[-1]['max_cycle'], seen[-1]['max_space'],
            seen[-1]['tol_residual']) == (1e-9, 11, 13, 1e-6)


# ---- the UCC solvers: Numerics.ucc

def _fold(numerics, monkeypatch, n=60, n_p=3):
    """fold_hermitian of a fixed symmetric matrix; returns (info, number of convergence checks, frequencies per
    check)."""
    import numpy as np
    from src.SingleReference.CC.ucc import folded
    rng = np.random.default_rng(7)
    h = rng.standard_normal((n, n))
    h = 0.5 * (h + h.T) + np.diag(np.arange(n, dtype=float))
    checks, forms = [], []
    roots, pole = folded._principal_roots, folded._pole_form

    def spy_roots(*a, **k):
        checks.append(len(forms))
        return roots(*a, **k)

    def spy_pole(*a, **k):
        forms.append(1)
        return pole(*a, **k)

    monkeypatch.setattr(folded, '_principal_roots', spy_roots)
    monkeypatch.setattr(folded, '_pole_form', spy_pole)
    _, info = folded.fold_hermitian(lambda x: h @ x, n_p, n, numerics)
    per_check = (len(forms) - 1) // max(len(checks), 1)
    return info, len(checks), per_check


def test_the_ucc_fold_reads_its_check_cadence_frequencies_and_deflation(monkeypatch):
    """The fold checks convergence every fold_check_every Lanczos blocks on fold_check_nu[2] imaginary frequencies;
    a fold_deflation_tol above every singular value ends it after the first block."""
    info, checks, per_check = _fold(Numerics(), monkeypatch)
    assert per_check == Numerics().ucc.fold_check_nu[2]
    num = Numerics().derive('test', ucc={'fold_check_every': 3, 'fold_check_nu': (0.05, 20.0, 5)})
    info3, checks3, per_check3 = _fold(num, monkeypatch)
    # a check at every third block, and one more where the Krylov space is exhausted
    nb = info3['n_blocks']
    assert per_check3 == 5 and checks3 in (nb // 3, -(-nb // 3)) and checks < info['n_blocks']
    info_d, _, _ = _fold(Numerics().derive('test', ucc={'fold_deflation_tol': 1e6}), monkeypatch)
    assert info_d['n_blocks'] == 1 and info_d['converged']


def test_the_cc2_force_tightens_the_ground_state_to_cc2_ground_tol():
    """The ee-cc3 kernels of a CC2 force converge the ground state to the cc3 section's cc2_ground_tol."""
    from src.gradients.cc2.reference import kernel_numerics
    loose = Numerics().derive('test', cc3={'ground_conv_tol': 1e-6, 'cc2_ground_tol': 1e-9})
    assert kernel_numerics(loose).cc3.ground_conv_tol == 1e-9
    assert kernel_numerics(Numerics().derive('test', cc3={'cc2_ground_tol': 1e-13})).cc3.ground_conv_tol == 1e-13
