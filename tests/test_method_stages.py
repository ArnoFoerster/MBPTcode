"""The stage driver on a method plug-in (photophysics.method_stages) with
ADC(2) (photophysics.method_plugins.ADC2Plugin).

Formaldehyde, 6-31G, DF-RHF on cc-pvdz-jkfit, ADC(2) on cc-pvdz-ri, the two
1s cores frozen, three roots of each spin. Checks:

  1. s0 and hess alone, then the whole TADF run in the same store: the s0 and
     hess records are read, not recomputed; the walks converge; the rate
     table is ADC(2)'s, with k_ic (d(S0,S1) at the S1 minimum, no longer
     refused) and the adiabatic energies the S1 and T1 records give.
  2. A relaunch computes nothing: with a plug-in whose state models and
     evaluations raise, every stage is read from the store, the same records.
  3. Another declaration on a held record is refused (`StoreRefused`):
     another n_states for vert, another basis for s0.
  4. A held walk flagged 'walk_not_converged' and asked again is set aside
     with the stages built on its minimum (s1: s1, s1_walked, t1, t1_walked,
     rate), into unconverged/; s0, hess and vert stay.
  5. Refusals: a continuum, n_states below 2, SCS-ADC(2), the vib stage, an
     unknown stage, a plug-in without a name, declared Hessian files beside
     the run's own excited Hessians.
  6. The excited Hessians (excited_hessians, stages hess_s1 and hess_t1, on
     a copy of the run's store without its rate record): at the S1 and the
     T1 minimum, u^T H u along a fixed direction equals the second central
     difference of that state's energy, (E(+h) + E(-h) - 2 E(0)) / h^2 at
     h = 5e-3 Bohr, to 2e-3 relative; the default stages take them; the
     rate table carries the Duschinsky block on the three Hessians of the
     method itself, with no TD-DFT zero-point flag, or that block refused by
     name where a Hessian is a saddle's (this T1 walk, saddle check off, ends
     on one: 242 cm^-1 imaginary).
  7. The UISC model (rate_model a UiscModel, two promoting modes, 1x1 block,
     a run of its own on the Breit-Pauli operator: S1-T1 is El-Sayed forbidden,
     |V| ~4e-9 Ha, and X2C's ~1e-12 Ha decoupling noise is as large in V^2 as
     the slope; under X2C the dominant mode scattered 1.34-1.48e-9 Ha between
     runs); the stage's own dq/2 noise check of the dominant mode records
     both crossings unflagged. `uisc.vib_noise_check` alone: flagged near X2C's
     noise floor and for a Richardson spread above the bar. the default stages take
     vib; at both minima every displaced root is the centre's (overlap above
     0.9); the Richardson error estimate of the dominant mode's |dV/dq| at
     dq = 0.1, |dV(0.2) - dV(0.1)| / 3, is under 1 percent (measured 0.4 on
     one machine, 0.7 on another; the O(dq^2) error of the central difference
     of V^2; a mode 1e4 times smaller is not a convergence check); the rate stage writes the UISC table (rate_model 'uisc',
     its Samanta rows) on the vib record's derivatives. These finite
     differences are the reference the complete analytic derivative is gated
     on (tests/test_adc2_complete_soc_derivative).
  8. A continuum (environment, the equilibrium loop, arm 'ss'): in a medium
     with eps = n^2 = 1 (no reaction field) every stage gives the gas run's
     numbers -- E0 at R0 to 1e-8 Ha, the free energies of S1 and T1 at R0
     and at their minima, and the adiabatic energies to 1e-6 eV (the walks
     stop where their own bars stop them), max |d(S0,S1)| to 1e-5 relative;
     the records carry the loop's absorption and emission. In toluene under
     'ss+lr' the vert stage stands in S0's equilibrium charges: e0 = G_eq(S0)
     below the gas E0, the S1 and T1 free energies the loops' absorptions.
  9. Scheme-B pieces: T2 and T3 in T1's slow charges (with eps = n^2 = 1 they
     lie above T1 by the T1 minimum's own splittings, to 1e-6 eV), several loop
     starts (toluene: the vert's loop starts recorded), and 'noneq' refused by
     name for a plug-in whose ground state has no loop response and in the
     gas phase (ADC(2)'s G_neq force: tests/test_adc2_noneq).
  10. R0's derivatives (vert_derivatives): by default the vert record holds
     the spectrum and the spin-orbit table, every derivative field None and
     marked withheld; asking it for one (`StateMinimum.derivative`, and the
     rate code's `rate_minimum`) is refused naming the policy. On a copy of
     the store without vert and rate, vert_derivatives=True computes them at
     R0 (soc_dv_cart, d_ground) and the rate table is the default's, bit for
     bit (`record_hash`): no rate reads R0's derivatives.
  11. A held store whose s1 took the single step of the whole operator (its
     minimum's provenance without SOC_OPERATOR_KEY) and whose t1 holds the
     two-path sums (no soc_dv_model), the derivatives of both off by 1e-3:
     the rate stage refuses the s1 naming --redo-soc-derivatives;
     redo_soc_derivatives with --stages s1 t1 rate recomputes them at the
     held minima without a state model (no walk, no other evaluation), the
     spin-orbit derivative fields the fresh run's bit for bit, every other
     field the held record's, the redo and its commit in the provenance, the
     old records set aside under soc_redone/; the rate table is the fresh
     run's bit for bit (`record_hash`); a second redo does nothing; a
     continuum refuses the policy.

  12. A store seeded without the saddle check, launched with it (a production
     store on the ADC/CC route): the S1 walk is taken up and checked where it
     ended, nothing walked again (its coordinates and cycles the held
     walk's, its record now carrying the check); t1 and rate are set aside
     into saddle_check/ and walk again; s0, hess and vert stay. The walk's
     progress is stamped without the check.
  13. The same in a medium (toluene): the S1 walk seeded without the check
     keeps the record of the surface it ended on in 's1_walked', and taken up
     with the check it reaches the checked point of a fresh walk with the
     check -- the same coordinates, energy, verdict and lowest Hessian
     curvature, bit for bit at one thread -- nothing walked again. These
     stages walk with no refreeze, so the loop is equilibrated again at every
     geometry and the record only seeds where it starts. A medium 's1_walked'
     written before it kept that record walks again (nothing held back).
Run: python -m pytest tests/test_method_stages.py
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import HARTREE_TO_EV
from src.photophysics import method_stages as ms, uisc
from src.photophysics.method_cli import run_numerics
from src.photophysics.method_plugins import ADC2Plugin
from src.photophysics.records import StageRefused
from src.photophysics.store import Store, StoreRefused

H2CO = 'C 0 0 -0.53; O 0 0 0.68; H 0 0.94 -1.12; H 0 -0.94 -1.12'
#: the run's Numerics as the command line builds them (`method_cli.run_numerics`)
NUMERICS = run_numerics()


def plugin(**kw):
    args = dict(basis='6-31g', auxbasis='cc-pvdz-ri', jk_auxbasis='cc-pvdz-jkfit',
                frozen=2, numerics=NUMERICS)
    args.update(kw)
    return ADC2Plugin(**args)


def mol(basis='6-31g'):
    return gto.M(atom=H2CO, basis=basis, verbose=0)


def new_run(store_dir, p=None, **kw):
    args = dict(saddle_check=False, n_states=3, temperature=300.0, lambda_env_ev=0.05)
    args.update(kw)
    return ms.MethodRun(p or plugin(), mol(), Store.at(store_dir), **args)


@pytest.fixture(scope='module')
def done(tmp_path_factory):
    d = tmp_path_factory.mktemp('adc2_run')
    first = ms.run_stages(new_run(d), ('s0', 'hess'))
    out = ms.run_stages(new_run(d))
    return d, first, out


def test_the_run_and_its_table(done):
    _, first, out = done
    for stage in ('s0', 'hess'):
        assert np.array_equal(np.asarray(first[stage]['coords_bohr'] if stage == 's0'
                                         else first[stage]['hess']),
                              np.asarray(out[stage]['coords_bohr'] if stage == 's0'
                                         else out[stage]['hess']))
    for stage in ('s0', 's1', 't1'):
        walk = out[stage]['walk']
        assert walk['converged'], stage
    table = out['rate']
    assert table['method'] == 'adc2' and table['plugin'] == 'adc2'
    assert 'd_ground' not in table['channels_refused']['S1']
    s1, t1, vert = (out[s]['minimum'] for s in ('s1', 't1', 'vert'))
    assert table['S1_adiabatic_eV'] == pytest.approx(
        (s1['energy']['S1'] - vert['e0']) * HARTREE_TO_EV, rel=1e-12)
    assert table['dE_ST_adiabatic_eV'] == pytest.approx(
        (s1['energy']['S1'] - t1['energy']['T1']) * HARTREE_TO_EV, rel=1e-12)
    assert np.abs(np.asarray(s1['d_ground'])).max() > 1e-4


class Refusing(ADC2Plugin):
    def make_state(self, kind, n_states):
        raise AssertionError('a relaunch built a state model')

    def minimum(self, mol, where, n_states):
        raise AssertionError('a relaunch evaluated a geometry')


def test_a_relaunch_computes_nothing(done):
    d, _, out = done
    again = ms.run_stages(new_run(d, Refusing(basis='6-31g', auxbasis='cc-pvdz-ri',
                                              jk_auxbasis='cc-pvdz-jkfit', frozen=2,
                                              numerics=NUMERICS)))
    assert set(again) == set(out)
    assert again['rate']['dE_ST_adiabatic_eV'] == out['rate']['dE_ST_adiabatic_eV']


def test_another_declaration_is_refused(done):
    d, _, _ = done
    with pytest.raises(StoreRefused):
        ms.run_stages(new_run(d, n_states=2), ('vert',))
    with pytest.raises(StoreRefused):
        ms.run_stages(new_run(d, plugin(basis='sto-3g')), ('s0',))


def test_an_unconverged_walk_goes_again(done, tmp_path):
    d, _, _ = done
    import shutil
    copy = tmp_path / 'copy'
    shutil.copytree(d, copy)
    run = new_run(copy)
    held = run.read('s1')
    run.write('s1', dict(held, numerical_flags={'walk_not_converged': 'a test'}))
    run.walk_again(('s1',))
    names = {n.split('.')[0] for n in run.store.names()}
    assert {'s0', 'hess', 'vert'} <= names
    assert not ({'s1', 's1_walked', 't1', 't1_walked', 'rate'} & names)
    assert any((copy / 'unconverged').iterdir())


def test_refusals(tmp_path):
    with pytest.raises(StageRefused, match='n_states'):
        new_run(tmp_path, n_states=1)
    with pytest.raises(ValueError, match='spin-orbit'):
        plugin(spin_scaling='scs')
    with pytest.raises(StageRefused, match='unknown|stages'):
        ms.run_stages(new_run(tmp_path), ('s2',))
    with pytest.raises(StageRefused, match='vib'):
        ms.vib(new_run(tmp_path))
    with pytest.raises(StageRefused, match='one Duschinsky block'):
        new_run(tmp_path, hessians=object(), excited_hessians=True)
    with pytest.raises(StageRefused, match='MethodPlugin'):
        ms.MethodRun(ms.MethodPlugin(), mol(), Store.at(tmp_path), saddle_check=False,
                     temperature=300.0, lambda_env_ev=0.05)


def test_excited_hessians(done, tmp_path):
    d, _, out = done
    import shutil
    copy = tmp_path / 'hessians'
    shutil.copytree(d, copy)
    (copy / 'rate.json').unlink(missing_ok=True)
    for f in copy.iterdir():
        if f.name.split('.')[0] == 'rate':
            f.unlink()
    run = new_run(copy, excited_hessians=True)
    assert run.default_stages() == ('s0', 'hess', 'vert', 's1', 't1', 'hess_s1',
                                    'hess_t1', 'rate')
    got = ms.run_stages(run)
    u = np.random.default_rng(7).normal(size=(4, 3))
    u -= u.mean(axis=0)
    u /= np.linalg.norm(u)
    h = 5e-3
    for stage, kind in (('hess_s1', 'singlet'), ('hess_t1', 'triplet')):
        rec = got[stage]
        m0 = run.molecule(rec['coords_bohr'])
        surf = run.surface(kind, m0)
        e = [surf.total_energy(run.molecule(rec['coords_bohr'] + s * h * u))
             for s in (1.0, -1.0, 0.0)]
        second = (e[0] + e[1] - 2.0 * e[2]) / h ** 2
        H = np.asarray(rec['hess'], float)
        if H.ndim == 4:                     # pyscf's (N, N, 3, 3)
            H = H.transpose(0, 2, 1, 3).reshape(12, 12)
        uHu = float(u.ravel() @ H @ u.ravel())
        assert abs(uHu - second) < 2e-3 * abs(second), (stage, uHu, second)
    block = got['rate']['duschinsky']
    if 'refused' in block:
        # a Hessian of a saddle (this 6-31G T1 walk, saddle check off, ends on
        # one): the block is refused by name, its imaginary mode recorded
        assert 'imaginary' in block['refused']
        assert got['hess_t1']['imaginary'] + got['hess_s1']['imaginary'] >= 1
    else:
        assert block['hessians']['computed'] is True
        assert 'tddft_t1_zero_point' not in block['numerical_flags']


def test_the_hessians_in_a_medium_hold_its_slow_charges(tmp_path):
    """S0 and T1 in a polar medium: each Hessian of the record against the
    second difference of its own energy, the one with R0's slow charges held
    and the equilibrium one."""
    run = new_run(tmp_path / 'medium', environment='eps=20.0,n2=2.0',
                  excited_hessians=True)
    r0 = run.mol0.atom_coords()
    run.write('s0', {'coords_bohr': r0})
    run.write('t1', {'walk': {'coords_bohr': r0}})
    records = {'S0': ms.ground_modes(run),
               'triplet': ms.excited_hessian(run, 'hess_t1')}
    u, h = np.zeros((4, 3)), 5e-3
    u[1, 2] = 1.0
    for kind, record in records.items():
        assert record['response'] == 'fast'
        surface = run.surface(kind, run.mol0)
        held = surface.held_slow()
        held.total_energy(run.mol0)
        for field, energies in (('hess', held),
                                ('hess_equilibrium', surface.untied())):
            e = [energies.total_energy(run.molecule(r0 + s * h * u))
                 for s in (1.0, -1.0, 0.0)]
            second = (e[0] + e[1] - 2.0 * e[2]) / h ** 2
            got = float(np.asarray(record[field])[1, 1, 2, 2])
            print(f'{kind} {field}: {got:.6f} against {second:.6f}')
            assert abs(got - second) < 2e-3 * abs(second)
        assert (np.asarray(record['hess'])[1, 1, 2, 2]
                > np.asarray(record['hess_equilibrium'])[1, 1, 2, 2])
    assert run.stamp('hess')['solvent_response'] == 'fast'
    assert 'solvent_response' not in new_run(tmp_path / 'gas').stamp('hess')
    with pytest.raises(StageRefused, match='external S0 Hessian'):
        new_run(tmp_path / 'mixed', environment='toluene', excited_hessians=True,
                hessian='external', external_hessian='s0.hess')


def _without_rate(d, dest):
    import shutil
    shutil.copytree(d, dest)
    for f in list(dest.iterdir()):
        if f.name.split('.')[0] == 'rate':
            f.unlink()
    return dest


def test_uisc_vib(tmp_path):
    from src.photophysics.declaration import UiscModel
    # the Breit-Pauli operator: S1-T1 of CH2O is El-Sayed forbidden (|V| ~4e-9
    # Ha), and X2C's decoupling noise of ~1e-12 Ha per element would be as large
    # in V^2 as the slope's own (dV dq)^2
    bp = plugin(numerics=NUMERICS.derive('an operator without the X2C decoupling noise',
                                         properties={'soc_one_electron': 'breit-pauli',
                                                     'soc_two_electron': 'somf'}))
    base = tmp_path / 'bp'
    ms.run_stages(new_run(base, bp), ('s0', 'hess', 'vert', 's1', 't1'))
    vibs = {}
    for dq in (0.2, 0.1):
        model = UiscModel(n_modes=2, dq=dq, s_block=1, t_block=1, lambda_samanta=(0.1, 0.2))
        run = new_run(_without_rate(base, tmp_path / f'uisc_{dq}'), bp, rate_model=model)
        assert 'vib' in run.default_stages()
        got = ms.run_stages(run)
        vibs[dq] = got['vib']
        for c in ('isc', 'risc'):
            assert np.asarray(got['vib'][f'overlap_{c}']).min() > 0.9
    for c in ('isc', 'risc'):
        a, b = (np.asarray(vibs[q][f'dv_dq_{c}']) for q in (0.2, 0.1))
        k = int(np.argmax(np.abs(b)))
        # the dominant mode: the central difference of V^2 carries an O(dq^2)
        # error, so |a - b| / 3 is the Richardson estimate of the dq = 0.1
        # value's own error, held under 1 percent; a mode orders of magnitude
        # smaller is not a convergence check
        assert abs(a[k] - b[k]) / 3.0 <= 1e-2 * abs(b[k]), (c, a, b)
    for c in ('isc', 'risc'):
        # the stage's own dq/2 check of the dominant mode, clean on Breit-Pauli
        noise = vibs[0.1][f'noise_{c}']
        assert noise['flagged'] is None, noise
    assert not vibs[0.1]['numerical_flags']
    table = got['rate']
    assert table['rate_model'] == 'uisc' and 'samanta' in table
    print('vib |dV/dq| (Ha) dq 0.2 / 0.1: isc', vibs[0.2]['dv_dq_isc'], vibs[0.1]['dv_dq_isc'],
          'risc', vibs[0.2]['dv_dq_risc'], vibs[0.1]['dv_dq_risc'])


def test_continuum(done, tmp_path):
    d, _, gas = done
    vac = ms.run_stages(new_run(tmp_path / 'eps1', environment='eps=1.0,n2=1.0'))
    assert abs(vac['s0']['e0'] - gas['s0']['e0']) < 1e-8
    for st in ('vert', 's1', 't1'):
        a, b = vac[st]['minimum'], gas[st]['minimum']
        for k in ('S1', 'T1'):
            assert abs(a['energy'][k] - b['energy'][k]) * HARTREE_TO_EV < 1e-6, (st, k)
        if st == 'vert':
            # R0's derivatives are withheld by default
            assert a['d_ground'] is None and b['d_ground'] is None
        else:
            da, db = (np.abs(np.asarray(m['d_ground'])).max() for m in (a, b))
            assert abs(da - db) < 1e-5 * db, (st, da, db)
        assert a['solvation'] == 'equilibrium'
    assert 'absorption_eV' in vac['vert'] and 'emission_eV' in vac['s1']
    for k in ('S1_adiabatic_eV', 'T1_adiabatic_eV', 'dE_ST_adiabatic_eV'):
        assert abs(vac['rate'][k] - gas['rate'][k]) < 1e-6, k
    tol = ms.run_stages(new_run(tmp_path / 'toluene', plugin(solvent_arm='ss+lr'),
                                environment='toluene'), ('s0', 'vert'))
    vert = tol['vert']['minimum']
    assert vert['e0'] < gas['vert']['minimum']['e0']
    for k in ('S1', 'T1'):
        assert abs(vert['energy'][k] - vert['e0']
                   - tol['vert']['absorption_eV'][k] / HARTREE_TO_EV) < 1e-10


def test_scheme_b_parity(done, tmp_path):
    from src.photophysics.method_cli import run_numerics as numerics_of
    vac = ms.run_stages(new_run(tmp_path / 'eps1', environment='eps=1.0,n2=1.0'),
                        ('s0', 'hess', 'vert', 's1', 't1'))
    above = vac['t1']['triplets_above']
    om = vac['t1']['minimum']['omega']
    for name in ('T2', 'T3'):
        assert abs(above[name]['vertical_eV'] - (om[name] - om['T1']) * HARTREE_TO_EV) < 1e-6
    tol = ms.run_stages(new_run(tmp_path / 'tol_multi', plugin(numerics=numerics_of(True)),
                                environment='toluene'), ('s0', 'vert'))
    assert 'loop_starts' in tol['vert']
    class NoResponse(ADC2Plugin):
        noneq_walks = False
    with pytest.raises(StageRefused, match='loop_response'):
        new_run(tmp_path / 'x', NoResponse(basis='6-31g', auxbasis='cc-pvdz-ri',
                                           jk_auxbasis='cc-pvdz-jkfit', frozen=2,
                                           numerics=NUMERICS),
                environment='toluene', solvent_scheme='noneq')
    with pytest.raises(StageRefused, match='gas phase'):
        new_run(tmp_path / 'y', solvent_scheme='noneq')


def test_vib_noise_check():
    """The vib stage's numerics warning (`uisc.vib_noise_check`): a
    Condon |V| within VIB_SOC_NOISE_FACTOR of X2C's element noise is flagged,
    the same |V| on Breit-Pauli is not; a dominant slope whose dq/dq/2
    Richardson estimate exceeds the bar is flagged; a clean one is not."""
    info, why = uisc.vib_noise_check(4e-11, 1.4e-9, 1.4e-9, 'x2c')
    assert why is not None and 'x2c' in why
    assert uisc.vib_noise_check(4e-11, 1.4e-9, 1.4e-9, 'breit-pauli')[1] is None
    info, why = uisc.vib_noise_check(1e-5, 1.48e-9, 1.34e-9, 'breit-pauli')
    assert why is not None and 'Richardson' in why and info['richardson_rel'] > 1e-2
    assert uisc.vib_noise_check(1e-5, 1.401e-9, 1.400e-9, 'x2c')[1] is None


def test_r0_derivatives_are_withheld_unless_declared(done, tmp_path):
    import shutil
    from src.Base.utils.record_io import record_hash
    from src.photophysics.minimum import (DERIVATIVE_FIELDS, DerivativesWithheld,
                                          GroundModes, R0_SOC_WITHHELD,
                                          StateMinimum, WITHHELD_KEY)
    from src.photophysics.rate_models import RateRefused, rate_minimum
    d, _, out = done
    vert = StateMinimum(**out['vert']['minimum'])
    # no rate reads R0's spin-orbit table: built only under vert_derivatives
    assert vert.socme is None
    assert vert.provenance['socme'] == R0_SOC_WITHHELD
    assert vert.dipole is not None and vert.f_osc is not None
    assert all(getattr(vert, f) is None for f in DERIVATIVE_FIELDS)
    assert WITHHELD_KEY in vert.provenance
    with pytest.raises(DerivativesWithheld, match='vert_derivatives'):
        vert.derivative('soc_dv_cart')
    modes = GroundModes.from_record(out['hess'])
    # R0 is no rate's minimum: without its table it is refused before its
    # derivatives are asked for
    with pytest.raises(RateRefused, match='no spin-orbit table'):
        rate_minimum(vert, modes, np.eye(3))
    # the minima keep theirs
    s1 = StateMinimum(**out['s1']['minimum'])
    assert s1.derivative('soc_dv_cart') is not None
    assert s1.derivative('d_ground') is not None

    copy = tmp_path / 'with_r0_derivatives'
    shutil.copytree(d, copy)
    for f in copy.iterdir():
        if f.is_file() and f.name.split('.')[0] in ('vert', 'rate'):
            f.unlink()
    again = ms.run_stages(new_run(copy, vert_derivatives=True), ('vert', 'rate'))
    held = StateMinimum(**again['vert']['minimum'])
    assert WITHHELD_KEY not in held.provenance
    assert held.derivative('soc_dv_cart') is not None
    assert held.derivative('d_ground') is not None
    assert record_hash(again['rate']) == record_hash(out['rate'])
    # the policy is in vert's stamp alone: the default store refuses it there
    with pytest.raises(StoreRefused):
        ms.run_stages(new_run(d, vert_derivatives=True), ('vert',))


class NoStates(ADC2Plugin):
    """Redoes spin-orbit derivatives; builds no state model and evaluates no
    minimum."""
    def make_state(self, kind, n_states, root=0):
        raise AssertionError('the redo built a state model')

    def minimum(self, *args, **kwargs):
        raise AssertionError('the redo evaluated a whole minimum')


def test_single_step_soc_is_redone(done, tmp_path):
    import shutil
    from src.Base.utils.record_io import record_hash
    from src.photophysics.minimum import SOC_DERIVATIVE_FIELDS, SOC_OPERATOR_KEY
    d, _, out = done
    copy = tmp_path / 'single_step'
    shutil.copytree(d, copy)
    run = new_run(copy)
    for stage in ('s1', 't1'):
        record = run.read(stage)
        m = dict(record['minimum'])
        if stage == 's1':
            m['provenance'] = {k: v for k, v in m['provenance'].items()
                               if k != SOC_OPERATOR_KEY}
        else:
            # a minimum of the two-path sums, which the rate stage reads
            m.update(soc_dv_model=None, soc_dv_parts=None, soc_dv_up_parts=None)
            assert ms.truncated_soc(dict(record, minimum=m))
        for f in ('soc_dv_cart', 'soc_dv_up_cart'):
            m[f] = (np.asarray(m[f]) * (1.0 + 1e-3)).tolist()
        run.write(stage, dict(record, minimum=m))
    for f in list(copy.iterdir()):
        if f.is_file() and f.name.split('.')[0] == 'rate':
            f.unlink()
    with pytest.raises(StageRefused, match='redo-soc-derivatives'):
        ms.run_stages(new_run(copy), ('rate',))
    p = NoStates(basis='6-31g', auxbasis='cc-pvdz-ri', jk_auxbasis='cc-pvdz-jkfit',
                 frozen=2, numerics=NUMERICS)
    again = ms.run_stages(new_run(copy, p, redo_soc_derivatives=True), ('s1', 't1', 'rate'))
    for stage in ('s1', 't1'):
        fresh, redone = out[stage]['minimum'], again[stage]['minimum']
        for f in SOC_DERIVATIVE_FIELDS:
            a, b = fresh[f], redone[f]
            if isinstance(a, dict):
                assert a.keys() == b.keys(), (stage, f)
                for k in a:
                    assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), (stage, f, k)
            else:
                assert np.array_equal(np.asarray(a), np.asarray(b)), (stage, f)
        for f in ('e0', 'energy', 'omega', 'socme', 'd_ground', 'dipole', 'coords_bohr'):
            assert np.array_equal(np.asarray(fresh[f] if not isinstance(fresh[f], dict)
                                             else sorted(fresh[f].items())),
                                  np.asarray(redone[f] if not isinstance(redone[f], dict)
                                             else sorted(redone[f].items()))), (stage, f)
        prov = redone['provenance']
        assert SOC_OPERATOR_KEY in prov
        assert prov['soc_dv_redone']['commit'] and prov['soc_dv_redone']['max_root_change_Ha'] < 1e-7
        assert record_hash(again[stage]['walk']) == record_hash(out[stage]['walk'])
    assert record_hash(again['rate']) == record_hash(out['rate'])
    under = list((copy / 'soc_redone').iterdir())
    assert len(under) == 1 and {f.name.split('.')[0] for f in under[0].iterdir()} >= {'s1', 't1'}
    # held Richardson derivatives: nothing to redo
    assert ms.redo_soc_derivatives(new_run(copy, p, redo_soc_derivatives=True), ('s1', 't1')) == []
    with pytest.raises(StageRefused, match='continuum'):
        new_run(tmp_path / 'medium', environment='eps=1.0,n2=1.0', redo_soc_derivatives=True)


def test_a_store_seeded_without_the_check_is_checked_from_its_walk(done, tmp_path,
                                                                   monkeypatch):
    d, _, out = done
    import shutil
    copy = tmp_path / 'seeded'
    shutil.copytree(d, copy)
    run = new_run(copy, saddle_check=True)
    assert 'saddle_check' not in run.stamp('s1_progress')
    assert run.stamp('s1_walked')['saddle_check'] is True

    def walked_again(*args, **kwargs):
        raise AssertionError('the seeded S1 walk was walked again')
    monkeypatch.setattr(ms.MethodRun, 'walk', walked_again)
    aside = run.rechecked(('s1',))
    names = {n.split('.')[0] for n in run.store.names()}
    assert {'s0', 'hess', 'vert'} <= names
    assert not ({'s1', 's1_walked', 't1', 't1_walked', 'rate'} & names)
    assert set(aside) == {'s1'} and any((copy / 'saddle_check').iterdir())
    s1 = ms.flagged(run, 's1', ms.STAGES['s1'])
    held = out['s1']['walk']
    assert np.array_equal(np.asarray(s1['walk']['coords_bohr']),
                          np.asarray(held['coords_bohr']))
    assert s1['walk']['cycles'] == held['cycles']
    assert s1['walk']['saddle_check']['status'] is not None
    assert s1['walk']['rechecked_from'] is False
    assert run.read('s1_walked')['walk']['saddle_check'] == s1['walk']['saddle_check']


@pytest.fixture
def one_thread():
    """Every BLAS and OpenMP pool at one thread: two walks of one surface are
    then the same bits (pyscf adds threaded partial sums in the order the
    threads finish)."""
    from src.Base.utils.parallel import threads
    if threads.threadpool_limits is None:
        yield
        return
    with threads.threadpool_limits(limits=1):
        yield


def test_a_medium_store_seeded_without_the_check_reaches_the_fresh_checked_point(tmp_path, monkeypatch,
                                                                                   one_thread):
    import shutil
    medium = dict(environment='toluene')
    # the check's own number: the lowest internal curvature of its Hessian
    curvatures = []
    checked = ms.checked_minimum

    def kept(*args, **kwargs):
        out = checked(*args, **kwargs)
        curvatures.append(out[2]['first']['lowest_curvature'])
        return out
    monkeypatch.setattr(ms, 'checked_minimum', kept)
    ms.run_stages(new_run(tmp_path / 'seeded', **medium), ('s0',))
    shutil.copytree(tmp_path / 'seeded', tmp_path / 'fresh')
    shutil.copytree(tmp_path / 'seeded', tmp_path / 'older')
    fresh = ms.run_stages(new_run(tmp_path / 'fresh', saddle_check=True, **medium), ('s1',))['s1']['walk']
    ms.run_stages(new_run(tmp_path / 'seeded', **medium), ('s1',))
    seed = new_run(tmp_path / 'seeded', **medium)
    held = seed.read('s1_walked')
    assert held['surface'] is not None and held['surface']['loop']['q'] is not None
    # a record written before 's1_walked' kept the surface
    older = new_run(tmp_path / 'older', **medium)
    older.write('s1_walked', {k: v for k, v in held.items() if k != 'surface'})

    def walked_again(*args, **kwargs):
        raise AssertionError('the seeded S1 walk was walked again')
    monkeypatch.setattr(ms.MethodRun, 'walk', walked_again)
    run = new_run(tmp_path / 'seeded', saddle_check=True, **medium)
    assert set(run.rechecked(('s1',))) == {'s1'}
    s1 = ms.flagged(run, 's1', ms.STAGES['s1'])['walk']
    d_x = float(np.abs(np.asarray(s1['coords_bohr']) - np.asarray(fresh['coords_bohr'])).max())
    print(f'taken up vs fresh: max |dR| {d_x:.3e} Bohr, dE {s1["energy"] - fresh["energy"]:.3e} Ha, '
          f'lowest curvature {curvatures}, '
          f'status {s1["saddle_check"]["status"]} / {fresh["saddle_check"]["status"]}')
    assert s1['saddle_check'] == fresh['saddle_check']
    # the check computed the same Hessian: its lowest curvature, bitwise
    assert len(curvatures) == 2 and curvatures[0] == curvatures[1], curvatures
    assert np.array_equal(np.asarray(s1['coords_bohr']), np.asarray(fresh['coords_bohr']))
    assert s1['energy'] == fresh['energy'] and s1['rechecked_from'] is False
    assert run.read('s1_walked')['surface'] is not None

    again = new_run(tmp_path / 'older', saddle_check=True, **medium)
    aside = again.rechecked(('s1',))
    assert 's1' not in again.__dict__.get('_rechecked', {})
    assert 's1_walked' in {n.split('.')[0] for n in aside['s1']}
