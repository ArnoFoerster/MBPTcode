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
     unknown stage, a plug-in without a name.

Run: python -m pytest tests/test_method_stages.py
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import HARTREE_TO_EV
from src.photophysics import method_stages as ms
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
    with pytest.raises(StageRefused, match='gas phase'):
        new_run(tmp_path, environment='toluene')
    with pytest.raises(StageRefused, match='n_states'):
        new_run(tmp_path, n_states=1)
    with pytest.raises(ValueError, match='spin-orbit'):
        plugin(spin_scaling='scs')
    with pytest.raises(StageRefused, match='unknown|stages'):
        ms.run_stages(new_run(tmp_path), ('s2',))
    with pytest.raises(StageRefused, match='vib'):
        ms.vib(new_run(tmp_path))
    with pytest.raises(StageRefused, match='MethodPlugin'):
        ms.MethodRun(ms.MethodPlugin(), mol(), Store.at(tmp_path), saddle_check=False,
                     temperature=300.0, lambda_env_ev=0.05)
