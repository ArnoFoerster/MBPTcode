"""The photophysics package's own contracts: what a declaration must name,
what the store refuses, what a relaunch reuses, the command line, and a
method-neutral minimum through the rate table.

  * a declaration that leaves a physics policy out is refused (no field has
    a default), and so is a numerical choice the chain could not read;
  * a record written under one declaration is refused under another, by the
    fields it differs in, and read back to the bit under its own;
  * a record stamped while the scf section held the retired orbital-response
    fields at their only values is read under today's stamp, the Hessian's
    scf section inside a later stage's stamp too; one at another value is
    refused, and a current stamp is read as it is;
  * `run_tadf` on a store that holds s0 and hess runs neither again: no walk,
    no Hessian, the records as written;
  * the command line refuses a run without its policies and, given them, makes
    the declaration and stops before the first SCF (`--dry-run`); without
    --stages it runs every stage of the declared rate model;
  * `python -m src.photophysics` is that command line, and `python -m
    src.photophysics solvated` the solvated driver's;
  * ADC(2) excitation energies at three geometries fill `StateMinimum`
    records that `tadf_rate_table` reads like GW-BSE ones; the channels whose
    ingredients ADC(2) leaves out are refused by name, and R0, S1 and T1 of
    two methods are not mixed in one table.
"""
import pathlib
import shlex
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.declaration import Excitation
from src.Base.utils.record_io import record_hash
from src.SingleReference.ADC.eeADC.solve import solve_ee_adc
from tests.adc_common import ee_numerics
from src.photophysics import cli, stages
from src.photophysics.declaration import DeclarationRefused, Policies
from src.photophysics.minimum import (GroundModes, StateMinimum, from_adc2,
                                      from_gw_bse_record)
from src.photophysics.rate_models import RateRefused, tadf_rate_table
from src.photophysics.stages import Run, run_tadf
from src.photophysics.store import Store, StoreRefused, stamp_as_read
from src.properties.excitations import surface_of
from src.properties.vibronic import normal_modes
from tests.photophysics_cases import (REQUIRED, argv, declaration, refusing,
                                      run_in)
from tests.molecules import WATER

S1_AT = 'O 0 0 0.1273; H 0 0.7872 -0.4892; H 0 -0.7872 -0.4892'
T1_AT = 'O 0 0 0.1223; H 0 0.7772 -0.4792; H 0 -0.7772 -0.4792'


# ----------------------------------------------------------- declaration
def test_a_declaration_without_a_policy_is_refused():
    d = declaration()
    fields = dict(d.policies.__dict__)
    fields.pop('nudge_bohr')
    with pytest.raises(TypeError, match='nudge_bohr'):
        Policies(**fields)
    with pytest.raises(DeclarationRefused, match='refreeze'):
        replace(d, policies=replace(d.policies, refreeze=None))
    with pytest.raises(DeclarationRefused, match='temperature'):
        replace(d, temperature=None)
    with pytest.raises(DeclarationRefused, match='hessian_numerics'):
        replace(d, policies=replace(d.policies, hessian='numerical'))


def test_a_choice_the_chain_cannot_read_is_refused():
    d = declaration()
    numerics = d.numerics.derive('a quadrature of a route the chain is not',
                                 imagfreq={'nfreq': 40})
    spec = stages.chain.chain_spec(replace(d, numerics=numerics), None)
    assert spec.numerics is numerics
    mol = gto.M(atom=d.system.atom, basis=d.system.basis, verbose=0)
    # refused by the entry point before any mean field is built
    with pytest.raises(TypeError, match='imagfreq.nfreq'):
        surface_of(spec, Excitation('singlet'), mol, None)


def test_the_identity_moves_with_every_policy():
    d = declaration()
    assert d.identity() == declaration().identity()
    for change in ({'nudge_bohr': 0.0}, {'df_check': True},
                   {'saddle_check': True}, {'refreeze': False}):
        other = replace(d, policies=replace(d.policies, **change))
        assert other.identity() != d.identity(), change


# ----------------------------------------------------------------- store
def test_a_record_of_another_declaration_is_refused(tmp_path):
    d = declaration()
    run = run_in(tmp_path, d)
    record = {'coords_bohr': run.mol_in.atom_coords(), 'x': np.arange(3.0)}
    run.write('s0', record)
    back = run.read('s0')
    assert np.array_equal(back['coords_bohr'], record['coords_bohr'])
    assert back['x'].dtype == record['x'].dtype
    held = run.store.held('s0')
    assert {'commit', 'blas', 'host'} <= set(held['provenance'])
    other = declaration('--scf-grid', 'G3')
    run_other = run_in(tmp_path, other)
    with pytest.raises(StoreRefused, match='mean_field'):
        run_other.read('s0')
    # a policy the ground state does not read leaves its record reusable
    nudged = declaration('--nudge', '0')
    assert run_in(tmp_path, nudged).reusable('s0')
    run.write('s1', {'k': 1})
    with pytest.raises(StoreRefused, match='nudge_bohr'):
        run_in(tmp_path, nudged).read('s1')


#: The scf fields stamps held before the orbital response read the
#: multiplier_* fields, at the one value each always had.
RETIRED_SCF = {'cphf_tol': 1e-9, 'cphf_max_cycle': 100, 'cphf_refinements': 10}


def with_old_scf(stamp, **fields):
    """`stamp` as written while the scf sections held `fields`: the stage's,
    and the Hessian's inside a later stage's."""
    old = dict(stamp, scf=dict(stamp['scf'], **fields))
    if 'hess' in old:
        old['hess'] = with_old_scf(old['hess'], **fields)
    return old


def test_a_record_stamped_with_the_retired_scf_fields_is_read(tmp_path):
    d = declaration()
    run = run_in(tmp_path, d)
    coords = run.mol_in.atom_coords()
    for name in ('s0', 's1_progress', 'rate'):
        run.store.write(name, {'coords_bohr': coords},
                        with_old_scf(run.stamp(name), **RETIRED_SCF))
        assert np.array_equal(run.read(name)['coords_bohr'], coords)
        assert run.reusable(name)
    # rewritten under today's stamp, without the retired fields
    run.store.update('s0', run.stamp('s0'), x=1)
    stamp = run.stamp('s0')
    assert run.store.held('s0')['stamp'] == dict(stamp,
                                                 identity=record_hash(stamp))
    assert not set(RETIRED_SCF) & set(run.store.held('s0')['stamp']['scf'])
    # a retired field at another value than it always held is refused
    for name, field in (('s0', 'cphf_tol'), ('rate', 'cphf_max_cycle')):
        moved = dict(RETIRED_SCF, **{field: 2 * RETIRED_SCF[field]})
        run.store.write(name, {'k': 1}, with_old_scf(run.stamp(name), **moved))
        with pytest.raises(StoreRefused, match=f'scf.{field}, a retired'):
            run.read(name)
    # a current stamp is read as it is
    run.write('vert', {'k': 2})
    held = run.store.held('vert')['stamp']
    assert stamp_as_read(held) is held
    assert run.read('vert')['k'] == 2


# ---------------------------------------------------------------- resume
def test_run_tadf_reuses_what_the_store_holds(tmp_path, monkeypatch):
    d = declaration()
    run = run_in(tmp_path, d)
    run.write('s0', {'coords_bohr': run.mol_in.atom_coords()})
    run.write('hess', {'omega': np.ones(6), 'route': 'analytic-df'})

    refused = refusing('a stored stage ran again')
    monkeypatch.setattr(stages, 'relax', refused)
    monkeypatch.setattr(stages, 'normal_modes', refused)
    monkeypatch.setattr(Run, 'analytic_df_hessian', refused)
    out = run_tadf(d, Store(tmp_path, d), stages=('s0', 'hess'),
                   max_memory=4000)
    assert np.array_equal(out['s0']['coords_bohr'], run.mol_in.atom_coords())
    assert np.array_equal(out['hess']['omega'], np.ones(6))
    with pytest.raises(stages.StageRefused, match='run s0 first'):
        run_tadf(d, Store(tmp_path / 'empty', d), stages=('hess',),
                 max_memory=4000)


# ----------------------------------------------------------------- cli
def test_the_command_line_needs_every_policy(tmp_path, capsys):
    full = argv(out=tmp_path)
    for flag in ('--nudge', '--refreeze', '--hessian', '--temperature',
                 '--span', '--manifold-gaps'):
        k = full.index(flag)
        with pytest.raises(SystemExit):
            cli.parser().parse_args(full[:k] + full[k + 2:])
    assert '--no-far-start' in REQUIRED


def test_the_command_line_has_no_default_grid(tmp_path):
    """No ISDF grid is a default: a run of the separable chain without
    --grid-accuracy is refused and the refusal names the option."""
    full = argv(out=tmp_path)
    k = full.index('--grid-accuracy')
    with pytest.raises(SystemExit, match='--grid-accuracy'):
        cli.declaration_of(cli.parser().parse_args(full[:k] + full[k + 2:]))
    assert cli.parser().parse_args(full).grid_accuracy == 'G3'


def test_the_help_example_is_a_declaration():
    """The first command line of the help (the module docstring) parses
    into a `Declaration`: every required option is in it."""
    lines = cli.__doc__.split('python -m src.photophysics', 1)[1]
    line = lines.split('\n\n', 1)[0].replace('\\\n', ' ')
    d = cli.declaration_of(cli.parser().parse_args(shlex.split(line)))
    assert d.system.name == 'formaldehyde'


def drop(full, flag):
    """The command line `full` without `flag` and its value."""
    k = full.index(flag)
    return full[:k] + full[k + 2:]


def test_the_isdf_mean_field_has_no_default_grid(tmp_path):
    """--scf isdf without --scf-grid is refused, naming the option; the DF
    mean field takes no grid."""
    full = drop(argv(out=tmp_path), '--scf-grid')
    with pytest.raises(SystemExit, match='--scf-grid'):
        cli.declaration_of(cli.parser().parse_args(full + ['--scf', 'isdf']))
    d = cli.declaration_of(cli.parser().parse_args(full + ['--scf', 'df']))
    assert d.numerics.scf.grid_level is None


def test_the_numerical_hessian_has_no_default_grid(tmp_path):
    """--hessian numerical without --hessian-grid is refused, naming the
    option; with it the Hessian's numerics carry that grid."""
    full = argv('--hessian', 'numerical', out=tmp_path)
    with pytest.raises(SystemExit, match='--hessian-grid'):
        cli.declaration_of(cli.parser().parse_args(full))
    d = cli.declaration_of(cli.parser().parse_args(full + ['--hessian-grid', 'GH']))
    assert d.hessian_numerics.scf.grid_level == 'GH'


def test_the_command_line_dry_run(tmp_path, capsys):
    assert cli.main(argv('--dry-run', '--threads', '2', '--max-memory',
                         '2000', out=tmp_path)) == 0
    said = capsys.readouterr().out
    assert 'formaldehyde: 4 atoms' in said and 'stored: nothing' in said
    assert (tmp_path / 'formaldehyde' / 'gas').is_dir()


def test_python_m_runs_both_command_lines():
    """`python -m src.photophysics` reaches the staged run's options and
    `python -m src.photophysics solvated` the solvated driver's."""
    repo = pathlib.Path(__file__).resolve().parents[1]

    def help_of(*words):
        out = subprocess.run([sys.executable, '-m', 'src.photophysics', *words,
                              '--help'], cwd=repo, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-2000:]
        return out.stdout
    staged, solvated = help_of(), help_of('solvated')
    assert '--rate-model' in staged and '--solvent-arm' not in staged
    assert 'python -m src.photophysics solvated' in solvated
    assert '--solvent-arm' in solvated and '--rate-model' not in solvated
    # the options both take have one name and type (`cli`'s groups)
    for option in ('--environment ENVIRONMENT', '--saddle-check {0,1}',
                   '--loop-tol-q LOOP_TOL_Q'):
        assert option in staged and option in solvated
    # the GW-BSE states' options, which an ADC(2) run has no use for
    for option in ('--grid-accuracy', '--refreeze', '--residues', '--reference'):
        assert option in staged and option not in solvated


def test_the_default_stages_are_the_rate_model_s(tmp_path):
    """Without --stages a run takes every stage of its rate model: 'vib'
    under the UISC model, which its rate stage reads, and not under the TADF
    model, whose vib stage refuses."""
    for model, vib in (('tadf', False), ('uisc', True)):
        args = cli.parser().parse_args(argv('--rate-model', model,
                                            out=tmp_path))
        assert args.stages is None
        default = stages.stages_of(cli.declaration_of(args).rate_model)
        assert ('vib' in default) is vib
        # the opt-in stages run only where named with --stages
        assert default == tuple(s for s in stages.STAGE_ORDER
                                if (vib or s != 'vib')
                                and s not in stages.OPT_IN_STAGES)


# ------------------------------------------------- ADC(2) through the table
def adc2_at(atom, where):
    """`StateMinimum` of ADC(2) (folded, DF) on RHF/6-31G at `atom`: E_0 the
    MP2 energy there, the two lowest singlets and triplets."""
    mol = gto.M(atom=atom, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol = 1e-11
    mf.kernel()
    mp2 = mf.MP2().run()
    omega = {spin: np.asarray(solve_ee_adc(
        mf, level='adc2', nroots=3, spin=spin, fold=True, frozen=1,
        auxbasis='cc-pvdz-ri', numerics=ee_numerics(conv_tol=1e-9))[0])
        for spin in ('singlet', 'triplet')}
    rng = np.random.default_rng(len(where))
    return from_adc2(where, mol.atom_coords(), mp2.e_tot, omega['singlet'],
                     omega['triplet'],
                     socme=1e-6 * np.abs(rng.standard_normal((4, 3))),
                     provenance={'socme': 'a test table, not ADC(2)'})


@pytest.fixture(scope='module')
def adc2():
    mol0 = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol0).run(conv_tol=1e-11)
    omega, modes, masses, _ = normal_modes(None, mol0,
                                           hess=mf.Hessian().kernel())
    return (mol0, GroundModes(omega, modes, masses, 'analytic'),
            adc2_at(WATER, 'R0'), adc2_at(S1_AT, 'S1'), adc2_at(T1_AT, 'T1'))


def test_an_adc2_minimum_goes_through_the_rate_table(adc2):
    mol0, modes, vert, s1, t1 = adc2
    table = tadf_rate_table(modes, vert, s1, t1, mol0, 300.0, 0.05,
                            'stacked')
    assert table['method'] == 'adc2'
    assert table['dE_ST_adiabatic_eV'] == pytest.approx(
        (s1.energy['S1'] - t1.energy['T1']) * HARTREE_TO_EV, rel=1e-14)
    assert table['S1_adiabatic_eV'] == pytest.approx(
        (s1.energy['S1'] - vert.e0) * HARTREE_TO_EV, rel=1e-14)
    for name in ('ISC S1->T1', 'RISC T1->S1'):
        ch = table['channels'][name]
        assert ch['dv_dq_rms_cm'] is None, 'Condon only: no derivative'
        # the test geometries are not minima (lambda_T comes out negative):
        # the displacement model is refused by its guard, by name, not run
        fc = ch['fc_lambda']
        assert fc['status'] == 'refused' and ch['A3_fc_condon'] is None
        assert np.isfinite(fc['lambda_sum_rule_eV'])
    # what ADC(2) left out is refused by name, not read as zero
    assert table['k_r'] is None and table['k_ic'] is None
    assert table['pl'] is None
    assert set(table['channels_refused']['S1']) == {'soc_dv_cart', 'dipole',
                                                    'd_ground',
                                                    'soc_dv_up_cart'}


def test_two_methods_are_not_mixed_in_one_table(adc2):
    mol0, modes, vert, s1, t1 = adc2
    gw = StateMinimum(**{**t1.to_record(), 'method': 'gw-bse'})
    with pytest.raises(RateRefused, match='one method'):
        tadf_rate_table(modes, vert, s1, gw, mol0, 300.0, 0.05, 'stacked')
    bare = replace(s1, socme=None)
    with pytest.raises(RateRefused, match='spin-orbit'):
        tadf_rate_table(modes, vert, bare, t1, mol0, 300.0, 0.05,
                        'stacked')


def test_a_gw_bse_record_reads_into_the_same_record():
    props = {'coords_bohr': np.zeros((3, 3)), 'e0': -1.0,
             'energy': {'S1': -0.8, 'T1': -0.85}, 'omega': {'S1': 0.2,
                                                           'T1': 0.15},
             'emitter': 'S1', 'reservoir': 'T1', 'f_osc': np.ones(2),
             'dipole': np.ones((2, 3)), 'socme': np.ones((3, 2)),
             'd_ground': np.zeros((3, 3)), 'soc_dv_cart': np.zeros((3, 3)),
             'soc_dv_paths': {}}
    m = from_gw_bse_record({'props': props, 'solvation': 'gas'}, 'S1')
    assert m.method == 'gw-bse' and m.where == 'S1'
    assert type(m) is StateMinimum
