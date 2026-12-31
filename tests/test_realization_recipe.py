"""The run's realization (`--realization`, `Declaration.realization`): the
walk recipe's one realization choice.

  * isdf (the default) is the separable chain on an ISDF-K mean field, and
    its declaration's identity and stage stamps are what they were before
    the choice existed: no realization in either, the factors' grid in the
    stamps;
  * df (the density-fitted factor with chi0 summed in frequency) is closed,
    refused with a message that names df_tau, under the walk recipe and
    without it; df_tau
    the density-fitted factor with chi0 on the separable chain's time grid;
    both on a density-fitted mean field, which the walk recipe sets, and
    both stamped with their realization and no factor grid, so a store of
    one is refused to a run of another;
  * a mix is refused: under the walk recipe a mean field of another route
    names the option, and under --recipe none the declaration refuses it; a
    density-fitted realization in a continuum is refused, and so is one
    fitted in another auxiliary basis than the paired RI set;
  * a density-fitted realization declares no ISDF grid: --grid-accuracy is
    ignored there with a note and required only by isdf, a declaration
    naming a level is refused, so is the ISDF-vs-DF check, and the run's
    header and memory estimate name the density-fitted factor, not a grid;
  * a density-fitted realization declares on the dRPA ground state
    (--ground rpa, and the default E_0, which is dRPA) and on E_KS: E_0 and
    the excited surface on it are the density-fitted rows of the surface
    table (`DFRPAGroundStateChain`, `RPABSESurface` on a `DFFactorization`),
    and its analytic Hessian is refused as on isdf, the message naming the
    realization;
  * the help text says df_tau exists to benchmark ISDF.
"""
from dataclasses import replace

import pytest
from pyscf import gto

from src.Base.numerics.constants import MB_PER_GB
from src.photophysics import cli
from src.Base.declaration import Excitation
from src.gradients.gwbse.surface_factory import find_row
from src.photophysics.chain import chain_spec, ground_row
from src.photophysics.declaration import DeclarationRefused
from src.photophysics.rank_memory import excited_step_estimate
from src.photophysics.stages import Stamps, factors_line
from tests.photophysics_cases import FORMALDEHYDE_TOY, argv, run_in


def declared(*extra):
    return cli.declaration_of(cli.parser().parse_args(argv(*extra)))


def stamps(d):
    mol = gto.M(atom=FORMALDEHYDE_TOY, basis='cc-pvdz', verbose=0)
    return Stamps(d, mol, {'cut': None, 'n_kept': None,
                           'nao': mol.nao_nr()})


@pytest.mark.parametrize('realization,scf,chi0,factorization', [
    ('isdf', 'isdf', 'space-time', 'isdf'),
    ('df_tau', 'df', 'space-time', 'df')])
def test_each_realization_takes_its_surface_and_mean_field(
        realization, scf, chi0, factorization):
    extra = () if realization == 'isdf' else ('--realization', realization)
    d = declared('--recipe', 'walk', *extra)
    assert d.realization == realization
    assert d.numerics.scf.route == scf
    spec = chain_spec(d, None)
    assert (spec.chi0, spec.factorization) == (chi0, factorization)
    s = stamps(d)('s1')
    if realization == 'isdf':
        assert 'realization' not in s and s['factors'] is not None
        assert 'realization' not in d.to_record() or \
            d.to_record()['realization'] == 'isdf'
    else:
        assert s['realization'] == realization and s['factors'] is None


def test_the_default_identity_names_no_realization():
    d = declared('--recipe', 'walk')
    # an explicit isdf is the default: the same declaration, the same hash
    assert replace(d, realization='isdf').identity() == d.identity()
    tau = declared('--recipe', 'walk', '--realization', 'df_tau')
    assert d.identity() != tau.identity()
    assert str(stamps(d)('vert')) != str(stamps(tau)('vert'))


def test_the_exact_poles_take_the_density_fitted_factor():
    d = declared('--recipe', 'walk', '--realization', 'df_tau',
                 '--qp-exact-poles')
    assert d.numerics.qp.exact_poles
    with pytest.raises(DeclarationRefused, match="realization 'df_tau'"):
        declared('--recipe', 'walk', '--qp-exact-poles')


def test_a_mix_is_refused():
    with pytest.raises(SystemExit, match='--scf isdf'):
        declared('--recipe', 'walk', '--realization', 'df_tau', '--scf',
                 'isdf')
    with pytest.raises(DeclarationRefused, match="'df' mean field"):
        declared('--recipe', 'none', '--realization', 'df_tau')
    d = declared('--recipe', 'walk', '--realization', 'df_tau')
    with pytest.raises(DeclarationRefused, match='gas phase'):
        replace(d, environment='toluene', solvent_scheme='scheme-a')
    with pytest.raises(DeclarationRefused, match='paired RI'):
        replace(d, numerics=d.numerics.derive(
            'another auxiliary basis', isdf={'auxbasis': 'cc-pvtz-ri'}))


def test_a_density_fitted_run_declares_no_isdf_grid(tmp_path, capsys):
    tau = declared('--recipe', 'walk', '--realization', 'df_tau',
                   '--pivot-points', '900')
    assert 'note: --grid-accuracy, --pivot-points ignored' in \
        capsys.readouterr().out
    assert tau.numerics.isdf.level is None
    assert tau.numerics.isdf.pivot_points is None
    no_grid = argv('--recipe', 'walk', '--realization', 'df_tau')
    i = no_grid.index('--grid-accuracy')
    del no_grid[i:i + 2]
    quiet = cli.declaration_of(cli.parser().parse_args(no_grid))
    assert 'ignored' not in capsys.readouterr().out
    assert quiet.identity() == tau.identity()
    with pytest.raises(SystemExit, match='--grid-accuracy'):
        cli.declaration_of(cli.parser().parse_args(
            [a for a in no_grid if a not in ('--realization', 'df_tau')]))
    with pytest.raises(DeclarationRefused, match='no ISDF grid'):
        replace(tau, numerics=tau.numerics.derive(
            'a grid', isdf={'level': 'G3'}))
    with pytest.raises(DeclarationRefused, match='df_check'):
        declared('--recipe', 'walk', '--realization', 'df_tau',
                 '--df-check', '1')
    run = run_in(tmp_path, tau)
    line = factors_line(run, None)
    assert 'density-fitted on cc-pvdz-ri' in line and 'G3' not in line
    est = excited_step_estimate(24, 84, 3, 1, tau.numerics,
                                density_fitted=True)
    assert est['factors'] == 84 * 24 * 24 * 8.0 / (MB_PER_GB * 1e6)


def test_the_help_says_what_df_tau_is_for():
    text = cli.parser().format_help()
    assert '--realization' in text and 'benchmark' in text


@pytest.mark.parametrize('recipe', [('--recipe', 'walk'),
                                    ('--recipe', 'none', '--scf', 'df')])
def test_chi0_summed_in_frequency_is_closed(recipe):
    with pytest.raises(DeclarationRefused, match="realization 'df_tau'"):
        declared(*recipe, '--realization', 'df')


@pytest.mark.parametrize('recipe', [('--recipe', 'walk'),
                                    ('--recipe', 'none', '--scf', 'df')])
def test_a_density_fitted_run_declares_on_the_drpa_ground_state(recipe):
    numerical = ('--hessian', 'numerical', '--hessian-grid', 'G3')
    d = declared(*recipe, '--realization', 'df_tau', '--ground', 'rpa',
                 *numerical)
    assert (d.ground, d.realization) == ('rpa', 'df_tau')
    no_ground = argv(*recipe, '--realization', 'df_tau', *numerical)
    i = no_ground.index('--ground')
    del no_ground[i:i + 2]
    assert '--ground' not in no_ground
    assert cli.declaration_of(
        cli.parser().parse_args(no_ground)).ground == 'rpa'
    assert ground_row(d).cls.__name__ == 'DFRPAGroundStateChain'
    spec = chain_spec(d, None)
    assert (spec.chi0, spec.factorization) == ('space-time', 'df')
    assert find_row(spec.ground_state, Excitation('singlet'), spec.chi0,
                    spec.factorization).cls.__name__ == 'RPABSESurface'
    # the tests' command line takes the Hessian of pyscf's density-fitted
    # mean field, which has no E_c^dRPA
    with pytest.raises(DeclarationRefused,
                       match='analytic-df: E_0 is rpa, which has no analytic '
                             'Hessian in pyscf'):
        declared(*recipe, '--realization', 'df_tau', '--ground', 'rpa')
    d = declared(*recipe, '--realization', 'df_tau', '--ground', 'dft')
    assert (d.ground, d.realization) == ('dft', 'df_tau')
