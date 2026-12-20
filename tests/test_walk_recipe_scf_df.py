"""The walk recipe stands its ISDF realization on a density-fitted mean field
where the run declares one (`recipes.SCF_ROUTES_OF_REALIZATION`).

Under --realization isdf the walk recipe takes --scf isdf, and --scf df as a
declared choice: the mean field density-fitted (J and K on <basis>-jkfit),
the GW-BSE factors ISDF as before. The route is in the declaration (its
numerics' identity, so a store of one is not a store of the other) and in
the ground state's record (`scf_fit`). Without --scf the run is the recipe's
ISDF-K one, its identity unchanged. A density-fitted realization still
refuses --scf isdf.

  * the command line and a library declaration: --scf df kept, the rest of
    the recipe as without it; the default stays isdf;
  * the s0 walk of water/cc-pVDZ under --recipe walk --scf df runs on the
    density-fitted mean field and its record says route 'df'.

Run: python -m pytest -q tests/test_walk_recipe_scf_df.py
"""
from dataclasses import replace

import pytest

from src.Base.numerics.constants import QP_SWITCH
from src.photophysics import cli
from src.photophysics.declaration import DeclarationRefused, scf_fit_record
from src.photophysics.recipes import (SCF_OF_REALIZATION, RecipeRefused,
                                      resolved_declaration)
from src.photophysics.stages import run_tadf
from tests.photophysics_cases import argv, run_in

WATER = ('--system', 'water', '--atom',
         'O 0 0 0.02; H 0 0.78 0.58; H 0 -0.75 0.60')


def declared(*extra):
    """The tests' run under the walk recipe (argparse takes the last
    --recipe), `extra` appended."""
    return cli.declaration_of(cli.parser().parse_args(
        argv('--recipe', 'walk', *extra)))


def test_the_walk_recipe_keeps_a_declared_density_fitted_mean_field():
    d = declared('--realization', 'isdf', '--scf', 'df')
    plain = declared()
    assert d.recipe == 'walk' and d.realization == 'isdf'
    assert d.numerics.scf.route == 'df'
    assert plain.numerics.scf.route == 'isdf' == SCF_OF_REALIZATION['isdf']
    # the route is part of the run's identity, nothing else moved
    assert d.numerics.identity() != plain.numerics.identity()
    assert d.numerics.qp == plain.numerics.qp
    assert d.numerics.isdf == plain.numerics.isdf
    assert d.qp_states == plain.qp_states and d.policies == plain.policies
    assert d.mean_field_name == 'DF jkfit'
    assert scf_fit_record(d.numerics)['route'] == 'df'
    # --scf isdf named is the default run
    assert (declared('--scf', 'isdf').numerics.identity()
            == plain.numerics.identity())


def test_a_library_declaration_keeps_it_too():
    plain = replace(cli.declaration_of(cli.parser().parse_args(argv(
        '--qp-states', 'admitted', '--qp-switch',
        *(str(v) for v in QP_SWITCH), '--qp-hamiltonian', '--scf', 'df'))),
        recipe=None)
    got = resolved_declaration(plain, ('s0', 'vert', 's1'))
    assert got.recipe == 'walk' and got.numerics.scf.route == 'df'
    # the declaration itself refuses it before the recipe reads it
    with pytest.raises((RecipeRefused, DeclarationRefused),
                       match=r"'df' mean field|numerics\.scf\.route"):
        resolved_declaration(replace(plain, realization='df_tau',
                                     numerics=plain.numerics.derive(
                                         'test', scf={'route': 'isdf'})),
                             ('s1',))


def test_a_density_fitted_realization_still_refuses_isdf():
    with pytest.raises(SystemExit, match='--scf isdf') as refused:
        declared('--realization', 'df_tau', '--scf', 'isdf')
    assert '--scf df' in str(refused.value)


def test_the_s0_walk_runs_on_the_density_fitted_mean_field(tmp_path):
    d = declared('--scf', 'df', *WATER)
    assert d.numerics.scf.route == 'df' and d.realization == 'isdf'
    record = run_tadf(d, run_in(tmp_path, d).store, max_memory=4000,
                      stages=('s0',))['s0']
    flags = record.get('numerical_flags') or {}
    assert 'walk_not_converged' not in flags, flags
    assert record['scf_fit']['route'] == 'df'
    assert record['scf_fit']['grid_level'] is None
