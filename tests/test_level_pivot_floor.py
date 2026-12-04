"""A named accuracy level carries the floor of its default pivot count
(`ao_product_fit.level_pivot_floor`, ISDF_GRID_PIVOTS_PER_ATOM); explicit
shell counts keep the default count, also where they equal a level's.

Gated:
  - the def2-TZVPP levels resolve to their counts and carry their pivots per
    atom, atom by atom on a basis map; explicit counts, other bases and no
    level carry none; GH is refused
    at def2-TZVPP, naming the Hessian grid;
  - a density-fitted realization declares no level and gets no floor;
  - on water/cc-pVDZ HF with a floor put on G1, the front end
    (`separable_factors`) fits on the floor's points when G1 is named and on
    the default count when G1's counts are given, and a walk's factorization
    (`FrozenFactorization`) carries the floor through a rebuild;
  - the chain the command line builds (`chain_spec`, `surface_of`) fits on
    the floor's points when the level is named and on the default count when
    its counts are given; a density-fitted row takes no level floor.
"""
import numpy as np
import pytest
from pyscf import gto, scf

import src.Base.factorization.ao_product_fit as ao_product_fit
from src.Base.factorization.ao_product_fit import (level_pivot_floor,
                                                   pivot_count, pivoted_points)
from src.Base.factorization.separable_ri import (SHELL_ORDER, atomic_frames,
                                                 resolve_grid,
                                                 resolve_isdf_grid)
from src.Base.numerics.constants import (ISDF_GRID_ACCURACY,
                                         ISDF_GRID_PIVOTS_PER_ATOM,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.declaration import Excitation, GroundState
from src.Base.environment_seam import NoEnvironment
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse import surface_factory
from src.properties.excitations import surface_of
from src.SingleReference.GW.space_time import separable_factors
from src.gradients.rpa.factor_chain import FrozenFactorization
from tests.molecules import WATER

BASIS, AUXBASIS = 'cc-pvdz', 'cc-pvdz-ri'
#: The floor put on cc-pVDZ G1 (points per atom), above water's default count.
PER_ATOM = 300


def water(basis=BASIS):
    return gto.M(atom=WATER, basis=basis, verbose=0)


def test_def2_tzvpp_levels_carry_their_pivots():
    mol = water('def2-tzvpp')
    for level in ('G1', 'G2', 'G3'):
        counts, _ = resolve_isdf_grid(level, 'def2-tzvpp', ('O', 'H'))
        assert tuple(counts[k] for k in SHELL_ORDER) == \
            ISDF_GRID_ACCURACY['def2-tzvpp'][level]
        assert level_pivot_floor(mol, level) == \
            ISDF_GRID_PIVOTS_PER_ATOM['def2-tzvpp'][level] * mol.natm
    spelled = ','.join(str(c) for c in ISDF_GRID_ACCURACY['def2-tzvpp']['G3'])
    assert level_pivot_floor(mol, spelled) is None
    assert level_pivot_floor(mol, None) is None
    assert level_pivot_floor(water(), 'G3') is None


def test_a_basis_map_sums_its_atoms_floors():
    """On a per-element map each atom carries its own basis's floor, an atom
    whose basis carries none its default per-atom count, so the floor never
    sits below what those atoms get by default; a map where no basis carries
    one has none, and a mixed map is not refused."""
    split = water({'O': 'def2-tzvpp', 'H': 'cc-pvdz'})
    assert level_pivot_floor(split, 'G1') == \
        ISDF_GRID_PIVOTS_PER_ATOM['def2-tzvpp']['G1'] \
        + 2 * ao_product_fit.ISDF_PIVOT_POINTS_PER_ATOM
    assert level_pivot_floor(water({'O': 'aug-cc-pvdz', 'H': 'cc-pvdz'}),
                             'G1') is None


def test_gh_is_refused_at_def2_tzvpp_naming_the_hessian_grid():
    with pytest.raises(ValueError, match='no Hessian grid is validated'):
        resolve_isdf_grid('GH', 'def2-tzvpp', ('O', 'H'))


@pytest.fixture
def g1_floor(monkeypatch):
    """PER_ATOM pivots per atom carried by cc-pVDZ G1."""
    monkeypatch.setitem(ao_product_fit.ISDF_GRID_PIVOTS_PER_ATOM, BASIS,
                        {'G1': PER_ATOM})


@pytest.fixture(scope='module')
def mean_field():
    mol = water()
    mf = scf.RHF(mol).density_fit(auxbasis=AUXBASIS)
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.kernel()
    return mol, mf


def default_and_floor(mol):
    """(default count, floor count) on water's G1 parent."""
    numerics = Numerics(isdf={'level': 'G1', 'auxbasis': AUXBASIS})
    radii, origins, _, _ = resolve_grid(mol, numerics.isdf)
    _, _, n_parent = pivoted_points(mol, radii, origins,
                                    atomic_frames(mol)[0], 1, numerics)
    default = pivot_count(mol.natm, n_parent)
    floor = min(n_parent, PER_ATOM * mol.natm)
    assert floor > default
    return default, floor


def test_front_end_fits_on_the_floor_only_for_a_named_level(mean_field,
                                                            g1_floor):
    mol, mf = mean_field
    default, floor = default_and_floor(mol)
    named = separable_factors(mf, mol, auxbasis=AUXBASIS, grid_accuracy='G1')
    counts = dict(zip(SHELL_ORDER, ISDF_GRID_ACCURACY[BASIS]['G1']))
    spelled = separable_factors(mf, mol, auxbasis=AUXBASIS, counts=counts)
    assert len(named[3]) == floor
    assert len(spelled[3]) == default


def test_a_walk_factorization_carries_the_floor(g1_floor):
    mol = water()
    default, floor = default_and_floor(mol)
    named = FrozenFactorization(mol, Numerics(
        isdf={'level': 'G1', 'auxbasis': AUXBASIS}))
    assert named.pivots_grown == PER_ATOM * mol.natm and named.M == floor
    rebuilt = named.rebuilt_at(mol)
    assert rebuilt.M == floor
    counts = dict(zip(SHELL_ORDER, ISDF_GRID_ACCURACY[BASIS]['G1']))
    spelled = FrozenFactorization(mol, Numerics(
        isdf={'counts': counts, 'auxbasis': AUXBASIS}))
    assert spelled.pivots_grown is None and spelled.M == default


def test_the_floor_never_reaches_a_density_fitted_run(monkeypatch):
    """A density-fitted realization declares no level, so no floor; the
    same command line on the ISDF realization carries it."""
    from src.photophysics import cli
    from tests.photophysics_cases import FORMALDEHYDE_TOY, argv
    monkeypatch.setitem(ao_product_fit.ISDF_GRID_PIVOTS_PER_ATOM, BASIS,
                        {'G3': PER_ATOM})
    mol = gto.M(atom=FORMALDEHYDE_TOY, basis=BASIS, verbose=0)

    def declared(*extra):
        return cli.declaration_of(cli.parser().parse_args(argv(*extra)))

    isdf = declared('--recipe', 'walk', '--realization', 'isdf')
    df = declared('--recipe', 'walk', '--realization', 'df_tau')
    assert level_pivot_floor(mol, isdf.numerics.isdf.level) == \
        PER_ATOM * mol.natm
    assert df.numerics.isdf.level is None
    assert level_pivot_floor(mol, df.numerics.isdf.level) is None


def cli_chain(mol, mf, *extra):
    """The excited chain the command line declares (`chain_spec`), built on
    the converged `mf`."""
    from src.photophysics import chain, cli
    from tests.photophysics_cases import argv
    d = cli.declaration_of(cli.parser().parse_args(
        argv('--reference', 'hf', *extra, atom=WATER)))
    spec = chain.chain_spec(d, NoEnvironment())
    return surface_of(spec, Excitation('singlet', root=1, kernel=d.kernel),
                      mol, lambda m: mf, mf=mf)


def test_the_command_line_chain_fits_on_the_floor(mean_field, monkeypatch):
    """A named level reaches the chain the command line builds, which the
    resolved counts it is handed (`chain_numerics`) do not carry: G3 fits on
    the floor's points, G3's counts spelled out on the default count."""
    monkeypatch.setitem(ao_product_fit.ISDF_GRID_PIVOTS_PER_ATOM, BASIS,
                        {'G3': PER_ATOM})
    mol, mf = mean_field
    numerics = Numerics(isdf={'level': 'G3', 'auxbasis': AUXBASIS})
    radii, origins, _, _ = resolve_grid(mol, numerics.isdf)
    _, _, n_parent = pivoted_points(mol, radii, origins,
                                    atomic_frames(mol)[0], 1, numerics)
    default = pivot_count(mol.natm, n_parent)
    floor = min(n_parent, PER_ATOM * mol.natm)
    assert floor > default
    spelled = ','.join(str(c) for c in ISDF_GRID_ACCURACY[BASIS]['G3'])
    named = cli_chain(mol, mf, '--grid-accuracy', 'G3')
    given = cli_chain(mol, mf, '--grid-accuracy', spelled)
    assert named.factorization.M == floor
    assert named.factorization.pivots_grown == PER_ATOM * mol.natm
    assert given.factorization.M == default
    assert given.factorization.pivots_grown is None


def test_a_density_fitted_row_takes_no_level_floor(monkeypatch):
    """Even handed a named level, a row without an ISDF grid (the
    density-fitted factor) gets no floor; the ISDF row does."""
    from types import SimpleNamespace
    monkeypatch.setitem(ao_product_fit.ISDF_GRID_PIVOTS_PER_ATOM, BASIS,
                        {'G3': PER_ATOM})
    mol = water()
    setup = SimpleNamespace(mol=mol, options={}, numerics=Numerics(
        isdf={'level': 'G3', 'auxbasis': AUXBASIS}))
    ground, state = GroundState('dft', 'pbe0'), Excitation('singlet')
    df = surface_factory.find_row(ground, state, 'space-time', 'df')
    isdf = surface_factory.find_row(ground, state, 'space-time', 'isdf')
    assert surface_factory.pivot_floor_of(setup, df) is None
    assert surface_factory.pivot_floor_of(setup, isdf) == PER_ATOM * mol.natm
