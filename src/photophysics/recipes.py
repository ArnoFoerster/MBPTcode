"""Named recipes of a TADF run: one set of choices a run takes whole.

A recipe fixes every choice it names. A run under it gets exactly those
values; a choice given with another value is refused, and the refusal names
it. Choices the recipe does not name keep their own meaning (the grids and
their pivot counts, the tolerances, the kernel, the physics policies).

'walk' is the excited-state walk of a GW-BSE run:

    the ISDF-K mean field                    --scf isdf
      (or, declared, a density-fitted one:   --scf df; the factors stay
      ISDF, `SCF_ROUTES_OF_REALIZATION`)
    the production XC grid                   --xc-grid XC_GRID_LEVEL
    the pole model for the residues          --residues sop
    the admitted quasiparticle set           --qp-states admitted
    the quasiparticle Hamiltonian's groups
    and the switched pairs between them      --qp-hamiltonian, --qp-switch
                                             QP_SWITCH, no --qp-offdiagonal
    the outside curve beyond the set         --outside-scissor curve
    core levels no knots of that curve       --qp-curve-core
                                             OUTSIDE_CURVE_CORE_HA
    members the pole condition no longer
    admits leave the set for that curve      --qp-beyond-reach outside
    refreeze at each minimum, and walk again
    while the refrozen surface moves it      --refreeze 1

so no orbital of the run is ever solved on the explicit residues.

EVERY RUN WITH A STAGE BEYOND THE SINGLE POINTS (a stage outside
SINGLE_POINT_STAGES: a walk, or the Hessian, rates or vibronics read off a
walk's store) TAKES 'walk' unless it names another recipe: on the command line where --recipe is
omitted, and in `stages.run_tadf` for a declaration that names none
(`resolved_declaration`), the recipe's choices filling those left at their
defaults. 'none' is the opt-out: every choice as given, as before the recipe
existed (a reference or benchmark walk). A single point (stages s0, vert
and point alone) takes no recipe unless it names one; a run that takes it
carries it to every stage, its vertical spectrum included, so a later
launch of hess, rate or vib on the same store is stamped as the walk was.

`resolved_declaration(declaration, stages)` is the one resolver a driver
calls; the command line resolves its options the same way (`recipe_for`,
`apply_recipe`).

    python -m src.photophysics --xyz emitter.xyz --basis aug-cc-pvdz \\
        --environment toluene --solvent-scheme scheme-b-eq --tda \\
        --scf-grid G3 --grid-accuracy G3 ... --out tadf
"""
import argparse
from dataclasses import dataclass, replace

from src.Base.numerics.constants import (OUTSIDE_CURVE_CORE_HA, QP_SWITCH,
                                         XC_GRID_LEVEL)
from src.Base.numerics.numerics import SECTIONS

#: The stages of a single point: a run of these alone takes no recipe unless
#: it names one; any other stage (a walk, or what is read off a walk's store:
#: the Hessian, the rates, the vibronics) takes the walk recipe by default.
SINGLE_POINT_STAGES = ('s0', 'vert', 'point')
#: The recipe a walk takes when it names none.
WALK_DEFAULT = 'walk'
#: The opt-out: every choice as given.
NO_RECIPE = 'none'


@dataclass(frozen=True)
class Recipe:
    """A named set of choices: options, ((dest, value, field), ...), each
    dest an attribute of the parsed command line and field the choice it is
    in a `Declaration` ('numerics.qp.residue_route', 'qp_states.kind',
    'policies.refreeze'; None: a command-line switch with no field of its
    own)."""
    name: str
    options: tuple

    def values(self):
        """{dest: value} of the recipe."""
        return {dest: value for dest, value, _ in self.options}


WALK = Recipe(WALK_DEFAULT, (
    ('scf', 'isdf', 'numerics.scf.route'),
    ('xc_grid', XC_GRID_LEVEL, 'numerics.scf.xc_grid'),
    ('residues', 'sop', 'numerics.qp.residue_route'),
    ('qp_states', 'admitted', 'qp_states.kind'),
    ('qp_hamiltonian', True, 'numerics.qp.hamiltonian'),
    ('qp_switch', tuple(QP_SWITCH), 'numerics.qp.switch'),
    ('no_qp_switch', False, None),
    ('qp_offdiagonal', None, 'numerics.qp.offdiagonal'),
    ('outside_scissor', 'curve', 'numerics.qp.outside_scissor'),
    ('qp_curve_core', OUTSIDE_CURVE_CORE_HA, 'numerics.qp.curve_core'),
    ('qp_beyond_reach', 'outside', 'numerics.qp.beyond_reach'),
    ('refreeze', 1, 'policies.refreeze'),
))
NONE = Recipe(NO_RECIPE, ())

#: The recipes `--recipe` names.
RECIPES = {r.name: r for r in (WALK, NONE)}


#: How the run's excited-state surface is realized: 'isdf' the separable
#: chain (the default and the production realization), 'df' the
#: density-fitted factor with chi0 summed in frequency, 'df_tau' the
#: density-fitted factor with chi0 on the separable chain's imaginary-time
#: grid, which exists to benchmark ISDF against density fitting.
REALIZATIONS = ('isdf', 'df', 'df_tau')
#: Realizations a run is refused, with the reason: the density-fitted factor
#: with chi0 summed in frequency walks to an unconverged minimum on
#: acetaldehyde (a quasiparticle's followed root moves to a satellite branch)
#: where the same factor on the time grid converges. Its surface stays in the
#: surface table, its gates with it.
CLOSED_REALIZATIONS = {
    'df': ("realization 'df' (the density-fitted factor, chi0 summed in "
           'frequency) is refused: its walks can follow a quasiparticle onto a '
           'satellite branch and fail to converge where the same factor on the '
           "time grid converges. Take realization 'df_tau', the density-fitted "
           'factor on the time grid, or the default isdf')}
#: The mean-field routes each realization may stand on, its default first:
#: the separable chain on ISDF-K, or on a density-fitted mean field where the
#: run declares one (--scf df: the augmented triple-zeta emitters, whose
#: ISDF-K mean field is retired; the GW-BSE factors stay ISDF); the
#: density-fitted factor on a density-fitted mean field only.
SCF_ROUTES_OF_REALIZATION = {'isdf': ('isdf', 'df'), 'df': ('df',),
                             'df_tau': ('df',)}
#: The mean-field route a realization takes where the run declares none.
SCF_OF_REALIZATION = {r: routes[0]
                      for r, routes in SCF_ROUTES_OF_REALIZATION.items()}


def wanted(dest, want, realization):
    """The recipe's value of `dest` under `realization`: the mean-field
    route follows the realization (`SCF_OF_REALIZATION`), every other choice
    is the recipe's own."""
    if dest == 'scf':
        return SCF_OF_REALIZATION[realization or 'isdf']
    return want


def declared_choice(dest, have, realization):
    """Whether `have` is a value of `dest` the recipe takes as declared
    under `realization` beside its own: a mean-field route the realization
    may stand on (`SCF_ROUTES_OF_REALIZATION`)."""
    return (dest == 'scf' and have is not None
            and have in SCF_ROUTES_OF_REALIZATION[realization or 'isdf'])


class RecipeRefused(ValueError):
    """A choice given with another value than the recipe the run is under."""


def beyond_single_points(stages):
    """Whether `stages` hold a stage outside SINGLE_POINT_STAGES."""
    return not set(stages) <= set(SINGLE_POINT_STAGES)


def recipe_for(named, stages):
    """The recipe a run of `stages` takes: the one it names, else 'walk'
    where a stage lies beyond the single points (`beyond_single_points`),
    else None (no recipe)."""
    if named is not None:
        return named
    return WALK_DEFAULT if beyond_single_points(stages) else None


def option_name(dest, value):
    """The command-line spelling of `dest` set to `value`."""
    if value is False and dest == 'qp_hamiltonian':
        return '--no-qp-hamiltonian'
    return '--' + dest.replace('_', '-')


def _same(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(float(x) == float(y)
                                        for x, y in zip(a, b))
    return a == b


def _shown(value):
    if isinstance(value, (list, tuple)):
        return ' '.join(f'{float(v):g}' for v in value)
    return str(value)


def _spelled(recipe, realization=None):
    out = []
    for dest, value, _ in recipe.options:
        value = wanted(dest, value, realization)
        if value is None or value is False:
            continue
        if dest == 'scf':
            value = '|'.join(SCF_ROUTES_OF_REALIZATION[realization or 'isdf'])
        out.append(option_name(dest, value) if value is True
                   else f'{option_name(dest, value)} {_shown(value)}')
    return ', '.join(out)


def apply_recipe(args, name, defaults, given=None):
    """`args` (an argparse namespace) with recipe `name` filled in, as a new
    namespace; `args` itself for None or 'none'.

    defaults: {dest: the parser's default}. given: the dests the command line
    set (None where unknown: an option then counts as given where its value
    is not the default). An option of the recipe that was given, or holds
    another value than its default, with a value other than the recipe's is
    refused (SystemExit), the refusal naming it. A mean-field route the
    realization may stand on (`declared_choice`) is kept as given."""
    if name is None or name == NO_RECIPE:
        return args
    recipe = RECIPES[name]
    out = argparse.Namespace(**vars(args))
    clash = []
    realization = getattr(args, 'realization', None)
    for dest, want, _ in recipe.options:
        want = wanted(dest, want, realization)
        have = getattr(args, dest, None)
        if _same(have, want) or declared_choice(dest, have, realization):
            continue
        set_here = (dest in given if given is not None
                    else not _same(have, defaults.get(dest)))
        if set_here or not _same(have, defaults.get(dest)):
            clash.append(option_name(dest, have) if isinstance(have, bool)
                         else f'{option_name(dest, have)} {_shown(have)}')
        setattr(out, dest, want)
    if clash:
        raise SystemExit(f'--recipe {name} fixes ' + ', '.join(clash)
                         + f': the recipe sets {_spelled(recipe, realization)}; '
                         f'drop the '
                         f'conflicting option, or opt out with --recipe '
                         f'{NO_RECIPE}')
    return out


def _numerics_default(section, name):
    return getattr(SECTIONS[section](), name)


def resolved_declaration(declaration, stages):
    """`declaration` as a run of `stages` takes it (`stages.run_tadf`): with
    the recipe it names, or 'walk' where it names none and a stage walks an
    excited state or reads a walk's store (`recipe_for`), filled in; as it
    is under 'none' or no recipe. The one resolver a driver calls.

    A numerics choice at its `Numerics` default takes the recipe's value; any
    other value than the recipe's is refused (`RecipeRefused`), naming the
    field (a mean-field route the realization may stand on is kept,
    `declared_choice`), as are the quasiparticle set and the refreeze policy, which a
    declaration always states. The result names the recipe it took."""
    name = recipe_for(getattr(declaration, 'recipe', None), stages)
    if name is None or name == NO_RECIPE:
        return declaration
    recipe = RECIPES[name]
    numerics = declaration.numerics
    change, clash = {}, []
    realization = getattr(declaration, 'realization', 'isdf')
    for dest, want, field in recipe.options:
        want = wanted(dest, want, realization)
        if field is None:
            continue
        head, *rest = field.split('.')
        if head == 'numerics':
            section, key = rest
            have = getattr(getattr(numerics, section), key)
            if _same(have, want) or declared_choice(dest, have, realization):
                continue
            if _same(have, _numerics_default(section, key)):
                change.setdefault(section, {})[key] = want
                continue
        elif head == 'qp_states':
            have = declaration.qp_states.kind
            if have == want:
                continue
        else:
            have = getattr(declaration.policies, rest[0])
            if _same(have, want):
                continue
        clash.append(f'{field}={have!r}')
    if clash:
        raise RecipeRefused(
            f'the {name!r} recipe, which every walk takes unless it names '
            f'another, fixes {", ".join(clash)}: give the recipe\'s value, or '
            f'declare recipe={NO_RECIPE!r}')
    if change:
        numerics = numerics.derive(f'the {name!r} recipe of the walk',
                                   **change)
    return replace(declaration, numerics=numerics, recipe=name)
