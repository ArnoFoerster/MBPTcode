"""The command line of a TADF run: arguments into one `Declaration`, then
`run_tadf`. Nothing else happens here.

    python -m src.photophysics --system formaldehyde \\
        --atom 'C 0 0 -0.5296; O 0 0 0.6742; H 0 0.9429 -1.1123; H 0 -0.9429 -1.1123' \\
        --basis cc-pvdz --environment gas --grid-accuracy G1 --scf-grid GH \\
        --temperature 300 --lambda-env 0.05 \\
        --nudge 0.02 --no-far-start --refreeze 1 --saddle-check 0 --df-check 0 \\
        --hessian analytic-df --relaxed-solvation equilibrium --span full \\
        --manifold-gaps stacked --ground dft --out tadf

    srun --mpi=pmi2 -n 8 python -m src.photophysics --xyz dmabn.xyz ... --distribute

The physics policies (--temperature, --lambda-env, --nudge, --far-start or
--no-far-start, --refreeze, --saddle-check, --df-check, --hessian,
--relaxed-solvation, --span, --manifold-gaps) have NO default: the run is refused until each is
given. The numerical settings default to the production chain's
(`production_numerics`), and the help names each default.

The factors are the AO-product fit, which keeps the diffuse AO products of an
augmented basis, on points pivoted from the parent grid of the
--grid-accuracy level (required: no ISDF grid is a default), --pivot-points
of them (omitted, the default count), fitted by rows over the ranks; the
Duchemin-Blase set on the tabulated grid is --isdf-test-set duchemin_blase.
A density-fitted --realization reads no ISDF grid: these three options are
ignored there with a note.
On augmented bases the mean field is best density-fitted (--scf df, J and K
on <basis>-jkfit):

    srun --mpi=pmi2 -n 8 python -m src.photophysics --xyz emitter.xyz \\
        --basis aug-cc-pvdz --environment toluene ... --tda --scf df \\
        --grid-accuracy G3 --pivot-points 9000 \\
        --scf-grad-tol 1e-9 --out tadf --distribute

A basis can differ by element or by atom: --basis names the set of every
atom, --basis-for EL=NAME another for an element and atoms=I-J:NAME another
for atoms counted from 1 (repeatable; an atom range wins over its element).
Each atom's -jkfit and -ri sets and its grid follow its own basis, and a
--grid-accuracy level is used where every named basis gives it the same
counts (aug-cc-pVDZ and cc-pVDZ do at G1-G3):

    python -m src.photophysics --xyz emitter.xyz --basis aug-cc-pvdz \\
        --basis-for H=cc-pvdz --environment gas ... --scf df --grid-accuracy G3
    python -m src.photophysics --xyz film.xyz --basis cc-pvdz \\
        --basis-for atoms=1-41:aug-cc-pvdz ... --scf df --grid-accuracy G3

In a continuum the run names how its states are solvated (--solvent-scheme,
required there, no default): 'scheme-a', the solvated BSE of Duchemin et
al.; 'scheme-b-eq' or 'scheme-b-noneq' (each also '-bare', without the
singlets' linear response), every state self-consistent with its
own relaxed density in the state-specific loop, the excited minima's
energies in their own equilibrium or in S0's slow charges (`stages` module
docstring), whose loops converge to --loop-tol-q / --loop-tol-energy; or
'one-shot-ss', S0 in its loop and an excited state solved once in S0's
charges with the reaction field of its density added (stages s0, s1, t1). A
scheme-B run of the AO-product route:

    srun --mpi=pmi2 -n 8 python -m src.photophysics --xyz emitter.xyz \\
        --basis aug-cc-pvdz --environment toluene --solvent-scheme scheme-b-eq \\
        --relaxed-solvation equilibrium --df-check 0 --no-far-start ... \\
        --tda --qp-states admitted --scf df --grid-accuracy G3 \\
        --isdf-test-set ao_products --pivot-points 5000 \\
        --scf-conv-tol 1e-10 --scf-grad-tol 1e-9 \\
        --hessian external --hessian-file s0.hess --out tadf --distribute

The vertical energies alone may take the analytic continuation instead of
the pole model (--residues pade): the Pade continuation of the space-time
self-energy, with no residues and no adjoint, on a set declared by kind and
without the quasiparticle Hamiltonian, in the gas phase or scheme A, on the
stages s0, hess and vert. Its record holds the energies, oscillator strengths
and spin-orbit table and no derivative coupling; every walk, the rates and
scheme B are refused. With --r0 input R0 is the input geometry as it is (a film
frame), recorded by the s0 stage with no SCF:

    srun --mpi=pmi2 -n 32 python -m src.photophysics --xyz film.xyz \\
        --basis cc-pvdz --basis-for atoms=1-41:aug-cc-pvdz --environment gas \\
        ... --residues pade --qp-states admitted --scf isdf --scf-grid G3 \\
        --scf-pivot-points 60000 --grid-accuracy G3 --pivot-points 60000 \\
        --r0 input --stages vert --out tadf --distribute

A named recipe fixes a set of choices whole (`recipes`). A run whose stages
go beyond the single points s0 and vert (a walk, or hess, rate or vib on
a walk's store) takes the walk recipe unless it names
another: the ISDF-K mean field on the production XC grid, the pole model on
the admitted set, the quasiparticle Hamiltonian with switched pairs, the
outside curve, members the pole condition no longer admits moved to that
curve instead of the explicit residues (--qp-beyond-reach outside), and
refreeze 1 (so --refreeze may be left out). An option it fixes, given with
another value, is refused by name; --recipe none opts out (a reference or
benchmark walk, every option as given):

    srun --mpi=pmi2 -n 4 python -m src.photophysics --xyz emitter.xyz \\
        --basis aug-cc-pvdz --environment toluene \\
        --solvent-scheme scheme-b-eq --tda --scf-grid G3 --grid-accuracy G3 \\
        ... --out tadf --distribute

--hessian analytic is the second derivative of the declared ground state
itself, on the surface R0 was relaxed on (gas phase or a scheme-B solvent; an
LDA, GGA or hybrid reference). With it the stages hess_s1 and hess_t1, taken only
where named, add the same for S1 and T1 at their minima, and the TADF table
carries the rates on their Duschinsky baths beside its own:

    python -m src.photophysics ... --hessian analytic \\
        --stages hess,hess_s1,hess_t1,rate --out tadf

The S0 Hessian may come from elsewhere (--hessian external): an ORCA .hess
file at R0, the geometry the s0 stage writes to s0.xyz; another geometry is
refused.

The thread environment (--threads) is set before this module is imported
(`launch`, from `__main__` and the launcher): numpy sizes its pools at
import.
"""
import argparse
import pathlib
import sys

from src.Base.numerics.constants import (HESSIAN_SCF_GRAD_TOL,
                                         ISDF_TEST_SETS, LOOP_FORCE_FRACTION,
                                         LOOP_SOLVER_TOL_FRACTION,
                                         PHOTOPHYSICS_LOOP_TOL_ENERGY,
                                         PHOTOPHYSICS_LOOP_TOL_Q, QP_OFFDIAGONAL_CUT,
                                         SCF_OPTIMIZATION_CONV_TOL,
                                         SCF_OPTIMIZATION_GRAD_TOL, TADF_ALLOCATION_MB,
                                         TADF_N_STATES,
                                         QP_BEYOND_REACH_MODES,
                                         TADF_NROOTS,
                                         TADF_OUTSIDE_SCISSOR,
                                         TADF_REFERENCE,
                                         TADF_THREADS, UISC_BLOCKS, UISC_DQ,
                                         UISC_LAMBDA_SAMANTA_EV, UISC_N_MODES)
from src.Base.basis.basis_map import molecule_basis, parse_basis_for
from src.Base.declaration import QPStates
from src.Base.numerics.numerics import QP_SCHEME_D, Numerics, qp_scheme_name
from src.Base.utils.parallel.memory import allocation_max_memory_mb
from src.Base.utils.parallel.mpi_grid import distributed, grid_comm
from src.environments.solvent_vocabulary import GAS, SCHEME_B, SOLVENT_SCHEMES
from src.photophysics.declaration import (ENGINES, GROUND_DEFAULT, GROUNDS,
                                          HESSIAN_ROUTES, RELAXED_SOLVATION,
                                          PROPERTY_SETS, R0_ROUTES, RESIDUES,
                                          SCF_FINISH, T1_STARTS,
                                          SCF_ROUTES,
                                          Declaration,
                                          ExternalHessian, FarStart, RestartRecord, Policies,
                                          System, TadfModel, TdaMinimum,
                                          UiscModel)
from src.photophysics.recipes import (REALIZATIONS, RECIPES, WALK_DEFAULT,
                                      apply_recipe,
                                      recipe_for)
from src.photophysics.stages import run_tadf, stages_of
from src.photophysics.rates import MANIFOLD_GAP_RULES
from src.photophysics.records import log
from src.photophysics.store import Store
from src.gradients.gwbse.state_model import parse_transition

#: The --span word for the full basis; any other value is a declared cut.
SPAN_FULL = 'full'


# ------------------------------------------------------------- arguments
class Parser(argparse.ArgumentParser):
    """An argument parser whose namespace also says which options the
    command line gave (`given`, a set of dests), so a recipe can tell an
    option asked for from one left at its default (`recipes.apply_recipe`)."""

    def parse_known_args(self, args=None, namespace=None):
        ns, rest = super().parse_known_args(args, namespace)
        ns.given = self._given(sys.argv[1:] if args is None else list(args))
        # --refreeze is a policy with no default, unless the recipe sets it
        if (getattr(ns, 'refreeze', 0) is None
                and recipe_of(ns) != WALK_DEFAULT):
            self.error('the following arguments are required: --refreeze')
        return ns, rest

    def _given(self, argv):
        held = [(a, a.default, a.required) for a in self._actions]
        groups = [(g, g.required) for g in self._mutually_exclusive_groups]
        try:
            for a in self._actions:
                a.default, a.required = argparse.SUPPRESS, False
            for g, _ in groups:
                g.required = False
            got, _ = argparse.ArgumentParser.parse_known_args(
                self, argv, argparse.Namespace())
        finally:
            for a, default, required in held:
                a.default, a.required = default, required
            for g, required in groups:
                g.required = required
        return set(vars(got))

    def defaults(self):
        """{dest: default} of every option."""
        return {a.dest: a.default for a in self._actions}


def parser():
    """The command line's arguments."""
    ap = Parser(
        prog='python -m src.photophysics', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--recipe', default=None, choices=tuple(RECIPES),
                    help="a named set of choices the run takes whole "
                         "(`recipes`): 'walk' is ISDF-K on the production XC "
                         "grid, residues sop, the admitted set, the "
                         "quasiparticle Hamiltonian with switched pairs, the "
                         "outside curve, members beyond the pole condition "
                         "to that curve, refreeze 1; an option given with "
                         "another value is refused. Omitted: 'walk' when a "
                         "stage lies beyond s0 and vert, else none; "
                         "'none' opts out (every option as given)")
    add_system(ap)
    add_policies(ap)
    add_physics(ap)
    add_numerics(ap)
    add_launch(ap)
    return ap


def add_system(ap):
    """The molecule, its basis and its environment."""
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument('--atom', help='pyscf atom string, Angstrom')
    where.add_argument('--xyz', metavar='PATH', help='an xyz file, Angstrom')
    ap.add_argument('--system', default=None,
                    help='the run\'s name (its store directory); omitted is '
                         'the xyz file\'s stem')
    add_basis_options(ap)
    add_environment_option(ap)
    ap.add_argument('--solvent-scheme', default=None,
                    choices=tuple(s for s in SOLVENT_SCHEMES if s != GAS),
                    help='in a continuum, required: how every state stands '
                         "in it ('scheme-a', 'scheme-b-eq' or "
                         "'scheme-b-noneq', each also '-bare', or "
                         "'one-shot-ss', stages s0, s1 and t1 alone); the gas "
                         "phase takes none")


def add_policies(ap):
    """The physics policies: required, no default."""
    pol = ap.add_argument_group('physics policies (required)')
    pol.add_argument('--temperature', type=float, required=True, help='K')
    pol.add_argument('--lambda-env', type=float, required=True,
                     help='eV of reorganization of the surroundings')
    pol.add_argument('--nudge', type=float, required=True,
                     help='Bohr, the seeded symmetry-breaking start of every '
                          'excited walk; 0 hands each walk the evaluation at '
                          'its start (START_NUDGE_BOHR is the production '
                          'value)')
    far = pol.add_mutually_exclusive_group(required=True)
    far.add_argument('--far-start', metavar='XYZ',
                     help='start the S1 walk at this geometry, on a chain '
                          'built there')
    ap.add_argument('--restart-from', metavar='PROGRESS_JSON[@HASH]',
                    default=None,
                    help="restart one walk from another store's "
                         "'<stage>_progress.json' (s0, s1 or t1, read off the "
                         'name): its last accepted geometry and optimizer '
                         'Hessian, not nudged, on a surface built there; '
                         "this store's own progress of that walk wins. With "
                         "'@HASH' (a geometry hash prefix, at least 12 "
                         "characters): the recorded step of that walk "
                         "('<stage>_trajectory') whose geometry it names, on "
                         'the guess Hessian unless it is the last step')
    far.add_argument('--no-far-start', action='store_true',
                     help='the S1 walk starts at R0')
    pol.add_argument('--tda-t1-minimum', metavar='XYZ', default=None,
                     help='scheme-b-* on the full BSE (no --tda), only there: '
                          'the T1 minimum of the Tamm-Dancoff run '
                          '(its t1.xyz), where the T1 single point is taken '
                          'when the full kernel\'s triplet walk stops at the '
                          'instability')
    # required too, unless the walk recipe sets it (`parser`)
    pol.add_argument('--refreeze', type=int, choices=(0, 1), default=None,
                     help='rebuild the frozen conventions at each excited '
                          'minimum and walk again while the drift exceeds '
                          'REFREEZE_TOL_MEV')
    add_saddle_check_option(pol)
    pol.add_argument('--df-check', type=int, choices=(0, 1), required=True)
    pol.add_argument('--hessian', choices=HESSIAN_ROUTES, required=True)
    pol.add_argument('--hessian-file', metavar='HESS', default=None,
                     help='with --hessian external: the ORCA .hess file of '
                          'the S0 Hessian at R0')
    pol.add_argument('--relaxed-solvation', required=True,
                     choices=RELAXED_SOLVATION)
    pol.add_argument('--span', required=True, type=span_option,
                     help="'full': every SCF in the full basis, and a "
                          'molecule whose orbital densities the factors miss '
                          'is refused (run it on the DF route); a number '
                          'between 0 and 1: every SCF in the canonical span '
                          'above that overlap eigenvalue (a declared cut, '
                          'never chosen by refusal)')
    pol.add_argument('--manifold-gaps', required=True,
                     choices=MANIFOLD_GAP_RULES,
                     help="the rate table's state manifold: 'stacked', each "
                          "state at its spin's adiabatic energy plus its "
                          "vertical splitting; 'adiabatic', each state at its "
                          'own minimum (S1 and T1 here)')
    ap.add_argument('--r0', default='walk', choices=R0_ROUTES,
                    help="where R0 comes from: 'walk' relaxes the ground "
                         "state (the s0 stage), 'input' takes the input "
                         'geometry as it is (a film or trajectory frame); '
                         'the s0 stage then only records it')
    ap.add_argument('--s0-saddle-check', action='store_true',
                    help='the Hessian of the ground state at the minimum the '
                         's0 stage reaches (6N forces), and a saddle left '
                         'along its negative mode, before any stage is built '
                         "on it; not with --r0 input")
    ap.add_argument('--t1-start', default=None,
                    choices=[t for t in T1_STARTS if t != 'far'],
                    help="where the T1 walk starts: 's1' the S1 minimum on "
                         "the S1 walk's Hessian (run s1 first; the "
                         "default), 'r0' R0, nudged as the S1 walk is, with "
                         'no S1 walk')
    ap.add_argument('--t1-far-start', metavar='XYZ', default=None,
                    help='start the T1 walk at this geometry, on a chain '
                         'built there (under scheme B a loop surface '
                         'there), nudged, with no S1 walk; not with '
                         '--t1-start')
    ap.add_argument('--vert-derivatives', action='store_true',
                    help="the vertical stage also computes R0's spin-orbit "
                         'table and derivatives (spin-orbit derivatives, '
                         'derivative couplings), which no rate reads; for '
                         'diagnostics')
    ap.add_argument('--point-states', default=None, metavar='S0,S1,T1',
                    help='the states the point stage evaluates (--stages '
                         'point: energy-only scheme-B equilibrium loops at '
                         "R0, the input geometry under --r0 input); "
                         'omitted is all three')
    ap.add_argument('--span-kept', type=int, default=None, metavar='N',
                    help='keep N overlap eigenvectors under the span cut in '
                         'every SCF, in place of the count at the input '
                         "geometry: the count the partner run's stamp "
                         "records ('span' 'n_kept'), so an S0 walk and its "
                         'excited partner started from different geometries '
                         'stand in one span')
    ap.add_argument('--hold-point-group', action='store_true',
                    help='hold every excited walk in the point group of its '
                         'start: symmetric nudge and force, so the state '
                         'keeps its irrep (for a minimum that keeps the '
                         'group; refused with --saddle-check 1)')
    ap.add_argument('--properties', default='all', choices=PROPERTY_SETS,
                    help="what the vertical stage and the walks' minima "
                         "compute besides the energies: 'all' (every "
                         "property a rate reads) or 'energies' (the "
                         'energies, oscillator strengths and transition '
                         'dipoles; no spin-orbit table, no coupling; only '
                         'the stages s0, hess, vert, s1 and t1)')


def add_physics(ap):
    """The physics with production values: the functional, the kernel, the
    states, the quasiparticle set and the rate model."""
    ap.add_argument('--reference', default=TADF_REFERENCE,
                    help=f'the Kohn-Sham functional (default {TADF_REFERENCE})')
    ap.add_argument('--tda', action='store_true',
                    help='the Tamm-Dancoff kernel (default full BSE)')
    ap.add_argument('--singlet', type=int, default=1)
    ap.add_argument('--singlet-transition', action='append', default=None,
                    help="the scheme-B singlet chosen by its character: the root "
                         "whose amplitudes overlap HOMO-k -> LUMO+l most at its "
                         "first evaluation, written 'H-k:L+l' (optionally '*w'; "
                         'repeat or join with commas for a weighted sum, e.g. '
                         "'H:L,H-1:L' for a charge-transfer state over a "
                         'near-degenerate donor pair); refused below '
                         'ROOT_FOLLOW_WEIGHT_MIN; replaces --singlet')
    ap.add_argument('--triplet', type=int, default=1)
    ap.add_argument('--n-states', type=int, default=TADF_N_STATES)
    ap.add_argument('--ground', default=GROUND_DEFAULT, choices=GROUNDS,
                    help="E_0: E_KS ('dft') or E_HF + E_c^dRPA ('rpa'), the "
                         "energy the s0 stage relaxes and the excited states "
                         f"sit on (default {GROUND_DEFAULT!r})")
    ap.add_argument('--qp-states', default='adaptive',
                    choices=('admitted', 'frontier', 'valence', 'all',
                             'adaptive'))
    ap.add_argument('--qp-tol-mev', type=float, default=None,
                    help='the adaptive set\'s budget; omitted is '
                         'ADAPTIVE_QP_TOL_MEV')
    ap.add_argument('--residues', default='sop', choices=RESIDUES,
                    help='how Sigma reaches the real axis: the pole model, '
                         'the explicit residues, or the analytic (Pade) '
                         'continuation, which has no adjoint and serves the '
                         'stages s0, hess and vert alone; or not at all: '
                         'linearized (and static) build the whole '
                         'quasiparticle Hamiltonian from the self-energy at '
                         'zero imaginary frequency, with (without) its '
                         'slope there, and take --recipe none and '
                         '--no-qp-hamiltonian')
    ap.add_argument('--rate-model', default='tadf', choices=('tadf', 'uisc'))
    ap.add_argument('--uisc-modes', type=int, default=UISC_N_MODES)
    ap.add_argument('--uisc-dq', type=float, default=UISC_DQ)
    ap.add_argument('--uisc-blocks', type=int, nargs=2, default=UISC_BLOCKS,
                    metavar=('S', 'T'))


def add_numerics(ap):
    """The numerics, at the production chain's values."""
    num = ap.add_argument_group('numerics (production defaults)')
    num.add_argument('--scf', default='isdf', choices=SCF_ROUTES)
    num.add_argument('--realization', default='isdf', choices=REALIZATIONS,
                     help='how the excited-state surface is realized: isdf '
                          '(default) the separable chain on an ISDF-K mean '
                          'field; df the density-fitted factor on a '
                          'density-fitted mean field, chi0 summed in '
                          'frequency (refused, see its message); df_tau the '
                          'density-fitted factor with '
                          'chi0 on the separable chain\'s imaginary-time '
                          'grid, which exists to benchmark ISDF against '
                          'density fitting. The walk recipe sets --scf from '
                          'it: isdf under isdf, which also stands on a '
                          'density-fitted mean field where --scf df is given '
                          '(the factors stay ISDF); df under a density-fitted '
                          'realization, which is gas-phase')
    num.add_argument('--scf-grid', default=None,
                     help='the ISDF-K mean field\'s grid level; required '
                          'with --scf isdf (no ISDF grid is a default)')
    # required by the separable chain alone (`separable_numerics_of`)
    add_factor_options(num, required=False)
    num.add_argument('--scf-isdf-test-set', default=None,
                     choices=ISDF_TEST_SETS,
                     help='the ISDF-K mean field\'s own fit, apart from the '
                          'factors\': omitted is the --scf-grid level\'s '
                          'tabulated fit')
    num.add_argument('--scf-pivot-points', type=int, default=None,
                     help='the ISDF-K mean field\'s AO-product points pivoted '
                          'from the --scf-grid level\'s parent. Given alone, '
                          'it SWITCHES the mean field from its default, the '
                          '--scf-grid level\'s tabulated Duchemin-Blase '
                          'grid, to the pivoted ao_products fit (it means '
                          '--scf-isdf-test-set ao_products), which converges '
                          'to other energies; the header and the records '
                          'name the fit that ran. Omitted, the tabulated '
                          'fit')
    num.add_argument('--scf-pivot-points-per-atom', type=int, default=None,
                     help='the per-atom count of the ISDF-K mean field\'s '
                          'default pivot count, in place of '
                          'ISDF_PIVOT_POINTS_PER_ATOM (400); 200 halves '
                          'the points (pivot-tie noise of a few meV), with '
                          'the same fraction term, level floors and growth. '
                          'Given alone it SWITCHES the mean field from its '
                          'default, the --scf-grid level\'s tabulated '
                          'Duchemin-Blase grid, to the pivoted ao_products '
                          'fit (it means --scf-isdf-test-set ao_products), '
                          'which converges to other energies; the header '
                          'and the records name the fit that ran. Refused '
                          'beside --scf-pivot-points and --scf df')
    num.add_argument('--hessian-grid', default=None,
                     help='the numerical Hessian\'s grid level; required '
                          'with --hessian numerical (no ISDF grid is a '
                          'default)')
    num.add_argument('--nroots', type=int, default=TADF_NROOTS)
    num.add_argument('--track', default='overlap',
                     choices=('overlap', 'anchor', 'index'),
                     help='how a walk follows its excited state: by overlap '
                          'with the last accepted step (overlap), with the '
                          'state it started on (anchor), or by root index')
    num.add_argument('--qp-hamiltonian', action=argparse.BooleanOptionalAction,
                     default=None,
                     help='solve the quasiparticle set\'s near-degenerate '
                          'groups as one Hamiltonian; omitted is on, in the '
                          'gas phase and in every medium (the scheme A_sw, '
                          'with the switched pairs); --no-qp-hamiltonian is '
                          'the diagonal scheme D (no groups and no switched '
                          'pairs)')
    num.add_argument('--qp-offdiagonal', type=float, default=None,
                     nargs='?', const=QP_OFFDIAGONAL_CUT, metavar='HA',
                     help='couple every two orbitals on one side of the gap '
                          'with |eps - mu| below HA (alone: the 20 eV cut, '
                          'past which fitted poles miss the elements) by '
                          'the off-diagonal '
                          'self-energy at their own roots, or at their '
                          'scissored energies outside the quasiparticle set '
                          '(residues sop only); omitted is diagonal')
    num.add_argument('--qp-switch', type=float, nargs=2, default=None,
                     metavar=('DELTA1', 'DELTA2'),
                     help='couple every two units of the quasiparticle '
                          'Hamiltonian on one side of the gap (a group, or '
                          'a lone orbital on the pole model) by the '
                          'off-diagonal self-energy at their own roots, '
                          'scaled by a switch of their quasiparticle gap: '
                          'whole below DELTA1, none above DELTA2 (Ha); '
                          'omitted is QP_SWITCH (the scheme A_sw), which '
                          'residues sop alone carry: --residues explicit or '
                          'laplace, and --qp-offdiagonal, take '
                          '--no-qp-switch')
    num.add_argument('--no-qp-switch', action='store_true',
                     help='no switched pairs (the groups alone)')
    num.add_argument('--qp-offdiagonal-eta', type=float, default=None,
                     metavar='HA',
                     help='the broadening of those elements; omitted is '
                          'QP_OFFDIAGONAL_ETA (0.1 eV)')
    num.add_argument('--qp-continued-points', type=int, default=None,
                     metavar='N',
                     help='the scheme A_sw, the diagonal one '
                          '(--no-qp-hamiltonian) or the off-diagonal window '
                          '(--qp-offdiagonal), with its self-energy '
                          'continued from N points of the imaginary axis in '
                          'place of the pole model. A root of '
                          'pole strength up to 2 is accepted, each above 1 '
                          'flagged z_outside. In a solvent the window is '
                          'refused, the other two run')
    num.add_argument('--qp-exact-poles', action='store_true',
                     help='the same schemes with their self-energy on every '
                          'pole of the direct RPA: the reference for the '
                          'explicit set on small molecules, density-fitted '
                          'factors in the gas phase (--realization df_tau)')
    num.add_argument('--outside-scissor', default=TADF_OUTSIDE_SCISSOR)
    num.add_argument('--qp-curve-core', type=curve_core_arg, default=None,
                     metavar='HA',
                     help='with --outside-scissor curve, an orbital below this '
                          'energy (Ha) is a core level and no knot of the '
                          'outside curve; omitted is OUTSIDE_CURVE_CORE_HA '
                          "(-2 Ha) with the curve; 'none' keeps every probe "
                          'a knot')
    num.add_argument('--qp-beyond-reach', default=None,
                     choices=QP_BEYOND_REACH_MODES,
                     help='where a member of the quasiparticle set the pole '
                          "condition does not admit at a fresh reference goes: "
                          "'explicit' (the explicit residues, the default) or "
                          "'outside' (the outside scissor, never the real "
                          'axis)')
    num.add_argument('--bse-conv-tol', type=float, default=None,
                     help='omitted is BSE_DAVIDSON_CONV_TOL')
    num.add_argument('--no-probe', action='store_true')
    add_xc_grid_option(num)
    num.add_argument('--scf-conv-tol', type=float, default=None,
                     help='omitted is SCF_OPTIMIZATION_CONV_TOL')
    num.add_argument('--scf-grad-tol', type=float, default=None,
                     help='omitted is SCF_OPTIMIZATION_GRAD_TOL')
    num.add_argument('--no-scf-warm-start', action='store_true')
    num.add_argument('--scf-finish', default='diis', choices=SCF_FINISH)
    num.add_argument('--engine', default='auto', choices=ENGINES)
    add_loop_options(num)


def add_launch(ap):
    """The launch: stages, ranks, threads, memory and the store."""
    ap.add_argument('--stages', default=None,
                    help='comma-separated; omitted is every stage of the '
                         'rate model (vib under uisc only)')
    ap.add_argument('--distribute', action='store_true')
    ap.add_argument('--threads', type=int, default=TADF_THREADS,
                    help='per rank, set before numpy loads (`launch`)')
    ap.add_argument('--max-memory', type=int, default=None,
                    help=f'MB; omitted is the allocation, else '
                         f'{TADF_ALLOCATION_MB}')
    ap.add_argument('--out', required=True, help='the store\'s root')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--fresh-conventions-on-resume', action='store_true',
                    help='resume a scheme-B walk whose checkpoint keeps no '
                         'surface record (written before scheme-B surfaces kept '
                         'one) on conventions frozen afresh where it resumes; '
                         'flagged walk_resumed_on_fresh_conventions. Without it '
                         'such a resume is refused')


# ------------------------------------------------------- groups of options
# --basis, --basis-for, --environment, --saddle-check and the loop's options
# have one name, one type and one meaning on two command lines: this one and
# the solvated driver's (`solvated`). An option the declaration requires has
# no default; `ap` is a parser or one of its groups.
def add_basis_options(ap):
    """--basis (required) and --basis-for."""
    ap.add_argument('--basis', required=True,
                    help='the orbital basis of every atom --basis-for does '
                         'not name')
    ap.add_argument('--basis-for', action='append', default=None,
                    metavar='EL=NAME',
                    help='another basis for one element (H=cc-pvdz) or for '
                         'atoms counted from 1 (atoms=1-41:aug-cc-pvdz, over '
                         'the element\'s), repeatable; each atom\'s auxiliary '
                         'sets (-jkfit, -ri) follow its own basis')


def add_environment_option(ap):
    """--environment (required): the gas phase or a continuum."""
    ap.add_argument('--environment', required=True,
                    help="'gas', a solvent of pyscf's SMD table, "
                         "'eps=EPS_S,n2=N2[,label=NAME]' or 'N2:EPS_STATIC', "
                         "each optionally ',cavity=NAME' (src.environments.medium)")


def environment_of(args):
    """--environment as a run reads it: GAS for the gas phase ('gas', 'none'
    or empty), else the continuum's name."""
    return (GAS if args.environment.lower() in ('', 'none', GAS)
            else args.environment)


def add_factor_options(ap, required=True):
    """The GW-BSE factors' fit: --grid-accuracy (no ISDF grid is a default:
    `required`, else refused where the run needs it), --isdf-test-set,
    --pivot-points."""
    ap.add_argument('--grid-accuracy', required=required, default=None,
                    help='the factors\' grid level (G1, G2, G3) or shell '
                         'counts; no ISDF grid is a default')
    ap.add_argument('--isdf-test-set', default=None, choices=ISDF_TEST_SETS,
                    help='the products the factors\' fit is trained on; '
                         'omitted is ao_products; duchemin_blase, the pair '
                         'set on the tabulated grid, by name')
    ap.add_argument('--pivot-points', type=int, default=None,
                    help='the AO-product fit\'s points pivoted from the '
                         '--grid-accuracy level\'s parent grid, refused '
                         'where its factors miss an orbital density; omitted '
                         'is ao_product_fit.pivot_count, grown where they '
                         'miss one')
    ap.add_argument('--pivot-points-per-atom', type=int, default=None,
                    help='the per-atom count of the factors\' default pivot '
                         'count, in place of ISDF_PIVOT_POINTS_PER_ATOM '
                         '(400); 200 halves the points (a cheaper fit, '
                         'pivot-tie noise of a few meV), with the same '
                         'fraction term, level floors and growth; refused '
                         'beside '
                         '--pivot-points and --isdf-test-set duchemin_blase')
    ap.add_argument('--pivot-threshold', type=float, default=None,
                    help='choose the number of the factors\' pivoted points '
                         'by a threshold in place of a count: the pivoted '
                         'Cholesky stops where the largest residual diagonal '
                         'falls below this fraction (in (0, 1)) of the '
                         'largest diagonal of the AO-product Gram matrix. A '
                         'walk decides the count at its reference geometry '
                         'and at each refreeze and keeps it between; the '
                         'orbital check and the growth of the count apply as '
                         'with a count, the named levels\' floors do not. '
                         'Refused beside --pivot-points, '
                         '--pivot-points-per-atom and --isdf-test-set '
                         'duchemin_blase'),


def add_xc_grid_option(ap):
    """--xc-grid: pyscf's XC grid level of a Kohn-Sham mean field."""
    ap.add_argument('--xc-grid', type=int, default=None,
                    help='pyscf\'s XC grid level of every Kohn-Sham mean '
                         'field; omitted is XC_GRID_LEVEL')


def add_saddle_check_option(ap):
    """--saddle-check, 0 or 1 with no default."""
    ap.add_argument('--saddle-check', type=int, choices=(0, 1), required=True,
                    help='the Hessian at each minimum, and a saddle left '
                         'along its negative mode')


def add_loop_options(ap, energy_only=True):
    """The state-specific loop's tolerances and starts: --loop-tol-q,
    --loop-tol-energy, --loop-tolerance and --loop-starts, and with
    `energy_only` the choices of a run whose stages take energies alone,
    --loop-density and --loop-qp-branch; each omitted for the run's
    default."""
    ap.add_argument('--loop-tol-q', type=float, default=None,
                    help='the loop\'s largest charge change (e) at '
                         'convergence; omitted is PHOTOPHYSICS_LOOP_TOL_Q')
    ap.add_argument('--loop-tol-energy', type=float, default=None,
                    help='the loop\'s change of G (Ha) at convergence; '
                         'omitted is PHOTOPHYSICS_LOOP_TOL_ENERGY (the TADF '
                         'run: the larger of it and the SCF\'s conv_tol, '
                         'where G settles no further)')
    ap.add_argument('--loop-tolerance', default=None,
                    choices=('fixed', 'gradient-tied'),
                    help='every walk loop to the tolerances above (fixed, '
                         'the default), or stopped once its estimated force '
                         'error is LOOP_FORCE_FRACTION of the walk\'s '
                         'gradient (the first gradient of each surface and '
                         'the converged one at the tolerances above)')
    if energy_only:
        ap.add_argument('--loop-density', default=None,
                        choices=('relaxed', 'unrelaxed'),
                        help='the density an excited state\'s solvation loop '
                             'builds its charges on: relaxed dOmega/dh (the '
                             'default) or the unrelaxed amplitude density, for '
                             'energy-only stages (vert) alone; a walk\'s or '
                             'force\'s loop refuses it')
        ap.add_argument('--loop-qp-branch', default=None,
                        choices=('refit', 'carried'),
                        help='the quasiparticle roots of a chain an excited '
                             'state\'s solvation loop rebuilds at the same '
                             'nuclei: picked again by the largest pole '
                             'strength (refit, the default) or following the '
                             'roots the chain before kept (carried), for '
                             'energy-only stages (vert) alone; a walk\'s or '
                             'force\'s loop refuses it')
    ap.add_argument('--loop-starts', default=None, choices=('multi', 'single'),
                    help='a vertical\'s equilibrium loop in a solvent from '
                         'S0\'s charges and the other spin\'s equilibrium '
                         'charges there, the lowest G kept (multi, the '
                         'default), or from S0\'s alone (single)')


# ----------------------------------------------------------- declaration
def production_numerics(args):
    """The `Numerics` of the production chain with the command line's
    choices: the factors on --grid-accuracy fitted by rows and sliced (the
    AO-product fit on pivoted points, or the Duchemin-Blase set named by
    --isdf-test-set, `isdf_numerics_of`), the grid adjoint, the ISDF-K mean field
    on --scf-grid converged for a walk, the span cut --span declares
    (`span_cut_of`), and under scheme B the loop's tolerances
    (`loop_numerics_of`) with the BSE roots converged below its charge
    tolerance (`Numerics.solved_for_the_loop`; a --bse-conv-tol above that
    bar is refused)."""
    bse = {'nroots': args.nroots, 'adjoint': 'grid',
           'track': None if args.track == 'index' else args.track}
    if args.bse_conv_tol is not None:
        bse['conv_tol'] = args.bse_conv_tol
    if args.no_probe:
        bse['probe'] = False
    loop = loop_numerics_of(args)
    if loop and args.bse_conv_tol is not None:
        bar = LOOP_SOLVER_TOL_FRACTION * loop['solvent']['loop_tol_q']
        if args.bse_conv_tol > bar:
            raise SystemExit(f'--bse-conv-tol {args.bse_conv_tol:g} is above '
                             f'{bar:g}, LOOP_SOLVER_TOL_FRACTION of the loop\'s charge '
                             'tolerance: the loop could not converge its charges')
    numerics = Numerics(
        **separable_numerics_of(args),
        scf={'route': args.scf,
             'grid_level': None if args.scf == 'df' else scf_grid_of(args),
             'conv_tol': scf_conv_tol_of(args),
             'conv_tol_grad': (SCF_OPTIMIZATION_GRAD_TOL
                               if args.scf_grad_tol is None
                               else args.scf_grad_tol),
             **({} if args.xc_grid is None else {'xc_grid': args.xc_grid}),
             **scf_fit_of(args)},
        span={'cut': span_cut_of(args)},
        qp={'outside_scissor': args.outside_scissor,
            **({} if getattr(args, 'qp_beyond_reach', None) is None
               else {'beyond_reach': args.qp_beyond_reach}),
            **({} if getattr(args, 'qp_curve_core', None) is None
               else {'curve_core': args.qp_curve_core}),
            'residue_route': args.residues,
            'offdiagonal': args.qp_offdiagonal,
            **qp_scheme_of(args),
            **({} if args.qp_offdiagonal_eta is None
               else {'offdiagonal_eta': args.qp_offdiagonal_eta}),
            **({} if getattr(args, 'qp_continued_points', None) is None
               else {'continued_points': args.qp_continued_points}),
            **({'exact_poles': True}
               if getattr(args, 'qp_exact_poles', False) else {})},
        bse=bse, **loop)
    return numerics.solved_for_the_loop('bse') if loop else numerics


def qp_scheme_of(args):
    """{'hamiltonian', 'switch'} the flags name, the rest left at
    `QPNumerics`' defaults (the scheme A_sw): --no-qp-hamiltonian is the
    diagonal scheme D (QP_SCHEME_D), --no-qp-switch the groups alone,
    --qp-switch its own (Delta1, Delta2), and --qp-offdiagonal without
    --qp-switch the off-diagonal window, which couples its pairs whole and
    takes no switched pairs (named both, the chain refuses the two)."""
    if args.no_qp_switch and args.qp_switch is not None:
        raise SystemExit('--qp-switch with --no-qp-switch: take one')
    if args.qp_hamiltonian is False:
        if args.qp_switch is not None:
            raise SystemExit('--qp-switch with --no-qp-hamiltonian: the '
                             'switched pairs couple the quasiparticle '
                             'Hamiltonian\'s units; take one')
        return dict(QP_SCHEME_D)
    if args.no_qp_switch:
        return {'switch': None}
    if args.qp_switch is not None:
        return {'switch': tuple(args.qp_switch)}
    if args.qp_offdiagonal is not None:
        return {'switch': None}
    return {}


def scf_grid_of(args):
    """--scf-grid, the ISDF-K mean field's grid level, refused when omitted:
    no ISDF grid is a default."""
    if args.scf_grid is None:
        raise SystemExit(f'--scf {args.scf} builds the ISDF-K mean field on '
                         f'--scf-grid, which is required: no ISDF grid is a '
                         f'default')
    return args.scf_grid


def loop_numerics_of(args):
    """{'solvent': the loop's tolerances} under a scheme-b-* --solvent-scheme
    or one-shot-ss, whose S0 runs that loop
    (omitted: PHOTOPHYSICS_LOOP_TOL_Q, and the larger of
    PHOTOPHYSICS_LOOP_TOL_ENERGY and the SCF's conv_tol; a walk's loop tied
    to its gradient by --loop-tolerance gradient-tied; several starts unless
    --loop-starts single), else nothing:
    another scheme runs no loop, and a tolerance given to it is refused."""
    given = [o for o in ('loop_tol_q', 'loop_tol_energy', 'loop_tolerance',
                         'loop_starts', 'loop_density', 'loop_qp_branch')
             if getattr(args, o, None) is not None]
    if args.solvent_scheme not in SCHEME_B:
        if given:
            raise SystemExit(', '.join('--' + o.replace('_', '-')
                                       for o in given)
                             + ' set the loop of a scheme-b-* or one-shot-ss '
                             'solvent scheme')
        return {}
    return {'solvent': {
        'loop_tol_q': (PHOTOPHYSICS_LOOP_TOL_Q if args.loop_tol_q is None
                       else args.loop_tol_q),
        'loop_tol_energy': (max(PHOTOPHYSICS_LOOP_TOL_ENERGY, scf_conv_tol_of(args))
                            if args.loop_tol_energy is None
                            else args.loop_tol_energy),
        'loop_force_fraction': (LOOP_FORCE_FRACTION
                                if args.loop_tolerance == 'gradient-tied'
                                else None),
        'loop_multi_start': getattr(args, 'loop_starts', None) != 'single',
        'loop_density': getattr(args, 'loop_density', None) or 'relaxed',
        'loop_qp_branch': getattr(args, 'loop_qp_branch', None) or 'refit'}}


def scf_conv_tol_of(args):
    """The SCF's conv_tol: --scf-conv-tol, else SCF_OPTIMIZATION_CONV_TOL."""
    return (SCF_OPTIMIZATION_CONV_TOL if args.scf_conv_tol is None
            else args.scf_conv_tol)


def solvent_scheme_of(args, environment):
    """The solvent scheme: 'gas' in the gas phase (where --solvent-scheme is
    refused), --solvent-scheme in a continuum (where it is required)."""
    if environment == GAS:
        if args.solvent_scheme is not None:
            raise SystemExit('--solvent-scheme names how states stand in a '
                             'continuum; the gas phase takes none')
        return GAS
    if args.solvent_scheme is None:
        raise SystemExit(f'--environment {environment} needs --solvent-scheme '
                         f'(scheme-a, a scheme-b-* one or one-shot-ss)')
    return args.solvent_scheme


def scf_fit_of(args):
    """The ISDF-K mean field's own fit, --scf-isdf-test-set and
    --scf-pivot-points, refused beside --scf df; empty where neither is
    given (the --scf-grid level's tabulated fit)."""
    fit = {k: v for k, v in (
        ('test_set', args.scf_isdf_test_set),
        ('pivot_points', args.scf_pivot_points),
        ('pivot_points_per_atom', args.scf_pivot_points_per_atom))
        if v is not None}
    if fit and args.scf != 'isdf':
        raise SystemExit('--scf-isdf-test-set, --scf-pivot-points and '
                         '--scf-pivot-points-per-atom are the ISDF-K mean '
                         'field\'s fit; --scf df has none')
    if args.scf_pivot_points is not None \
            and args.scf_pivot_points_per_atom is not None:
        raise SystemExit('--scf-pivot-points is a total count and '
                         '--scf-pivot-points-per-atom the per-atom count of '
                         'the default rule: give one or the other')
    if args.scf_isdf_test_set == 'duchemin_blase' \
            and args.scf_pivot_points_per_atom is not None:
        raise SystemExit('--scf-pivot-points-per-atom counts the points of '
                         'the AO-product fit, not --scf-isdf-test-set '
                         'duchemin_blase')
    return fit


def separable_numerics_of(args):
    """The separable factors' fit and row layout (`isdf_numerics_of`, the
    rows sliced) under realization isdf, where --grid-accuracy is required;
    none under a density-fitted realization, whose factor reads no ISDF
    grid: --grid-accuracy, --isdf-test-set and --pivot-points are ignored
    there with a note, as --scf-grid is under --scf df."""
    if getattr(args, 'realization', 'isdf') == 'isdf':
        if args.grid_accuracy is None:
            raise SystemExit('the following arguments are required: '
                             '--grid-accuracy (no ISDF grid is a default)')
        return {'isdf': isdf_numerics_of(args), 'layout': {'sliced': True}}
    given = [opt for opt, value in (
        ('--grid-accuracy', args.grid_accuracy),
        ('--isdf-test-set', args.isdf_test_set),
        ('--pivot-points', args.pivot_points),
        ('--pivot-points-per-atom', args.pivot_points_per_atom),
        ('--pivot-threshold', args.pivot_threshold))
        if value is not None]
    if given:
        log(f'note: {", ".join(given)} ignored: realization '
            f'{args.realization!r} reads the density-fitted factor, no ISDF '
            'grid')
    return {}


def isdf_numerics_of(args):
    """The factors' fit, by rows over the ranks, on --grid-accuracy: the
    AO-product fit on --pivot-points points pivoted from that level's parent
    grid (omitted: `ao_product_fit.pivot_count`), or with --isdf-test-set
    duchemin_blase the Duchemin-Blase set on the level's grid as it is. A
    pivot count beside the Duchemin-Blase set is refused."""
    isdf = {'level': args.grid_accuracy, 'fit': 'rows'}
    if args.isdf_test_set == 'duchemin_blase':
        if args.pivot_points is not None:
            raise SystemExit('--pivot-points pivots the points of the '
                             'AO-product fit, not --isdf-test-set '
                             'duchemin_blase')
        if args.pivot_points_per_atom is not None:
            raise SystemExit('--pivot-points-per-atom counts the points of '
                             'the AO-product fit, not --isdf-test-set '
                             'duchemin_blase')
        if args.pivot_threshold is not None:
            raise SystemExit('--pivot-threshold selects the points of the '
                             'AO-product fit, not --isdf-test-set '
                             'duchemin_blase')
        return dict(isdf, test_set='duchemin_blase')
    if args.isdf_test_set is not None:
        isdf['test_set'] = args.isdf_test_set
    if args.pivot_points is not None:
        isdf['pivot_points'] = args.pivot_points
    if args.pivot_points_per_atom is not None:
        if args.pivot_points is not None:
            raise SystemExit('--pivot-points is a total count and '
                             '--pivot-points-per-atom the per-atom count of '
                             'the default rule: give one or the other')
        isdf['pivot_points_per_atom'] = args.pivot_points_per_atom
    if args.pivot_threshold is not None:
        if args.pivot_points is not None or args.pivot_points_per_atom is not None:
            raise SystemExit('--pivot-threshold chooses the count; '
                             '--pivot-points and --pivot-points-per-atom '
                             'give it: give one of the three')
        isdf['pivot_threshold'] = args.pivot_threshold
    return isdf


def curve_core_arg(text):
    """--qp-curve-core's value: an orbital energy (Ha) below zero, or 'none'
    (every probe a knot of the outside curve)."""
    if text.lower() == 'none':
        return 'none'
    try:
        core = float(text)
    except ValueError:
        core = None
    if core is None or not core < 0.0:
        raise argparse.ArgumentTypeError(
            f"{text!r}: an orbital energy (Ha) below zero, or 'none'")
    return core


def span_option(text):
    """--span's value: SPAN_FULL, or a cut between 0 and 1."""
    if text == SPAN_FULL:
        return text
    try:
        cut = float(text)
    except ValueError:
        cut = None
    if cut is None or not 0 < cut < 1:
        raise argparse.ArgumentTypeError(
            f"{text!r}: '{SPAN_FULL}', or a cut between 0 and 1")
    return text


def span_cut_of(args):
    """The cut --span declares: None for SPAN_FULL, else the cut."""
    return None if args.span == SPAN_FULL else float(args.span)


def system_of(args):
    """The `System` of --xyz (named by its stem unless --system) or --atom
    (named by --system)."""
    if args.xyz is not None:
        path = pathlib.Path(args.xyz)
        return System(args.system or path.stem,
                      *basis_of(args, xyz_atoms(path.read_text())))
    if args.system is None:
        raise SystemExit('--atom carries no name: pass --system')
    return System(args.system, *basis_of(args, args.atom))


def basis_of(args, atom):
    """(atom, basis): `atom` and --basis, or with --basis-for the
    molecule's per-element or per-atom basis and its atoms labelled for it
    (`molecule_basis`: the plain name where every atom ends up on one
    set)."""
    if not args.basis_for:
        return atom, args.basis
    try:
        return molecule_basis(atom, args.basis, *parse_basis_for(args.basis_for))
    except ValueError as err:
        raise SystemExit(f'--basis-for: {err}')


def hessian_numerics_of(args, numerics):
    """The numerical Hessian's numerics: the run's own where they already
    are the Hessian's (its grid, SCF gradient converged to the run's threshold
    or HESSIAN_SCF_GRAD_TOL, whichever is tighter), else derived from them;
    None for the analytic route."""
    if args.hessian != 'numerical':
        return None
    if args.hessian_grid is None:
        raise SystemExit('--hessian numerical needs --hessian-grid, the '
                         'displaced forces\' grid level: no ISDF grid is a '
                         'default')
    scf = {'grid_level': args.hessian_grid,
           'conv_tol_grad': min(numerics.scf.conv_tol_grad,
                                HESSIAN_SCF_GRAD_TOL)}
    if all(getattr(numerics.scf, k) == v for k, v in scf.items()):
        return numerics
    return numerics.derive('the finite-difference S0 Hessian: displaced '
                           'forces converged for a derivative, on the '
                           'Hessian grid', scf=scf)


def policies_of(args):
    """The `Policies` of the command line's required options."""
    far = (None if args.far_start is None else
           FarStart(xyz_atoms(pathlib.Path(args.far_start).read_text())))
    if (args.hessian == 'external') != (args.hessian_file is not None):
        raise SystemExit('--hessian external reads --hessian-file, and only '
                         'it does')
    t1_far = None
    if args.t1_far_start is not None:
        if args.t1_start is not None:
            raise SystemExit(
                f'--t1-far-start starts the T1 walk at its geometry and '
                f'--t1-start {args.t1_start} at '
                + ('the S1 minimum' if args.t1_start == 's1' else 'R0')
                + ': give one of them')
        t1_far = FarStart(xyz_atoms(
            pathlib.Path(args.t1_far_start).read_text()))
    t1_start = ('far' if t1_far is not None
                else args.t1_start if args.t1_start is not None else 's1')
    return Policies(
        nudge_bohr=args.nudge, far_start=far, refreeze=bool(args.refreeze),
        saddle_check=bool(args.saddle_check), df_check=bool(args.df_check),
        hessian=args.hessian, relaxed_solvation=args.relaxed_solvation,
        scf_warm_start=not args.no_scf_warm_start, engine=args.engine,
        scf_finish=args.scf_finish,
        external_hessian=(None if args.hessian_file is None
                          else ExternalHessian.of(args.hessian_file)),
        tda_t1_minimum=(None if args.tda_t1_minimum is None else TdaMinimum(
            xyz_atoms(pathlib.Path(args.tda_t1_minimum).read_text()))),
        r0=args.r0, properties=args.properties, t1_start=t1_start,
        hold_point_group=args.hold_point_group, t1_far_start=t1_far,
        vert_derivatives=args.vert_derivatives,
        restart_from=restart_record_of(getattr(args, 'restart_from', None)),
        point_states=point_states_of(getattr(args, 'point_states', None)),
        span_kept=getattr(args, 'span_kept', None),
        s0_saddle_check=getattr(args, 's0_saddle_check', False))


def point_states_of(text):
    """--point-states 'S0,S1' as a tuple, or None."""
    if text is None:
        return None
    return tuple(s.strip().upper() for s in str(text).split(',') if s.strip())


def restart_record_of(path):
    """The `RestartRecord` of --restart-from `path`, or None. `path` may
    end in '@<geometry hash prefix>': the recorded step of that walk to
    restart from (its '<stage>_trajectory'), not its last one."""
    if path is None:
        return None
    path, _, geometry_hash = str(path).rpartition('@') if '@' in str(path) \
        else (str(path), '', None)
    geometry_hash = geometry_hash or None
    from src.photophysics.walks import read_restart
    stage, _, digest = read_restart(path, geometry_hash)
    return RestartRecord(path=str(pathlib.Path(path).resolve()), stage=stage,
                         digest=digest, geometry_hash=geometry_hash)


def qp_states_of(args):
    """The `QPStates` of --qp-states: an adaptive set's targets are the
    followed singlet and triplet. 'frontier' is retired and refused."""
    if args.qp_states == 'frontier':
        raise SystemExit(
            '--qp-states frontier is retired: a half-width around the gap '
            'leaves out orbitals the lowest excitations need on their '
            'diagonal; declare admitted (the pole condition), valence or all')
    if args.qp_tol_mev is not None and args.qp_states != 'adaptive':
        raise SystemExit('--qp-tol-mev is the budget of --qp-states adaptive')
    if args.qp_states == 'adaptive':
        return QPStates('adaptive', tol_meV=args.qp_tol_mev,
                        targets=(('singlet', args.singlet - 1),
                                 ('triplet', args.triplet - 1)))
    return QPStates(kind=args.qp_states)


def rate_model_of(args):
    """`TadfModel()`, or the `UiscModel` of the --uisc-* options."""
    if args.rate_model == 'tadf':
        return TadfModel()
    return UiscModel(n_modes=args.uisc_modes, dq=args.uisc_dq,
                     s_block=args.uisc_blocks[0], t_block=args.uisc_blocks[1],
                     lambda_samanta=UISC_LAMBDA_SAMANTA_EV)


def stages_asked(args):
    """The stages --stages names, else every stage of the rate model."""
    if getattr(args, 'stages', None) is None:
        return stages_of(rate_model_of(args))
    return tuple(s.strip() for s in args.stages.split(',') if s.strip())


def recipe_of(args):
    """The recipe the run takes: --recipe, else 'walk' where a stage asked
    lies beyond s0 and vert, else None (`recipes.recipe_for`)."""
    return recipe_for(getattr(args, 'recipe', None), stages_asked(args))


def declaration_of(args):
    """The `Declaration` the parsed command line `args` says, with the
    recipe it takes filled in (`recipe_of`, `recipes.apply_recipe`)."""
    recipe = recipe_of(args)
    args = apply_recipe(args, recipe, parser().defaults(),
                        getattr(args, 'given', None))
    numerics = production_numerics(args)
    environment = environment_of(args)
    return Declaration(
        system=system_of(args), ground=args.ground, reference=args.reference,
        environment=environment,
        solvent_scheme=solvent_scheme_of(args, environment),
        kernel='bse-tda' if args.tda else 'bse', singlet=args.singlet,
        singlet_transition=(None if not getattr(args, 'singlet_transition', None)
                            else parse_transition(args.singlet_transition)),
        triplet=args.triplet, n_states=args.n_states,
        qp_states=qp_states_of(args), numerics=numerics,
        hessian_numerics=hessian_numerics_of(args, numerics),
        policies=policies_of(args), temperature=args.temperature,
        lambda_env_ev=args.lambda_env, rate_model=rate_model_of(args),
        manifold_gaps=args.manifold_gaps, recipe=recipe,
        realization=args.realization)


def xyz_atoms(text):
    """The atoms of an xyz file's text as a pyscf atom string, Angstrom."""
    lines = text.splitlines()
    n = int(lines[0].split()[0])
    return '; '.join(' '.join(line.split()[:4]) for line in lines[2:2 + n])


# ------------------------------------------------------------------ main
def main(argv=None):
    """Parse `argv` and run the declared stages."""
    args = parser().parse_args(argv)
    declaration = declaration_of(args)
    comm = None
    if args.distribute:
        world, _, size = grid_comm()
        comm = None if size == 1 else world
    max_memory = (args.max_memory if args.max_memory is not None
                  else allocation_max_memory_mb(default=TADF_ALLOCATION_MB))
    stages = (None if args.stages is None else
              tuple(s.strip() for s in args.stages.split(',') if s.strip()))
    with distributed(comm):
        store = Store(args.out, declaration)
        log(f'quasiparticle scheme: '
            f'{qp_scheme_name(declaration.numerics.qp)}')
        run_tadf(declaration, store, stages=stages, max_memory=max_memory,
                 dry_run=args.dry_run,
                 fresh_conventions=args.fresh_conventions_on_resume)
    return 0
