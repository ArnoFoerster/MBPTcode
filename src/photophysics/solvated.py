"""Solvated absorption, emission and adiabatic energies of the lowest ADC(2)
or GW-BSE singlet and triplet of one molecule, in the gas phase and in a
continuum, written as one JSON record.

    python -m src.photophysics solvated --xyz mol.xyz \
        --basis cc-pvdz --auxbasis cc-pvdz-ri --jk-auxbasis cc-pvdz-jkfit \
        --environment toluene --saddle-check 1 --out record.json
    python -m src.photophysics solvated --method gwbse --refreeze 1 \
        --saddle-check 1 --grid-accuracy G1 --xyz mol.xyz --basis cc-pvdz \
        --environment toluene --out record.json

from the repository root (or with it on PYTHONPATH); `main(argv)` is the
same run from Python. The threads are the environment's (no --threads). The
options this driver shares with the TADF run (`cli`: --basis, --basis-for,
--environment, --grid-accuracy, --isdf-test-set, --pivot-points, --xc-grid,
--refreeze, --saddle-check, --loop-tol-q, --loop-tol-energy,
--loop-tolerance) have one name, type and meaning on both, and a required
one has no default here either.

--environment names the continuum: a solvent of pyscf's SMD table, or any
medium by its two constants, eps=EPS_S,n2=N2 (src.environments.medium), on
the cavity --cavity names; 'gas' runs the gas phase alone. Every state
model, loop and SCF of the run reads that one medium.

For each medium (gas, and the solvent if given):

    S0 minimum      the ground state (MP2; for GW-BSE the mean-field
                    reference, or with --ground rpa E_HF + E_c^dRPA on it)
                    optimized (equilibrium-solvated: its
                    reaction field self-consistent with its relaxed density)
    absorption      at the S0 minimum, each state in the slow charges of S0
                    (src.environments.solvation_loop.vertical_energies)
    X minimum       S1 and T1 optimized on their equilibrium-solvated surface
                    from the S0 minimum (a seeded nudge breaks its symmetry),
                    or from a given geometry (--walk-start, below)
    emission        at the X minimum, S0 in the slow charges of X
    adiabatic       G_eq(X at its minimum) - G_eq(S0 at its minimum); dEST =
                    adiabatic S1 - adiabatic T1 (no zero-point energies)

S1 and T1 are the lowest root of each spin at every geometry (--track index,
the adiabatic states); --track overlap follows one root's character instead.
The S1 / T1 walks start START_NUDGE_BOHR off the S0 minimum (a symmetric
start can only reach the symmetric stationary point). Every minimum (S0, S1,
T1) is saddle-checked under --saddle-check 1 (required, no default): the
Hessian of G_eq from 6N central differences of its force, and at a saddle a
step along its negative mode and a second walk (properties.excitations.saddle_check, the check the
photophysics stages take); the record keeps the check. The loops of
the walks and of the Hessian run at --loop-tol-q / --loop-tol-energy; with
--loop-tolerance gradient-tied a walk's loop stops instead once its
estimated force error is LOOP_FORCE_FRACTION of the walk's gradient
(SolvatedSurface's tie, the photophysics stages' option): the first gradient
of every surface and any below the walk's convergence bar run to the
tolerances, and the Hessian of the saddle check takes its forces on the
untied twin (SolvatedSurface.untied), every loop to the tolerances. Each
minimum's record keeps the walk's loop log (loop_log). The option is a
setting of the record (and its resume key); a record made before it existed
ran 'fixed'.

ADC(2) runs on the folded route (eeADC), forces from the dense reference
(src.gradients.df_correlation_force), so this is for molecules of up to
a few hundred basis functions. The singlet carries the LR term at eps_inf.
--spin-scaling scs|sos runs SCS- or SOS-ADC(2) on SCS- or SOS-MP2 with the
same factors (ADC2_SPIN_SCALING): every state model of the run, its loop,
relaxed density and force are the scaled ones (the triplet is the Ms = 0
component, MP2State's spin_scaling).

--solvent-arm names how an ADC(2) state meets the continuum (SOLVENT_ARMS):
'ss' (the default) the state-specific loop alone (no LR term: the singles
block sees the bare interaction; the medium enters through the loop's
charges only), 'ss+lr' the loop with the singlet's LR term at eps_inf. A
triplet has no LR term, so its numbers are the same in both arms. The arm is
a setting of a record in a solvent (and its resume key); a record made
before the option existed ran 'ss+lr'. The gas phase has no arm.

--loop-starts multi (the default) starts each vertical's equilibrium loop of
S1 or T1 in a solvent from S0's charges and from the other spin's
equilibrium charges at that geometry (at the S0 minimum the other state's
own vertical loop, at an X minimum that state's loop run there; GW-BSE
takes only the other state's vertical loop at the S0 minimum, a partner
chain there costing a whole GW-BSE build), and keeps
the lowest converged G (solvation_loop.equilibrate_starts): where two states
of one spin but different polarity lie close, the loop from S0's charges can
converge, unflagged, to the upper of two self-consistent solutions. The
record keeps every start (absorption_loop_starts, emission_loop_starts: G,
cycles, convergence, flags); starts whose G disagree beyond the Numerics'
loop_start_spread are flagged 'solvation_starts_disagree' on that vertical,
and at an X minimum on its adiabatic energy too (the walk followed the
other solution). --loop-starts single runs one start; a record made before
the option existed ran single, so it resumes only with --loop-starts single.
Walks run one start per geometry; where the vertical at the S0 minimum kept
another start than S0's, the state's walk starts from that loop's charges
(absorption_eq_start, absorption_eq_q) and its minimum is flagged
'walk_start_non_default' (start_charges_from names the start).

--walk-start STATE=PATH (S1 or T1, repeatable) starts that state's walk, in
each medium, at the geometry of the xyz file PATH (Angstrom) instead of the
S0 minimum, e.g. a minimum of another method:

    python -m src.photophysics solvated --xyz mol.xyz --basis cc-pvdz \
        --environment toluene --saddle-check 1 --walk-start T1=t1.xyz \
        --out record.json

The file must hold the atoms of --xyz in the same order, else the run is
refused. The walk is not nudged there, and its surface is built there. The
S0 minimum, the absorption and the emission are what they are without the
option. In a solvent under --loop-starts multi the walk's first loop starts
from S0's equilibrium charges and from the other spin's at that geometry, the
lowest G kept (solvation_loop.equilibrate_starts); the minimum records every
start (start_loop_starts) and the one kept (start_loop_kept), and a kept
start other than S0's is flagged 'walk_start_non_default' as above. Each
minimum names its start in `walk_start`: the file's path and sha256, or 'S0
minimum'. The files' sha256 are a setting of the record (walk_start, in its
resume key), so a rerun with another start is refused; a walk's progress
(below) resumes as before, and progress from another start is walked again.

--method gwbse: G0W0-BSE on the --reference mean field (scheme B in the loop,
src.gradients.gwbse.state_model), on the --grid-accuracy level (no
default grid), the Casida step by --bse-solver, on the Tamm-Dancoff kernel
(--bse-kernel tda, the default for walks: a full-BSE triplet on a Hartree-Fock
reference turns (A - B)-unstable as a walk distorts the molecule; full is a
comparison). A GW-BSE surface is fixed by
the chain its first evaluation builds: a walk (and its saddle check) moves
that one model to every geometry (GWBSEState.at), and each vertical energy
builds its own at its geometry. --track index is the
chain's index (bse.track None), overlap its state following.

Refreeze (--refreeze 1; --refreeze 0 switches it off; required with --method
gwbse, no default): a GW-BSE
S1 / T1 walk freezes the chain's conventions at its start, so each minimum
is refrozen as the gas walks are (properties.optimize.relax(refreeze=1)):
the surface is rebuilt at the minimum (SolvatedSurface.refreeze: a fresh
chain there, as a vertical's), the drift E_new(R*) - E_old(R*) is measured
at that one geometry and the state walks again on the rebuilt surface while
|drift| > REFREEZE_TOL_MEV, at most REFREEZE_MAX_PASSES passes. The minimum
records refreeze ('measured', 'not measured', 'nothing frozen' or 'not converged'),
refreeze_drift_meV, refreeze_shift_bohr, refreeze_converged and
refreeze_passes (each pass's drift, shift and walk convergence); the saddle
check and G are taken on the last rebuilt surface. A drift still above the
tolerance after the last pass is warned about, the minimum kept and flagged
(`flags`: 'refreeze_not_converged'; the policy: refuse inputs, warn numerics).
ADC(2), and the GW-BSE reference (S0), freeze nothing: their
walks are not refrozen and are what they were.
walk_vs_vertical_G_Ha in the record is G_eq of the state at its minimum on
the walk's surface minus the same on the vertical's (for ADC(2) a
loop-tolerance number). On a refrozen GW-BSE walk it is the drift a further
pass would measure (the last surface was built at the previous pass's
minimum): flagged (walk_vs_vertical_flag) and warned about above
REFREEZE_TOL_MEV, the bar of the refreeze loop; on a walk that was not
refrozen above WALK_VERTICAL_G_FLAG_FACTOR loop tolerances.
Restartable: each finished piece is written to the record as it ends, and a
rerun skips what the record holds. A rerun on a record made with other
settings (RESUME_KEY: geometry -- the sha256 of the xyz file's content, not
its path --, bases, solvent, frozen core, roots,
following, saddle check, loop tolerances, code) is refused: its pieces and
the new ones would not belong to one calculation. The code is
`src.Base.utils.record_io.code_id`: the short commit, with '+dirty:' and a digest
of the edit on an edited tree; a record stamped with a full commit
resumes on a clean checkout of that commit.
Numerical events warn, are flagged and the run carries on (the policy: refuse
inputs, warn numerics). A walk that does not reach its
minimum is kept as `S0` / `minimum` with converged false and the flag
'walk_not_converged' (no saddle check is taken there); a solvation loop that
does not converge, an SCF that stops short, an unconverged or lost ADC(2)
root are flagged by the surface (SolvatedSurface.flags) and a minimum's
`flags` names those at its last geometry. Every number carries the names of
the flags it is built on: absorption_flags, emission_flags, adiabatic_flags,
dEST_adiabatic_flags (empty when clean). A rerun walks an unconverged
minimum again (e.g. with a larger --maxiter) and drops what was built on it.

A walk interrupted part way (a job's time limit) is not lost: every accepted
step writes the walk's state to the store `<out>.walks/` (`store.Store.at`),
one progress record per medium and state (`gas_S1_progress`,
`solvent_T1_progress`, ...), and a rerun starts that walk again from its
last accepted geometry, on its optimizer Hessian, not nudged, on a surface
built there (`walks.restart_from`, as the photophysics stages restart a
scheme-B walk; a GW-BSE surface freezes its conventions there, so the
restarted walk stands on another surface than the first; the refreeze loop
at its minimum measures and removes that, as for any walk). The minimum
records `restarted_from` (the pass, the accepted steps and G at the restart
geometry); the progress is set aside into `<out>.walks/finished/` once the
minimum is in the record. Progress of another calculation (settings, medium
or state: the record's settings, the code apart, and the state are its
stamp) is refused (`store.StoreRefused`); progress from another start is
walked again from this one. A checkpoint of the earlier form beside the
record (`<out>.walk.<medium>.<state>.json`) is refused: remove it, and that
walk starts again.

ADC(2) runs its folded operator's doubles on --device ('cpu', the default, or
'gpu': CuPy, one GPU per rank, refused up front where the process has
neither): numerics.layout.device, which every solve of the run reads, the
force's own included, so a walk never changes device. The device is not part
of the settings a record or a progress record is compared under; the record
names it (`device`: 'cpu', or the GPU, its CUDA runtime, cuBLAS and CuPy), and
so does each progress record. A walk's progress written on another device is
resumed only where it holds nothing in an orbital gauge (an ADC(2) walk's
geometry, Hessian and history: `walks.device_resume_check`); its
`restarted_from` then names that device.

A Kohn-Sham reference is integrated on --xc-grid (pyscf's grid level; omitted
is the Numerics default, XC_GRID_LEVEL). GW-BSE reads the frozen shift
beyond the explicit quasiparticle set (--outside-scissor) and the residue
route (--residues) from the command line, each the Numerics default when
omitted. Every molecule's memory budget (MB per rank, its max_memory, which
pyscf and the tiled forces' memory check read) is --max-memory, else this
rank's share of the SLURM allocation (allocation_max_memory_mb), else
PYSCF_MAX_MEMORY; with none of them the budget is unknown: pyscf's default is
kept, warned about and flagged 'memory_budget_unknown' (the record's
`run_flags`), since a tiled force above it is then refused.

GW-BSE takes the AO-product fit, which keeps the diffuse products of an
augmented basis, on points pivoted from the --grid-accuracy level's parent grid:
--pivot-points of them, else the default count (`ao_product_fit.pivot_count`).
The Duchemin-Blase fit on the tabulated points is --isdf-test-set
duchemin_blase:

    python -m src.photophysics solvated --method gwbse --reference lrc-wpbeh \
        --basis aug-cc-pvdz --jk-auxbasis aug-cc-pvdz-jkfit --grid-accuracy G3 \
        --pivot-points 3500 \
        --refreeze 1 --saddle-check 1 --xyz mol.xyz --environment toluene \
        --out record.json

The mean field stays density-fitted (--jk-auxbasis); only the GW-BSE factors
are interpolated. The points are pivoted where a surface is built, so a walk
keeps them (they move with their atoms) and a refreeze pivots again at the
minimum.
--distribute runs the calculation over the ranks of the launch (rank 0
writes the record and the walks' progress, every rank holds rank 0's
numbers).
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import time

import numpy as np
from pyscf import dft, gto, lib, scf

from src.Base.orbital_spaces import frozen_core
from src.Base.basis.basis_map import atom_basis_names, molecule_basis, parse_basis_for
from src.Base.basis.ri_fallback import paired_auxbasis, paired_jk_auxbasis
from src.Base.numerics.constants import (ADC2_SPIN_SCALING, BOHR_TO_ANGSTROM,
                                         HARTREE_TO_EV,
                                         ISDF_DEFAULT_TEST_SET, ISDF_TEST_SETS,
                                         LOOP_FORCE_FRACTION,
                                         PHOTOPHYSICS_LOOP_TOL_ENERGY,
                                         PHOTOPHYSICS_LOOP_TOL_Q,
                                         SCF_MAX_CYCLE, SCF_OPTIMIZATION_CONV_TOL,
                                         STATE_MODEL_SCF_GRAD_TOL,
                                         START_NUDGE_BOHR, XC_GRID_LEVEL)
from src.Base.numerical_flags import flag
from src.Base.numerics.numerics import Numerics
from src.Base.utils.device import DEVICES, DeviceUnavailable, device_of
from src.Base.utils.parallel.memory import allocation_max_memory_mb
from src.Base.utils.parallel.mpi_grid import distributed, grid_comm, is_root
from src.environments import solvation_loop as sl
from src.environments.reaction_field import ContinuumField, NoMedium
from src.environments.solvent_vocabulary import GAS
from src.Base.utils.record_compat import SOLVATED_ABSENT, same_code, solvated_absent
from src.Base.utils.record_io import code_id
from src.Base.factorization.separable_ri import resolve_isdf_grid
from src.environments.medium import (CAVITY_CONVENTIONS, DEFAULT_CAVITY,
                                     parse as parse_medium)
from src.gradients.state_models import HFState, MP2State
from src.gradients.adc.ee_state_model import ADC2State
from src.properties.excitations import relaxation_fields, relaxation_flags
from src.properties.optimize import derived_walk, relax, resolved_conv
from src.gradients.solvated_surface import SolvatedSurface
from src.Base.geometry.geometry import elements_of, molecule_at
from src.photophysics import cli
from src.photophysics.declaration import GROUND_DEFAULT, GROUNDS
from src.photophysics.store import Store, on_root
from src.photophysics.walks import (checked_minimum, progress_writer,
                                    restart_from, walk_progress)
from src.photophysics.state_specific import (gwbse_states, vertical,
                                             walk_vs_vertical)

#: How an ADC(2) state meets the continuum: the state-specific loop with the
#: singlet's LR term, or alone (module docstring).
SOLVENT_ARMS = ('ss', 'ss+lr')
#: The walks' convergence bar on the force (`relax`'s default), below which a
#: loop tied to the gradient runs to its tolerances (module docstring).
WALK_GRAD_MAX = resolved_conv(None)['opt_grad_max']
#: The ADC(2) options' values when not given (GW-BSE takes none of them).
ADC2_DEFAULTS = dict(auxbasis='cc-pvdz-ri', nroots=3, solvent_arm=SOLVENT_ARMS[0],
                     device='cpu')
#: The options of one method only, refused with the other.
ADC2_ONLY = ('auxbasis', 'nroots', 'frozen', 'spin_scaling', 'solvent_arm', 'device')
GWBSE_ONLY = ('reference', 'ground', 'grid_accuracy', 'bse_solver', 'bse_kernel', 'refreeze',
              'outside_scissor', 'residues', 'xc_grid', 'isdf_test_set',
              'pivot_points', 'pivot_points_per_atom', 'pivot_threshold')


def _parse_args(argv=None):
    """The command-line options of `argv` (omitted: the command line); the
    options the TADF run also takes come from its groups (`cli`: one name,
    one type and one meaning). args.solvent is the continuum --environment
    names, None in the gas phase; the loop's tolerances omitted are
    PHOTOPHYSICS_LOOP_TOL_Q, PHOTOPHYSICS_LOOP_TOL_ENERGY and 'fixed'."""
    # no abbreviations: a retired option (--solvent, --xc) is refused, not
    # read as the one it begins (--solvent-arm, --xc-grid)
    p = argparse.ArgumentParser(prog='python -m src.photophysics solvated',
                                description=__doc__.split('\n')[0], allow_abbrev=False)
    p.add_argument('--xyz', required=True)
    p.add_argument('--method', choices=('adc2', 'gwbse'), default='adc2')
    p.add_argument('--reference', default=None,
                   help='gwbse: the mean field (default hf, or a functional)')
    p.add_argument('--ground', choices=GROUNDS, default=None,
                   help="gwbse: E_0 under every state, the reference's own "
                        "energy ('dft') or E_HF + E_c^dRPA on it ('rpa'), in "
                        f"the loop's charges (default {GROUND_DEFAULT!r})")
    cli.add_factor_options(p, required=False)
    p.add_argument('--bse-solver', default=None, help="gwbse: the chain's Casida solver")
    p.add_argument('--bse-kernel', choices=('tda', 'full'), default=None,
                   help='gwbse: the BSE kernel (default tda: walks run on the Tamm-Dancoff '
                        'BSE, whose triplets have no (A - B) instability; full is a comparison)')
    p.add_argument('--outside-scissor', default=None,
                   help='gwbse: the frozen shift beyond the explicit set')
    p.add_argument('--residues', default=None,
                   help="gwbse: the route of Sigma's real-axis residues")
    cli.add_xc_grid_option(p)
    p.add_argument('--distribute', action='store_true',
                   help='run over the ranks of the launch')
    p.add_argument('--max-memory', type=int, default=None,
                   help='memory budget of one rank in MB (default: its share of '
                        'the SLURM allocation, else PYSCF_MAX_MEMORY)')
    cli.add_basis_options(p)
    p.add_argument('--auxbasis', default=None,
                   help="adc2: default cc-pvdz-ri; with --basis-for each element's -ri")
    p.add_argument('--jk-auxbasis', default=None,
                   help="default cc-pvdz-jkfit; with --basis-for each element's -jkfit")
    cli.add_environment_option(p)
    p.add_argument('--cavity', default=None, choices=sorted(CAVITY_CONVENTIONS),
                   help='the cavity convention, radius set and scale (default '
                        'the one --environment names, else DEFAULT_CAVITY)')
    p.add_argument('--frozen', type=int, default=None,
                   help='adc2: default the core shells')
    p.add_argument('--nroots', type=int, default=None, help='adc2: default 3')
    p.add_argument('--spin-scaling', choices=tuple(ADC2_SPIN_SCALING), default=None,
                   help='adc2: spin-component scaled ADC(2) on the same-scaled MP2 '
                        '(default none: ADC(2))')
    p.add_argument('--solvent-arm', choices=SOLVENT_ARMS, default=None,
                   help="adc2: 'ss' (default) the state-specific loop alone, "
                        "'ss+lr' the loop with the singlet's LR term")
    p.add_argument('--device', choices=DEVICES, default=None,
                   help="adc2: where the folded operator's doubles run, 'cpu' "
                        "(default) or 'gpu' (CuPy, one GPU per rank); the whole run "
                        'stays on it')
    p.add_argument('--maxiter', type=int, default=100)
    p.add_argument('--states', nargs='+', default=['singlet', 'triplet'])
    p.add_argument('--walk-start', action='append', default=None, metavar='STATE=PATH',
                   help="start STATE's walk (S1 or T1) at the xyz file PATH, the atoms "
                        'of --xyz in the same order (repeatable; default the S0 minimum)')
    p.add_argument('--track', choices=('index', 'overlap'), default='index',
                   help='root picking (index: adiabatic, the lowest root of each '
                        'spin; overlap: follow one state)')
    p.add_argument('--media', nargs='+', choices=('gas', 'solvent'),
                   default=['gas', 'solvent'],
                   help='which of gas and the --environment continuum to run (one '
                        'record file each when they run in separate processes)')
    cli.add_walk_policies(p, refreeze_required=False)
    cli.add_loop_options(p)
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    environment = cli.environment_of(args)
    args.solvent = None if environment == GAS else environment
    if args.loop_tol_q is None:
        args.loop_tol_q = PHOTOPHYSICS_LOOP_TOL_Q
    if args.loop_tol_energy is None:
        args.loop_tol_energy = PHOTOPHYSICS_LOOP_TOL_ENERGY
    if args.loop_tolerance is None:
        args.loop_tolerance = 'fixed'
    if args.loop_starts is None:
        args.loop_starts = 'multi'
    args.saddle_check = bool(args.saddle_check)
    return args


RESUME_KEY = ('xyz_sha256', 'basis', 'auxbasis', 'jk_auxbasis', 'solvent', 'frozen',
              'nroots', 'follow', 'saddle_check', 'tol_q', 'tol_energy', 'code',
              'state_method', 'xc', 'isdf_grid', 'bse_solver', 'bse_kernel',
              'refreeze') + tuple(SOLVATED_ABSENT)


def _settings(args):
    """The run's settings that every number of the record depends on; the
    geometry by the xyz file's content (xyz_sha256), its path for the reader."""
    with open(args.xyz, 'rb') as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    return dict(xyz=os.path.abspath(args.xyz), xyz_sha256=digest, basis=_basis_setting(args),
                auxbasis=args.auxbasis, jk_auxbasis=args.jk_auxbasis,
                solvent=args.solvent, frozen=args.frozen, nroots=args.nroots,
                follow=args.track, saddle_check=args.saddle_check,
                tol_q=args.loop_tol_q, tol_energy=args.loop_tol_energy, code=code_id(),
                state_method=args.method, xc=args.reference, isdf_grid=args.grid_accuracy,
                bse_kernel=args.bse_kernel,
                bse_solver=args.bse_solver, refreeze=args.refreeze,
                **{k: getattr(args, k, SOLVATED_ABSENT[k]) for k in SOLVATED_ABSENT
                   if k not in ('cavity', 'solvent_arm', 'walk_start', 'ground')},
                cavity=_cavity(args), walk_start=_walk_start_setting(args),
                solvent_arm=None if args.solvent is None else getattr(args, 'solvent_arm', None),
                # None: the reference's own energy, as every record before
                # the option was written with
                ground=None if getattr(args, 'ground', None) in (None, 'dft')
                else args.ground)


#: The states whose walk --walk-start can start elsewhere, by the spin
#: --states names them.
WALK_START_STATES = {'S1': 'singlet', 'T1': 'triplet'}


def _sha256(path):
    """The sha256 of the file's content."""
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _walk_start_files(args):
    """{state: path} of --walk-start STATE=PATH; a malformed entry, a state
    other than S1 / T1, one given twice, one --states does not run or a
    missing file is refused."""
    files = {}
    for given in getattr(args, 'walk_start', None) or ():
        state, sep, path = given.partition('=')
        if not sep or not path:
            raise SystemExit(f'--walk-start {given}: give STATE=PATH, e.g. T1=t1.xyz')
        if state not in WALK_START_STATES:
            raise SystemExit(f'--walk-start {given}: the state is one of '
                             f'{", ".join(WALK_START_STATES)}')
        if state in files:
            raise SystemExit(f'--walk-start names {state} twice')
        if WALK_START_STATES[state] not in args.states:
            raise SystemExit(f'--walk-start {given}: --states runs no '
                             f'{WALK_START_STATES[state]}')
        if not os.path.isfile(path):
            raise SystemExit(f'--walk-start {given}: no file {path}')
        files[state] = path
    return files


def _walk_start_setting(args):
    """The record's walk_start setting: {state: the sha256 of its start
    file} (the content, not the path, as for --xyz), None without the
    option."""
    files = _walk_start_files(args)
    return {state: _sha256(path) for state, path in sorted(files.items())} or None


def _walk_starts(args, mol0):
    """{state: {'path', 'sha256', 'coords_bohr'}} of --walk-start, each
    file's geometry (xyz, Angstrom) in Bohr; a file whose atoms are not
    those of --xyz in the same order (mol0's elements) is refused."""
    want = [mol0.atom_pure_symbol(i) for i in range(mol0.natm)]
    out = {}
    for state, path in _walk_start_files(args).items():
        with open(path) as fh:
            lines = fh.read().splitlines()
        try:
            n = int(lines[0].split()[0])
            rows = [line.split() for line in lines[2:2 + n]]
            atoms = [gto.mole._std_symbol(r[0]) for r in rows]
            coords = np.array([[float(x) for x in r[1:4]] for r in rows])
        except (IndexError, ValueError) as err:
            raise SystemExit(f'--walk-start {state}={path}: not an xyz file ({err})') from err
        if atoms != want:
            raise SystemExit(f'--walk-start {state}={path}: its atoms {atoms} are not '
                             f'those of --xyz in the same order, {want}')
        out[state] = dict(path=os.path.abspath(path), sha256=_sha256(path),
                          coords_bohr=coords / BOHR_TO_ANGSTROM)
    return out


def _basis_setting(args):
    """The basis a record is keyed on: the name or per-element map, or each
    atom's set where a per-atom basis labels the atoms (the xyz file holds
    the geometry without them)."""
    if isinstance(args.basis, dict) and any('@' in key for key in args.basis):
        return atom_basis_names(args.atom, args.basis)
    return args.basis


def _cavity(args):
    """The run's cavity convention: --environment's or --cavity, else the default."""
    medium = None if args.solvent is None else parse_medium(args.solvent, getattr(args, 'cavity', None))
    return medium.cavity if medium is not None else getattr(args, 'cavity', None) or DEFAULT_CAVITY


def _start_record(args):
    """The record: the file's content if present (refused when made with
    other settings, RESUME_KEY), with the run's settings."""
    settings = _settings(args)
    rec = on_root(lambda: _read_json(args.out))
    if rec is None:
        rec = {}
    else:
        made = {k: rec[k] if k in rec else solvated_absent(rec, k) for k in RESUME_KEY}
        differ = {k: (made[k], settings[k]) for k in RESUME_KEY
                  if made[k] != settings[k]
                  and not (k == 'code' and same_code(made[k], settings[k]))}
        if differ:
            raise SystemExit(f'{args.out} was made with other settings (record, this '
                             f'run): {differ}; write to another --out')
    # an unnamed test set is the AO-product fit (ISDF_DEFAULT_TEST_SET)
    test_set = getattr(args, 'isdf_test_set', None) or ISDF_DEFAULT_TEST_SET
    threshold = getattr(args, 'pivot_threshold', None)
    fit = (f', {test_set} fit'
           + ('' if test_set != 'ao_products' else
              f' on the points pivoted down to {threshold:g} of the largest '
              'diagonal (the count is chosen at the reference and at each '
              'refreeze)' if threshold is not None else
              ' on the default count of pivoted points'
              if getattr(args, 'pivot_points', None) is None else
              f' on {args.pivot_points} pivoted points'))
    scaled = getattr(args, 'spin_scaling', None)
    adc = ('ADC(2) (folded, DF) on DF-MP2' if scaled is None else
           f'{scaled.upper()}-ADC(2) (folded, DF) on DF-{scaled.upper()}-MP2, '
           f'(c_os, c_ss) = {tuple(ADC2_SPIN_SCALING[scaled])}')
    if args.method == 'adc2' and args.solvent is not None:
        adc += ('; singlets with the LR term at eps_inf'
                if (getattr(args, 'solvent_arm', None) or SOLVENT_ARMS[0]) == 'ss+lr'
                else '; no LR term (state-specific loop only)')
    what = (adc if args.method == 'adc2' else
            f'G0W0-BSE (scheme B, ISDF {args.grid_accuracy}{fit}) on {args.reference}')
    medium = None if args.solvent is None else parse_medium(args.solvent, getattr(args, 'cavity', None))
    rec.update(settings, host=platform.node(),
               medium=None if medium is None else medium.record(),
               method=f'{what}, '
               'equilibrium/non-equilibrium state-specific PCM with relaxed '
               'densities (src.environments.solvation_loop)')
    return rec


def _read_json(path):
    """The JSON tree at path, or None where there is no file."""
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def _save(rec, out):
    """Write the record to out atomically: rank 0 writes, and a failure
    raises on every rank (`store.on_root`)."""
    def act():
        with open(out + '.tmp', 'w') as fh:
            json.dump(rec, fh, indent=1)
        os.replace(out + '.tmp', out)
    on_root(act)


def _make_scf(m, jk_auxbasis, converged, xc='hf', xc_grid=None):
    """The density-fitted RHF (or RKS of xc on pyscf's XC grid level xc_grid)
    of m, converged as `converged`, the scf section of the run's Numerics
    (conv_tol, conv_tol_grad, max_cycle), the one the record states."""
    mf = (scf.RHF(m) if xc == 'hf' else dft.RKS(m, xc=xc)).density_fit(
        auxbasis=jk_auxbasis)
    if xc != 'hf':
        mf.grids.level = xc_grid
    mf.conv_tol, mf.conv_tol_grad = converged.conv_tol, converged.conv_tol_grad
    mf.max_cycle = converged.max_cycle
    mf.verbose = 0
    return mf


def _loop_settings(args):
    """The loop's section of the run's Numerics: its tolerances, and a walk's
    tie to its gradient under --loop-tolerance gradient-tied
    (SolventNumerics.loop_force_fraction; module docstring)."""
    tied = getattr(args, 'loop_tolerance', 'fixed') == 'gradient-tied'
    return {'loop_tol_q': args.loop_tol_q, 'loop_tol_energy': args.loop_tol_energy,
            'loop_force_fraction': LOOP_FORCE_FRACTION if tied else None,
            'loop_multi_start': getattr(args, 'loop_starts', 'single') == 'multi'}


def adc2_numerics(args):
    """The one Numerics of an ADC(2) run: the loop's tolerances and the mean
    field's convergence of a walk (the GW-BSE walk route's energy test
    SCF_OPTIMIZATION_CONV_TOL, the orbital gradient a state model needs at
    most, STATE_MODEL_SCF_GRAD_TOL, SCF_MAX_CYCLE cycles; a cap reached is
    warned about and flagged by the state model); the ADC roots converged
    below the loop's charge tolerance (`Numerics.solved_for_the_loop`); the
    device of --device (layout.device, 'cpu' where not given), refused up
    front where it is 'gpu' and this process has no CuPy or GPU."""
    numerics = Numerics(solvent=_loop_settings(args),
                        scf={'conv_tol': SCF_OPTIMIZATION_CONV_TOL,
                             'conv_tol_grad': STATE_MODEL_SCF_GRAD_TOL,
                             'max_cycle': SCF_MAX_CYCLE},
                        layout={'device': getattr(args, 'device', None) or 'cpu'}
                        ).solved_for_the_loop('adc')
    try:
        device_of(numerics)
    except DeviceUnavailable as err:
        raise SystemExit(f'--device gpu: {err}') from err
    return numerics


def _resolve_basis(args):
    """--basis with --basis-for as the molecule's per-element or per-atom
    basis (`molecule_basis`; args.atom the xyz file's atoms, labelled for a
    per-atom one), and the auxiliary sets that go with it: under a map each
    atom's -jkfit and -ri set follow its own basis, and one named set for
    every atom is refused, since it is matched to none of them. Without
    --basis-for the sets are the named ones, else cc-pvdz-jkfit (and
    ADC(2)'s default -ri)."""
    args.atom = args.xyz
    if getattr(args, 'basis_for', None):
        with open(args.xyz) as fh:
            lines = fh.read().splitlines()
        atoms = '; '.join(' '.join(line.split()[:4])
                          for line in lines[2:2 + int(lines[0].split()[0])])
        try:
            args.atom, args.basis = molecule_basis(atoms, args.basis,
                                                   *parse_basis_for(args.basis_for))
        except ValueError as err:
            raise SystemExit(f'--basis-for: {err}') from err
    if isinstance(args.basis, dict):
        named = [f'--{n.replace("_", "-")}' for n in ('auxbasis', 'jk_auxbasis')
                 if getattr(args, n) is not None]
        if named:
            raise SystemExit(f'{", ".join(named)} names one set for every element of '
                             f'a per-element basis; omit it to pair each element\'s '
                             f'auxiliary set with its own basis')
        args.jk_auxbasis = paired_jk_auxbasis(args.basis)
        if args.method == 'adc2':
            args.auxbasis = paired_auxbasis(args.basis)
    elif args.jk_auxbasis is None:
        args.jk_auxbasis = 'cc-pvdz-jkfit'


def _check_args(args, mol0):
    """Refuse the other method's options; fill this method's defaults."""
    if args.solvent is not None:
        try:
            parse_medium(args.solvent, getattr(args, 'cavity', None))
        except ValueError as err:
            raise SystemExit(f'--environment {args.solvent}: {err}') from err
    other = GWBSE_ONLY if args.method == 'adc2' else ADC2_ONLY
    given = [name for name in other if getattr(args, name, None) is not None]
    if given:
        raise SystemExit(f'--method {args.method} takes no '
                         + ', '.join('--' + g.replace('_', '-') for g in given))
    if args.method == 'adc2':
        for name, value in ADC2_DEFAULTS.items():
            if getattr(args, name, None) is None:
                setattr(args, name, value)
        if args.frozen is None:
            args.frozen = frozen_core(mol0)
        return
    if args.grid_accuracy is None:
        raise SystemExit('--method gwbse needs --grid-accuracy (no default grid)')
    if args.reference is None:
        args.reference = 'hf'
    if args.ground is None:
        args.ground = GROUND_DEFAULT
    if args.reference == 'hf' and getattr(args, 'xc_grid', None) is not None:
        raise SystemExit('--xc-grid sets the grid of a Kohn-Sham reference; '
                         'the Hartree-Fock reference has none')
    if args.reference != 'hf' and getattr(args, 'xc_grid', None) is None:
        args.xc_grid = XC_GRID_LEVEL
    if args.bse_kernel is None:
        args.bse_kernel = 'tda'
    if args.refreeze is None:
        raise SystemExit('--method gwbse needs --refreeze 0 or 1 (no default)')
    args.refreeze = bool(args.refreeze)


def gwbse_numerics(args, mol0):
    """The one Numerics of a GW-BSE run: the chain's grid (refused here,
    before the first walk, when the radii table lacks a row for an element,
    or an atom of its own basis, on the factors' paired -ri set) and its fit's test set and pivoted
    points, the quasiparticle options and solver, the reference's XC grid, the loop's
    tolerances; an option not given is the Numerics default (a pivot without
    the AO-product test set is refused there)."""
    bse = {'track': 'overlap' if args.track == 'overlap' else None}
    if args.bse_solver is not None:
        bse['solver'] = args.bse_solver
    counts = resolve_isdf_grid(args.grid_accuracy, mol0.basis,
                               elements=elements_of(mol0),
                               auxbasis=paired_auxbasis(mol0.basis))[0]
    qp = {key: getattr(args, name) for key, name in
          (('outside_scissor', 'outside_scissor'), ('residue_route', 'residues'))
          if getattr(args, name, None) is not None}
    scf_ = {} if getattr(args, 'xc_grid', None) is None else {'xc_grid': args.xc_grid}
    isdf = {'counts': counts}
    isdf.update({key: getattr(args, key) for key in ('isdf_test_set', 'pivot_points',
                                                'pivot_points_per_atom',
                                                'pivot_threshold')
                 if getattr(args, key, None) is not None})
    if 'isdf_test_set' in isdf:
        isdf['test_set'] = isdf.pop('isdf_test_set')
    return Numerics(isdf=isdf, bse=bse, qp=qp, scf=scf_,
                    solvent=_loop_settings(args)).solved_for_the_loop('bse')


def _factories(args, medium, loop_kw):
    """(make_field, make_state) for one medium; make_state(kind) builds a state."""
    if medium == 'gas':
        make_field = NoMedium
    else:
        continuum = parse_medium(medium, getattr(args, 'cavity', None))
        make_field = lambda m: ContinuumField.from_environment(continuum.screening(m))

    def make_scf(m):
        return _make_scf(m, args.jk_auxbasis, loop_kw['numerics'].scf,
                         args.reference or 'hf', getattr(args, 'xc_grid', None))

    if args.method == 'gwbse':
        return make_field, gwbse_states(make_scf, loop_kw['numerics'],
                                        args.bse_kernel == 'tda',
                                        ground=args.ground)

    def make_adc2_scf(m):
        return _make_scf(m, args.jk_auxbasis, loop_kw['numerics'].scf)

    arm = getattr(args, 'solvent_arm', None) or SOLVENT_ARMS[0]

    def make_state(kind):
        def build(m, field):
            mp2 = MP2State(HFState(m, make_adc2_scf), args.frozen, args.auxbasis,
                           numerics=loop_kw['numerics'],
                           spin_scaling=getattr(args, 'spin_scaling', None))
            if kind == 'S0':
                return mp2
            lr = (field.transition_environment()
                  if kind == 'singlet' and arm == 'ss+lr' else None)
            return ADC2State(mp2, kind, 0, args.nroots, lr, follow=args.track)
        return build
    return make_field, make_state


def _geom(m):
    """The atoms of m as [symbol, x, y, z] in Angstrom."""
    return [[m.atom_symbol(i), *map(float, m.atom_coord(i, unit='Angstrom'))]
            for i in range(m.natm)]


def _mol_of(g, basis, max_memory):
    """The molecule of a geometry list from _geom, its budget max_memory (MB)."""
    return gto.M(atom=[(a[0], tuple(a[1:])) for a in g], basis=basis, verbose=0,
                 max_memory=max_memory)


def memory_budget(asked=None, flags=None):
    """The memory budget of one rank (MB, module docstring): `asked`
    (--max-memory), else this rank's share of the SLURM allocation, else
    PYSCF_MAX_MEMORY; unknown otherwise: pyscf's default, warned about and
    flagged 'memory_budget_unknown' into `flags`."""
    if asked is not None:
        return int(asked)
    share = allocation_max_memory_mb(default=None)
    if share is not None:
        return int(share)
    if os.environ.get('PYSCF_MAX_MEMORY'):
        return int(lib.param.MAX_MEMORY)
    flag('memory_budget_unknown',
         f'no --max-memory, SLURM allocation or PYSCF_MAX_MEMORY: each rank keeps '
         f"pyscf's default of {lib.param.MAX_MEMORY} MB, and a tiled force whose "
         'estimate exceeds it is refused', RuntimeWarning, into=flags)
    return int(lib.param.MAX_MEMORY)


def _refreezes(args, kind):
    """1 when a walk of `kind` runs the refreeze loop (module docstring): a
    GW-BSE excited state's surface freezes its chain's conventions; ADC(2)
    and the GW-BSE reference freeze nothing."""
    return int(bool(args.refreeze) and args.method == 'gwbse' and kind != 'S0')


def _walk_record(info, asked):
    """A walk's entries in the record: the optimizer's fields under their one
    naming (`excitations.relaxation_fields`) and the refreeze passes, or
    'nothing frozen' where the surface freezes nothing (module docstring)."""
    out = relaxation_fields(info)
    if asked is None:
        out['refreeze'] = 'nothing frozen'
    elif asked:
        out['refreeze_passes'] = [dict(p, shift=float(p['shift']))
                                  for p in info.get('refreeze_passes') or []]
    return out


def _walk_store(args):
    """The store of the walks' progress: the directory <out>.walks (module
    docstring)."""
    return Store.at(args.out + '.walks')


def _progress_name(medium, key):
    """The progress record of the walk of state `key` ('S0', 'S1', 'T1') in
    `medium`: the gas phase's or the solvent's."""
    return f'{"gas" if medium == "gas" else "solvent"}_{key}_progress'


def _walk_stamp(args, kind):
    """What a walk's progress belongs to: the record's settings (the code
    apart, which the record itself checks) and the state; its start, the
    --walk-start files included, is checked apart (`walks.walk_progress`)."""
    settings = _settings(args)
    return dict({k: settings[k] for k in RESUME_KEY if k not in ('code', 'walk_start')},
                kind=kind)


def _set_progress_aside(store, name):
    """Set the progress `name` aside into finished/ once its minimum is in
    the record: a rerun that walks that minimum again starts from its
    start."""
    store.set_aside([n for n in store.names() if n.split('.')[0] == name],
                    'finished')


def _refuse_retired_checkpoints(args):
    """Refuse a walk checkpoint of the earlier form beside the record
    (`<out>.walk.<medium>.<state>.json`), which this driver does not read
    (module docstring)."""
    old = on_root(lambda: sorted(glob.glob(glob.escape(args.out) + '.walk.*.json')))
    if old:
        raise SystemExit(f'{old[0]} is a walk checkpoint of an earlier form, which '
                         f'this driver does not read (the walks keep their progress '
                         f'in {args.out}.walks/): remove it, and that walk starts '
                         f'again from its start')


def _minimum(args, surf, start, nudge, kind, progress=None):
    """(mol, the record) of a walk on surf from start, refrozen where its
    surface freezes conventions (`_refreezes`) and saddle-checked when it
    converged (`excitations.saddle_check`, the photophysics stages' check);
    `flags` the names flagged at its last geometry (module docstring): the
    surface's, and the walk's own 'walk_not_converged',
    'refreeze_not_converged', 'saddle_check' and 'hessian_asymmetric', each warned about
    (`excitations.relaxation_flags`, `saddle_verdict`). The saddle check, its
    escape walk (refrozen as the first) and G are taken on the surface the
    last walk ran on.
    progress: (store, name) of the progress record the first walk writes
    after every accepted step and restarts from (module docstring); None
    keeps none."""
    t = time.time()
    refreeze = _refreezes(args, kind)
    asked = None if (args.method == 'adc2' or kind == 'S0') else refreeze
    first, restarted = {}, None
    if progress is not None:
        store, name = progress
        stamp = _walk_stamp(args, kind)
        device = getattr(args, 'device', None) or 'cpu'
        first['checkpoint'] = progress_writer(store, name, stamp, start, device)
        state = walk_progress(store, name, stamp, start, device)
        if state is not None:
            template = start
            start, first['hess_init'], restarted = restart_from(
                state, lambda coords: molecule_at(template, coords))
            if 'resumed_from_device' in state:
                restarted['device'] = state['resumed_from_device']
            nudge = 0

    def walk(s, at, nudge=0, **kw):
        return relax(s, at, nudge=nudge, refreeze=refreeze,
                     numerics=derived_walk(s, 'the command line caps the walk',
                                           max_cycle=args.maxiter), **kw)
    m, info = walk(surf, start, nudge, **first)
    final = info.get('final_surface', surf)
    out = _walk_record(info, asked)
    if restarted is not None:
        out['restarted_from'] = restarted
    flags = relaxation_flags(kind, info)
    if args.saddle_check and out['converged']:
        m, again, chk, checked = checked_minimum(final, m, walk, kind)
        first = chk['first']
        out['saddle_check'] = dict(
            status=chk['status'],
            lowest_curvature=first['lowest_curvature'],
            negative_modes=first['negative_modes'],
            tolerance=first['tolerance'],
            hessian_asymmetry_rel=chk.get('hessian_asymmetry_rel'),
            hessian_asymmetric=chk.get('hessian_asymmetric'),
            energy_drop=chk.get('energy_drop'),
            second_lowest_curvature=(chk['second'] or {}).get('lowest_curvature'))
        if again is None:
            flags = dict(flags, **checked)
        else:
            out['first_walk'] = dict(out)
            out.update(_walk_record(again, asked))
            final = again.get('final_surface', final)
            flags = checked
    out.update(geometry=_geom(m), G=final.total_energy(m), wall_s=time.time() - t)
    # one log for the walk, its refreezes, the Hessian's twin and an escape walk
    out['loop_log'] = getattr(final, 'loop_log', [])
    # a refrozen surface shares the walk's flag log (SolvatedSurface.refreeze)
    out['flags'] = sorted(set(final.flags_at(m)) | set(flags))
    out['flagged_evaluations'] = len(final.flags)
    return m, out


def _store_minimum(rec, out, R, key, entry):
    """Store a walk's entry under R[key]; one that did not converge was warned
    about by `_minimum` and carries 'walk_not_converged' (module docstring)."""
    R[key] = entry
    R.pop(key + '_failed', None)
    _save(rec, out)


def _flag_names(*parts):
    """The sorted union of flag names: lists of names, or vertical_energies'
    {loop: names}."""
    out = set()
    for part in parts:
        for v in (part.values() if isinstance(part, dict) else [part]):
            out.update(v or [])
    return sorted(out)


# what a rerun drops with an unconverged minimum: everything built on it
_EMISSION_KEYS = ('emission_eV', 'emission_G', 'emission_wall_s', 'emission_flags',
                  'adiabatic_eV', 'adiabatic_flags', 'walk_vs_vertical_G_Ha',
                  'walk_vs_vertical_flag')


def _drop_unconverged(R):
    """A rerun walks an unconverged minimum again: drop it and what was built
    on it (module docstring); an old record's `_failed` entries go too."""
    for key in [k for k in R if k.endswith('_failed')]:
        R.pop(key)
    for X in (R.get('S1'), R.get('T1')):
        if isinstance(X, dict):
            X.pop('minimum_failed', None)
    if 'S0' in R and not R['S0'].get('converged'):
        R.clear()
        return
    for key in ('S1', 'T1'):
        X = R.get(key)
        if isinstance(X, dict) and 'minimum' in X and not X['minimum'].get('converged'):
            for k in ('minimum',) + _EMISSION_KEYS:
                X.pop(k, None)
            R.pop('dEST_adiabatic_eV', None)
            R.pop('dEST_adiabatic_flags', None)


def _ground_state(args, rec, R, medium, mol0, make_field, make_state, loop_kw,
                  store):
    """S0 minimum of one medium into R, unless the record holds it; its
    walk's progress in `store`."""
    if 'S0' not in R:
        def surface():
            return SolvatedSurface(mol0, make_field, make_state('S0'),
                                   label=f'S0 {medium}',
                                   final_grad_max=WALK_GRAD_MAX,
                                   rebuild=surface, **loop_kw)
        surf = surface()
        name = _progress_name(medium, 'S0')
        _store_minimum(rec, args.out, R, 'S0',
                       _minimum(args, surf, mol0, 0, 'S0', progress=(store, name))[1])
        _set_progress_aside(store, name)


def _partner(kind):
    """The other spin's lowest state, whose equilibrium charges start a
    state's loop as well under --loop-starts multi (module docstring)."""
    return 'triplet' if kind == 'singlet' else 'singlet'


def _loop_starts(r):
    """The record's entry of a vertical's equilibrium loop starts (every
    start's G, cycles, convergence and flags), or None for one start."""
    return (r.get('starts') or {}).get('eq_state')


def _absorption(args, rec, R, X, kind, mS0, make_field, make_state, loop_kw,
                eq_q=None):
    """Vertical absorption at the S0 minimum into X, unless the record holds it.
    eq_q: {kind: equilibrium charges at the S0 minimum} of the states done in
    this run, each a start of the others' loops (the partner's, else its loop
    is run) under --loop-starts multi."""
    if 'absorption_eV' not in X:
        t = time.time()
        eq_q = {} if eq_q is None else eq_q
        other = eq_q.get(_partner(kind))
        # under --loop-starts multi the state's walk may start from this
        # vertical's equilibrium charges: its loops then run to the tolerances
        multi = getattr(args, 'loop_starts', 'single') == 'multi'
        r = vertical(make_field, make_state, kind, mS0, loop_kw,
                     starts=None if other is None else {'partner': other},
                     partner=_partner(kind) if args.method == 'adc2' else None,
                     settle=not multi)
        eq = r['loops']['eq_state']
        eq_q[kind] = eq.q
        if getattr(eq, 'start', 'default') != 'default':
            # the walk from here starts on the branch this loop kept
            X.update(absorption_eq_start=eq.start, absorption_eq_q=eq.q.tolist())
        X.update(absorption_eV=r['absorption'] * HARTREE_TO_EV,
                 absorption_G=r['G'], absorption_wall_s=time.time() - t,
                 absorption_flags=_flag_names(R['S0'].get('flags'), r['flags']))
        if _loop_starts(r) is not None:
            X['absorption_loop_starts'] = _loop_starts(r)
        _save(rec, args.out)


def _start_loops(args, kind, medium, start, make_field, make_state, loop_kw):
    """The first loop of a walk started at the geometry `start` (--walk-start)
    in a solvent under --loop-starts multi: the state's equilibrium loop from
    S0's charges there and from the other spin's equilibrium charges there
    (its loop run from S0's), the lowest G kept (`equilibrate_starts`). None
    in the gas phase or with one start."""
    if medium == 'gas' or getattr(args, 'loop_starts', 'single') != 'multi':
        return None
    field = make_field(start)
    g0 = sl.equilibrate(make_state('S0')(start, field), field, **loop_kw)
    other = sl.equilibrate(make_state(_partner(kind))(start, field), field, q0=g0.q,
                           **loop_kw)
    r = sl.equilibrate_starts(lambda: make_state(kind)(start, field), field,
                              {'partner': other.q}, q0=g0.q, **loop_kw)
    return r if getattr(r, 'starts', None) is not None else None


def _excited_minimum(args, rec, X, key, kind, medium, mS0, make_field, make_state,
                     loop_kw, store):
    """Minimum of the state on its surface from the S0 minimum, or from its
    --walk-start geometry (module docstring), unless recorded; its walk's
    progress in `store`."""
    if 'minimum' not in X:
        given = (getattr(args, 'walk_starts', None) or {}).get(key)
        loops = None
        if given is None:
            start, nudge = mS0, START_NUDGE_BOHR
            # a vertical that kept another start than S0's: the walk starts
            # from its charges, on that branch, and its minimum says so
            kept = X.get('absorption_eq_start')
            charges = X.get('absorption_eq_q')
        else:
            start, nudge = molecule_at(mS0, given['coords_bohr']), 0
            loops = _start_loops(args, kind, medium, start, make_field, make_state,
                                 loop_kw)
            kept = None if loops is None else loops.start
            charges = None if loops is None else loops.q
        chosen = kept not in (None, 'default')

        def surface(start=start, kind=kind, key=key,
                    charges=charges if chosen else None):
            return SolvatedSurface(
                start, make_field, make_state(kind), label=f'{key} {medium}',
                final_grad_max=WALK_GRAD_MAX, make_ground=make_state('S0'),
                start_charges=charges,
                rebuild=lambda: surface(start, kind, key, charges), **loop_kw)
        surf = surface()
        name = _progress_name(medium, key)
        entry = _minimum(args, surf, start, nudge, kind,
                         progress=(store, name))[1]
        entry['walk_start'] = ('S0 minimum' if given is None else
                               {'path': given['path'], 'sha256': given['sha256']})
        if loops is not None:
            entry.update(start_loop_starts=loops.starts, start_loop_kept=loops.start,
                         start_loop_flags=sorted({f['flag'] for f in loops.flags}))
        if chosen:
            entry['flags'] = sorted(set(entry['flags']) | {'walk_start_non_default'})
            entry['start_charges_from'] = kept
        _store_minimum(rec, args.out, X, 'minimum', entry)
        _set_progress_aside(store, name)


def _emission(args, rec, R, X, kind, make_field, make_state, loop_kw):
    """Vertical emission at the X minimum and the adiabatic energy, unless recorded."""
    if 'emission_eV' not in X:
        t = time.time()
        mX = _mol_of(X['minimum']['geometry'], args.basis, args.max_memory)
        r = vertical(make_field, make_state, kind, mX, loop_kw,
                     partner=_partner(kind) if args.method == 'adc2' else None)
        X.update(emission_eV=r['emission'] * HARTREE_TO_EV,
                 emission_G=r['G'], emission_wall_s=time.time() - t,
                 emission_flags=_flag_names(X['minimum'].get('flags'), r['flags']))
        if _loop_starts(r) is not None:
            X['emission_loop_starts'] = _loop_starts(r)
        X['adiabatic_eV'] = (X['minimum']['G'] - R['S0']['G']) * HARTREE_TO_EV
        # a lower solution than the walk's at its minimum: the walk followed
        # the upper one, so the adiabatic energy carries the caveat
        X['adiabatic_flags'] = _flag_names(
            X['minimum'].get('flags'), R['S0'].get('flags'),
            [n for n in r['flags'].get('eq_state', [])
             if n == 'solvation_starts_disagree'])
        refrozen = X['minimum'].get('refreeze') in ('measured', 'not converged')
        X['walk_vs_vertical_G_Ha'], X['walk_vs_vertical_flag'] = walk_vs_vertical(
            kind, X['minimum']['G'], r['G']['eq_state'], refrozen, args.loop_tol_energy)
        _save(rec, args.out)


def _run_medium(args, rec, medium, mol0, loop_kw):
    """All pieces of one medium: S0, then absorption, minimum, emission per state."""
    R = rec.setdefault(medium, {})
    _drop_unconverged(R)
    make_field, make_state = _factories(args, medium, loop_kw)
    store = _walk_store(args)
    _ground_state(args, rec, R, medium, mol0, make_field, make_state, loop_kw,
                  store)
    mS0 = _mol_of(R['S0']['geometry'], args.basis, args.max_memory)
    eq_q = {}
    for kind in args.states:
        key = 'S1' if kind == 'singlet' else 'T1'
        X = R.setdefault(key, {})
        _absorption(args, rec, R, X, kind, mS0, make_field, make_state, loop_kw,
                    eq_q=eq_q)
        _excited_minimum(args, rec, X, key, kind, medium, mS0, make_field,
                         make_state, loop_kw, store)
        _emission(args, rec, R, X, kind, make_field, make_state, loop_kw)
    if 'S1' in R and 'T1' in R and 'adiabatic_eV' in R['S1'] and 'adiabatic_eV' in R['T1']:
        R['dEST_adiabatic_eV'] = R['S1']['adiabatic_eV'] - R['T1']['adiabatic_eV']
        R['dEST_adiabatic_flags'] = _flag_names(R['S1'].get('adiabatic_flags'),
                                                R['T1'].get('adiabatic_flags'))
        _save(rec, args.out)


def _print_summary(rec, media):
    """Print the eV entries of the record for the media run (rank 0)."""
    if not is_root():
        return
    print(json.dumps({m: {k: {kk: vv for kk, vv in v.items() if kk.endswith('eV')}
                          if isinstance(v, dict) else v
                          for k, v in rec[m].items()} for m in media}, indent=1))


def main(argv=None):
    """Parse `argv` (omitted: the command line) and run; the exit status."""
    args = _parse_args(argv)
    run_flags = []
    args.max_memory = memory_budget(args.max_memory, run_flags)
    _resolve_basis(args)
    mol0 = gto.M(atom=args.atom, basis=args.basis, verbose=0, max_memory=args.max_memory)
    _check_args(args, mol0)
    args.walk_starts = _walk_starts(args, mol0)
    if args.method == 'gwbse':
        # one object: every GW-BSE model holds it, the loops are handed the same
        loop_kw = dict(numerics=gwbse_numerics(args, mol0))
    else:
        loop_kw = dict(numerics=adc2_numerics(args))
    comm = None
    if args.distribute:
        world, _, size = grid_comm()
        comm = None if size == 1 else world
    with distributed(comm):
        rec = _start_record(args)
        _refuse_retired_checkpoints(args)
    rec.update(max_memory_mb=args.max_memory, numerics=loop_kw['numerics'].to_record(),
               device=device_of(loop_kw['numerics']).identity(),
               run_flags=sorted({f['flag'] for f in run_flags}))
    media = ((['gas'] if 'gas' in args.media else [])
             + ([args.solvent] if args.solvent and 'solvent' in args.media else []))
    with distributed(comm):
        for medium in media:
            _run_medium(args, rec, medium, mol0, loop_kw)
        _print_summary(rec, media)
    return 0
