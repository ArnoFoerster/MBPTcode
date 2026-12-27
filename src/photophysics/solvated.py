"""Solvated absorption, emission and adiabatic energies of the lowest ADC(2)
singlet and triplet of one molecule, in the gas phase and in a continuum,
written as one JSON record.

    python -m src.photophysics solvated --xyz mol.xyz \
        --basis cc-pvdz --auxbasis cc-pvdz-ri --jk-auxbasis cc-pvdz-jkfit \
        --environment toluene --saddle-check 1 --out record.json

GW-BSE states in a continuum are walked by the photophysics stages (`stages`,
--solvent-scheme scheme-b-eq); --method gwbse is refused with that name.

Run it from the repository root (or with it on PYTHONPATH); `main(argv)` is the
same run from Python. The threads are the environment's (no --threads). The
options this driver shares with the TADF run (`cli`: --basis, --basis-for,
--environment, --saddle-check, --loop-tol-q, --loop-tol-energy,
--loop-tolerance, --loop-starts) have one name, type and meaning on both, and
a required one has no default here either.

--environment names the continuum: a solvent of pyscf's SMD table, or any
medium by its two constants, eps=EPS_S,n2=N2 (src.environments.medium), on
the cavity --cavity names; 'gas' runs the gas phase alone. Every state
model, loop and SCF of the run reads that one medium.

For each medium (gas, and the solvent if given):

    S0 minimum      the ground state (MP2) optimized (equilibrium-solvated:
                    its reaction field self-consistent with its relaxed
                    density)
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
own vertical loop, at an X minimum that state's loop run there), and keeps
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
another start than S0's and with it another solution
(`solvation_loop.on_other_solution`: G lower by more than that spread), the
state's walk starts from that loop's charges
(absorption_eq_start, absorption_eq_q) and its minimum is flagged
'walk_start_non_default' (start_charges_from names the start); the charges
the state ends in there (loop_charges) start the emission's loop as well.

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
start (start_loop_starts) and the one kept (start_loop_kept), and a start
kept with another solution is flagged 'walk_start_non_default' as above. Each
minimum names its start in `walk_start`: the file's path and sha256, or 'S0
minimum'. The files' sha256 are a setting of the record (walk_start, in its
resume key), so a rerun with another start is refused; a walk's progress
(below) resumes as before, and progress from another start is walked again.

An ADC(2) surface freezes nothing at its first geometry, so no walk is
refrozen and every minimum's record says so (refreeze: 'nothing frozen').
walk_vs_vertical_G_Ha in the record is G_eq of the state at its minimum on
the walk's surface minus the same on the vertical's, a number of the loop
tolerance's size: flagged (walk_vs_vertical_flag) and warned about above
WALK_VERTICAL_G_FLAG_FACTOR loop tolerances.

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
built there (`walks.restart_from`). The minimum records `restarted_from` (the
pass, the accepted steps and G at the restart geometry); the progress is set
aside into `<out>.walks/finished/` once the minimum is in the record. Progress of another calculation (settings, medium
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

The mean field is density-fitted Hartree-Fock (--jk-auxbasis). Every
molecule's memory budget (MB per rank, its max_memory, which pyscf and the
tiled forces' memory check read) is --max-memory, else this rank's share of the SLURM allocation (allocation_max_memory_mb), else
PYSCF_MAX_MEMORY; with none of them the budget is unknown: pyscf's default is
kept, warned about and flagged 'memory_budget_unknown' (the record's
`run_flags`), since a tiled force above it is then refused.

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
from pyscf import gto, lib, scf

from src.Base.orbital_spaces import frozen_core
from src.Base.basis.basis_map import atom_basis_names, molecule_basis, parse_basis_for
from src.Base.basis.ri_fallback import paired_auxbasis, paired_jk_auxbasis
from src.Base.numerics.constants import (ADC2_SPIN_SCALING, BOHR_TO_ANGSTROM,
                                         HARTREE_TO_EV, LOOP_FORCE_FRACTION,
                                         PHOTOPHYSICS_LOOP_TOL_ENERGY,
                                         PHOTOPHYSICS_LOOP_TOL_Q,
                                         SCF_MAX_CYCLE, SCF_OPTIMIZATION_CONV_TOL,
                                         STATE_MODEL_SCF_GRAD_TOL,
                                         START_NUDGE_BOHR)
from src.Base.numerical_flags import flag
from src.Base.numerics.numerics import Numerics
from src.Base.utils.device import DEVICES, DeviceUnavailable, device_of
from src.Base.utils.parallel.memory import allocation_max_memory_mb
from src.Base.utils.parallel.mpi_grid import distributed, grid_comm, is_root
from src.environments import solvation_loop as sl
from src.environments.reaction_field import ContinuumField, NoMedium
from src.environments.solvent_vocabulary import GAS
from src.Base.utils.record_compat import (SOLVATED_ABSENT, SOLVATED_GWBSE,
                                          same_code, solvated_absent)
from src.Base.utils.record_io import code_id
from src.environments.medium import (CAVITY_CONVENTIONS, DEFAULT_CAVITY,
                                     parse as parse_medium)
from src.gradients.state_models import HFState, MP2State
from src.gradients.adc.ee_state_model import ADC2State
from src.properties.excitations import relaxation_fields, relaxation_flags
from src.properties.optimize import derived_walk, relax, resolved_conv
from src.gradients.solvated_surface import SolvatedSurface
from src.Base.geometry.geometry import molecule_at
from src.photophysics import cli
from src.photophysics.store import Store, on_root
from src.photophysics.walks import (checked_minimum, progress_writer,
                                    restart_from, walk_progress)
from src.photophysics.state_specific import vertical, walk_vs_vertical

#: How an ADC(2) state meets the continuum: the state-specific loop with the
#: singlet's LR term, or alone (module docstring).
SOLVENT_ARMS = ('ss', 'ss+lr')
#: The walks' convergence bar on the force (`relax`'s default), below which a
#: loop tied to the gradient runs to its tolerances (module docstring).
WALK_GRAD_MAX = resolved_conv(None)['opt_grad_max']
#: The options' values when not given.
ADC2_DEFAULTS = dict(auxbasis='cc-pvdz-ri', nroots=3, solvent_arm=SOLVENT_ARMS[0],
                     device='cpu')


def _method(name):
    """--method's value; GW-BSE is refused with the command that walks it."""
    if name == 'gwbse':
        raise argparse.ArgumentTypeError(
            'GW-BSE states in the gas phase and in a continuum are walked by '
            'the photophysics stages: python -m src.photophysics --environment '
            'toluene --solvent-scheme scheme-b-eq --tda ... '
            '(the whole command: docs/methods/photophysics.md, "Energies in a '
            'solvent")')
    return name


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
    p.add_argument('--method', type=_method, choices=('adc2',), default='adc2',
                   help='the state models: ADC(2)')
    p.add_argument('--distribute', action='store_true',
                   help='run over the ranks of the launch')
    p.add_argument('--max-memory', type=int, default=None,
                   help='memory budget of one rank in MB (default: its share of '
                        'the SLURM allocation, else PYSCF_MAX_MEMORY)')
    cli.add_basis_options(p)
    p.add_argument('--auxbasis', default=None,
                   help="default cc-pvdz-ri; with --basis-for each element's -ri")
    p.add_argument('--jk-auxbasis', default=None,
                   help="default cc-pvdz-jkfit; with --basis-for each element's -jkfit")
    cli.add_environment_option(p)
    p.add_argument('--cavity', default=None, choices=sorted(CAVITY_CONVENTIONS),
                   help='the cavity convention, radius set and scale (default '
                        'the one --environment names, else DEFAULT_CAVITY)')
    p.add_argument('--frozen', type=int, default=None,
                   help='default the core shells')
    p.add_argument('--nroots', type=int, default=None, help='default 3')
    p.add_argument('--spin-scaling', choices=tuple(ADC2_SPIN_SCALING), default=None,
                   help='spin-component scaled ADC(2) on the same-scaled MP2 '
                        '(default none: ADC(2))')
    p.add_argument('--solvent-arm', choices=SOLVENT_ARMS, default=None,
                   help="'ss' (default) the state-specific loop alone, "
                        "'ss+lr' the loop with the singlet's LR term")
    p.add_argument('--device', choices=DEVICES, default=None,
                   help="where the folded operator's doubles run, 'cpu' "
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
    cli.add_saddle_check_option(p)
    # every run walks, and a walk's loop takes neither energy-only choice
    cli.add_loop_options(p, energy_only=False)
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
                state_method='adc2', **SOLVATED_GWBSE,
                **{k: getattr(args, k, SOLVATED_ABSENT[k]) for k in SOLVATED_ABSENT
                   if k not in ('cavity', 'solvent_arm', 'walk_start')},
                cavity=_cavity(args), walk_start=_walk_start_setting(args),
                solvent_arm=None if args.solvent is None else getattr(args, 'solvent_arm', None))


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
    scaled = getattr(args, 'spin_scaling', None)
    adc = ('ADC(2) (folded, DF) on DF-MP2' if scaled is None else
           f'{scaled.upper()}-ADC(2) (folded, DF) on DF-{scaled.upper()}-MP2, '
           f'(c_os, c_ss) = {tuple(ADC2_SPIN_SCALING[scaled])}')
    if args.solvent is not None:
        adc += ('; singlets with the LR term at eps_inf'
                if (getattr(args, 'solvent_arm', None) or SOLVENT_ARMS[0]) == 'ss+lr'
                else '; no LR term (state-specific loop only)')
    medium = None if args.solvent is None else parse_medium(args.solvent, getattr(args, 'cavity', None))
    rec.update(settings, host=platform.node(),
               medium=None if medium is None else medium.record(),
               method=f'{adc}, '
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


def _make_scf(m, jk_auxbasis, converged):
    """The density-fitted RHF of m, converged as `converged`, the scf section
    of the run's Numerics (conv_tol, conv_tol_grad, max_cycle), the one the
    record states."""
    mf = scf.RHF(m).density_fit(auxbasis=jk_auxbasis)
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
    """The one Numerics of a run: the loop's tolerances and the mean field's
    convergence of a walk (the photophysics stages' energy test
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
    `ADC2_DEFAULTS`' -ri)."""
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
        args.auxbasis = paired_auxbasis(args.basis)
    elif args.jk_auxbasis is None:
        args.jk_auxbasis = 'cc-pvdz-jkfit'


def _check_args(args, mol0):
    """Refuse a medium --environment cannot name; fill the defaults."""
    if args.solvent is not None:
        try:
            parse_medium(args.solvent, getattr(args, 'cavity', None))
        except ValueError as err:
            raise SystemExit(f'--environment {args.solvent}: {err}') from err
    for name, value in ADC2_DEFAULTS.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)
    if args.frozen is None:
        args.frozen = frozen_core(mol0)


def _factories(args, medium, loop_kw):
    """(make_field, make_state) for one medium; make_state(kind) builds a state."""
    if medium == 'gas':
        make_field = NoMedium
    else:
        continuum = parse_medium(medium, getattr(args, 'cavity', None))
        make_field = lambda m: ContinuumField.from_environment(continuum.screening(m))

    def make_scf(m):
        return _make_scf(m, args.jk_auxbasis, loop_kw['numerics'].scf)

    arm = getattr(args, 'solvent_arm', None) or SOLVENT_ARMS[0]

    def make_state(kind):
        def build(m, field):
            mp2 = MP2State(HFState(m, make_scf), args.frozen, args.auxbasis,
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


def _walk_record(info):
    """A walk's entries in the record: the optimizer's fields under their one
    naming (`excitations.relaxation_fields`); the surface freezes nothing
    (module docstring)."""
    return dict(relaxation_fields(info), refreeze='nothing frozen')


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
    """(mol, the record) of a walk on surf from start, saddle-checked when it
    converged (`excitations.saddle_check`, the photophysics stages' check);
    `flags` the names flagged at its last geometry (module docstring): the
    surface's, and the walk's own 'walk_not_converged', 'saddle_check' and
    'hessian_asymmetric', each warned about (`excitations.relaxation_flags`,
    `saddle_verdict`). The saddle check, its escape walk and G are taken on
    the surface the last walk ran on.
    progress: (store, name) of the progress record the first walk writes
    after every accepted step and restarts from (module docstring); None
    keeps none."""
    t = time.time()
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
        return relax(s, at, nudge=nudge, refreeze=0,
                     numerics=derived_walk(s, 'the command line caps the walk',
                                           max_cycle=args.maxiter), **kw)
    m, info = walk(surf, start, nudge, **first)
    final = info.get('final_surface', surf)
    out = _walk_record(info)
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
            out.update(_walk_record(again))
            final = again.get('final_surface', final)
            flags = checked
    out.update(geometry=_geom(m), G=final.total_energy(m), wall_s=time.time() - t)
    if getattr(final, 'kept_start', False) and final.last is not None:
        # a branch S0's charges do not lead to: a start of the emission's loop
        out['loop_charges'] = np.asarray(final.last['result'].q, float).tolist()
    # one log for the walk, the Hessian's twin and an escape walk
    out['loop_log'] = getattr(final, 'loop_log', [])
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
                     partner=_partner(kind),
                     settle=not multi)
        eq = r['loops']['eq_state']
        eq_q[kind] = eq.q
        if sl.on_other_solution(eq, loop_kw['numerics'].solvent.loop_start_spread):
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
            # a vertical that kept another solution than S0's charges lead
            # to: the walk starts from its charges, on that branch, and its
            # minimum says so
            kept = X.get('absorption_eq_start')
            charges = X.get('absorption_eq_q')
            chosen = kept is not None
        else:
            start, nudge = molecule_at(mS0, given['coords_bohr']), 0
            loops = _start_loops(args, kind, medium, start, make_field, make_state,
                                 loop_kw)
            kept = None if loops is None else loops.start
            charges = None if loops is None else loops.q
            chosen = loops is not None and sl.on_other_solution(
                loops, loop_kw['numerics'].solvent.loop_start_spread)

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
        walked = X['minimum'].get('loop_charges')
        r = vertical(make_field, make_state, kind, mX, loop_kw,
                     starts=None if walked is None else {'walk': walked},
                     partner=_partner(kind))
        X.update(emission_eV=r['emission'] * HARTREE_TO_EV,
                 emission_G=r['G'], emission_wall_s=time.time() - t,
                 emission_flags=_flag_names(X['minimum'].get('flags'), r['flags']))
        if _loop_starts(r) is not None:
            X['emission_loop_starts'] = _loop_starts(r)
        X['adiabatic_eV'] = (X['minimum']['G'] - R['S0']['G']) * HARTREE_TO_EV
        # a lower solution than the one the walk's start leads to at its
        # minimum: the walk followed the upper one, so the adiabatic energy
        # carries the caveat
        X['adiabatic_flags'] = _flag_names(
            X['minimum'].get('flags'), R['S0'].get('flags'),
            [n for n in r['flags'].get('eq_state', [])
             if n == 'solvation_starts_disagree' and sl.on_other_solution(
                 r['loops']['eq_state'],
                 loop_kw['numerics'].solvent.loop_start_spread,
                 than='default' if walked is None else 'walk')])
        X['walk_vs_vertical_G_Ha'], X['walk_vs_vertical_flag'] = walk_vs_vertical(
            kind, X['minimum']['G'], r['G']['eq_state'], False, args.loop_tol_energy)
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
    # one object: every state model holds it, the loops are handed the same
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
