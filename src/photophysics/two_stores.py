"""The S0 Hessian and the rate table of a run whose T1 minimum was walked in a
store of its own.

A production run may walk S1 and T1 at the same time, each from R0 in its own
store: the S1 store holds s0, vert and s1, the T1 store s0 and t1, under ONE
declaration. This command takes the S1 store's command line (the same
arguments, `--out` its root) and names the T1 store's root with `--t1-out`.
It runs the hess stage in the S1 store, then the rate stage there, reading t1
from the T1 store (`stages.rates`, `stages.t1_of_store`):

    python -m src.photophysics rates --xyz emitter.xyz ... --out s1_store \\
        --t1-out t1_store

The T1 store is refused, with the difference named, unless both stores hold
this declaration's records, the same R0 to the bit, and records written on one
clean commit. That is checked before the Hessian is computed (without the
Hessian's own record) and again, with it, before the table.

The table's bath is the S0 modes (`rate_models.BATH`); its rates are the
quoted ones. With `--duschinsky-hessians S0 S1 T1` (three ORCA .hess files,
each at that program's own minimum of the state, of the run's medium) the
table also carries ISC, RISC and k_IC on Duschinsky baths of those Hessians,
labelled as such (`duschinsky_rates`), with each file's sha256:

    python -m src.photophysics rates ... --out s1_store --t1-out t1_store \\
        --duschinsky-hessians s0.hess s1.hess t1.hess \\
        --duschinsky-grids DEFGRID2 grid7 grid7

The files are hashed when the command line is read, and read on the run's
atoms before the S0 Hessian is computed.
"""
import functools
import warnings

from src.Base.utils.parallel.memory import allocation_max_memory_mb
from src.Base.utils.parallel.mpi_grid import distributed, grid_comm
from src.photophysics import cli, duschinsky_rates, stages
from src.photophysics.recipes import resolved_declaration
from src.photophysics.records import StageRefused, log
from src.photophysics.store import Store

#: The stages this command runs, in the S1 store.
STAGES = ('hess', 'rate')
#: The S1 store's records the T1 store is checked against before the
#: Hessian exists.
BEFORE_HESS = ('s0', 'vert', 's1')


def parser():
    """The photophysics command line (`cli.parser`), --t1-out and
    --duschinsky-hessians."""
    ap = cli.parser()
    ap.prog = 'python -m src.photophysics rates'
    ap.description = __doc__
    ap.add_argument('--t1-out', required=True, metavar='ROOT',
                    help='the root of the store the T1 walk wrote (its '
                         '--out), under the same declaration')
    ap.add_argument('--duschinsky-hessians', nargs=3, default=None,
                    metavar=('S0', 'S1', 'T1'),
                    help='three ORCA .hess files of S0, S1 and T1, each at '
                         'its own minimum, of the run\'s medium: ISC, RISC '
                         'and k_IC on their Duschinsky baths beside the '
                         'table (frequencies and mode mixing only)')
    ap.add_argument('--duschinsky-grids', nargs=3, default=None,
                    metavar=('S0', 'S1', 'T1'),
                    help='with --duschinsky-hessians, required: the '
                         'integration grid each was computed on (a label, '
                         'e.g. DEFGRID2 or grid7); different labels flag '
                         'duschinsky_mixed_grids')
    return ap


def rate_from_two_stores(declaration, store, t1_store, *, max_memory,
                         dry_run=False, hessians=None):
    """{stage: record} of the hess and rate stages of `declaration` in
    `store`, the rate table reading t1 from `t1_store` and, with `hessians`
    (`duschinsky_rates.ExcitedHessians`), carrying the Duschinsky block.
    Refused before any SCF where `store` lacks s0, vert or s1, `t1_store` is
    not this run's T1 store (`stages.t1_of_store`), or a declared Hessian
    cannot be read on the run's atoms."""
    # the declaration a run of these stages takes, as `stages.run_tadf` does:
    # the walk's recipe where it names none, so the stamps are the walk's
    declaration = resolved_declaration(declaration, STAGES)
    run = stages.Run(declaration, store, max_memory)
    stages.describe_run(run, STAGES, run.refuse_early(STAGES))
    log(f't1 from {t1_store.dir}')
    missing = [n for n in BEFORE_HESS if not run.reusable(n)]
    if missing:
        raise StageRefused(f'rates: {store.dir} needs {", ".join(missing)} '
                           f'(the S1 walk\'s stages s0, vert and s1)')
    stages.ground_minimum(run)
    stages.t1_of_store(run, t1_store, here=BEFORE_HESS)
    if hessians is not None:
        with warnings.catch_warnings():
            # read again, warned about and flagged, by the rate stage
            warnings.simplefilter('ignore')
            hessians.read(run.mol_in, [])
    if dry_run:
        return {}
    out = {}
    for name, stage in (('hess', stages.ground_modes),
                        ('rate', functools.partial(stages.rates,
                                                   t1_store=t1_store,
                                                   hessians=hessians))):
        log(f'===== {name} =====')
        out[name] = stages.flag_scfs(run, name, stage)
    log(f'{declaration.system.name}: hess and rate done')
    return out


def main(argv=None):
    """Parse `argv` and run hess and rate across the two stores."""
    args = parser().parse_args(argv)
    if args.stages is not None:
        raise SystemExit('rates runs the stages hess and rate: give no '
                         '--stages')
    declaration = cli.declaration_of(args)
    if (args.duschinsky_hessians is None) != (args.duschinsky_grids is None):
        raise SystemExit('--duschinsky-hessians and --duschinsky-grids go '
                         'together: each Hessian with the grid it was '
                         'computed on')
    hessians = (None if args.duschinsky_hessians is None else
                duschinsky_rates.ExcitedHessians.of(
                    *args.duschinsky_hessians,
                    grids=args.duschinsky_grids))
    comm = None
    if args.distribute:
        world, _, size = grid_comm()
        comm = None if size == 1 else world
    max_memory = (args.max_memory if args.max_memory is not None
                  else allocation_max_memory_mb(default=cli.TADF_ALLOCATION_MB))
    with distributed(comm):
        rate_from_two_stores(declaration, Store(args.out, declaration),
                             Store(args.t1_out, declaration),
                             max_memory=max_memory, dry_run=args.dry_run,
                             hessians=hessians)
    return 0
