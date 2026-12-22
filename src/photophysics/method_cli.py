"""`python -m src.photophysics method ...`: the TADF stages of a correlated
wavefunction method (`method_stages`) from the command line, in the gas
phase:

    python -m src.photophysics method --method adc2 --xyz mol.xyz \
        --basis cc-pvdz --auxbasis cc-pvdz-ri --jk-auxbasis cc-pvdz-jkfit \
        --frozen 2 --n-states 3 --saddle-check 1 --hessian numerical \
        --excited-hessians 0 --temperature 300 --lambda-env 0.05 --out store_dir

from the repository root. The store is --out itself; a second launch with
the same options reads what is there and runs what is not (a walk resumes
from its last accepted step). --stages names some of s0 hess vert s1 t1
rate (default: all of them). --redo-soc-derivatives with --stages s1 t1
rate recomputes the spin-orbit derivatives of held minima that took the
single step of the whole operator or are ADC(2) two-path sums, without walking, and the rate table on
them. Every option without a default is required:
the run states what it computes. The threads are the environment's.

The plug-ins are `PLUGINS` by name; a method is added there and in
`method_plugins`, nothing else.
"""
import argparse

from pyscf import gto

from src.Base.numerics.constants import (SCF_MAX_CYCLE, SCF_OPTIMIZATION_CONV_TOL,
                                         PHOTOPHYSICS_LOOP_TOL_ENERGY,
                                         PHOTOPHYSICS_LOOP_TOL_Q,
                                         STATE_MODEL_SCF_GRAD_TOL, UISC_BLOCKS, UISC_DQ,
                                         UISC_N_MODES)
from src.photophysics.cli import rate_model_of
from src.Base.numerics.numerics import Numerics
from src.photophysics.method_plugins import ADC2Plugin, CC2Plugin
from src.photophysics.method_stages import (HESSIAN_ROUTES, MethodRun, STAGE_ORDER,
                                            run_stages)
from src.environments.medium import parse as parse_medium
from src.photophysics.store import Store

#: The method plug-ins by name.
PLUGINS = {'adc2': ADC2Plugin, 'cc2': CC2Plugin}


def parser():
    p = argparse.ArgumentParser(prog='python -m src.photophysics method',
                                description=__doc__.split('\n\n')[0])
    p.add_argument('--method', required=True, choices=sorted(PLUGINS))
    p.add_argument('--xyz', required=True, help='the start geometry (Angstrom)')
    p.add_argument('--basis', required=True)
    p.add_argument('--auxbasis', required=True, help='the correlation fit')
    p.add_argument('--jk-auxbasis', required=True, help="the SCF's fit")
    p.add_argument('--frozen', required=True, type=int, help='frozen core orbitals')
    p.add_argument('--n-states', required=True, type=int,
                   help='roots of each spin in every walk and evaluation (at least 2)')
    p.add_argument('--saddle-check', required=True, type=int, choices=(0, 1))
    p.add_argument('--hessian', required=True, choices=HESSIAN_ROUTES)
    p.add_argument('--external-hessian', default=None, help='an ORCA .hess at R0')
    p.add_argument('--vert-derivatives', action='store_true',
                   help="the vert stage also computes R0's spin-orbit table and "
                        'derivatives (spin-orbit derivatives, d_ground), which no rate '
                        'reads; for diagnostics')
    p.add_argument('--redo-soc-derivatives', action='store_true',
                   help='recompute the spin-orbit derivatives of the held s1/t1 minima '
                        'that took the single step of the whole operator or are ADC(2) '
                        'two-path sums, without walking')
    p.add_argument('--excited-hessians', required=True, type=int, choices=(0, 1),
                   help='1: the S1 and T1 Hessians by central differences of the '
                        'method\'s forces (stages hess_s1, hess_t1), and the '
                        'Duschinsky block beside the rate table')
    p.add_argument('--temperature', required=True, type=float, help='K')
    p.add_argument('--lambda-env', required=True, type=float,
                   help='the surroundings\' reorganization energy, eV')
    p.add_argument('--manifold-gaps', default='stacked', choices=('stacked', 'adiabatic'))
    p.add_argument('--track', default='index', choices=('index', 'overlap'))
    p.add_argument('--environment', default='gas',
                   help="'gas', or a continuum (src.environments.medium): its equilibrium "
                        'state-specific loop around every state (method_stages)')
    p.add_argument('--cavity', default=None)
    p.add_argument('--solvent-arm', default='ss', choices=('ss', 'ss+lr'))
    p.add_argument('--solvent-scheme', default='eq', choices=('eq', 'noneq'),
                   help="'noneq': the excited walks on G_neq(X | S0) (method_stages)")
    p.add_argument('--loop-starts', default='single', choices=('single', 'multi'),
                   help="'multi': each vertical's equilibrium loop also starts from the "
                        "other spin's equilibrium charges, the lowest G kept")
    p.add_argument('--rate-model', default='tadf', choices=('tadf', 'uisc'),
                   help='uisc: the vib stage and the UISC table (`uisc`)')
    p.add_argument('--uisc-modes', type=int, default=UISC_N_MODES)
    p.add_argument('--uisc-dq', type=float, default=UISC_DQ)
    p.add_argument('--uisc-blocks', type=int, nargs=2, default=UISC_BLOCKS,
                   metavar=('S', 'T'))
    p.add_argument('--stages', nargs='+', default=None, choices=STAGE_ORDER)
    p.add_argument('--out', required=True, help='the store directory')
    return p


def run_numerics(multi_start=False):
    """The run's Numerics: every mean field to the walk route's energy
    test and the orbital gradient a state model needs at most, the roots
    below the loop's charge tolerance (as the solvated driver's); multi_start:
    the solvent loop's several starts (--loop-starts multi)."""
    return Numerics(scf={'conv_tol': SCF_OPTIMIZATION_CONV_TOL,
                         'conv_tol_grad': STATE_MODEL_SCF_GRAD_TOL,
                         'max_cycle': SCF_MAX_CYCLE},
                    solvent={'loop_tol_q': PHOTOPHYSICS_LOOP_TOL_Q,
                             'loop_tol_energy': PHOTOPHYSICS_LOOP_TOL_ENERGY,
                             'loop_multi_start': bool(multi_start)}
                    ).solved_for_the_loop('adc')


def main(argv=None):
    args = parser().parse_args(argv)
    mol = gto.M(atom=args.xyz, basis=args.basis, verbose=0)
    plugin = PLUGINS[args.method](basis=args.basis, auxbasis=args.auxbasis,
                                  jk_auxbasis=args.jk_auxbasis, frozen=args.frozen,
                                  numerics=run_numerics(args.loop_starts == 'multi'),
                                  track=args.track,
                                  solvent_arm=args.solvent_arm)
    medium = None if args.environment == 'gas' else parse_medium(args.environment, args.cavity)
    run = MethodRun(plugin, mol, Store.at(args.out, None if medium is None else medium.record()),
                    environment=args.environment, cavity=args.cavity,
                    solvent_scheme=args.solvent_scheme,
                    saddle_check=bool(args.saddle_check),
                    hessian=args.hessian, external_hessian=args.external_hessian,
                    n_states=args.n_states, temperature=args.temperature,
                    lambda_env_ev=args.lambda_env, manifold_gaps=args.manifold_gaps,
                    excited_hessians=bool(args.excited_hessians),
                    vert_derivatives=args.vert_derivatives,
                    redo_soc_derivatives=args.redo_soc_derivatives,
                    rate_model=(None if args.rate_model == 'tadf' else rate_model_of(args)))
    run_stages(run, args.stages)
    return 0
