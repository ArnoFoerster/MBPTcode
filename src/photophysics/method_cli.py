"""`python -m src.photophysics method ...`: the TADF stages of a correlated
wavefunction method (`method_stages`) from the command line, in the gas
phase:

    python -m src.photophysics method --method adc2 --xyz mol.xyz \
        --basis cc-pvdz --auxbasis cc-pvdz-ri --jk-auxbasis cc-pvdz-jkfit \
        --frozen 2 --n-states 3 --saddle-check 1 --hessian numerical \
        --temperature 300 --lambda-env 0.0 --out store_dir

from the repository root. The store is --out itself; a second launch with
the same options reads what is there and runs what is not (a walk resumes
from its last accepted step). --stages names some of s0 hess vert s1 t1
rate (default: all of them). Every option without a default is required:
the run states what it computes. The threads are the environment's.

The plug-ins are `PLUGINS` by name; a method is added there and in
`method_plugins`, nothing else.
"""
import argparse

from pyscf import gto

from src.Base.numerics.constants import (SCF_MAX_CYCLE, SCF_OPTIMIZATION_CONV_TOL,
                                         STATE_MODEL_SCF_GRAD_TOL)
from src.Base.numerics.numerics import Numerics
from src.photophysics.method_plugins import ADC2Plugin
from src.photophysics.method_stages import (HESSIAN_ROUTES, MethodRun, STAGE_ORDER,
                                            run_stages)
from src.photophysics.store import Store

#: The method plug-ins by name.
PLUGINS = {'adc2': ADC2Plugin}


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
    p.add_argument('--temperature', required=True, type=float, help='K')
    p.add_argument('--lambda-env', required=True, type=float,
                   help='the surroundings\' reorganization energy, eV')
    p.add_argument('--manifold-gaps', default='stacked', choices=('stacked', 'adiabatic'))
    p.add_argument('--track', default='index', choices=('index', 'overlap'))
    p.add_argument('--stages', nargs='+', default=None, choices=STAGE_ORDER)
    p.add_argument('--out', required=True, help='the store directory')
    return p


def run_numerics():
    """The run's Numerics: every mean field to the walk route's energy
    test and the orbital gradient a state model needs at most, the roots
    below the loop's charge tolerance (as the solvated driver's)."""
    return Numerics(scf={'conv_tol': SCF_OPTIMIZATION_CONV_TOL,
                         'conv_tol_grad': STATE_MODEL_SCF_GRAD_TOL,
                         'max_cycle': SCF_MAX_CYCLE}).solved_for_the_loop('adc')


def main(argv=None):
    args = parser().parse_args(argv)
    mol = gto.M(atom=args.xyz, basis=args.basis, verbose=0)
    plugin = PLUGINS[args.method](basis=args.basis, auxbasis=args.auxbasis,
                                  jk_auxbasis=args.jk_auxbasis, frozen=args.frozen,
                                  numerics=run_numerics(), track=args.track)
    run = MethodRun(plugin, mol, Store.at(args.out), saddle_check=bool(args.saddle_check),
                    hessian=args.hessian, external_hessian=args.external_hessian,
                    n_states=args.n_states, temperature=args.temperature,
                    lambda_env_ev=args.lambda_env, manifold_gaps=args.manifold_gaps)
    run_stages(run, args.stages)
    return 0
