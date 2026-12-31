"""The solvation loop over MPI ranks (src.environments.solvation_loop with the state
models of src.gradients.state_models and eeADC.ee_state_model): every
rank runs the loop with its own molecule, medium and state objects, and every
rank must come back with the serial loop's numbers to a few ulp (each rank
computes them). Two and three simulated ranks
(simulated_comm.run_simulated; the fold and the relaxed densities shared out over
them), water 6-31G (bent, non-symmetric), frozen 1, cc-pvdz-ri /
cc-pvdz-jkfit, toluene IEF-PCM.

  1. G_eq, E(q), the charges, the relaxed density, the cycle count and the
     force of G_eq, for MP2 S0, ADC(2) S1 (with its LR term) and T1, and the
     S1 absorption and emission (vertical_energies: two equilibrium and two
     non-equilibrium loops, the slow charges handed between them): every
     rank holds rank 0's numbers to a few ulp, and 2 ranks give 3 ranks' to
     round-off (ROUNDOFF) where the two loops end in the same cycle: each
     rank count divides the SCF over its ranks and sums its partials in its
     own pieces. That round-off can end one of them a cycle earlier (S1: in 10
     of 271 pairs, 8 against 9 cycles, density 1.2e-9, force 1.0e-10, charges
     1.7e-11, G 1.4e-12); such a pair agrees at the loop's tolerance, as in 2.
  2. MP2 S0 and ADC(2) equal the serial run at the loop's tolerance
     (SERIAL_BARS): the SCF is divided over the ranks and the distributed
     fold sums the auxiliary index in chunks (ee_ri_fold.bare_factors), so
     each cycle's answer differs from serial at round-off, which can end the
     loop in another cycle (measured: S1 6 serial vs 9 cycles and 11 vs 9, at
     most G 7.3e-12, q 1.5e-10, force 9.0e-10, density 1.1e-8; T1 8 vs 6
     cycles).

Run: python tests/test_solvation_loop_ranks.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.environments import solvation_loop as sl
from src.environments.reaction_field import ContinuumField
from src.environments.solvent_screening import SolventScreening
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.state_models import HFState, MP2State
from src.gradients.adc.ee_state_model import ADC2State
from tests.adc_common import (ADC_TIGHT, ADC_NUMERICS, ATOMS, AUX, NF, check, make_scf_loop,
                              molecule)
from tests.pins import RECORDING_BLAS, matches

KINDS = ('S0', 'S1', 'T1')
ROUNDOFF = 1e-10    # Ha, Ha/Bohr, e: two ranks vs three, loops of equal length
#: ranks vs serial, and two ranks vs three where their loops end in different
#: cycles, per quantity, at the loop's tolerance (loop_tol_q 1e-10 e,
#: loop_tol_energy 1e-12 Ha): G (Ha), the charges at 10 loop_tol_q (e), the
#: force (Ha/Bohr) and the relaxed density, which follow the charges
#: (at most on S1: 7.3e-12, 1.5e-10, 9.0e-10, 1.1e-8)
SERIAL_BARS = {'G': 1e-10, 'E': 1e-10, 'q': 1e-9, 'F': 5e-9, 'dm': 5e-8}


def build(kind):
    """(field, state) on a molecule of their own (pyscf moves a shared mol's
    rinv origin under a force)."""
    mol = molecule(ATOMS)
    field = ContinuumField.from_environment(SolventScreening(mol, solvent='toluene'))

    def state():
        mp2 = MP2State(HFState(mol, make_scf_loop), NF, AUX, force_route='dense',
                       numerics=ADC_NUMERICS)
        if kind == 'S0':
            return mp2
        lr = field.transition_environment() if kind == 'S1' else None
        return ADC2State(mp2, 'singlet' if kind == 'S1' else 'triplet', 0, 3, lr,
                         follow='index')
    return field, state


def loop_and_force(comm=None):
    out = {}
    for kind in KINDS:
        field, make = build(kind)
        st = make()
        r = sl.equilibrate(st, field, **ADC_TIGHT)
        out[kind] = dict(G=r.energy, E=r.state_energy, q=r.q, dm=r.dm_eff,
                         cycles=len(r.history), converged=r.converged,
                         F=sl.force(st, field, r))
    field, make_s1 = build('S1')
    _, make_s0 = build('S0')
    v = sl.vertical_energies(make_s0, make_s1, field, **ADC_TIGHT)
    out['vertical'] = dict(absorption=v['absorption'], emission=v['emission'],
                           G=v['G'], converged=v['converged'])
    return out


def same(a, b):
    """Two runs' records: counts and flags equal, numbers to a few ulp."""
    if isinstance(a, dict):
        return (isinstance(b, dict) and a.keys() == b.keys()
                and all(same(a[k], b[k]) for k in a))
    x, y = np.asarray(a), np.asarray(b)
    if x.dtype.kind in 'biu' or y.dtype.kind in 'biu':
        return np.array_equal(x, y)
    return matches(x, y, RECORDING_BLAS)


def differences(a, b, keys):
    """{key: the largest difference of two runs' entry, a number, an array or
    a dict of numbers} of `keys`."""
    def values(x):
        return np.asarray(list(x.values()) if isinstance(x, dict) else x)
    return {k: float(np.max(np.abs(values(a[k]) - values(b[k])))) for k in keys}


def told(worst):
    return ', '.join(f'{k} {v:.1e}' for k, v in worst.items())


def run():
    all_ok = True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ref = loop_and_force()
        for kind in KINDS:
            all_ok &= check(ref[kind]['converged'], f'{kind}: serial loop converged',
                            f"{ref[kind]['cycles']} cycles, G {ref[kind]['G']:.12f}")
        all_ok &= check(ref['vertical']['converged'],
                        'S1 absorption / emission loops converged (serial)',
                        f"{ref['vertical']['absorption']:.10f} / "
                        f"{ref['vertical']['emission']:.10f} Ha")
        first = {}
        for size in (2, 3):
            outs = run_simulated(loop_and_force, size)
            first[size] = outs[0]
            for kind in KINDS + ('vertical',):
                all_ok &= check(all(same(o[kind], outs[0][kind]) for o in outs),
                                f'{size} ranks, {kind}: every rank holds rank 0\'s numbers')
                all_ok &= check(outs[0][kind]['converged'],
                                f'{size} ranks, {kind}: converged')
        for kind in KINDS + ('vertical',):
            two, three = first[2][kind], first[3][kind]
            bars = SERIAL_BARS if kind != 'vertical' else dict.fromkeys(
                ('absorption', 'emission', 'G'), SERIAL_BARS['G'])
            # each rank count divides the SCF over its ranks
            # (`distributed_mean_field`) and sums its partials in its own
            # pieces: round-off apart, unless that round-off ends the two
            # loops in different cycles
            cycles = two.get('cycles'), three.get('cycles')
            alike = cycles[0] == cycles[1]
            worst = differences(two, three, bars)
            all_ok &= check(all(v < (ROUNDOFF if alike else bars[k])
                                for k, v in worst.items()),
                            f'{kind}: 2 ranks = 3 ranks '
                            + ('to round-off' if alike else 'to the loop tolerance'),
                            ('' if cycles[0] is None else
                             f'{cycles[0]} and {cycles[1]} cycles, ') + told(worst))
            # against serial at the loop's own tolerance: round-off in each
            # cycle's SCF can end the loop in another cycle, within
            # loop_tol_q of the fixed point (cycle counts not compared)
            worst = differences(two, ref[kind], bars)
            all_ok &= check(all(v < bars[k] for k, v in worst.items()),
                            f'{kind}: ranks = serial to the loop tolerance', told(worst))
    print('ALL PASSED' if all_ok else 'FAILURES DETECTED')
    return all_ok


def test_solvation_loop_ranks():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
