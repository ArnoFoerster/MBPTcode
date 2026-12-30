"""Small pieces every stage shares: state labels, the log line, and what a
walk's record keeps of its optimizer's."""
import time

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.utils.parallel.mpi_grid import is_root
from src.properties.excitations import relaxation_fields
from src.properties.hessian import EQUILIBRIUM, FAST


class StageRefused(RuntimeError):
    """A stage that cannot run on what the store holds."""


def label(key):
    """'S1', 'T2' for a (spin, root) key, root counted from 0."""
    spin, root = key
    return f'{spin[0].upper()}{int(root) + 1}'


def key_of(name):
    """The (spin, root) key of a label 'S1', 'T2'."""
    return ({'S': 'singlet', 'T': 'triplet'}[name[0]], int(name[1:]) - 1)


def following(spin, root):
    """The (spin, root) key and the one above it, which the second-order
    coupling runs through."""
    return (spin, int(root)), (spin, int(root) + 1)


def log(msg, t0=None):
    """A time-stamped line from rank 0 of the enclosing distribution, with
    the seconds since `t0`."""
    if not is_root():
        return
    stamped(msg + ('' if t0 is None else f'   [{time.time() - t0:.1f} s]'))


def reference_force(hessians):
    """The force at the reference geometry that the displaced forces of
    `properties.hessian.solvent_hessians` were taken beside, None where they
    hold none (no such Hessians, the analytic route, a reference read
    back)."""
    return (None if hessians is None
            else hessians[EQUILIBRIUM][1].get('reference_force'))


def response_fields(hessians):
    """What a Hessian stage's record holds beside its own (fast) Hessian where
    the solvent answers it (`properties.hessian.solvent_hessians`)."""
    hess, info = hessians[EQUILIBRIUM]
    return {'response': FAST, 'hess_equilibrium': np.asarray(hess),
            'info_equilibrium': info}


def flag_response(response, where):
    """Warn, and flag 'hess_solvent_follows', where a Hessian the rates read
    does not hold the solvent's slow charges; {flag: message}."""
    message = (f'{where}: its Hessian in the continuum is '
               + ('of a file that does not say how the solvent answers a '
                  'vibration' if response is None else
                  'one whose slow charges follow the nuclei')
               + '; the rates take the solvent\'s reorganization apart, so '
               'their vibrations should hold those charges')
    flag('hess_solvent_follows', message, RuntimeWarning, stacklevel=3)
    return {'hess_solvent_follows': message}


def require_one_response(records):
    """Refuse a rate on Hessians {state: record} of which some hold the
    solvent's slow charges and some do not."""
    fast = {state: r.get('response') == FAST for state, r in records.items()}
    if len(set(fast.values())) > 1:
        held = ', '.join(s for s, f in fast.items() if f)
        follow = ', '.join(s for s, f in fast.items() if not f)
        raise StageRefused(f'rate: the Hessians of {held} hold the slow '
                           f'solvent charges, those of {follow} do not: one '
                           'Duschinsky model takes one response')


def shown(value, spec):
    """`value` formatted by `spec`, 'none' for None: a walk whose start did not
    evaluate has no energy and no residual."""
    return 'none' if value is None else format(value, spec)


def stamped(msg):
    """`msg` printed as a time-stamped line, on whichever rank calls it
    (`log` is the rank-0 one)."""
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def walk_fields(info):
    """What a walk's record keeps of its optimizer's: no per-cycle Hessian.

    The optimizer's own fields under their one naming
    (`excitations.relaxation_fields`: convergence, cycles, residual, the
    refreeze's drift, move and energy change), and beside them the walk's
    rejected steps, its energy and omega (the last surface's), whether the
    first point was handed over, the first walk's history, the refrozen
    walk's rigid move, the explicit states the rebuild added (grow-only
    adaptive set), what the walks leave undetermined (`walk_resolution`,
    meV), the numerical events flagged on it (`relaxation_flags`,
    `numerical_flags`), the rounds of the walk returned and its convention
    refreezes, each with the round it started and its jump
    (`optimize.refreeze_round`), and the refrozen walk's own convergence again
    under `last_walk` (the last pass's, also where that pass failed)."""
    last = info.get('refreeze_info') or info
    return dict(
        relaxation_fields(info),
        rejected=info.get('rejected'), energy=info.get('energy'),
        omega=info.get('omega'),
        first_point_replayed=info.get('first_point_replayed'),
        history=[dict(h) for h in info.get('history') or []],
        refreeze_rigid_shift_bohr=info.get('refreeze_rigid_shift'),
        refreeze_qp_growth=info.get('refreeze_qp_growth'),
        first_walk_de_meV=info.get('first_walk_de_meV'),
        numerical_flags=dict(info.get('numerical_flags') or {}),
        rounds=info.get('rounds'),
        convention_refreezes=[dict(e) for e in
                              info.get('convention_refreezes') or []],
        last_walk={k: last.get(k) for k in ('converged', 'cycles',
                                            'opt_grad_max', 'status')})


def refreeze_summary(record):
    """One log line of a walk's refreeze."""
    drift = record.get('refreeze_drift_meV')
    if drift is None:
        return f'refreeze {record.get("refreeze")}'
    return (f'refreeze drift at the minimum {drift:+.4f} meV, '
            f'converged {record.get("refreeze_converged")}'
            + (' (FLAGGED: above REFREEZE_TOL_MEV)'
               if record.get('refreeze') == 'not converged' else ''))


