"""What a relaunch does with a stored walk that did not end on a minimum: one
rule for the GW-BSE stages (`stages.walk_again`) and the correlated-method
stages (`method_stages.MethodRun.walk_again`).

A walk is stored with its status among the stage's numerical flags
(`excitations.relaxation_flags`):

    'walk_not_converged'                  it stopped for a reason other than
                                          its budget: the stage and every stage
                                          built on its minimum are set aside,
                                          its own progress with them, and the
                                          walk starts again from its start
    'walk_budget_exhausted_descending'    it ran out of steps still on its way
                                          down: the stage and every stage built
                                          on its minimum are set aside, its
                                          progress and optimizer files stay,
                                          and the walk resumes from them with a
                                          fresh budget
    'refreeze_not_converged'              its walks converged but the refreeze
                                          loop around them did not (its drift
                                          at the minimum, meV, or the pass that
                                          raised): walked again as one that did
                                          not converge. Only the GW-BSE stages
                                          refreeze; the method stages walk with
                                          refreeze=0 and never carry it

A walk without these flags, and a stage the launch does not ask for, stay.

A stored stage whose stamp differs from the declaration's in the saddle
check alone is found by `saddle_check_held`, which both stage drivers read
before they set it aside and check again.
"""
import time

from src.photophysics.store import StoreRefused

#: The two flags of a walk that did not end on a minimum.
NOT_CONVERGED = 'walk_not_converged'
BUDGET_EXHAUSTED = 'walk_budget_exhausted_descending'
#: A refreeze loop that did not converge around converged walks.
REFREEZE_NOT_CONVERGED = 'refreeze_not_converged'

#: The verdicts of `walk_verdict`.
AGAIN, RESUME = 'again', 'resume'


def walk_verdict(flag_sets):
    """(AGAIN, status), (RESUME, None) or (None, None) for a stage whose
    records carry the numerical flags `flag_sets` (each a mapping or None):
    a plain unconverged walk takes precedence over a refreeze loop that did
    not converge (`refreeze_status`), and both over one that ran out of steps
    descending."""
    sets = [dict(f or {}) for f in flag_sets]
    for flags in sets:
        if flags.get(NOT_CONVERGED) is not None:
            return AGAIN, flags[NOT_CONVERGED]
    for flags in sets:
        if flags.get(REFREEZE_NOT_CONVERGED) is not None:
            return AGAIN, refreeze_status(flags[REFREEZE_NOT_CONVERGED])
    if any(BUDGET_EXHAUSTED in flags for flags in sets):
        return RESUME, None
    return None, None


def refreeze_status(drift):
    """The status of a refreeze loop that did not converge: its drift at the
    minimum (meV), or the text of the pass that failed."""
    if isinstance(drift, (int, float)):
        return (f'the refreeze loop did not converge, its drift at the '
                f'minimum {drift:+.3f} meV in size above REFREEZE_TOL_MEV')
    return f'the refreeze loop did not converge: {drift}'


def kept_stems(stage, verdict, escaping=False):
    """The record stems of `stage` that stay where the walk resumes: its
    progress, its trajectory and the optimizer's files; where the walk that
    ran out of steps is the saddle check's escape walk (`escaping`), that
    walk's too, with the first walk's record and the Hessian it left from."""
    if verdict != RESUME:
        return ()
    walks = (stage, f'{stage}_escape') if escaping else (stage,)
    return (*(kept for walk in walks for kept in (
        f'{walk}_progress', f'{walk}_trajectory', f'geometric_{walk}')),
        *((f'{stage}_walked', f'hess_{stage}') if escaping else ()))


def set_aside_under(stage, why='unconverged'):
    """The directory under which the set-aside records go: `why`
    ('unconverged', or 'saddle_check' for a stage checked again)/<stage>-<time>."""
    return f'{why}/{stage}-{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}'


def saddle_check_held(store, name, stamp):
    """(the saddle check the stored record `name` was written under, the
    record) where its stamp differs from `stamp` in the saddle check alone;
    None where it is absent, written under the same check or under none, or
    differs in more (`Store.read` refuses that as before)."""
    if not store.has(name) or 'saddle_check' not in stamp:
        return None
    held = store.held(name)['stamp'].get('saddle_check')
    if held is None or held == stamp['saddle_check']:
        return None
    try:
        record = store.read(name, dict(stamp, saddle_check=held))
    except StoreRefused:
        return None
    return held, record
