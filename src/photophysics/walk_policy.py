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

A walk without either flag, and a stage the launch does not ask for, stay.
"""
import time

#: The two flags of a walk that did not end on a minimum.
NOT_CONVERGED = 'walk_not_converged'
BUDGET_EXHAUSTED = 'walk_budget_exhausted_descending'

#: The verdicts of `walk_verdict`.
AGAIN, RESUME = 'again', 'resume'


def walk_verdict(flag_sets):
    """(AGAIN, status), (RESUME, None) or (None, None) for a stage whose
    records carry the numerical flags `flag_sets` (each a mapping or None):
    a plain unconverged walk takes precedence over one that ran out of steps
    descending."""
    sets = [dict(f or {}) for f in flag_sets]
    for flags in sets:
        if flags.get(NOT_CONVERGED) is not None:
            return AGAIN, flags[NOT_CONVERGED]
    if any(BUDGET_EXHAUSTED in flags for flags in sets):
        return RESUME, None
    return None, None


def kept_stems(stage, verdict):
    """The record stems of `stage` that stay where the walk resumes: its
    progress, its trajectory and the optimizer's files."""
    if verdict != RESUME:
        return ()
    return (f'{stage}_progress', f'{stage}_trajectory', f'geometric_{stage}')


def set_aside_under(stage):
    """The directory under which the set-aside records go."""
    return f'unconverged/{stage}-{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}'
