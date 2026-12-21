"""Wall-clock seconds of a named stage, accumulated into a dict, and the
stages a driver asks to hear about announced as they start and end."""
import functools
import time
from contextlib import contextmanager

#: The stages whose announcements carry the wall clock (the three the
#: quasiparticle forward's tail runs).
CLOCK_IN_LINE = ('outside_curve', 'switched_pairs', 'offdiag_window')

#: The stages of a force evaluation, each clocked wherever it runs
#: (`STAGE_WALLS`), in the order a vertical state's evaluation meets them.
#: Nested stages are listed under their parent (`NESTING`); a wall inside
#: another is part of it, never added to it.
CLOCKED_STAGES = (
    # the mean field and the chain's setup: the reference mean field every
    # surface reads (`reference_mean_field`), a loop cycle's and the chain's
    'reference_scf', 'loop_scf', 't_scf', 'chain_factorization', 't_factors', 't_screening',
    # the forward quasiparticle set and its parts
    'forward', 't_qp', 'qp_sigma', 'qp_continuation', 'qp_select.bse',
    'qp_select.verify', 'qp_grouped_hamiltonian', 'switched_pairs',
    'outside_scissor', 'outside_curve', 'offdiag_window',
    # the BSE / Casida solve
    't_casida',
    # the reverse pass: the quasiparticle and screening adjoints, the BSE
    # adjoint, the multiplier (CPKS / Z-vector) and the integrals' assembly
    'excitation_gradient', 't_qp_backward', 't_screening_backward',
    't_reaction_field_backward', 't_bse_backward', 't_xc_chain', 't_multiplier',
    't_fock_skeleton', 't_orbital', 't_held_skeletons', 't_fit',
    't_collocation',
    # a dRPA ground state's force
    'ground_forward', 'ground_assembly', 'ground_reference_force',
    # the solvation loop: a cycle's state call, its charges, the force on the
    # loop's result, the ground state's loop response, and the force a tied
    # loop takes at its first cycle to calibrate its stop
    'solvation_state', 'solvation_charges', 'solvation_force',
    'solvation_response', 'loop_calibration_force',
    # the mean field's own skeleton force (`mean_field_force`), wherever a
    # force takes it
    'mean_field_force')

#: {stage: the stages that may run inside it}: a wall of such a stage lies
#: inside the stage's wall, so a sum over stages counts it once only by
#: leaving it out. A stage that is no key is not a parent. Which stages are
#: inside on a given run depends on the route: `qp_sigma` is inside `t_qp`
#: on a forward and inside `outside_curve` when the outside curve's
#: continuation builds it. The reverse pass's `t_*` steps are inside
#: `excitation_gradient`, which a loop cycle's relaxed density runs inside
#: `solvation_state` (the pass up to the integrals) and the force finishes;
#: an interstate element's pass (`interstate_gradient_of`) is not one.
#: The orbital response (`t_orbital`) holds the multiplier solve and the
#: skeletons it reads, so those three are inside it on every route.
NESTING = {
    'forward': ('t_factors', 't_screening', 't_qp', 'qp_sigma', 'qp_continuation',
                'qp_select.bse', 'qp_select.verify',
                'qp_grouped_hamiltonian', 'switched_pairs',
                'outside_scissor', 'outside_curve', 'offdiag_window'),
    't_qp': ('qp_sigma', 'qp_continuation', 'qp_select.bse',
             'qp_select.verify'),
    'outside_scissor': ('outside_curve', 'qp_sigma'),
    'outside_curve': ('qp_sigma',),
    'excitation_gradient': ('t_qp_backward', 't_screening_backward',
                            't_reaction_field_backward', 't_bse_backward',
                            't_xc_chain', 't_multiplier', 't_fock_skeleton', 't_orbital',
                            't_held_skeletons', 't_fit', 't_collocation'),
    't_orbital': ('t_multiplier', 't_fock_skeleton', 't_held_skeletons'),
    'solvation_force': ('excitation_gradient', 't_multiplier',
                        'solvation_response', 'mean_field_force'),
    'loop_calibration_force': ('solvation_force', 'excitation_gradient'),
    'solvation_state': ('loop_scf', 't_scf', 'chain_factorization',
                        't_factors', 't_screening', 'forward', 't_qp',
                        't_casida', 'excitation_gradient'),
}

#: {key: seconds} of the clocked stages, summed over every run of the stage
#: in this process since `reset_stage_walls`.
STAGE_WALLS = {}

#: [{'loop': n, 'cycle': c, <stage>: seconds}] in the order the solvation
#: loops' cycles ran since `reset_stage_walls`: the stage walls of each loop
#: cycle (a stage run outside a cycle is in `STAGE_WALLS` alone). `loop`
#: counts the loops started (`loop_cycles`), so two loops' cycle 1 stay apart.
CYCLE_WALLS = []

_LOOPS = [0]
_CYCLE = [None]

# the clocked stages open now: a stage run inside one of its own key (a
# caller's clock around a function that clocks itself) is the outer one's
_OPEN = set()

# (callback, keys): the stages announced, by key, through the callback
# (`announce_stages`); None announces nothing.
_ANNOUNCED = None


def announce_stages(callback, keys):
    """From now on, call `callback(text)` when a stage whose key is in `keys`
    starts ('<key> started') and when it ends ('<key> done, <s> s'), whether
    or not a timer records it: a driver's progress log. callback None stops
    the announcements."""
    global _ANNOUNCED
    _ANNOUNCED = None if callback is None else (callback, frozenset(keys))


def reset_stage_walls():
    """Zero the clocked stages' sums (`STAGE_WALLS`, `CYCLE_WALLS`)."""
    STAGE_WALLS.clear()
    del CYCLE_WALLS[:]
    _LOOPS[0] = 0
    _CYCLE[0] = None


def stage_walls():
    """{key: seconds} of every clocked stage (`CLOCKED_STAGES`), 0.0 for one
    that did not run since `reset_stage_walls`."""
    return {k: float(STAGE_WALLS.get(k, 0.0)) for k in CLOCKED_STAGES}


def cycle_walls():
    """[{'loop': n, 'cycle': c, <stage>: seconds}] of the loop cycles run
    since `reset_stage_walls` (`CYCLE_WALLS`), a copy."""
    return [dict(entry) for entry in CYCLE_WALLS]


def set_cycle(cycle):
    """The solvation loop `loop_cycles` is running starts its cycle `cycle`:
    the clocked stages from here on are summed into that cycle's entry too."""
    _CYCLE[0] = {'loop': _LOOPS[0], 'cycle': int(cycle)}
    CYCLE_WALLS.append(_CYCLE[0])


def loop_cycles(function):
    """Decorate a solvation loop: it is loop number n of this process, its
    cycles set by `set_cycle`, and no cycle is current outside it."""
    @functools.wraps(function)
    def run(*args, **kwargs):
        _LOOPS[0] += 1
        outer = _CYCLE[0]
        _CYCLE[0] = None
        try:
            return function(*args, **kwargs)
        finally:
            _CYCLE[0] = outer
    return run


def clocked(key):
    """Decorate a function so its whole call is the stage `key`."""
    def wrap(function):
        @functools.wraps(function)
        def run(*args, **kwargs):
            with stage(None, key):
                return function(*args, **kwargs)
        return run
    return wrap


@contextmanager
def stage(timer, key):
    """Add the block's seconds to `timer[key]` (accumulating) by one
    assignment at its end; nothing when `timer` is None. A stage announced
    (`announce_stages`) is announced at its start and at its end. A clocked
    stage inside an open one of the same key adds to its own `timer` only:
    the outer one clocks and announces it, so its seconds count once."""
    is_clocked = key in CLOCKED_STAGES and key not in _OPEN
    say = (_ANNOUNCED[0] if _ANNOUNCED is not None and key in _ANNOUNCED[1]
           and key not in _OPEN else None)
    if timer is None and say is None and not is_clocked:
        yield
        return
    if say is not None:
        say(f'{key} started' + (f' at {_clock()}' if key in CLOCK_IN_LINE else ''))
    if is_clocked:
        _OPEN.add(key)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        seconds = time.perf_counter() - t0
        if is_clocked:
            _OPEN.discard(key)
        if timer is not None:
            timer[key] = timer.get(key, 0.0) + seconds
        if is_clocked:
            STAGE_WALLS[key] = STAGE_WALLS.get(key, 0.0) + seconds
            if _CYCLE[0] is not None:
                _CYCLE[0][key] = _CYCLE[0].get(key, 0.0) + seconds
    if say is not None:
        say(f'{key} done' + (f' at {_clock()}' if key in CLOCK_IN_LINE else '')
            + f', {seconds:.1f} s')


def _clock():
    """The wall clock, to the second."""
    return time.strftime('%Y-%m-%d %H:%M:%S')
