"""Wall-clock seconds of a named stage, accumulated into a dict, and the
stages a driver asks to hear about announced as they start and end."""
import time
from contextlib import contextmanager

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


@contextmanager
def stage(timer, key):
    """Add the block's seconds to `timer[key]` (accumulating) by one
    assignment at its end; nothing when `timer` is None. A stage announced
    (`announce_stages`) is announced at its start and at its end."""
    say = (_ANNOUNCED[0] if _ANNOUNCED is not None and key in _ANNOUNCED[1]
           else None)
    if timer is None and say is None:
        yield
        return
    if say is not None:
        say(f'{key} started')
    t0 = time.perf_counter()
    try:
        yield
    finally:
        seconds = time.perf_counter() - t0
        if timer is not None:
            timer[key] = timer.get(key, 0.0) + seconds
    if say is not None:
        say(f'{key} done, {seconds:.1f} s')
