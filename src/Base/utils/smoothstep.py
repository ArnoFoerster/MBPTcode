"""The quintic smoothstep that the QP switches, windows and curves blend with.

w(t) = t^3 (10 - 15 t + 6 t^2) rises from 0 at t = 0 to 1 at t = 1 with w' = w'' = 0 at both ends, so a quantity
blended by it is C2.
"""


def quintic_step(t):
    """(w, dw/dt) of the quintic smoothstep at t in [0, 1] (a float or an array; the caller clips or branches
    outside)."""
    return t ** 3 * (10.0 - 15.0 * t + 6.0 * t * t), 30.0 * t * t * (1.0 - t) ** 2
