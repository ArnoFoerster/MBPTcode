"""What a derivative coupling does for a pair of roots closer than
COUPLING_GAP_MIN, for every method that has one (GW-BSE, ADC(2)).

d_mn = <m|dM/dR|n> / (E_n - E_m) divides by the pair's gap, and two roots
that close have no well-defined pair of eigenvectors to differentiate. A
caller that asked for that one coupling (below_gap='refuse', the default) is
refused; one that takes it as one property among many -- a vertical or a
minimum record, the paths of a spin-vibronic derivative -- gets NaN for it,
warned about and flagged 'coupling_gap_undefined' (below_gap='undefined'),
and keeps everything else. A rate that reads a derivative built on a NaN
coupling is refused where it reads it
(`photophysics.rate_models.require_defined_derivative`).
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import COUPLING_GAP_MIN


def require_coupling_gap(gap, m, n):
    """Refuse a pair of roots closer than COUPLING_GAP_MIN: the amplitude
    term divides by their gap, and two roots that close have no well-defined
    pair of eigenvectors to differentiate."""
    if not abs(gap) >= COUPLING_GAP_MIN:
        raise RuntimeError(
            f'roots {m!r} and {n!r} are {abs(gap):.2e} Ha apart, below '
            f'COUPLING_GAP_MIN = {COUPLING_GAP_MIN:.0e}: their derivative '
            f'coupling divides by that gap and is not defined there')


def undefined_coupling(gap, m, n, mol):
    """The coupling of a pair closer than COUPLING_GAP_MIN where the caller
    takes it as one property among many (`below_gap='undefined'`): NaN
    (natm, 3) on `mol`, warned about and flagged 'coupling_gap_undefined', so
    the record keeps everything else and says this pair has none; None where
    the gap is wide enough."""
    if abs(gap) >= COUPLING_GAP_MIN:
        return None
    flag('coupling_gap_undefined',
         f'roots {m!r} and {n!r} are {abs(gap):.2e} Ha apart, below '
         f'COUPLING_GAP_MIN = {COUPLING_GAP_MIN:.0e}: their derivative '
         f'coupling is not defined there and is recorded as NaN',
         RuntimeWarning, stacklevel=3)
    return np.full((mol.natm, 3), np.nan)


def gap_rule(below_gap, gap, m, n, mol):
    """None where the pair's coupling is to be computed, or the NaN coupling
    of a pair below COUPLING_GAP_MIN under below_gap='undefined';
    below_gap='refuse' (the default of every caller that asked for this one
    coupling) refuses it (`require_coupling_gap`)."""
    if below_gap == 'refuse':
        require_coupling_gap(gap, m, n)
        return None
    if below_gap != 'undefined':
        raise ValueError(f"below_gap={below_gap!r}: 'refuse' or 'undefined'")
    return undefined_coupling(gap, m, n, mol)
