"""R0's derivatives withheld by the vertical stage (policies.vert_derivatives,
off by default), on the GW-BSE side, with no calculation:

  * the declaration's default is off, and its absence from a stamp means off
    (`record_compat.STAGE_STAMP_ABSENT`), so a vert record from before the
    policy (which holds the derivatives) is still read;
  * `minimum.from_gw_bse_record` reads a vert record without derivatives:
    every derivative field None (a record of the old form, with them, reads
    as before), the record's withheld mark in the provenance;
  * asking such a minimum for a derivative (`StateMinimum.derivative`) is
    refused naming the policy; a minimum whose method has none (no mark)
    gives None, and an unknown field name is refused.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.utils.record_compat import STAGE_STAMP_ABSENT, stamp_unless
from src.photophysics.declaration import Policies
from src.photophysics.minimum import (DERIVATIVE_FIELDS, R0_DERIVATIVES_WITHHELD,
                                      WITHHELD_KEY, DerivativesWithheld,
                                      from_gw_bse_record, withheld_at_r0)

NATM = 2


def props(derivatives):
    """The props of a GW-BSE stage record, with or without derivatives."""
    out = {'coords_bohr': np.zeros((NATM, 3)), 'e0': -1.0,
           'energy': {'S1': -0.8, 'T1': -0.85}, 'omega': {'S1': 0.2, 'T1': 0.15},
           'emitter': 'S1', 'reservoir': 'T1', 'socme': np.ones((2, 1)) * 1e-5,
           'dipole': np.zeros((1, 3)), 'f_osc': np.zeros(1),
           'soc_dv_cart': None, 'soc_dv_paths': None, 'd_ground': None}
    if derivatives:
        out.update(soc_dv_cart=np.full((NATM, 3, 3), 1e-6),
                   soc_dv_paths={'triplet2': np.zeros((NATM, 3, 3))},
                   d_ground=np.full((NATM, 3), 1e-3))
    return out


def test_the_default_is_off_and_its_absence_means_off():
    assert Policies.__dataclass_fields__['vert_derivatives'].default is False
    assert STAGE_STAMP_ABSENT['vert_derivatives'] is False
    assert stamp_unless({'n': 1}, 'vert_derivatives', False) == {'n': 1}
    assert stamp_unless({'n': 1}, 'vert_derivatives', True) == {
        'n': 1, 'vert_derivatives': True}


def test_a_vert_record_without_derivatives_reads_and_refuses():
    record = {'props': props(False), 'method': 'gw-bse', **withheld_at_r0(True)}
    m = from_gw_bse_record(record, 'R0')
    assert all(getattr(m, f) is None for f in DERIVATIVE_FIELDS)
    assert m.provenance[WITHHELD_KEY] == R0_DERIVATIVES_WITHHELD
    for name in ('soc_dv_cart', 'd_ground', 'soc_dv_up_cart'):
        with pytest.raises(DerivativesWithheld, match='vert_derivatives'):
            m.derivative(name)


def test_a_record_with_derivatives_reads_as_before():
    m = from_gw_bse_record({'props': props(True), 'method': 'gw-bse'}, 'R0')
    assert WITHHELD_KEY not in m.provenance
    assert np.array_equal(m.derivative('soc_dv_cart'), np.full((NATM, 3, 3), 1e-6))
    assert np.array_equal(m.d_ground_reverse, -m.d_ground)
    assert m.derivative('soc_dv_up_cart') is None     # none recorded, none withheld
    with pytest.raises(ValueError, match='not a derivative field'):
        m.derivative('socme')


def test_withheld_marks_only_what_was_withheld():
    assert withheld_at_r0(False) == {}
    assert withheld_at_r0(True) == {WITHHELD_KEY: R0_DERIVATIVES_WITHHELD}
