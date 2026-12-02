"""A pair of roots closer than COUPLING_GAP_MIN costs its own coupling, not
the record that holds it.

The vertical stage computes the T1-T2 and S1-S2 couplings and the
spin-vibronic paths as properties of one evaluation. A pair closer than
COUPLING_GAP_MIN has no coupling (it divides by their gap); before, that
refused the whole vertical. Now (formaldehyde LRC-wPBEh/cc-pVDZ, ISDF-K GH,
the pole model, R0 the input geometry, the vertical declared to compute its
derivatives (--vert-derivatives), the triplet gap closed to 9e-5 Ha in the
evaluation's spectrum after it was evaluated):
  - the vertical record is written; T1-T2 is NaN, S1-S2 is finite; the
    spin-orbit derivative and its T2 path are NaN; the record's
    numerical_flags carry 'coupling_gap_undefined';
  - asked for that one coupling (the default, below_gap='refuse'), the same
    evaluation still refuses it;
  - a rate that reads the derivative built on it is refused
    (`rate_models.require_defined_derivative`); a finite one passes;
  - the ADC(2) coupling and its spin-vibronic paths follow the same rule.
"""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from src.Base.numerics.constants import COUPLING_GAP_MIN
from src.gradients.gwbse.state_manifold import StateManifold
from src.photophysics.rate_models import RateRefused, require_defined_derivative
from src.photophysics.stages import run_tadf
from tests.photophysics_cases import declaration, run_in

T1, T2 = ('triplet', 0), ('triplet', 1)
#: Ha: the triplet gap the evaluation is handed, the one the report met
CLOSED = 9e-5


def test_the_vertical_keeps_its_record(tmp_path, monkeypatch):
    warnings.simplefilter('ignore')
    assert CLOSED < COUPLING_GAP_MIN
    original = StateManifold.evaluate
    held = {}

    def closed(self, *args, **kwargs):
        ev = original(self, *args, **kwargs)
        omega, x, y = ev.spectrum['triplet']
        omega = np.array(omega, float)
        omega[ev.root[T2]] = omega[ev.root[T1]] + CLOSED
        ev.spectrum['triplet'] = (omega, x, y)
        held['ev'] = ev
        return ev
    monkeypatch.setattr(StateManifold, 'evaluate', closed)
    # the vertical computes R0's couplings only where declared
    d = declaration('--r0', 'input', '--qp-states', 'admitted', '--vert-derivatives')
    store = run_in(tmp_path, d).store
    rec = run_tadf(d, store, max_memory=4000, stages=('vert',))['vert']
    props = rec['props']
    assert np.isnan(np.asarray(props['nac']['T1-T2'])).all()
    assert np.isfinite(np.asarray(props['nac']['S1-S2'])).all()
    assert np.isnan(np.asarray(props['soc_dv_cart'])).all()
    assert np.isnan(np.asarray(props['soc_dv_paths']['triplet2'])).all()
    assert np.isfinite(props['soc_v0'])
    assert 'coupling_gap_undefined' in (rec.get('numerical_flags') or {})
    with pytest.raises(RuntimeError, match='COUPLING_GAP_MIN'):
        held['ev'].coupling(T1, T2)


def test_a_rate_on_an_undefined_derivative_is_refused():
    finite = SimpleNamespace(method='gw-bse', where='T1',
                             soc_dv_cart=np.zeros((2, 3, 3)),
                             soc_dv_paths={'triplet2': np.zeros((2, 3, 3))})
    require_defined_derivative(finite)
    undefined = SimpleNamespace(
        method='gw-bse', where='T1', soc_dv_cart=np.full((2, 3, 3), np.nan),
        soc_dv_paths={'triplet2': np.full((2, 3, 3), np.nan),
                      'singlet2': np.zeros((2, 3, 3))})
    with pytest.raises(RateRefused, match=r"\['triplet2'\].*coupling_gap"):
        require_defined_derivative(undefined)


# ------------------------------------------------------------------ ADC(2)
def test_the_adc2_coupling_follows_the_same_rule():
    """ADC(2) (formaldehyde twisted, cc-pVDZ, the derivative-coupling test's
    spectrum) with the T1-T2 gap closed to 9e-5 Ha: asked for alone the
    coupling is refused; as a spin-vibronic path of the minimum's record it
    is NaN and flagged, and the path and the total built on it are NaN; the
    S2 path stays finite."""
    from pyscf import gto
    from src.Base.numerical_flags import collecting
    from src.gradients.adc import ee_coupling
    from src.properties.adc2_spin_vibronic import adc2_spin_vibronic
    from tests.test_adc2_derivative_coupling import (BASIS, GEOM, S1, S2,
                                                     TIGHT, spectrum)
    warnings.simplefilter('ignore')
    spec = spectrum(gto.M(atom=GEOM, basis=BASIS, verbose=0))
    omega = np.array(spec.omega['triplet'], float)
    omega[1] = omega[0] + CLOSED
    spec.omega['triplet'] = omega
    with pytest.raises(RuntimeError, match='COUPLING_GAP_MIN'):
        ee_coupling.derivative_coupling(spec, T2, T1)
    raised = []
    with collecting(raised):
        out = adc2_spin_vibronic(spec, S1, T1, (S2,), (T2,), direct=False,
                                 numerics=TIGHT, below_gap='undefined')
    assert any(r['flag'] == 'coupling_gap_undefined' for r in raised)
    assert out['undefined'] == {'triplet2': True}
    assert np.isnan(out['paths']['triplet2']).all()
    assert np.isfinite(out['paths']['singlet2']).all()
    assert np.isnan(out['dv_cart']).all()
