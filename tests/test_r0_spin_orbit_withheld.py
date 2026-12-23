"""R0's spin-orbit table is built only where something reads it.

No rate reads the spin-orbit table at R0: every table takes R0's geometry,
E_0, excitation energies and state labels, and its spin-orbit elements and
their derivatives from the S1 and T1 minima. The vertical stage built the
table anyway (an ADC(2) vertical of TPA-Ph2CN spent most of its time on it),
so it is built only under policies.vert_derivatives, for both methods:

  * `spectrum_properties(soc_table=False)` asks for the ground-state
    transition densities alone and returns the dipoles and oscillator
    strengths, socme None;
  * an ADC(2) minimum without derivatives (R0's) carries no table, the
    withheld mark in its provenance;
  * a GW-BSE vert record without a table reads as a minimum with socme None
    and the mark in its provenance.
"""
import numpy as np
from pyscf import gto

from src.photophysics.minimum import (R0_SOC_WITHHELD, from_adc2_spectrum,
                                      from_gw_bse_record)
from src.properties.transition_moments import spectrum_properties

N = 2


class _MF:
    def __init__(self, mol):
        self.mo_coeff = np.eye(mol.nao_nr())


class _Spectrum:
    """Transition densities on demand, the pairs asked recorded."""
    method = 'adc2'
    flags = []

    def __init__(self):
        self.mol = gto.M(atom='O 0 0 0; H 0 0.76 -0.5; H 0 -0.76 -0.5',
                         basis='sto-3g', verbose=0)
        self.mf = _MF(self.mol)
        self.e0 = -75.0
        self.omega = {'singlet': np.array([0.30, 0.35]),
                      'triplet': np.array([0.25, 0.32])}
        self.asked = []

    def transition_densities(self, pairs):
        self.asked.extend(pairs)
        rng = np.random.default_rng(7)
        n = self.mol.nao_nr()
        return {p: (rng.standard_normal((n, n)), rng.standard_normal((n, n)))
                for p in pairs}


def test_without_spin_orbit_only_the_dipoles_are_built():
    spec = _Spectrum()
    props = spectrum_properties(spec, N, numerics=None, soc_table=False)
    assert props['socme'] is None and props['soc_term'] is None
    assert spec.asked == [(('ground', 0), ('singlet', i)) for i in range(N)]
    assert props['dipole'].shape == (N, 3) and props['f_osc'].shape == (N,)


def test_an_adc2_minimum_without_derivatives_carries_no_table():
    spec = _Spectrum()
    m = from_adc2_spectrum(spec, 'R0', N, derivatives=False, numerics=None)
    assert m.socme is None
    assert m.provenance['socme'] == R0_SOC_WITHHELD
    assert all(p[0] == ('ground', 0) and p[1][0] == 'singlet'
               for p in spec.asked)


def test_a_gw_bse_vert_record_without_a_table_reads():
    props = {'coords_bohr': np.zeros((3, 3)), 'e0': -1.0,
             'energy': {'S1': -0.8, 'T1': -0.85},
             'omega': {'S1': 0.2, 'T1': 0.15}, 'emitter': 'S1',
             'reservoir': 'T1', 'socme': None, 'dipole': np.zeros((1, 3)),
             'f_osc': np.zeros(1), 'soc_dv_cart': None, 'soc_dv_paths': None,
             'd_ground': None}
    m = from_gw_bse_record({'props': props, 'method': 'gw-bse',
                            'spin_orbit_withheld': R0_SOC_WITHHELD}, 'R0')
    assert m.socme is None
    assert m.provenance['socme'] == R0_SOC_WITHHELD
