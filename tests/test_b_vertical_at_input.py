"""A vertical on the off-diagonal window at a stored geometry: --r0 input,
the vert stage, SOP residues on the admitted set, the quasiparticle
Hamiltonian with --qp-offdiagonal alone (the 20 eV default), on the tests'
formaldehyde run, Tamm-Dancoff and full BSE.

The vertical record names the window its energies were taken on
(`qp_bookkeeping['offdiagonal']`: the window, the cut, the members and how
many orbitals it left out), and the cut's warning is among its flags.
"""
import warnings

import pytest

from src.Base.numerics.constants import QP_OFFDIAGONAL_CUT
from src.photophysics.stages import run_tadf
from tests.photophysics_cases import declaration, run_in

B = ('--r0', 'input', '--residues', 'sop', '--qp-states', 'admitted',
     '--qp-hamiltonian', '--qp-offdiagonal')


@pytest.mark.parametrize('bse', ['tda', 'full'])
def test_a_window_vertical_at_the_input_geometry(tmp_path, bse):
    warnings.simplefilter('ignore')
    d = declaration(*B, *(('--tda',) if bse == 'tda' else ()))
    assert d.numerics.qp.offdiagonal == QP_OFFDIAGONAL_CUT
    out = run_tadf(d, run_in(tmp_path, d).store, max_memory=4000,
                   stages=('vert',))
    assert out['s0']['r0'] == 'input'
    vert = out['vert']
    omega = vert['props']['omega']
    assert 0 < omega['T1'] < omega['S1']
    window = vert['qp_bookkeeping']['offdiagonal']
    assert window['window_Ha'] == QP_OFFDIAGONAL_CUT
    assert window['cut_Ha'] == QP_OFFDIAGONAL_CUT
    assert window['members'] and window['left_out'] > 0
    assert 'qp_offdiagonal_window_cut' in vert['numerical_flags']
