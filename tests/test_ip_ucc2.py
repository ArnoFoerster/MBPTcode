"""IP-UCC2 against independent code, and the solver contract it shares with IPUCC. Needs no generated modules.

Without the orbital rotation, IP-UCC2 is the non-Dyson IP-ADC(2) matrix on the MP2 ground state, so its ground
energy is the MP2 energy and its principal IP is pyscf's RADC ip-adc(2) root. Ne/6-31G, all electrons. The rotated
form returns the same kinds of objects as IPUCC: a float energy and (IP, eigenvector of the cation matrix, 1h weight).
"""
import numpy as np
import pytest
from pyscf import adc, gto, mp, scf

from src.SingleReference.CC.ucc.presets import ip_ucc_preset
from src.SingleReference.CC.ucc.ucc2 import IPUCC2

#: IPUCC2(rotate=False) vs pyscf's MP2 energy and RADC ip-adc(2) 2p root (Ha); pyscf's Davidson stops at an
#: eigenvalue change of 1e-12 Ha but a residual of 1e-6, so the bar is set by its residual
PYSCF_TOL = 1e-9
#: eigenvector identities of the cation matrix (Ha, and dimensionless for the norms)
EIGEN_TOL = 1e-10


@pytest.fixture(scope='module')
def neon():
    mf = scf.RHF(gto.M(atom='Ne', basis='6-31g', verbose=0))
    mf.conv_tol = 1e-12
    return mf.run()


def test_unrotated_is_mp2_and_ip_adc2(neon):
    ucc2 = IPUCC2(neon, rotate=False)
    e = ucc2.solve_ground()
    assert isinstance(e, float)
    assert abs(e - mp.MP2(neon).run(verbose=0).e_tot) < PYSCF_TOL
    ip = ucc2.principal_ip(ucc2.homo())[0]
    ref = adc.RADC(neon)
    ref.verbose = 0
    ref.method, ref.method_type = 'adc(2)', 'ip'
    assert abs(ip - ref.kernel(nroots=1)[0][0]) < PYSCF_TOL


def test_rotated_returns_the_ipucc_contract(neon):
    ucc2 = IPUCC2(neon, frozen_core=1)
    e = ucc2.solve_ground()
    assert isinstance(e, float) and e == ucc2.ground['energy'] and ucc2.ground['converged']
    hole = ucc2.homo()
    ip, x, z = ucc2.principal_ip(hole, level=[1, 2, 3])
    A, C, D = ucc2.cation_blocks()
    m = np.block([[A, C], [C.T, np.diag(D)]])
    assert x.shape == (m.shape[0],)
    assert abs(np.linalg.norm(x) - 1) < EIGEN_TOL
    assert np.max(np.abs(m @ x - ip * x)) < EIGEN_TOL
    assert abs(z - np.sum(x[:A.shape[0]] ** 2)) < EIGEN_TOL
    assert 0 < ucc2.roots[hole]['weight'] <= z


def test_unsupported_options_are_refused(neon):
    with pytest.raises(ValueError, match='spin'):
        ip_ucc_preset(neon, 'ucc2', spin='so')
    ucc2 = IPUCC2(neon, frozen_core=1)
    ucc2.solve_ground()
    for level in ([0, 1], [3, 4], [3.0]):
        with pytest.raises(ValueError, match='level'):
            ucc2.principal_ip(3, level=level)
