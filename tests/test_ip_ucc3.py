"""IP-UCC3 (src/SingleReference/CC/ucc/ucc3.py): order, spin forms, record, flags, checkpoint, refusals.

  * Exact through fourth order: on F + lambda (H - F) (Ne/6-31G, all electrons, the same RHF orbitals for every
    lambda) the 2p IP error against full CI falls as lambda^5.
  * The restricted spin blocks and the spin orbitals give the same E_0 and IPs (Ne and H2O, 6-31G).
  * The Ne/6-31G 2p IP of the reference implementation is reproduced.
  * A rotation or amplitude solve stopped short keeps its last iterate and is flagged; a checkpoint resumes to the
    uninterrupted result, also on the same RHF with orbital signs flipped and the 2p triple rotated, and one at or
    past ucc.max_cycle is refused; inputs outside the method are refused.

The two modules are generated here (pure Python, 40 s each on a workstation with two threads: the engine drops every
term above its block's order as it expands the four commutators).
"""
import copy
import os
import shutil
import sys

import numpy as np
import pytest
from pyscf import fci, gto, scf
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from molecules import WATER                                          # noqa: E402
from src.Base.numerics.constants import HARTREE_TO_EV                # noqa: E402
from src.Base.numerics.numerics import Numerics                      # noqa: E402
from src.CodeGeneration.ucc.generate import GenerateUCC              # noqa: E402
from src.SingleReference.CC.ucc.cache import UCCSpec                 # noqa: E402
from src.SingleReference.CC.ucc.presets import ip_ucc_preset         # noqa: E402
from src.SingleReference.CC.ucc.ucc import active_space              # noqa: E402
from src.SingleReference.CC.ucc.ucc3 import (IPUCC3, UCC3AmplitudesNotConverged,  # noqa: E402
                                             UCC3RotationNotConverged)

#: restricted vs spin orbitals, E_0 and IPs (Ha): both solve to 1e-10
SPIN_TOL = 1e-10
#: the reference implementation's Ne/6-31G 2p IP (all electrons), eV: rotated to max |R1| 1e-7 there
RECORD_NE_631G_EV = 20.78115933565264
RECORD_BAR_EV = 1e-6
#: the order scan: lambdas, and the least fitted log-log slope of |IP - IP_FCI| (lambda^5: exact through fourth order;
#: the reference implementation's fit over the same lambdas is 4.9)
LAMBDAS = (0.05, 0.1, 0.2)
MIN_SLOPE = 4.6
#: a resumed checkpoint against the uninterrupted solve (Ha)
RESUME_TOL = 1e-9


def rhf(atom):
    mf = scf.RHF(gto.M(atom=atom, basis='6-31g', verbose=0))
    mf.conv_tol = 1e-12
    return mf.run()


@pytest.fixture(scope='module', autouse=True)
def generated():
    GenerateUCC(*[UCCSpec(rank=3, bch=4, kmax=3, spin=s, truncation='ucc3') for s in ('restricted', 'so')], log=None)


@pytest.fixture(scope='module')
def neon():
    return rhf('Ne')


def test_ip_is_exact_through_fourth_order(neon):
    h1, eri, no, _ = active_space(neon, 0, 'test')
    n = h1.shape[0]
    eps = neon.mo_energy
    err = []
    for lam in LAMBDAS:
        h, g = (1 - lam) * np.diag(eps) + lam * h1, lam * eri
        solver = fci.direct_spin1.FCI()
        solver.conv_tol = 1e-13
        e_n = solver.kernel(h, g, n, (no, no))[0]
        e_ion = solver.kernel(h, g, n, (no - 1, no))[0]
        ucc3 = IPUCC3.from_integrals(h, g, no)
        ucc3.solve_ground()
        assert ucc3.ground['converged']
        err.append(abs(ucc3.principal_ip(ucc3.homo())[0] - (e_ion - e_n)))
    slopes = np.diff(np.log(err)) / np.diff(np.log(LAMBDAS))
    assert np.min(slopes) > MIN_SLOPE, (err, slopes)


@pytest.mark.parametrize('atom', ['Ne', WATER])
def test_restricted_equals_spin_orbital(atom):
    mf = rhf(atom)
    out = {}
    for spin in ('restricted', 'so'):
        ucc3 = IPUCC3(mf, spin=spin, frozen_core=1)
        e0 = ucc3.solve_ground()
        holes = [ucc3.homo(), 0]                         # alpha holes carry the spatial index in both forms
        out[spin] = e0, [ucc3.principal_ip(h)[0] for h in holes], ucc3
    (e_r, ip_r, u_r), (e_so, ip_so, u_so) = out['restricted'], out['so']
    assert abs(e_r - e_so) < SPIN_TOL
    assert np.max(np.abs(np.subtract(ip_r, ip_so))) < SPIN_TOL, (ip_r, ip_so)
    assert u_r.hermiticity() < 1e-12 and u_r.dim < u_so.dim


def test_reference_ip_reproduced(neon):
    ucc3 = ip_ucc_preset(neon, 'ucc3')
    ucc3.solve_ground()
    ip = ucc3.principal_ip(ucc3.homo())[0] * HARTREE_TO_EV
    assert abs(ip - RECORD_NE_631G_EV) < RECORD_BAR_EV, ip - RECORD_NE_631G_EV
    e = ucc3.ground['e0_block']
    assert e[3] > e[2] > e[1]                         # E_0 through orders 0, 2, 4: each order lowers it here


def test_shortfalls_are_kept_and_flagged(neon):
    short = IPUCC3(neon, frozen_core=1, numerics=Numerics(ucc={'max_cycle': 2}))
    with pytest.warns(UCC3RotationNotConverged), pytest.warns(UCC3AmplitudesNotConverged):
        e = short.solve_ground()
    assert np.isfinite(e) and short.ground['converged'] is False
    assert [f['flag'] for f in short.numerical_flags] == ['ucc3_amplitudes_unconverged', 'ucc3_rotation_unconverged']


def test_checkpoint_resumes_to_the_uninterrupted_result(neon, tmp_path):
    path = str(tmp_path / 'ucc3.npz')
    full = IPUCC3(neon, frozen_core=1)
    e_full = full.solve_ground()
    first = IPUCC3(neon, frozen_core=1, numerics=Numerics(ucc={'max_cycle': 3}))
    with pytest.warns(RuntimeWarning):
        first.solve_ground(checkpoint=path)
    # the same RHF in another orbital frame: 2s and a virtual with flipped signs, the degenerate 2p triple rotated.
    # The stored rotation must be mapped by C^T S C_old; a map that is the identity only for C_old = C fails here.
    other = copy.copy(neon)
    c = np.array(neon.mo_coeff)
    p2 = slice(2, 5)
    assert np.ptp(neon.mo_energy[p2]) < 1e-8
    c[:, [1, 6]] *= -1
    c[:, p2] = c[:, p2] @ expm(np.array([[0.0, 0.3, -0.5], [-0.3, 0.0, 0.7], [0.5, -0.7, 0.0]]))
    other.mo_coeff = c
    other_path = str(tmp_path / 'ucc3_other.npz')
    shutil.copy(path, other_path)
    ip_full = full.principal_ip(full.homo())[0]
    for mf, ck in ((neon, path), (other, other_path)):
        resumed = IPUCC3(mf, frozen_core=1)
        e = resumed.solve_ground(checkpoint=ck)
        assert resumed.ground['converged'] and abs(e - e_full) < RESUME_TOL
        assert abs(resumed.principal_ip(resumed.homo())[0] - ip_full) < RESUME_TOL
        assert len(resumed.ground['singles_history']) == full.ground['rotations'] + 1


def test_checkpoint_past_max_cycle_is_refused(neon, tmp_path):
    path = str(tmp_path / 'ucc3.npz')
    first = IPUCC3(neon, frozen_core=1, numerics=Numerics(ucc={'max_cycle': 3}))
    with pytest.warns(RuntimeWarning):
        first.solve_ground(checkpoint=path)             # the checkpoint is at rotation 2
    short = IPUCC3(neon, frozen_core=1, numerics=Numerics(ucc={'max_cycle': 2}))
    with pytest.raises(ValueError, match=r'rotation 2, at or past ucc.max_cycle = 2'):
        short.solve_ground(checkpoint=path)


def test_inputs_outside_the_method_are_refused(neon):
    for bad in (dict(rank=2), dict(bch=3), dict(kmax=2), dict(truncation='ucc4')):
        with pytest.raises(ValueError):
            UCCSpec(**dict(dict(rank=3, bch=4, kmax=3, truncation='ucc3'), **bad))
    with pytest.raises(ValueError, match='kmax'):
        ip_ucc_preset(neon, 'ucc3', kmax=2)
    with pytest.raises(ValueError, match='frozen_core'):
        IPUCC3(neon, frozen_core=5)
    h1, eri, no, _ = active_space(neon, 0, 'test')
    for nocc in (0, h1.shape[0]):
        with pytest.raises(ValueError, match='nocc'):
            IPUCC3.from_integrals(h1, eri, nocc)
    with pytest.raises(ValueError, match='h1'):
        IPUCC3.from_integrals(h1[:, :-1], eri, no)
    with pytest.raises(ValueError, match='eri'):
        IPUCC3.from_integrals(h1, eri[:-1], no)
