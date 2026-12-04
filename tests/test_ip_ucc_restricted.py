"""Restricted IP-UCC (spin='restricted', the spin blocks of the closed-shell reference) against the spin-orbital form.

Both forms solve the same equations, so they must give the same ground-state energy and the same principal IPs.
Ne/6-31G with the 1s frozen, UCCSD, 2p and 2s holes, at two nested commutators with 1h + 2h1p and with + 3h2p, and at
three and four with 1h + 2h1p (from four on the restricted terms are merged, src/CodeGeneration/ucc/spin.py); the
spin-flip mirrors of the restricted amplitudes; IP-UCC2's flags. Every module is generated here (pure Python, a few
minutes, most of it M = 4).
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.CodeGeneration.ucc.generate import GenerateUCC
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.SingleReference.CC.ucc.ucc import IPUCC, antisymmetrize
from src.SingleReference.CC.ucc.ucc2 import IPUCC2, UCC2RootNotConverged, UCC2RotationNotConverged

#: restricted vs spin orbitals, E_0 and IPs (Ha); both solve to 1e-10 in the projective residual
SPIN_TOL = 1e-10
#: symmetry of the restricted cation matrix (Ha)
HERMITIAN_TOL = 1e-12
#: every residual block at the solution (Ha): the solved ones stop below ucc.conv_tol (1e-10); a mirrored block is the
#: spin flip of a residual the solver does not drive, so it gets a decade of room
MIRROR_RESIDUAL_TOL = 1e-9

VARIANTS = ((2, 2), (2, 3), (3, 2), (4, 2))


@pytest.fixture(scope='module')
def neon():
    GenerateUCC(*[UCCSpec(rank=2, bch=m, kmax=k, spin=s) for m, k in VARIANTS for s in ('so', 'restricted')],
                log=None)
    mf = scf.RHF(gto.M(atom='Ne', basis='6-31g', verbose=0))
    mf.conv_tol = 1e-12
    return mf.run()


@pytest.mark.parametrize('bch,kmax', VARIANTS)
def test_restricted_equals_spin_orbital(neon, bch, kmax):
    out = {}
    for spin in ('so', 'restricted'):
        ucc = IPUCC(neon, rank=2, bch=bch, kmax=kmax, spin=spin, frozen_core=1)
        e0 = ucc.solve_ground()
        out[spin] = e0, [ucc.principal_ip(h)[0] for h in (ucc.homo(), 0)], ucc
    (e_so, ip_so, _), (e_r, ip_r, ucc_r) = out['so'], out['restricted']
    assert abs(e_r - e_so) < SPIN_TOL
    assert np.max(np.abs(np.subtract(ip_r, ip_so))) < SPIN_TOL
    assert ucc_r.hermiticity() < HERMITIAN_TOL
    assert ucc_r.dim < out['so'][2].dim


def test_restricted_holes_are_spatial(neon):
    ucc = IPUCC(neon, rank=2, bch=2, kmax=2, spin='restricted', frozen_core=1)
    assert ucc.homo() == ucc.ham.no - 1 == 3
    ucc.solve_ground()
    with pytest.raises(ValueError, match='hole'):
        ucc.principal_ip(ucc.ham.no)


def test_mirrored_blocks_are_the_spin_flips_of_the_solved_ones(neon):
    """Only aa, aaaa and abab are solved; bb and bbbb are their spin flips, and every residual, mirrored blocks
    included, vanishes at the solution."""
    ucc = IPUCC(neon, rank=2, bch=2, kmax=2, spin='restricted', frozen_core=1)
    ucc.solve_ground()
    names = [p for _, p, _ in ucc.amp_blocks]
    assert [names[i] for i in ucc.solved] == ['aa', 'abab', 'aaaa']
    args = ucc.amp_args(ucc.ground['t'])
    for n, p, g in ucc.amp_blocks:
        assert np.max(np.abs(antisymmetrize(getattr(ucc.eqs, f'residual{n}_{p}')(*args), g))) < MIRROR_RESIDUAL_TOL


def test_ucc2_shortfalls_are_kept_and_flagged(neon):
    ucc2 = IPUCC2(neon, frozen_core=1, numerics=Numerics(ucc={'max_cycle': 1, 'root_max_cycle': 1}))
    with pytest.warns(UCC2RotationNotConverged):
        ucc2.solve_ground()
    assert ucc2.ground['converged'] is False
    with pytest.warns(UCC2RootNotConverged):
        ip = ucc2.principal_ip(ucc2.homo())[0]
    assert np.isfinite(ip) and ucc2.roots[ucc2.homo()]['converged'] is False
    assert [f['flag'] for f in ucc2.numerical_flags] == ['ucc2_rotation_unconverged', 'ucc2_root_unconverged']
