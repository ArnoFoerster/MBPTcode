"""Two inside-scissor members of the switched coupling that cross are one
block (`qp_switch`, `QuasiparticleSet._blend_elements`).

A set member the pole model does not admit takes eps_p + <p|Sigma_x - v_xc|p>
+ its frozen shift; two such members closer than the switch blend their
shifts to one at s = 1. Where the two orbitals rotate into each other at an
avoided crossing, their static diagonals swap with the orbitals' characters
while <p|Sigma_x - v_xc|q> rotates in between: without that element the
surface carries a notch and the force misses the slot's turnover. With it,
s <p|Sigma_x - v_xc|q> between them, the pair at s = 1 is (F + Sigma_x -
v_xc) on its span plus one shift, invariant to the rotation.

Pinned on PBE0/cc-pVDZ formaldehyde (the switch tests' chain: set 4-17, of
which 11-17 are on the inside scissor, SOP, groups, switch (0.03, 0.1)), H(2)
moved along y, where virtuals 12 and 13 come within 0.4 mHa near +0.057 Bohr
(blended at s = 1 throughout), the chain frozen at +0.05 Bohr:
  - the pair carries the static element between them, s times
    <12|Sigma_x - v_xc|13> (3.4 mHa at the reference, 4.6 mHa at the
    crossing; nothing without the fix);
  - across the crossing the energy is smooth: its finite differences between
    neighbours (2.5e-3 Bohr) are the mean of the analytic slopes within
    SMOOTH_TOL (2.6e-3 Ha/Bohr without the element);
  - at and beside the crossing the force is the central difference of the
    energy within FD_TOL.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.static_correction import qp_xc_correction_matrix
from src.gradients.rpa.chain_settings import with_setting
from src.gradients.surface import evaluate
from tests.isdf_test_grid import g1_numerics
from tests.test_qp_hamiltonian import (BASIS, FORMALDEHYDE, WINDOW, displaced,
                                       pbe0)

#: (atom, axis) moved, and the reference's displacement along it (Bohr)
ALONG = (2, 1)
REFERENCE = 0.05
#: Bohr: points across the crossing of virtuals 12 and 13 (near +0.057)
ACROSS = np.linspace(0.05, 0.065, 7)
CROSSING = (0.055, 0.0575, 0.06)
PAIR = (12, 13)
SWITCH = (0.03, 0.1)
#: Ha/Bohr: neighbours' finite difference against the mean analytic slope
#: (2.5e-3 Bohr apart: the slope's curvature is below 1e-6 there)
SMOOTH_TOL = 1e-6
FD_STEP = 1e-4
FD_TOL = 1e-6


@pytest.fixture(scope='module')
def chain():
    warnings.simplefilter('ignore')
    mol = displaced(gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0),
                    *ALONG, REFERENCE)
    numerics = Numerics()
    for field, value in (('qp.window', WINDOW), ('qp.residue_route', 'sop'),
                         ('qp.hamiltonian', True), ('qp.switch', SWITCH),
                         ('qp.scissor', 'calibrate'), ('bse.solver', 'dense')):
        numerics = with_setting(numerics, field, value)
    return ExcitedStateChain(mol, pbe0, mf=pbe0(mol),
                             numerics=g1_numerics(mol, numerics))


def at(chain, t):
    return displaced(chain.mol0, *ALONG, t - REFERENCE)


def test_the_pair_carries_its_static_element(chain):
    for t in (REFERENCE, 0.0575):
        mol = at(chain, t)
        mf = chain.mean_field(mol)[1]
        shared = chain.shared_forward(mol, mf)
        blend = {tuple(b['members']): b['s']
                 for b in shared.qp_h.switch.blend.record()}
        assert blend[PAIR] == 1.0
        static = qp_xc_correction_matrix(mf, PAIR)[0, 1]
        # s = 1: the element itself (its matrix is taken over every blended
        # member there, so the last bits follow that GEMM's shape)
        assert static != 0.0
        assert shared.qp_h.h[PAIR] == pytest.approx(static, abs=1e-12)


def test_the_energy_is_smooth_across_the_crossing(chain):
    points = [evaluate(chain, at(chain, t))[:2] for t in ACROSS]
    for (g0, e0), (g1, e1), t0, t1 in zip(points, points[1:], ACROSS,
                                          ACROSS[1:]):
        fd = (e1 - e0) / (t1 - t0)
        mean = 0.5 * (np.asarray(g0)[ALONG] + np.asarray(g1)[ALONG])
        assert abs(fd - mean) < SMOOTH_TOL, (t0, t1, fd, mean)


@pytest.mark.parametrize('t', CROSSING)
def test_the_force_is_the_derivative_at_the_crossing(chain, t):
    grad = np.asarray(evaluate(chain, at(chain, t))[0])
    e = [evaluate(chain, at(chain, t + k * FD_STEP))[1] for k in (-1, 1)]
    fd = (e[1] - e[0]) / (2 * FD_STEP)
    assert abs(fd - grad[ALONG]) < FD_TOL, (t, fd, grad[ALONG])
