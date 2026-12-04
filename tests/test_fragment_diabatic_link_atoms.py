"""The fragment-diabatic GW-BSE elements of a QM region cut out of a larger
system: link atoms and point charges, against finite differences.

The ethylene dimer of tests/test_fragment_diabatic.py in its point charges,
with one hydrogen of the first ethylene replaced by a link atom: it caps the
bond from that carbon (Q1) to the carbon of an MM methyl group (M1), whose
charges join the point charges, M1's own removed as charge shifting would. M1
sits where the link atom at ratio g lands on the original hydrogen, so the QM
molecule is the dimer the charged tests use. Gated, Tamm-Dancoff and full BSE,
the dressed elements:

  * the element gradient on the QM molecule, folded onto the QM atoms by the
    lever rule (`QMMMBoundary.project`), is the central finite difference of
    the elements in the QM atoms' positions with the link atom following its
    Q1 and the MM atoms fixed (`QMMMBoundary.displace`), Richardson-extrapolated
    from FD_STEPS.
"""
import numpy as np
import pytest
from pyscf import gto

from src.environments.qmmm_boundary import QMMMBoundary
from src.gradients.fragment_diabatic import DiabaticGradient
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.fragment_diabatic import BSEFragmentMethod
from src.Base.numerics.numerics import numerics_of
from tests.fragment_diabatic_fd import diabatic_derivative
from tests.isdf_test_grid import g1
from tests.test_fragment_diabatic import (AUX, BASIS, BOTH_CT, CHARGES, DIMER,
                                          OMEGA0_CHARGED, PINNED_SET, SITES,
                                          factory)

#: The central-difference steps (Bohr) the Richardson value comes from. At
#: 2.5e-4 the difference of element (1,1) sits in the rounding floor of A_eff
#: (~3.5e-12 over the step): at 8 threads, D(h) - analytic is -1.77e-8,
#: -2.6e-9, +6.8e-9 at h = 1e-3, 5e-4, 2.5e-4, so the pair (5e-4, 2.5e-4)
#: missed the bar by up to 8 % at 8 threads, on main as well, while the
#: pair (1e-3, 5e-4) gives -2.3e-9 to -2.5e-9 on three fresh chains, four
#: times inside it.
FD_STEPS = (1e-3, 5e-4)
#: the replaced hydrogen (index in DIMER) and its carbon
H_LINK, Q1 = 2, 0
G = 1.090 / 1.526
#: the MM methyl's hydrogens around M1 (offsets in Angstrom) and their charges;
#: M1's charge is removed (charge shifting), the methyl charges are small
METHYL_H = np.array([[0.36, 1.03, 0.0], [0.36, -0.51, 0.89],
                     [0.36, -0.51, -0.89]])
METHYL_Q = [0.03, 0.03, 0.03]


def system():
    """(symbols, full coordinates, boundary): the dimer without H_LINK, then
    M1 and its three hydrogens (MM)."""
    symbols = [s for s, _ in DIMER]
    xyz = np.array([c for _, c in DIMER], float)
    m1 = xyz[Q1] + (xyz[H_LINK] - xyz[Q1]) / G
    axis = (m1 - xyz[Q1]) / np.linalg.norm(m1 - xyz[Q1])
    # the methyl hydrogens on the far side of M1
    frame = np.linalg.qr(np.column_stack([axis, np.eye(3)[:, :2]]))[0]
    frame[:, 0] *= np.sign(frame[:, 0] @ axis)
    hs = m1 + METHYL_H @ frame.T
    full = np.vstack([xyz, m1, hs])
    symbols = symbols + ['C', 'H', 'H', 'H']
    qm = [i for i in range(len(DIMER)) if i != H_LINK]
    coords = np.vstack([np.asarray(CHARGES[0], float), hs])
    charges = list(CHARGES[1]) + METHYL_Q
    return symbols, full, QMMMBoundary(qm, [(Q1, len(DIMER), G)], coords,
                                       charges)


@pytest.fixture(scope='module', params=[True, False], ids=['tda', 'full'])
def cut(request):
    symbols, full, boundary = system()
    mol = gto.M(atom=boundary.qm_molecule(symbols, full), basis=BASIS,
                verbose=0)
    chain = ExcitedStateChain(mol, factory, bse_tda=request.param,
                              environment=boundary.environment,
                              numerics=numerics_of({'auxbasis': AUX,
                                                    'counts': g1(mol),
                                                    'qp_window': PINNED_SET}))
    fragments = [boundary.fragment_atoms([i for i in range(6) if i != H_LINK]),
                 boundary.fragment_atoms(range(6, 12))]
    return chain, boundary, fragments


def test_the_link_atom_is_the_replaced_hydrogen():
    symbols, full, boundary = system()
    h = boundary.qm_molecule(symbols, full)[-1][1]
    assert np.allclose(h, DIMER[H_LINK][1], atol=1e-12)


def test_elements_through_the_link_atom_match_finite_differences(cut):
    chain, boundary, fragments = cut
    d = np.random.default_rng(21).normal(size=(len(boundary.qm_atoms), 3))
    d /= np.linalg.norm(d)
    method = BSEFragmentMethod(chain)
    grad = DiabaticGradient(method, fragments, SITES, BOTH_CT,
                            omega0=OMEGA0_CHARGED, dressed=True)
    fd = [diabatic_derivative(BSEFragmentMethod(chain), fragments, SITES,
                              boundary.displace(d), BOTH_CT,
                              omega0=OMEGA0_CHARGED, step=h)[0]['a_eff']
          for h in FD_STEPS]
    fd = (4.0 * fd[1] - fd[0]) / 3.0
    scale = np.abs(fd).max()
    n = len(grad.partition.labels)
    for a in range(n):
        for b in range(a, n):
            an = float((boundary.project(grad.element(a, b)[0]) * d).sum())
            assert abs(an - fd[a, b]) < 1e-6 * scale, (a, b, an, fd[a, b])
