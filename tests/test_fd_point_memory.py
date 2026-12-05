"""A finite difference's second point costs what its first did: nothing of the
+ point is held while the - point is built.

The ethylene dimer in point charges with a link atom
(tests/test_fragment_diabatic_link_atoms.py), Tamm-Dancoff BSE on the ISDF
chain, the oracle's central difference (`fragment_diabatic_fd.diabatic_derivative`).
A walk asks a geometry again, so the chain keeps the last geometries'
mean fields, environments and fits, and the process its pivots and fits
(`ao_product_fit`); a finite difference never does, and between its points
the + point's partition (its singles operator) and everything the method
holds of the + geometry go (`FragmentMethod.release_displaced`). Measured
with tracemalloc, which counts numpy's buffers:

  * the - point's peak is within POINT_PEAK_BAR of the + point's: before,
    the + point's partition, mean field and fits stayed resident through the
    - point (18 % above on this case; ~23 GB of rank-0 memory on a
    chlorophyll-dimer QM/MM run);
  * after each point, live memory is back within RESIDUE_BAR_MB of where it
    was before the point;
  * the derivative is unchanged: a fresh chain whose release is a no-op
    gives A_eff within SAME_DERIVATIVE_BAR of the largest element (two
    chains are two solves of every SCF; threaded, they agree to rounding,
    not bitwise).
"""
import gc
import os
import sys
import tracemalloc

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto

import tests.fragment_diabatic_fd as fdm
from src.Base.numerics.numerics import numerics_of
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.fragment_diabatic import BSEFragmentMethod
from tests.isdf_test_grid import g1
from tests.test_fragment_diabatic import (AUX, BASIS, BOTH_CT, OMEGA0_CHARGED,
                                          PINNED_SET, SITES, factory)
from tests.test_fragment_diabatic_link_atoms import H_LINK, system

#: the - point's peak over the + point's
POINT_PEAK_BAR = 1.02
#: live memory a point may leave behind (the bounded metric eigensystems)
RESIDUE_BAR_MB = 4.0
#: A_eff of a fresh chain without the release, over the largest element
SAME_DERIVATIVE_BAR = 1e-7
STEP = 5e-3
MB = 1024.0 ** 2


def _case():
    symbols, full, boundary = system()
    mol = gto.M(atom=boundary.qm_molecule(symbols, full), basis=BASIS,
                verbose=0)
    chain = ExcitedStateChain(mol, factory, bse_tda=True,
                              environment=boundary.environment,
                              numerics=numerics_of({'auxbasis': AUX,
                                                    'counts': g1(mol),
                                                    'qp_window': PINNED_SET}))
    fragments = [boundary.fragment_atoms([i for i in range(6) if i != H_LINK]),
                 boundary.fragment_atoms(range(6, 12))]
    d = np.random.default_rng(21).normal(size=(len(boundary.qm_atoms), 3))
    d /= np.linalg.norm(d)
    return BSEFragmentMethod(chain), fragments, boundary.displace(d)


@pytest.fixture(scope='module')
def measured():
    """(points, a_eff): per point (peak MB, live MB before, live MB after),
    the + point first, and the oracle's A_eff derivative."""
    tracemalloc.start()
    try:
        method, fragments, direction = _case()
        reference = fdm.diabatic_matrix(method, fragments, SITES, BOTH_CT,
                                        OMEGA0_CHARGED)
        points, build = [], fdm.diabatic_matrix

        def measured_point(*a, **k):
            gc.collect()
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            part = build(*a, **k)
            points.append([tracemalloc.get_traced_memory()[1] / MB,
                           before / MB, None])
            return part

        fdm.diabatic_matrix = measured_point
        try:
            out, _ = fdm.diabatic_derivative(method, fragments, SITES,
                                             direction, BOTH_CT,
                                             reference=reference, step=STEP)
            gc.collect()
            # live after a point = live before the next one
            points[0][2] = points[1][1]
            points[1][2] = tracemalloc.get_traced_memory()[0] / MB
        finally:
            fdm.diabatic_matrix = build
        return points, out['a_eff']
    finally:
        tracemalloc.stop()


def test_the_second_point_peaks_where_the_first_did(measured):
    (peak_plus, _, _), (peak_minus, _, _) = measured[0]
    print(f'\npeak + {peak_plus:.1f} MB, - {peak_minus:.1f} MB; live before/after '
          + ', '.join(f'{b:.1f}/{c:.1f}' for _, b, c in measured[0]))
    assert peak_minus <= POINT_PEAK_BAR * peak_plus, (peak_plus, peak_minus)


def test_a_point_leaves_its_geometry_behind(measured):
    for peak, before, after in measured[0]:
        assert after - before < RESIDUE_BAR_MB, (before, after)


def test_the_release_moves_the_derivative_by_rounding_only(measured):
    """The same derivative on a fresh chain whose release is a no-op."""
    method, fragments, direction = _case()
    method.release_displaced = lambda: None
    reference = fdm.diabatic_matrix(method, fragments, SITES, BOTH_CT,
                                    OMEGA0_CHARGED)
    kept = fdm.diabatic_derivative(method, fragments, SITES, direction,
                                   BOTH_CT, reference=reference,
                                   step=STEP)[0]['a_eff']
    scale = np.abs(measured[1]).max()
    diff = np.abs(kept - measured[1]).max()
    print(f'\nA_eff without the release - with: {diff:.2e} '
          f'(largest element {scale:.2e})')
    assert diff <= SAME_DERIVATIVE_BAR * scale


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
