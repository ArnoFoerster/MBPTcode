"""The one-shot GWGammaInf at k-points with the point group of the mesh, and over ranks, against time reversal alone on one
rank: Si on a 2x2x2 mesh, where the group has 48 operations and 3 stars, and on a 3x3x1 mesh, where q and -q differ."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import dft, gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.Periodic.pbc_dlin import KPointDlinGWGammaInf


@pytest.fixture(scope='module', params=[None, 'pbe'])
def silicon(request):
    cell = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0)
    kpts = cell.make_kpts([2, 2, 2])
    mf = scf.KRHF(cell, kpts) if request.param is None else dft.KRKS(cell, kpts, xc=request.param)
    mf = mf.density_fit()
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.kernel()
    return mf, KPointDlinGWGammaInf(mf, head=True)


def levels(calc):
    F = calc.static_fock()
    return np.array([calc.qp_energies(k, F[k], 2, 2)[1] for k in range(calc.dfints.nkpts)])


def density(calc):
    return np.array([c @ d @ c.conj().T for c, d in zip(calc.start.mo_coeff, calc.dD)])


def bar(calc):
    """Ha: the symmetry can hold no better than the mean field has it."""
    return 1e-6 + 2 * max(calc.stars.leak, calc.stars.split)


def compare(calc, want, label):
    qp = np.abs(levels(calc) - levels(want)).max()
    dm = np.abs(density(calc) - density(want)).max()
    print(f'{label}: QP {qp * HARTREE_TO_EV:.1e} eV, density {dm:.1e}, head {calc.eps_inverse - want.eps_inverse:.1e}, '
          f'leak {calc.stars.leak:.1e}, split {calc.stars.split:.1e} Ha')
    assert qp < bar(calc) and dm < bar(calc) and abs(calc.eps_inverse - want.eps_inverse) < bar(calc)


def test_point_group_gives_every_transfer_and_k_point(silicon):
    mf, want = silicon
    calc = KPointDlinGWGammaInf(mf, head=True, symmetry=True)
    assert sum(x is not None for x in calc.excitons) == 3
    print(f'pairs (k, q): {len(calc.stars.pairs())} against {len(want.stars.pairs())} of {len(calc.excitons) ** 2}')
    assert len(calc.stars.pairs()) < len(want.stars.pairs()) / 4
    compare(calc, want, 'point group')


def test_point_group_on_a_mesh_where_q_and_minus_q_differ():
    """Si on 3x3x1: 8 operations, 4 of the 9 transfers irreducible. On 2x2x2 every q equals -q, and a pair (k, q) carried
    to the wrong one of the two would not show."""
    cell = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0, precision=1e-12)
    mf = scf.KRHF(cell, cell.make_kpts([3, 3, 1])).density_fit()
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-7
    mf.kernel()
    want, calc = (KPointDlinGWGammaInf(mf, head=True, symmetry=s) for s in (False, True))
    assert sum(x is not None for x in calc.excitons) == 4
    assert len(calc.stars.pairs()) < len(want.stars.pairs())
    frontier = []
    for c in (want, calc):
        F = c.static_fock()
        frontier.append([c.qp_energies(k, F[k], 4, 4, n_solve=1)[1] for k in range(c.dfints.nkpts)])
    qp, dm = np.abs(np.subtract(*frontier)).max(), np.abs(density(calc) - density(want)).max()
    print(f'3x3x1: QP {qp:.1e} Ha, density {dm:.1e}, head {calc.eps_inverse - want.eps_inverse:.1e}, bar {bar(calc):.1e}')
    assert qp < bar(calc) and dm < bar(calc) and abs(calc.eps_inverse - want.eps_inverse) < bar(calc)


def test_ranks_give_the_serial_result(silicon):
    mf, _ = silicon
    want = KPointDlinGWGammaInf(mf, head=True, symmetry=True)
    for i, (qp, dm) in enumerate(run_simulated(
            lambda comm: (lambda c: (levels(c), density(c)))(KPointDlinGWGammaInf(mf, head=True, symmetry=True)), 3)):
        print(f'rank {i}: QP {np.abs(qp - levels(want)).max():.1e} Ha, density {np.abs(dm - density(want)).max():.1e}')
        assert np.abs(qp - levels(want)).max() < 1e-9 and np.abs(dm - density(want)).max() < 1e-9


def test_a_determinant_without_the_symmetry_is_refused(silicon):
    mf, want = silicon
    start = want.updated_start()
    start.mo_energy = start.mo_energy.copy()
    start.mo_energy[want.stars.symmetry.irreducible[-1]] += 1e-3
    with pytest.raises(ValueError, match='breaks the symmetry'):
        KPointDlinGWGammaInf(mf, head=True, start=start, symmetry=True)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
