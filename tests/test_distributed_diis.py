"""The distributed DIIS is the serial `ScaledCDIIS` with the error vector cut
in fixed row blocks over the ranks.

  the blocks       the row blocks of C^T (S D F - F D S) C, each made from the
                   rows and columns of C^T S D F C alone, put together are
                   pyscf's error vector to round-off.
  the extrapolation
                   replayed on one recorded SCF trajectory, the extrapolated
                   Fock matrices are the same bits at 1, 2, 3 and 5 simulated
                   ranks (the blocks do not depend on the rank count) and
                   the serial scaled DIIS's to round-off, which the DIIS
                   matrix's condition amplifies (`extrapolation_bar`).
  the SCF          a distributed SCF runs on it, converges to the same
                   tolerance in the same number of cycles as the serial SCF
                   (`distributed_mean_field` without ranks), and keeps every
                   rank in step.

Run as a script, this file hands itself to pytest and exits with its verdict.
"""
import sys
import warnings

import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.scf import diis as scf_diis

from src.Base.factorization import distributed_diis
from src.Base.factorization.distributed_df import distributed_mean_field
from src.Base.factorization.distributed_diis import error_rows, row_blocks
from src.Base.pyscf.scaled_diis import ScaledCDIIS
from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.molecules import WATER

#: Relative agreement of the blocked error vector and of the extrapolated Fock
#: matrix with pyscf's: products of other shapes, so round-off apart.
ROUND_OFF = 1e-12

#: Relative agreement of the extrapolated Fock matrix with the serial scaled
#: DIIS's. The DIIS coefficients solve a system whose matrix is the error
#: vectors' overlaps, ill conditioned near convergence, so round-off in the
#: error vector reaches them amplified. Up to a condition number of
#: WELL_CONDITIONED of the scaled DIIS matrix the two agree to 2.3e-15 over
#: these cycles on every machine measured.
EXTRAPOLATION_BAR = 1e-13
#: Above it, the round-off is the machine's: at the last of these cycles the
#: scaled matrix has condition 5.3e13, and the serial DIIS itself, given
#: one-ulp random noise in its own error vector, moves by 2.2e-15 (Linux,
#: AMD Genoa), 4.8e-14 to 6.8e-14 (macOS) relative; the distributed one
#: differs from it by 4.1e-15, 6.5e-14 and, on a GitHub Linux runner,
#: 1.18e-13. Ten times the bar holds that with room and still fails a real
#: difference (a planted 1e-11, `test_a_real_difference_fails_the_bar`).
ILL_CONDITIONED_BAR = 1e-12
#: Condition number of the scaled DIIS matrix up to which EXTRAPOLATION_BAR
#: holds.
WELL_CONDITIONED = 1e12

#: The SCF thresholds of the converged comparisons.
CONV_TOL, CONV_TOL_GRAD = 1e-10, 1e-7


def mean_field():
    """Water/cc-pVDZ PBE0, density fitted, unconverged."""
    warnings.simplefilter('ignore')
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = dft.RKS(mol, xc='pbe0').density_fit()
    mf.conv_tol, mf.conv_tol_grad = CONV_TOL, CONV_TOL_GRAD
    return mf


@pytest.fixture(scope='module')
def trajectory():
    """`recorded_trajectory`, once for the module."""
    return recorded_trajectory()


def recorded_trajectory():
    """(S, Corth, [(D, F)]) of the first cycles of a serial SCF driven by
    pyscf's CDIIS, the inputs every DIIS below is replayed on."""
    mf = mean_field()
    s, h = mf.get_ovlp(), mf.get_hcore()
    dm = mf.get_init_guess()
    f = h + mf.get_veff(mf.mol, dm)
    _, corth = mf.eig(f, s)
    reference = scf_diis.CDIIS(mf)
    reference.Corth = corth
    steps = []
    for _ in range(8):
        f = h + mf.get_veff(mf.mol, dm)
        steps.append((dm, f))
        e, c = mf.eig(reference.update(s, dm, f), s)
        dm = mf.make_rdm1(c, mf.get_occ(e, c))
    return s, corth, steps


@pytest.mark.parametrize('step', [0, -1])
def test_row_blocks_make_pyscf_error_vector(trajectory, step):
    """Round-off is judged against sdf = C^T S D F C, whose two halves the
    error vector is the difference of: near convergence the difference is
    seven orders below them."""
    s, corth, steps = trajectory
    dm, f = steps[step]
    ref = scf_diis.get_err_vec_orth(s, dm, f, corth).reshape(corth.shape[1], -1)
    scale = np.abs(corth.T @ s @ dm @ f @ corth).max()
    blocks = row_blocks(corth.shape[1], block=7)
    got = np.vstack([error_rows(s, dm, f, corth, *b) for b in blocks])
    assert np.abs(got - ref).max() <= ROUND_OFF * scale
    assert not np.diagonal(got).any()


def replay(trajectory, size):
    """The extrapolated Fock matrices of a `DistributedCDIIS` on `size`
    simulated ranks, rank 0's, after checking every rank holds the same."""
    s, corth, steps = trajectory

    def one_rank(comm):
        diis = distributed_diis.diis_class(comm)()
        diis.Corth = corth.copy()
        return [diis.update(s, dm, f) for dm, f in steps]

    out = run_simulated(one_rank, size)
    for other in out[1:]:
        assert all(np.array_equal(a, b) for a, b in zip(out[0], other))
    return out[0]


def extrapolation_bar(diis):
    """The bar of the step `diis` (a serial scaled DIIS) just took:
    EXTRAPOLATION_BAR while its scaled DIIS matrix is conditioned up to
    WELL_CONDITIONED, ILL_CONDITIONED_BAR beyond."""
    nd = diis.get_num_vec()
    if diis._H is None or nd < 2:
        return EXTRAPOLATION_BAR
    h = np.array(diis._H[1:nd + 1, 1:nd + 1])
    cond = np.linalg.cond(h / np.max(np.diag(h)))
    return EXTRAPOLATION_BAR if cond <= WELL_CONDITIONED else ILL_CONDITIONED_BAR


def worst_miss(steps, s, corth, runs):
    """max over steps of |distributed - serial| / (max|serial| x the step's
    bar): above 1 the extrapolation is not the serial one."""
    reference = ScaledCDIIS()
    reference.Corth = corth
    worst = 0.0
    for (dm, f), got in zip(steps, runs):
        want = reference.update(s, dm, f)
        bar = extrapolation_bar(reference)
        worst = max(worst, np.abs(got - want).max() / (bar * np.abs(want).max()))
    return worst


def test_extrapolation_is_the_same_bits_at_every_rank_count(trajectory,
                                                            monkeypatch):
    # blocks of 3 rows: more blocks than ranks, and uneven deals
    monkeypatch.setattr(distributed_diis, 'DIIS_ROW_BLOCK', 3)
    runs = {size: replay(trajectory, size) for size in (1, 2, 3, 5)}
    for size in (2, 3, 5):
        assert all(np.array_equal(a, b) for a, b in zip(runs[1], runs[size])), size
    s, corth, steps = trajectory
    assert worst_miss(steps, s, corth, runs[1]) <= 1.0


def test_a_real_difference_fails_the_bar(trajectory, monkeypatch):
    """A distributed extrapolation 1e-11 off the serial one (relative, at
    every step) is refused, the ill-conditioned step's bar included."""
    monkeypatch.setattr(distributed_diis, 'DIIS_ROW_BLOCK', 3)
    s, corth, steps = trajectory
    runs = replay(trajectory, 1)
    planted = [x + 1e-11 * np.abs(x).max() for x in runs]
    assert worst_miss(steps, s, corth, runs) <= 1.0
    assert worst_miss(steps, s, corth, planted) > 1.0


def test_distributed_scf_converges_in_the_same_cycles():
    serial = mean_field()
    distributed_mean_field(serial)
    made = []

    def counting(*args):
        made.append(1)
        return error_rows(*args)

    mfs = [mean_field() for _ in range(3)]

    def one_rank(comm):
        mf = mfs[comm.Get_rank()]
        distributed_mean_field(mf, comm)
        return mf.e_tot, mf.cycles, mf.converged, np.asarray(mf.mo_coeff)

    distributed_diis.error_rows, original = counting, error_rows
    try:
        out = run_simulated(one_rank, 3)
    finally:
        distributed_diis.error_rows = original
    assert made, 'the distributed DIIS was not the one the loop used'
    assert all(o[2] for o in out)
    assert all(o[1] == out[0][1] and o[0] == out[0][0]
               and np.array_equal(o[3], out[0][3]) for o in out)
    assert out[0][1] == serial.cycles
    assert abs(out[0][0] - serial.e_tot) <= 10 * CONV_TOL
    assert mfs[0].DIIS is scf_diis.CDIIS, 'the install was not taken back'


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
