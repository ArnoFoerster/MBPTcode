"""The complete derivative of an ADC(2) spin-orbit element over real ranks.

    python tests/test_adc2_soc_complete_mpi.py                 # one rank
    OMP_NUM_THREADS=1 srun --mpi=pmi2 -n 2 python tests/test_adc2_soc_complete_mpi.py

Script, not a pytest module: it initializes MPI. The eigenvector response of
`gradients.adc.ee_element_response` solves on rank 0 alone and takes every
product on all ranks (ee_ri_fold.drive), so on real ranks it must return the
same bits on every rank and the one-rank numbers (to 1e-9, up to the roots'
signs), and a root not held inside COUPLING_GAP_MIN must be refused on every
rank, none left waiting in a collective. Twisted formaldehyde of
test_adc2_soc_complete. Every rank's verdict is gathered.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np                                           # noqa: E402
from pyscf import gto                                        # noqa: E402

from src.Base.utils.parallel.mpi_grid import distributed, grid_comm  # noqa: E402
from src.gradients.adc import ee_element_response as eer     # noqa: E402
from tests.test_adc2_derivative_coupling import BASIS, GEOM, S1, T1  # noqa: E402
from tests.test_adc2_soc_complete import weights             # noqa: E402
from tests.test_adc2_spin_vibronic import tight_spectrum     # noqa: E402
from tests.test_distributed_fit_mpi import Gate              # noqa: E402


def main(comm):
    gate = Gate(comm)
    mol = gto.M(atom=GEOM, basis=BASIS, verbose=0)
    gate.section('the element response')
    one = tight_spectrum(mol)
    serial, _ = eer.element_response(one, S1, T1, weights(one))
    with distributed(comm):
        sp = tight_spectrum(mol)
        out, info = eer.element_response(sp, S1, T1, weights(sp))
    every = gate.everyone(out)
    gate.check(all(np.array_equal(every[0], x) for x in every), 'every rank the same bits')
    gap = min(np.abs(out - serial).max(), np.abs(out + serial).max()) / np.abs(serial).max()
    gate.check(gap < 1e-9, 'the one-rank numbers to 1e-9', f'{gap:.1e}')
    gate.check(all(all(r['converged']) for r in info['response'].values()), 'every solve converged')

    gate.section('a near root not held')
    near = eer._near_gap
    eer._near_gap = lambda *a: 1e-6
    try:
        with distributed(comm):
            sp = tight_spectrum(mol)
            try:
                eer.element_response(sp, S1, T1, weights(sp))
                refused = False
            except RuntimeError as err:
                refused = 'COUPLING_GAP_MIN' in str(err)
    finally:
        eer._near_gap = near
    gate.check(refused, 'refused on this rank')
    return gate.finish()


if __name__ == '__main__':
    sys.exit(main(grid_comm()[0]))
