"""A run's converged mean field kept on disk, so a relaunch starts from it
(`scf_convergence.StoredWarmStart`).

A 676-atom film cluster converged its SCF in 26 h and then stopped in the GW
stage; the relaunch began the SCF again from
pyscf's guess. With a `StoredWarmStart` on the SCF factory, the converged
density and orbitals are written when the SCF converges (rank 0, a temporary
file renamed into place), and a relaunch with the same key starts from them.

Water/cc-pVDZ, LRC-wPBEh, density-fitted:
  * a first run reads nothing, converges from pyscf's guess, and leaves the
    file holding its key;
  * a relaunch reads it (`restored`, one guess `used`), converges in at most
    two cycles where the first took many, to the first run's energy (1e-10
    Ha) and orbital energies (1e-8 Ha);
  * a file written for another key is refused (`StoredWarmStartMismatch`);
  * under two simulated ranks one file is written, by rank 0, and every rank
    starts from it.

Run: python -m pytest tests/test_stored_warm_start.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.pyscf import scf_convergence
from src.Base.pyscf.scf_convergence import (StoredWarmStart, StoredWarmStartMismatch,
                                            warm_started)
from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.molecules import WATER_ROUNDED

KEY = 'water-lrc-wpbeh-df'


def converged(holder):
    mol = gto.M(atom=WATER_ROUNDED, basis='cc-pvdz', verbose=0)
    mf = dft.RKS(mol, xc='lrc-wpbeh').density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf = warm_started(mf, holder)
    mf.kernel()
    assert mf.converged
    return mf


def test_a_relaunch_starts_from_the_stored_mean_field(tmp_path):
    path = tmp_path / 'scf' / f'{KEY}.npz'
    first_holder = StoredWarmStart(path, KEY)
    assert not first_holder.restored and not path.exists()
    first = converged(first_holder)
    assert path.exists() and first_holder.declined == 1
    with np.load(path) as held:
        assert str(held['key']) == KEY
    again_holder = StoredWarmStart(path, KEY)
    assert again_holder.restored
    again = converged(again_holder)
    assert again_holder.used == 1
    assert again.cycles <= 2 < first.cycles, (again.cycles, first.cycles)
    assert abs(again.e_tot - first.e_tot) < 1e-10
    assert np.abs(again.mo_energy - first.mo_energy).max() < 1e-8


def test_a_file_of_another_declaration_is_refused(tmp_path):
    path = tmp_path / f'{KEY}.npz'
    converged(StoredWarmStart(path, KEY))
    with pytest.raises(StoredWarmStartMismatch, match='another-key|not'):
        StoredWarmStart(path, 'another-key')


def test_one_rank_writes_and_every_rank_reads(tmp_path, monkeypatch):
    path = tmp_path / f'{KEY}.npz'
    writes = []
    savez = np.savez

    def counted(*args, **kw):
        writes.append(args[0])
        return savez(*args, **kw)

    monkeypatch.setattr(scf_convergence.np, 'savez', counted)

    def body(comm):
        holder = StoredWarmStart(path, KEY)
        holder.keep(converged_once[0])
        return holder

    converged_once = [converged(StoredWarmStart(tmp_path / 'serial.npz', KEY))]
    writes.clear()
    run_simulated(body, 2)
    assert len(writes) == 1
    restored = run_simulated(lambda comm: StoredWarmStart(path, KEY).restored, 2)
    assert restored == [True, True]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
