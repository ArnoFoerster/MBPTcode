"""Vertex-corrected self-consistent GW: the nested cycle of `solve_qp_energy_scgw(vertex=...)`.

H2/cc-pVDZ. The fixed point is checked by its own equation, Sigma = Sigma^GWGammaInf[G], and by
its independence of the starting orbitals; plain scGW must be untouched by the additions.

Run: python tests/test_scgw_vertex_cycle.py
"""
import os
import sys
import warnings

import numpy as np
import pytest
from pyscf import gto, lib, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.numerics import Numerics
from src.Base.utils.grids.ir_pair import IRPair
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.Base.utils.parallel.mpi_grid import current_comm
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW.dyson import build_G_from_F, ir_grid_rule
from src.SingleReference.GW.scgw import _solve_qp_energy_scgw, solve_qp_energy_scgw
from src.SingleReference.GW.scgw_correction import ScGWVertexNotConverged, solve_corrected_scgw
from src.SingleReference.GW.scgw_vertex import ScGWVertex, vertex_self_energy
from src.SingleReference.GW.scgw_sigma import calc_new_sigma
from tests.isdf_test_grid import TEST_GRID_LEVEL
from tests.scgw_vertex_systems import AUX, mean_field, ri_tensor

GRID = {'beta': 100.0, 'omega_max': 14.0}
RI = {'method': 'RI', 'auxbasis': AUX, **GRID}
TIGHT = Numerics(scgw_vertex={'correction_tol': 1e-6})


def run(mf, vertex=ScGWVertex(), nocc=1, **kw):
    """(result, history) of the vertex cycle before the real axis."""
    out = {}
    kw = {**RI, 'numerics': TIGHT, **kw}
    return solve_corrected_scgw(_solve_qp_energy_scgw, mf, mf.mol, nocc, vertex, out=out,
                                **kw), out


@pytest.fixture(scope='module')
def h2():
    return mean_field('h2')


@pytest.fixture(scope='module')
def static(h2):
    return run(h2)


def test_the_cycle_takes_its_own_grids_and_tensor(h2):
    """Handing the cycle the grids and the tensor it builds itself, and no correction, gives
    plain scGW again to rounding: two runs need not agree bit for bit on every machine."""
    plain = _solve_qp_energy_scgw(h2, h2.mol, 1, **RI)
    beta, omega_max, factor = ir_grid_rule(h2.mo_energy, 1, **GRID)
    grids = [TimeFrequencyGrid.ir(beta, omega_max, statistics=s, n_matsubara_factor=factor)
             for s in ('fermion', 'boson')]
    given = _solve_qp_energy_scgw(h2, h2.mol, 1, grids=grids, B=ri_tensor(h2), **RI)
    for a, b in zip(plain, given):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-11)


@pytest.mark.parametrize('vertex', [ScGWVertex(), ScGWVertex(screening='bse'),
                                    ScGWVertex(dynamic=True)],
                         ids=['static', 'bse-screening', 'dynamical'])
def test_the_fixed_point_solves_its_equation(h2, vertex):
    """Sigma = Sigma^GWGammaInf[G] at the G it defines, in one full evaluation. The dynamical
    vertex does not conserve the electron count exactly, so mu, and with it the values at fixed
    i.omega, keep moving by a few 1e-5 (6-31G: its build is the longest)."""
    if vertex.dynamic:
        h2 = mean_field('h2', basis='6-31g')
    (sigma, F, mu, omega, energy), out = run(h2, vertex)
    assert out['converged'] and abs(energy - out['e_scgw']) > 1e-4
    beta, omega_max, factor = ir_grid_rule(h2.mo_energy, 1, **GRID)
    grids = [TimeFrequencyGrid.ir(beta, omega_max, statistics=s, n_matsubara_factor=factor)
             for s in ('fermion', 'boson')]
    ir, B = IRPair(*grids), ri_tensor(h2)
    G = build_G_from_F(mu, omega, sigma, F)
    _, _, W, _ = calc_new_sigma(G, *grids, B=B, method='RI', return_all=True)
    full, complete = vertex_self_energy(ir, ir.to_tau(G, 'fermion'), B, vertex,
                                        TIGHT.scgw_vertex, W0=W[0], W_iw=W - np.eye(len(B)))
    assert complete
    assert np.abs(ir.to_matsubara(full, 'fermion') - sigma).max() < (1e-4 if vertex.dynamic else 1e-6)


def test_the_fixed_point_forgets_the_start(h2, static):
    (_, _, _, _, energy), out = static
    (_, _, _, _, other), other_out = run(mean_field('h2', xc='pbe0'))
    assert out['converged'] and other_out['converged']
    assert abs(energy - other) < 1e-6


def test_isdf_factors_and_ranks(h2):
    """The cycle on ISDF factors, and over two ranks the serial result on every rank."""
    kw = dict(method='ISDF', grid_accuracy=TEST_GRID_LEVEL)
    (_, _, _, _, serial), out = run(h2, **kw)
    assert out['converged']
    results = run_simulated(lambda comm: run(mean_field('h2'), **kw), 2)
    energies = [r[0][4] for r in results]
    assert energies[0] == energies[1]
    assert abs(energies[0] - serial) < 1e-8


def test_checkpoint_resumes_and_seeds(h2, static, tmp_path):
    """A run cut off after two builds and resumed, from other orbitals of the same basis, ends
    on the uninterrupted fixed point; the checkpoint of another vertex only starts a run; one of
    another molecule or grid is refused."""
    (_, _, _, _, energy), _ = static
    path = str(tmp_path / 'vertex.npz')
    short = Numerics(scgw_vertex={'correction_tol': 1e-6, 'max_builds': 2})
    with pytest.warns(ScGWVertexNotConverged):
        _, cut = run(h2, numerics=short, checkpoint=path)
    assert not cut['converged'] and len(cut['energies']) == 2
    assert [f['flag'] for f in cut['numerical_flags']] == ['scgw_vertex_unconverged']

    flipped = h2.copy()
    flipped.mo_coeff = h2.mo_coeff * np.where(np.arange(h2.mo_coeff.shape[1]) % 2, -1.0, 1.0)
    (_, _, _, _, resumed), out = run(flipped, checkpoint=path)
    assert out['converged'] and out['energies'][0] == cut['energies'][0]
    assert abs(resumed - energy) < 1e-7

    seeded, out = run(h2, ScGWVertex(kernel='bare'), checkpoint=path)
    direct, _ = run(h2, ScGWVertex(kernel='bare'))
    assert out['converged'] and len(out['energies']) >= 2
    assert abs(seeded[4] - direct[4]) < 1e-6 < abs(seeded[4] - energy)

    with pytest.raises(ValueError, match='beta'):
        run(h2, checkpoint=path, beta=50.0)
    with pytest.raises(ValueError, match='another molecule'):
        run(mean_field('h2', basis='6-31g'), checkpoint=path)


def test_a_resumed_truncation_keeps_its_orbitals(h2, tmp_path):
    """window=2 of a run cut off after two builds and resumed from other orbitals of the same
    basis: the natural orbitals, and with them the fixed point, are those of the uninterrupted
    run. A run of another truncation keeps the same ones."""
    path = str(tmp_path / 'vertex.npz')

    def numerics(**section):
        return Numerics(scgw_vertex={'window': 2, 'correction_tol': 1e-6, **section})

    def kept():
        """The density of the three natural orbitals kept, in the AO basis."""
        with np.load(path) as f:
            C = f['mo_coeff'] @ f['natural_orbitals'][:, :3]
        return C @ C.T

    (_, _, _, _, whole), out = run(h2, numerics=numerics())
    assert out['converged']
    with pytest.warns(ScGWVertexNotConverged):
        run(h2, numerics=numerics(max_builds=2), checkpoint=path)
    first = kept()
    (_, _, _, _, resumed), out = run(mean_field('h2', xc='pbe0'), numerics=numerics(),
                                     checkpoint=path)
    assert out['converged'] and len(out['energies']) > 2      # it built, and wrote, again
    assert np.abs(kept() - first).max() < 1e-8
    assert abs(resumed - whole) < 1e-6

    with pytest.warns(ScGWVertexNotConverged):
        run(h2, numerics=numerics(window=3, max_builds=1), checkpoint=path)
    assert np.abs(kept() - first).max() < 1e-8


def test_a_seeded_truncation_is_the_direct_one(h2, tmp_path):
    """window=2 with the bare kernel, started from the checkpoint of the untruncated static
    vertex, ends on the fixed point of the run without a checkpoint."""
    path, bare = str(tmp_path / 'vertex.npz'), ScGWVertex(kernel='bare')
    window = Numerics(scgw_vertex={'window': 2, 'correction_tol': 1e-6})
    with pytest.warns(ScGWVertexNotConverged):
        run(h2, numerics=Numerics(scgw_vertex={'max_builds': 2}), checkpoint=path)
    (_, _, _, _, seeded), out = run(h2, bare, numerics=window, checkpoint=path)
    (_, _, _, _, direct), direct_out = run(h2, bare, numerics=window)
    assert out['converged'] and direct_out['converged']
    assert abs(seeded - direct) < 1e-6


def test_a_checkpoint_of_another_scgw_is_refused(h2, tmp_path):
    """Electron count, method, auxiliary basis and grid level: each mismatch names itself; a
    file that does not record them is refused, another spelling of the same basis is not."""
    ri, isdf = str(tmp_path / 'ri.npz'), str(tmp_path / 'isdf.npz')
    once = Numerics(scgw_vertex={'max_builds': 1})
    grid = dict(method='ISDF', auxbasis=None, numerics=once, checkpoint=isdf)
    with pytest.warns(ScGWVertexNotConverged):
        _, first = run(h2, numerics=once, checkpoint=ri)
    with pytest.warns(ScGWVertexNotConverged):
        run(h2, grid_accuracy=TEST_GRID_LEVEL, **grid)
    with pytest.raises(ValueError, match="nocc is '2' in this run, but '1'"):
        run(h2, nocc=2, checkpoint=ri)
    with pytest.raises(ValueError, match="auxbasis is 'cc-pvtz-ri' in this run, but 'cc-pvdz-ri'"):
        run(h2, auxbasis='cc-pvtz-ri', checkpoint=ri)
    with pytest.raises(ValueError, match="method is 'ISDF' in this run, but 'RI'"):
        run(h2, **{**grid, 'checkpoint': ri}, grid_accuracy=TEST_GRID_LEVEL)
    with pytest.raises(ValueError, match="grid_accuracy is 'g2' in this run, but 'g1'"):
        run(h2, grid_accuracy='G2', **grid)

    with pytest.warns(ScGWVertexNotConverged):
        _, again = run(h2, numerics=once, auxbasis=AUX.upper(), checkpoint=ri)
    assert again['e_scgw'] == first['e_scgw']
    with np.load(ri) as f:
        old = {key: f[key] for key in f.files if key != 'auxbasis'}
    np.savez(ri, **old)
    with pytest.raises(ValueError, match='auxbasis.*not recorded'):
        run(h2, checkpoint=ri)


def test_a_checkpoint_of_another_hamiltonian_is_refused(h2, tmp_path):
    """The same basis and orbital space with density-fitted J and K, a relativistic core
    Hamiltonian, a field across the bond (which leaves the energy of the reference density
    unchanged), or the nuclei and ghosts of a dimer exchanged; other orbitals of the same
    Hamiltonian are no other Hamiltonian."""
    once = Numerics(scgw_vertex={'max_builds': 1})

    def written_by(mf, name):
        path = str(tmp_path / f'{name}.npz')
        with pytest.warns(ScGWVertexNotConverged):
            run(mf, numerics=once, checkpoint=path)
        return path

    def converged(mf):
        mf.conv_tol = 1e-12
        mf.kernel()
        assert mf.converged
        return mf

    path = written_by(h2, 'exact')
    field = scf.RHF(h2.mol)
    h = field.get_hcore() + 1e-2 * h2.mol.intor('int1e_r')[0]
    field.get_hcore = lambda *args: h
    for other in (scf.RHF(h2.mol).density_fit(auxbasis=AUX), scf.RHF(h2.mol).x2c(), field):
        with pytest.raises(ValueError, match='another Hamiltonian'):
            run(converged(other), numerics=once, checkpoint=path)
    with pytest.warns(ScGWVertexNotConverged):
        run(mean_field('h2', xc='pbe0'), numerics=once, checkpoint=path)

    dimer = '{0}H 0 0 0; {0}H 0 0 0.74; {1}H 3 0 0; {1}H 3 0 0.90'
    left, right = (converged(scf.RHF(gto.M(atom=dimer.format(*ghost), basis='sto-3g', verbose=0)))
                   for ghost in (('', 'ghost-'), ('ghost-', '')))
    path = written_by(left, 'left')
    with pytest.raises(ValueError, match='another Hamiltonian'):
        run(right, numerics=once, checkpoint=path)


def test_checkpoint_over_two_ranks(h2, tmp_path):
    """Written and resumed over two ranks: the serial numbers, and every request for J and K
    outside the communicator, as a mean field divided over the ranks needs it."""
    once = Numerics(scgw_vertex={'max_builds': 1})
    alone = []

    def rank(comm, path):
        mf = mean_field('h2')
        get_jk = mf.get_jk

        def watched(*args, **kw):
            alone.append(current_comm() is None)
            return get_jk(*args, **kw)
        mf.get_jk = watched
        (_, _, _, _, energy), out = run(mf, numerics=once, checkpoint=path)
        return energy, out['e_scgw']

    paths = [str(tmp_path / name) for name in ('serial.npz', 'ranks.npz')]
    for _ in range(2):                                  # a fresh run, then a resumed one
        with pytest.warns(ScGWVertexNotConverged):
            serial = rank(None, paths[0])
            results = run_simulated(rank, 2, paths[1])
        assert results[0] == results[1]
        assert np.allclose(results[0], serial, rtol=0, atol=1e-8)
    assert alone and all(alone)


def test_a_seeded_run_builds_its_own_vertex(h2, tmp_path):
    """max_builds=1 from the checkpoint of another vertex: one build of the vertex asked for."""
    path = str(tmp_path / 'vertex.npz')
    once = Numerics(scgw_vertex={'max_builds': 1})
    with pytest.warns(ScGWVertexNotConverged):
        _, seed = run(h2, numerics=once, checkpoint=path)
    with pytest.warns(ScGWVertexNotConverged):
        _, out = run(h2, ScGWVertex(kernel='bare'), numerics=once, checkpoint=path)
    assert len(out['energies']) == 1 and out['correction_change'] == [np.inf]
    assert np.abs(out['correction'] - seed['correction']).max() > 1e-6


def test_the_front_door(h2, static, tmp_path):
    """solve_qp_energy_scgw(vertex=...) returns the vertex energy, with plain scGW's
    beside it, and writes the vertex next to the cycle's results."""
    (_, _, _, _, energy), _ = static
    name, out = str(tmp_path / 'h2'), {}
    qpes, _, _, e_gm, _ = solve_qp_energy_scgw(h2, h2.mol, 1, vertex=ScGWVertex(),
                                               numerics=TIGHT, out=out, save_file=name,
                                               save_sigma=True, **RI)
    assert abs(e_gm - energy) < 1e-7 and out['converged']
    saved = lib.chkfile.load(name + '.h5', 'scgw')
    assert abs(saved['E_gm'] - e_gm) < 1e-7
    assert len(saved['vertex']['energies']) == len(out['energies'])
    again = solve_qp_energy_scgw(h2, h2.mol, 1, ref_file=name + '.h5')
    assert np.allclose(np.sort(again[0]), np.sort(qpes), atol=1e-6)
    plain = solve_qp_energy_scgw(h2, h2.mol, 1, **RI)
    assert abs(plain[3] - out['e_scgw']) < 1e-9
    assert abs(plain[3] - e_gm) > 1e-4


def test_misplaced_arguments_are_refused(h2):
    with pytest.raises(ValueError, match='pass vertex'):
        solve_qp_energy_scgw(h2, h2.mol, 1, checkpoint='x.npz', **RI)
    with pytest.raises(ValueError, match='skip_scf'):
        solve_qp_energy_scgw(h2, h2.mol, 1, vertex=ScGWVertex(), skip_scf=True, **RI)
    with pytest.raises(TypeError):
        solve_qp_energy_scgw(h2, h2.mol, 1, vertex='static', **RI)


if __name__ == '__main__':
    warnings.simplefilter('default')
    sys.exit(pytest.main([__file__, '-v']))
