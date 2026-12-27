"""The static vertex of k-point scGW from rows of the BSE solution (`pbc_scgw_vertex_tau`), on
silicon in a minimal basis. The reference is the dense route, which solves in the pair space.

* Both routes give one self-energy: for the RPA response, the vertex, and the vertex with the
  q -> 0 head of W0; on 1x1x3, where q and -q differ and the orbitals are complex, and on 2x2x1.
* One k-point is the molecular solver (`GW.scgw_vertex_bse`).
* The irreducible sectors of the mesh symmetry give the full result, and three ranks the serial
  one, also where a rank holds other auxiliary functions.
* The two orders of the exchange products are its definition, and cutting the rows into blocks
  changes nothing.
* The route and its tolerance are those of `Numerics.pbc_scgw`, a GMRES that stops short is
  flagged, a screening made for other ones is refused, and a nested run goes over from one route
  to the other at a checkpoint.
* A vertex correction in a checkpoint stands only for a run that asks for no better one, and is
  flagged again where its GMRES had stopped short.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto, scf

import src.SingleReference.GW.scgw_vertex_bse as scgw_vertex_bse
import src.SingleReference.Periodic.pbc_scgw as pbc_scgw
import src.SingleReference.Periodic.pbc_scgw_vertex as pbc_scgw_vertex
import src.SingleReference.Periodic.pbc_scgw_vertex_tau as pbc_scgw_vertex_tau
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import IR_EPS, SCGW_VERTEX_GMRES_RESTART
from src.Base.numerics.numerics import Numerics, ScGWVertexNumerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW.scgw_vertex_bse import (TauBSE, VertexGMRESNotConverged,
                                                    pair_space_self_energy_tau)
from src.SingleReference.Periodic.pbc_scgw import PeriodicScGWNotConverged, ir_pair, scgw_k
from src.SingleReference.Periodic.pbc_scgw_sigma import (KPointDFScreening, gw_self_energy_k,
                                                         orthonormal_frames,
                                                         reference_greens_function_k,
                                                         static_screening_k)
from src.SingleReference.Periodic.pbc_scgw_vertex import gw_gamma_inf_self_energy_k
from src.SingleReference.Periodic.pbc_scgw_vertex_tau import SectorTauBSE
from src.SingleReference.Periodic.pbc_symmetry import KMeshSymmetry

BETA = 300.0
SI_LATTICE = np.array([[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]])
# relative residual asked of GMRES, and the largest error of the self-energy (Ha) it may leave
TIGHT = 1e-12
BAR = 1e-10


def silicon(mesh, exxdiv='ewald'):
    cell = gto.M(a=SI_LATTICE, atom='Si 0 0 0; Si 1.3575 1.3575 1.3575', basis='gth-szv',
                 pseudo='gth-pade', verbose=0, precision=1e-12)
    mf = scf.KRHF(cell, cell.make_kpts(mesh), exxdiv=exxdiv).density_fit()
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    return mf


class Crystal:
    """A mean field and its G^k(tau)."""

    def __init__(self, mesh):
        self.mf = silicon(mesh)
        eps, C, occ = (np.asarray(x) for x in (self.mf.mo_energy, self.mf.mo_coeff, self.mf.mo_occ))
        mu = 0.5 * (eps[occ > 1].max() + eps[occ < 1].min())
        self.grid = ir_pair(BETA, 3.0 * np.abs(eps - mu).max(), IR_EPS)
        self.G = reference_greens_function_k(self.grid, eps, C, mu)
        self.S = np.asarray(self.mf.get_ovlp())
        self.known = {}

    def screening(self, head=False, symmetry=None, **settings):
        return KPointDFScreening(self.mf, head=head, all_transfers=True, symmetry=symmetry,
                                 numerics=Numerics(pbc_scgw=dict(beta=BETA, **settings)))

    def sigma(self, solver, vertex=True, head=False, symmetry=None, gmres=TIGHT, **settings):
        screening = self.screening(head, symmetry, vertex_solver=solver, vertex_gmres_tol=gmres,
                                   **settings)
        return gw_gamma_inf_self_energy_k(self.grid, screening, self.G, self.S, vertex=vertex, head=head)

    def dense(self, vertex=True, head=False):
        if (vertex, head) not in self.known:
            self.known[vertex, head] = self.sigma('dense', vertex, head)
        return self.known[vertex, head]


@pytest.fixture(scope='module')
def si_113():
    return Crystal([1, 1, 3])


@pytest.fixture(scope='module')
def si_221():
    return Crystal([2, 2, 1])


@pytest.fixture(scope='module')
def si_gamma():
    return Crystal([1, 1, 1])


@pytest.mark.parametrize('vertex, head', [(False, False), (True, False), (True, True)],
                         ids=['rpa', 'nohead', 'withhead'])
@pytest.mark.parametrize('mesh', ['113', '221'])
def test_rows_give_the_dense_self_energy(mesh, vertex, head, request):
    crystal = request.getfixturevalue(f'si_{mesh}')
    ref = crystal.dense(vertex, head)
    error = np.abs(crystal.sigma('tau', vertex, head) - ref).max()
    print(f'{mesh}: error {error:.1e} Ha of {np.abs(ref).max():.1e}')
    assert error < BAR
    # each part of the kernel is seen: 1e-4 Ha is a million times the bar
    if head:
        assert np.abs(ref - crystal.dense()).max() > 1e-4
    elif vertex:
        assert np.abs(ref - crystal.dense(vertex=False)).max() > 1e-4


def test_the_mesh_113_tells_q_from_minus_q(si_113):
    """What the comparison on it stands on: transfers that are not their own inverse, and a
    complex Green's function."""
    screening = si_113.screening()
    assert all(screening.kplus[q, q] != 0 for q in (1, 2))
    frames = orthonormal_frames(si_113.S, screening.settings.lindep_tol)
    G = frames[1].conj().T @ si_113.S[1] @ si_113.G[1, 0] @ si_113.S[1] @ frames[1]
    assert np.abs(G - G.conj().T).max() < 1e-12
    G_ao = si_113.S[1] @ si_113.G[1, 0] @ si_113.S[1]
    assert np.abs(G_ao.imag).max() > 1e-3


def test_one_k_point_is_the_molecular_solver(si_gamma):
    c = si_gamma
    screening = c.screening()
    x = orthonormal_frames(c.S, screening.settings.lindep_tol)[0]
    left = x.conj().T @ c.S[0]
    W0 = static_screening_k(c.grid, screening, c.G)[0][0]
    B = x.conj().T @ screening.B[0][0] @ x
    G = left @ c.G[0] @ left.conj().T
    assert max(np.abs(a.imag).max() for a in (left, W0, B, G)) < 1e-11
    bse = TauBSE(c.grid, G.real, B.real, ScGWVertexNumerics(gmres_tol=TIGHT))
    ref = pair_space_self_energy_tau(bse, W0.real, True)[0]
    got = c.sigma('tau')[0]
    assert np.abs(got - left.conj().T @ ref @ left).max() < 1e-9


@pytest.mark.parametrize('head', [False, True], ids=['nohead', 'withhead'])
@pytest.mark.parametrize('mesh', ['113', '221'])
def test_irreducible_sectors_give_the_full_result(mesh, head, request):
    c = request.getfixturevalue(f'si_{mesh}')
    symmetry = KMeshSymmetry(c.mf.cell, c.mf.kpts)
    assert len(symmetry.irreducible) < len(c.mf.kpts)
    assert np.abs(c.sigma('tau', head=head, symmetry=symmetry) - c.dense(head=head)).max() < BAR


@pytest.mark.parametrize('fit', ['same', 'turned'])
def test_three_ranks_give_the_serial_result(si_113, fit):
    """turned: rank 1 holds the same fit over other auxiliary functions, one more of them."""
    c = si_113

    def build(comm):
        screening = c.screening(head=True, vertex_solver='tau', vertex_gmres_tol=TIGHT)
        if fit == 'turned' and comm.Get_rank() == 1:
            rng = np.random.default_rng(3)
            for q, B in enumerate(screening.B):
                n = B.shape[1]
                U = np.linalg.qr(rng.normal(size=(n + 1, n)) + 1j * rng.normal(size=(n + 1, n)))[0]
                screening.B[q] = np.einsum('PQ,kQmn->kPmn', U, B, optimize=True)
        return gw_gamma_inf_self_energy_k(c.grid, screening, c.G, c.S, head=True)

    ref = c.dense(head=True)
    for sigma in run_simulated(build, 3):
        assert np.abs(sigma - ref).max() < BAR


@pytest.mark.parametrize('memory', [1e9, 1.0], ids=['all_lines', 'one_line'])
def test_both_orders_of_the_exchange_are_its_definition(memory):
    rng = np.random.default_rng(11)

    def random(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    bse = object.__new__(SectorTauBSE)
    bse.n, bse.memory = 4, memory
    Y, left, right = random(3, 4, 4), random(6, 4, 4), random(6, 4, 4)
    sign = np.array([1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    ref = np.einsum('l,lrt,irs,lsu->itu', sign, left, Y, right.conj(), optimize=True)
    assert np.abs(bse.block_exchange(Y, left, right, sign) - ref).max() < 1e-12
    assert np.abs(bse.line_exchange(Y, left, right, sign) - ref).max() < 1e-12


def test_blocks_of_rows_add_up(si_gamma, monkeypatch):
    c = si_gamma
    naux, n = c.screening().B[0].shape[1:3]
    # the Krylov space of a quarter of the rows
    memory = 16 * (naux / 4) * n * n * (SCGW_VERTEX_GMRES_RESTART + 1) / 1e9
    seen = []

    class Recording(SectorTauBSE):
        def row_blocks(self, count):
            seen.append(super().row_blocks(count))
            return seen[-1]

    monkeypatch.setattr(pbc_scgw_vertex_tau, 'SectorTauBSE', Recording)
    sigma = c.sigma('tau', vertex_memory_gb=memory)
    assert len(seen) == 1 and len(seen[0]) >= 4
    assert np.abs(sigma - c.dense()).max() < BAR


def test_the_tolerance_is_that_of_the_run(si_gamma):
    assert np.abs(si_gamma.sigma('tau', gmres=1e-2) - si_gamma.dense()).max() > 100 * BAR


def test_a_solve_that_stops_short_is_flagged(si_gamma, monkeypatch):
    monkeypatch.setattr(scgw_vertex_bse, 'SCGW_VERTEX_GMRES_RESTART', 1)
    monkeypatch.setattr(scgw_vertex_bse, 'SCGW_VERTEX_GMRES_RESTARTS', 1)
    flags = []
    with collecting(flags), pytest.warns(VertexGMRESNotConverged, match='stopped above'):
        si_gamma.sigma('tau')
    assert {f['flag'] for f in flags} == {'scgw_vertex_gmres_unconverged'}


def test_the_route_is_a_setting():
    assert Numerics().pbc_scgw.vertex_solver == 'dense'
    with pytest.raises(ValueError, match='vertex_solver'):
        Numerics(pbc_scgw={'vertex_solver': 'direct'})


@pytest.mark.parametrize('name, value', [('vertex_solver', 'tau'), ('vertex_gmres_tol', 1e-6),
                                         ('vertex_memory_gb', 1.0)], ids=['solver', 'gmres', 'memory'])
def test_a_screening_of_another_route_is_refused(si_gamma, name, value):
    """The vertex reads its settings from the screening, which would win over those of the run."""
    settings = dict(beta=BETA, max_cycle=1, max_builds=1)
    with pytest.raises(ValueError, match=name):
        scgw_k(si_gamma.mf, vertex=True, screening=si_gamma.screening(),
               numerics=Numerics(pbc_scgw={**settings, name: value}))


def test_a_nested_run_changes_route_at_its_checkpoint(si_211, tmp_path, monkeypatch):
    """The first build dense, the second from rows, without a matrix in the pair space."""
    path = str(tmp_path / 'one_build.npz')

    def run(builds, solver, checkpoint=None):
        settings = dict(beta=BETA, energy_tol=1e-9, density_tol=1e-7, correction_tol=1e-7,
                        max_builds=builds, vertex_solver=solver)
        with pytest.warns(PeriodicScGWNotConverged, match='did not settle'):
            return scgw_k(si_211, vertex=True, checkpoint=checkpoint, numerics=Numerics(pbc_scgw=settings))

    ref = run(2, 'dense')
    run(1, 'dense', path)

    def stop(*args):
        raise AssertionError('a matrix in the pair space')

    monkeypatch.setattr(pbc_scgw_vertex, 'l0_sector', stop)
    got = run(2, 'tau', path)
    assert len(got.builds) == 2
    assert abs(got.energy - ref.energy) < 1e-8
    assert np.abs(got.correction - ref.correction).max() < 1e-7



# tolerances at which a nested run settles in a few builds, the residual of its GMRES apart
NESTED = dict(beta=BETA, energy_tol=1e-3, density_tol=1e-4, correction_tol=1e-2)
RESIDUAL = 1e-8
GMRES_FLAG = 'scgw_vertex_gmres_unconverged'


def nested(mf, path, grid=None, **settings):
    """The run and its GMRES flags."""
    settings = {**NESTED, 'vertex_solver': 'tau', 'vertex_gmres_tol': RESIDUAL, **settings}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = scgw_k(mf, vertex=True, checkpoint=path, grid=grid, numerics=Numerics(pbc_scgw=settings))
    return res, [f['message'] for f in res.numerical_flags if f['flag'] == GMRES_FLAG]


def entries(path):
    with np.load(path) as f:
        return {key: f[key] for key in f.files}


@pytest.fixture(scope='module')
def si_211():
    return silicon([2, 1, 1], exxdiv=None)


@pytest.fixture(scope='module')
def settled(si_211, tmp_path_factory):
    """(the entries of the checkpoint of a settled run, the run)."""
    path = str(tmp_path_factory.mktemp('scgw') / 'settled.npz')
    res, flags = nested(si_211, path)
    assert res.converged and not flags
    return entries(path), res


def test_a_correction_to_a_loose_residual_is_built_again(si_211, tmp_path):
    """The run that goes on ends at a correction to its own residual, that of the dense route on the
    G of the last build."""
    path = str(tmp_path / 'loose.npz')
    loose = nested(si_211, path, vertex_gmres_tol=1e-3)[0]
    assert loose.converged and entries(path)['build_gmres_tol'] == 1e-3
    tight = nested(si_211, path, vertex_gmres_tol=TIGHT)[0]
    assert tight.converged and len(tight.builds) > len(loose.builds)
    held = entries(path)
    assert held['build_gmres_tol'] == TIGHT
    screening = KPointDFScreening(si_211, all_transfers=True, numerics=Numerics(pbc_scgw={'beta': BETA}))
    G, S = held['G_tau'], np.asarray(si_211.get_ovlp())
    want = gw_gamma_inf_self_energy_k(tight.grid, screening, G, S) - gw_self_energy_k(tight.grid, screening, G)
    assert np.abs(tight.correction - want).max() < 1e-9


@pytest.mark.parametrize('case, again', [('as_written', False), ('tighter_file', False), ('looser_file', True),
                                         ('dense_file', True), ('silent_file', True), ('wider_grid', True)])
def test_a_stored_correction_stands_only_if_it_is_as_good(si_211, settled, tmp_path, case, again):
    """The entries of the file of a settled run changed one at a time. A file without them was
    written before they existed."""
    held, res = dict(settled[0]), settled[1]
    path, grid = str(tmp_path / 'own.npz'), None
    assert held['build_solver'] == 'tau' and held['build_gmres_tol'] == RESIDUAL
    if case == 'tighter_file':
        held['build_gmres_tol'] = 0.1 * RESIDUAL
    elif case == 'looser_file':
        held['build_gmres_tol'] = 10 * RESIDUAL
    elif case == 'dense_file':
        held.update(build_solver='dense', build_gmres_tol=0.0)
    elif case == 'silent_file':
        for name in ('build_solver', 'build_gmres_tol', 'build_unconverged'):
            del held[name]
    elif case == 'wider_grid':
        grid = ir_pair(BETA, 1.2 * float(held['omega_max']), IR_EPS)
    np.savez(path, **held)
    got, flags = nested(si_211, path, grid)
    assert got.converged and not flags
    assert (len(got.builds) > len(res.builds)) == again and len(got.builds) >= len(res.builds)
    assert abs(got.energy - res.energy) < 2 * NESTED['energy_tol']


@pytest.mark.parametrize('case', ['same_run', 'looser_run'])
def test_a_settled_run_with_an_unconverged_solve_does_not_resume_in_silence(si_211, settled, tmp_path, case):
    """Asked for the same residual the correction stands and is flagged. Asked for a larger one it is
    built again, since it did not reach the one it names, and the new one is good."""
    held, res = settled
    path = str(tmp_path / 'own.npz')
    text = 'GMRES for the BSE stopped above 1e-08 at bosonic frequency 0'
    np.savez(path, **dict(held, build_unconverged=np.array([text])))
    got, flags = nested(si_211, path, vertex_gmres_tol=RESIDUAL if case == 'same_run' else 10 * RESIDUAL)
    assert got.converged
    if case == 'same_run':
        assert flags == [text] and len(got.builds) == len(res.builds)
    else:
        assert not flags and len(got.builds) > len(res.builds)
        assert not len(entries(path)['build_unconverged'])


def test_a_checkpoint_keeps_the_flag_of_its_last_build(si_211, tmp_path, monkeypatch):
    path = str(tmp_path / 'short.npz')
    with monkeypatch.context() as patch:
        patch.setattr(scgw_vertex_bse, 'SCGW_VERTEX_GMRES_RESTART', 1)
        patch.setattr(scgw_vertex_bse, 'SCGW_VERTEX_GMRES_RESTARTS', 1)
        flags = nested(si_211, path, max_builds=1)[1]
    assert flags

    def stop(*args, **kwargs):
        raise AssertionError('a vertex build')

    monkeypatch.setattr(pbc_scgw, 'gw_gamma_inf_self_energy_k', stop)
    assert nested(si_211, path, max_builds=1)[1] == flags


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
