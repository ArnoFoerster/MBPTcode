"""Work the GW-BSE force's fold to the nuclei no longer repeats, at the bits
of the work it repeated.

WHAT BREAKS IF THIS FAILS. Rank 0 decomposed the auxiliary metric V, and
each dressed V + vtilde, three times in one force: for the forward fit's
metric root, again for the same root in the fit adjoint, and again for the
root's adjoint, every other rank waiting each time.

  * a `MetricEigensystems` keeps the eigensystem and root `metric_root`
    formed, bit for bit those a fresh `metric_eigenpairs` / `metric_root`
    call gives, bare and dressed; a held root is handed back as it is, and a
    holder refuses another geometry; a slab of a kept (read-only) root is an
    array of its own, since over several nodes the broadcast writes the
    moved rows into rank 0's slab too;
  * the AO-product row fit's adjoint on a holder the forward filled
    (`metric_root_rows`) makes no eigendecomposition, and its centre terms
    and point adjoints are those without the holder bit for bit, at one rank
    and on three simulated ranks.

The held skeleton passes waited for their slowest rank: the four-centre
exchange pass has few costly tiles (CzBN1: about 170 of ~30 s over 32 or 64
ranks), so ranks idled up to a tile before the grid pass dealt its small
tiles t % size.

  * `held_skeletons` with an exchange and a grid channel claims every tile of
    both passes from one window on each of 3 and 12 simulated ranks (12:
    more ranks than exchange tiles), the exchange tiles first, and its sum is
    the one-rank sum and the two passes evaluated apart bit for bit. The grid
    pass is claimed by runs of tiles, one for each thread, and the window
    names a run by its first tile.

The one-electron skeleton of the Lagrangian looped over every atom on every
rank.

  * over 3 simulated ranks whose densities differ in their last bits, each
    rank evaluates its atoms alone (`one_electron_skeleton_split`) and holds
    the one-rank skeleton of rank 0's densities bit for bit.

This file is collected first in some runs, so the path it puts the
repository on is the one src is loaded from for the whole process.

  * imported first in a fresh process, it loads every src module under the
    repository's own absolute path, never `tests/..`: the tests that trace
    a force (`test_chain_row_fit_adjoint`) know src frames by that path and
    found none after this file ran first.

Run: python -m pytest tests/test_fold_fixed_part.py
"""
import copy
import os
import subprocess
import sys
import threading
import warnings

import numpy as np
import pytest
import scipy.linalg
from pyscf import dft, gto
from pyscf.grad import rhf as rhf_grad

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.factorization import ao_product_fit as apf  # noqa: E402
from src.Base.factorization.separable_ri import (MetricEigensystems,  # noqa: E402
                                                 metric_eigenpairs,
                                                 metric_root, root_slab)
from src.Base.utils.parallel.mpi_grid import distributed  # noqa: E402
from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402
from src.environments.solvent_screening import SolventScreening  # noqa: E402
from src.gradients.ao_product_fit_adjoint import ao_product_fit_rows_adjoints  # noqa: E402
from src.gradients.isdf_fit_adjoint import AdjointSeeds, GaugeSeeds  # noqa: E402
from src.gradients import skeleton_tiles  # noqa: E402
from src.gradients.isdf_derivatives import PendingFitAdjoint  # noqa: E402
from src.gradients.mean_field_response import held_skeletons  # noqa: E402
from src.gradients.one_electron import one_electron_skeleton  # noqa: E402
from src.gradients.skeleton_tiles import one_electron_skeleton_split  # noqa: E402
from src.gradients.skeleton_tiles import (exchange_skeleton_tiled,  # noqa: E402
                                          exchange_skeleton_tiles,
                                          xc_grid_skeleton)
from tests.molecules import WATER  # noqa: E402
from tests.test_ao_product_fit_rows import water  # noqa: E402,F401

#: Grid points per fit tile: several tiles on water.
TILE = 24
#: The attenuation of the held exchange channel (any: the pass is linear).
OMEGA = 0.3


def toluene(mol):
    """PCM(toluene) around `mol`, its response at eps_inf."""
    warnings.simplefilter('ignore')
    return SolventScreening(mol, solvent='toluene')


def moved(mol):
    m = mol.copy()
    x = mol.atom_coords()
    x[0, 2] += 1e-3
    m.set_geom_(x, unit='Bohr')
    m.build(False, False)
    return m


def test_kept_eigensystems_are_the_recomputed_bits(water):
    mol, auxmol, _, _ = water
    env = toluene(mol)
    held = MetricEigensystems()
    for environment in (None, env):
        root0, _ = metric_root(auxmol, environment)
        w0, Z0, _ = metric_eigenpairs(auxmol, environment)
        root1, _ = metric_root(auxmol, environment, held)
        w, Z, root = held.get(auxmol, environment)
        for a, b in ((w, w0), (Z, Z0), (root, root0), (root1, root0)):
            assert a.shape == b.shape and np.array_equal(a, b)
        root2, _ = metric_root(auxmol, environment, held)
        assert root2 is root
        assert not root.flags.writeable and not Z.flags.writeable
    assert held.nbytes() == 2 * (w0.nbytes + 2 * Z0.nbytes)
    with pytest.raises(ValueError, match='another auxiliary molecule'):
        held.get(moved(auxmol), None)
    naux = root.shape[0]
    slab = root_slab(root, slice(1, naux // 2), slice(0, naux), None)
    assert slab.flags.writeable and slab.flags.c_contiguous
    assert not np.shares_memory(slab, root)
    assert np.array_equal(slab, root[1:naux // 2])


def _seeds(nk, naux, env):
    rng = np.random.default_rng(7)
    d_bar, d_dressed = (rng.normal(size=(nk, naux)) for _ in range(2))
    root_bar, kernel_bar = (rng.normal(size=(naux, naux)) for _ in range(2))
    return AdjointSeeds(d_bar=d_bar, gauges=[GaugeSeeds(
        d_dressed, env, root_bar=root_bar, kernel_bar=kernel_bar)])


@pytest.mark.parametrize('size', [1, 3])
def test_the_adjoint_reads_the_forward_eigensystems(water, size, monkeypatch):
    mol, auxmol, coords, _ = water
    naux = auxmol.nao_nr()
    calls = []
    eigh = scipy.linalg.eigh

    def counted(a, *args, **kwargs):
        if np.shape(a) == (naux, naux):
            calls.append(1)
        return eigh(a, *args, **kwargs)

    def rank(comm):
        env = toluene(mol)
        fit = apf.ao_product_fit_rows(mol, auxmol, coords, block=TILE)
        held = MetricEigensystems()
        for environment in (env, None):
            fit.metric_root_rows(auxmol, environment, held)
        seeds = _seeds(len(coords), naux, env)
        before = len(calls)
        out = {}
        for name, eigensystems in (('held', held), ('fresh', None)):
            adj = ao_product_fit_rows_adjoints(mol, auxmol, coords, [seeds],
                                               block=TILE,
                                               eigensystems=eigensystems)[0]
            out[name] = (adj.fit_centre, adj.fit_points, adj.coll_centre,
                         adj.coll_points)
            if name == 'held':
                out['decompositions'] = len(calls) - before
        return out

    monkeypatch.setattr(scipy.linalg, 'eigh', counted)
    runs = run_simulated(rank, size) if size > 1 else [rank(None)]
    for r, out in enumerate(runs):
        assert out['decompositions'] == 0, f'rank {r} decomposed a metric'
        for a, b in zip(out['held'], out['fresh']):
            a, b = np.asarray(a), np.asarray(b)
            assert a.shape == b.shape and np.array_equal(a, b), f'rank {r}'
    # the forward fills the holder on rank 0 alone: two metrics, and the
    # fresh adjoint decomposes each twice (its root, then the root's adjoint)
    assert len(calls) == 2 + 4


def _rank_mf(mf):
    """`mf` with a molecule of its own: the exchange pass sets the range
    separation on its molecule, which simulated ranks must not share."""
    out = copy.copy(mf)
    out.mol = mf.mol.copy()
    return out


@pytest.fixture(scope='module')
def lrc_water():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    m = dft.RKS(mol, xc='lrc-wpbeh').density_fit()
    m.conv_tol = 1e-11
    m.kernel()
    return m


def _held(mf, g_ao, D):
    pending = PendingFitAdjoint(mf)
    pending.hold_skeleton(('exchange', OMEGA), g_ao, D)
    pending.hold_skeleton(('xc', None), g_ao, D)
    pending.open = False
    return pending


@pytest.mark.parametrize('size', [3, 12])
def test_held_skeleton_passes_share_one_pool(lrc_water, size, monkeypatch):
    mf = lrc_water
    mol = mf.mol
    rng = np.random.default_rng(3)
    a = rng.standard_normal((mol.nao, mol.nao))
    g_ao, D = a + a.T, np.asarray(mf.make_rdm1())
    with distributed(None):
        apart = (0.0 + exchange_skeleton_tiled(mol.copy(), g_ao, D, OMEGA, 1.0)
                 + xc_grid_skeleton(mol, mf.grids, mf._numint, mf.xc, g_ao, D))
        one = held_skeletons(mf, _held(mf, g_ao, D))
    assert one.shape == apart.shape and np.array_equal(one, apart)
    ntiles = len(exchange_skeleton_tiles(mol))
    windows, lock = [], threading.Lock()
    own = skeleton_tiles.claimed

    def counted(order, comm):
        order = list(order)
        with lock:
            windows.append(order)
        yield from own(order, comm)

    monkeypatch.setattr(skeleton_tiles, 'claimed', counted)

    def rank(comm):
        m = _rank_mf(mf)
        return held_skeletons(m, _held(m, g_ao, D))

    out = run_simulated(rank, size)
    for r, got in enumerate(out):
        assert got.shape == one.shape and np.array_equal(got, one), f'rank {r}'
    # one window per rank, holding every exchange tile and the first tile of
    # every run of the grid pass: the grid's runs are claimed by whoever is
    # free, not dealt t % size
    assert len(windows) == size
    for order in windows:
        passes = {p for p, _ in order}
        assert passes == {0, 1}
        assert sorted(t for p, t in order if p == 0) == list(range(ntiles))
        assert order[:ntiles] == [(0, t) for _, t in order[:ntiles]]


def test_the_one_electron_skeleton_over_atoms(lrc_water, monkeypatch):
    mf = lrc_water
    mol = mf.mol
    rng = np.random.default_rng(9)
    gammas, Ms = [], []
    for _ in range(2):
        a, b = rng.standard_normal((2, mol.nao, mol.nao))
        gammas.append(a + a.T)
        Ms.append(b + b.T)
    serial = one_electron_skeleton(mol, mf, gammas, Ms)
    asked, lock = {}, threading.Lock()
    own = rhf_grad.Gradients.hcore_generator

    def generator(self, m=None):
        hgen = own(self, m)

        def counted(iatm):
            with lock:
                asked.setdefault(threading.current_thread().name, []).append(iatm)
            return hgen(iatm)
        return counted

    monkeypatch.setattr(rhf_grad.Gradients, 'hcore_generator', generator)

    def rank(comm):
        m = _rank_mf(mf)
        # every rank's own last bits: the skeleton is rank 0's densities'
        r = comm.Get_rank()
        mine = [g + r * 1e-13 * np.abs(g).max() for g in gammas]
        return (threading.current_thread().name,
                one_electron_skeleton_split(m.mol, m, mine, Ms, comm=comm))

    out = run_simulated(rank, 3)
    atoms = []
    for r, (name, got) in enumerate(out):
        assert got.shape == serial.shape and np.array_equal(got, serial), r
        assert asked[name] == list(range(r, mol.natm, 3))
        atoms.extend(asked[name])
    assert sorted(atoms) == list(range(mol.natm))


def test_imported_first_src_loads_under_the_repository_path(tmp_path):
    here = os.path.abspath(__file__)
    src = os.path.join(os.path.dirname(os.path.dirname(here)), 'src') + os.sep
    code = ('import importlib.util, sys\n'
            f"spec = importlib.util.spec_from_file_location('first', {here!r})\n"
            'spec.loader.exec_module(importlib.util.module_from_spec(spec))\n'
            "print(sorted({m.__file__ for n, m in list(sys.modules.items())\n"
            "              if n.startswith('src.') and getattr(m, '__file__', None)}))\n")
    out = subprocess.run([sys.executable, '-c', code], cwd=tmp_path,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    files = eval(out.stdout.strip().splitlines()[-1])
    assert files and all(f.startswith(src) for f in files), [
        f for f in files if not f.startswith(src)][:5]
