"""A Hessian stopped in the middle resumes and returns the uninterrupted one.

WHAT BREAKS IF THIS FAILS. pyscf's analytic Hessian is one call that takes
more than a day for an emitter of a thousand orbitals; a job that hit its
walltime inside it kept nothing and started again. `checkpointed_hessian`
keeps its parts, and the run's analytic S0 Hessian uses it. Gates:

  * a Hessian stopped after each of its parts in turn and relaunched equals
    the uninterrupted one bit for bit (one thread), in the gas phase and in a
    continuum, with the CPHF solve cut into several blocks, and computes no
    part twice;
  * a block-wise CPHF solve agrees with pyscf's own call on Hartree-Fock;
  * with a functional, where pyscf's solve of all directions at once stops
    short, the corrected solve gives the same Hessian whether the atoms are
    solved together or one at a time, and it is the one finite differences of
    the gradient give;
  * a part of another Hessian is refused;
  * the run's analytic Hessian resumes, and `ground_modes` removes its parts
    once the record holds the Hessian;
  * a CPHF solve that runs out of cycles is corrected with more of them,
    or flagged, on a computed and on a resumed block;
  * the numerical Hessian on a mean field keeps its displaced forces, and
    with them how their SCFs ended.

Water and formaldehyde, density-fitted PBE0 (the agreement with pyscf on
density-fitted Hartree-Fock).
"""
import functools
import os
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.hessian import rhf as rhf_hessian

from src.Base.numerical_flags import collecting
from src.Base.numerics import constants
from src.Base.pyscf.scf_convergence import (SCFHistory, kept_in,
                                            report_scf_outcome)
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.mpi_grid import mpi_map
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients import df_hessian_checkpoint as ckpt
from src.gradients.mean_field_surface import MeanFieldSurface
from src.photophysics import stages
from src.properties import hessian
from tests.photophysics_cases import Stop, declaration, run_at_r0

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
#: mean_field, partial, h1, cphf_plan and one cphf block per atom of water
WATER_PARTS = 4 + 3
RUN_TO_RUN = 1e-7    # Ha/Bohr^2, between Hessians on two SCFs of one molecule


def water(medium):
    mf = dft.RKS(gto.M(atom=WATER, basis='cc-pvdz', verbose=0), xc='pbe0')
    mf = mf.density_fit()
    if medium:
        mf = mf.PCM()
        mf.with_solvent.method, mf.with_solvent.eps = 'IEF-PCM', 2.38
    mf.conv_tol = 1e-11
    mf.kernel()
    return mf


def stop_after(monkeypatch, parts):
    """The process dies as it would write part number `parts` + 1."""
    written = []
    replace = os.replace

    def dying(src, dst):
        if len(written) == parts:
            raise Stop
        written.append(os.path.basename(dst))
        replace(src, dst)
    # the module's own `os`: the run's store writes through `os.replace` too
    monkeypatch.setattr(ckpt, 'os', SimpleNamespace(replace=dying))
    return written


@pytest.mark.parametrize('medium', [False, True], ids=['gas', 'pcm'])
def test_a_stopped_hessian_resumes_bit_for_bit(tmp_path, monkeypatch, medium):
    monkeypatch.setattr(constants, 'HESSIAN_CPHF_BLOCK_ATOMS', 1)
    mf = water(medium)
    whole = ckpt.checkpointed_hessian(mf, tmp_path / 'whole', 'water')
    assert len(list((tmp_path / 'whole').glob('*.npz'))) == WATER_PARTS
    # stopped after 1, then 2, ... parts, each relaunch going one further
    target = tmp_path / 'cut'
    done = []
    for _ in range(WATER_PARTS - 1):   # the last relaunch writes the last part
        with monkeypatch.context() as patch:
            written = stop_after(patch, 1)
            with pytest.raises(Stop):
                ckpt.checkpointed_hessian(water(medium), target, 'water')
        assert len(written) == 1 and written[0] not in done
        done += written
    resumed = ckpt.checkpointed_hessian(water(medium), target, 'water')
    assert np.array_equal(resumed, whole)


def test_the_block_wise_solve_agrees_with_pyscfs(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, 'HESSIAN_CPHF_BLOCK_ATOMS', 1)
    mf = scf.RHF(gto.M(atom=WATER, basis='cc-pvdz', verbose=0)).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    cut = ckpt.checkpointed_hessian(mf, tmp_path, 'water')
    np.testing.assert_allclose(cut, mf.Hessian().kernel(), rtol=0, atol=1e-6)


def test_the_cphf_solve_does_not_depend_on_the_blocks(tmp_path, monkeypatch):
    mf = water(False)
    together = ckpt.checkpointed_hessian(mf, tmp_path / 'all', 'water')
    monkeypatch.setattr(constants, 'HESSIAN_CPHF_BLOCK_ATOMS', 1)
    apart = ckpt.checkpointed_hessian(mf, tmp_path / 'one', 'water')
    np.testing.assert_allclose(together, apart, rtol=0, atol=2e-6)
    # one column by central differences of the analytic gradient (0.002 Bohr);
    # the bar is the grid and auxiliary-basis response the analytic Hessian
    # leaves out
    def gradient(shift):
        moved = mf.mol.atom_coords()
        moved[1, 1] += shift
        g = dft.RKS(mf.mol.set_geom_(moved, unit='Bohr', inplace=False),
                    xc='pbe0').density_fit()
        g.conv_tol = 1e-11
        g.kernel()
        force = g.Gradients()
        force.auxbasis_response, force.grid_response = True, True
        return force.kernel()
    column = (gradient(2e-3) - gradient(-2e-3)) / 4e-3
    np.testing.assert_allclose(together[:, 1, :, 1], column, rtol=0, atol=1e-4)


def test_a_part_of_another_hessian_is_refused(tmp_path, monkeypatch):
    mf = water(False)
    with monkeypatch.context() as patch:
        stop_after(patch, 2)
        with pytest.raises(Stop):
            ckpt.checkpointed_hessian(mf, tmp_path, 'water')
    with pytest.raises(ckpt.ForeignHessianCheckpoint):
        ckpt.checkpointed_hessian(mf, tmp_path, 'another functional')


@pytest.mark.parametrize('environment', ['gas', 'toluene'])
def test_the_runs_analytic_hessian_resumes(tmp_path, monkeypatch, environment):
    scheme = () if environment == 'gas' else ('--solvent-scheme', 'scheme-a')

    def run(where):
        return run_at_r0(tmp_path / where, declaration(
            '--environment', environment, *scheme, '--scf', 'df'))
    whole = run('whole').analytic_df_hessian()
    with monkeypatch.context() as patch:
        written = stop_after(patch, 3)
        with pytest.raises(Stop):
            run('cut').analytic_df_hessian()
    assert written == ['mean_field.npz', 'partial.npz', 'h1.npz']
    relaunched = run('cut')
    # two runs, each on an SCF of its own: threaded sums leave their densities,
    # and so the Hessians, equal to about 1e-9 only (the resume itself is bit
    # for bit on one SCF, `test_a_stopped_hessian_resumes_bit_for_bit`)
    np.testing.assert_allclose(relaunched.analytic_df_hessian(), whole,
                               rtol=0, atol=RUN_TO_RUN)
    assert (relaunched.store.dir / stages.ANALYTIC_HESSIAN_PARTS).is_dir()
    record = stages.ground_modes(relaunched)
    np.testing.assert_allclose(record['hess'], whole, rtol=0, atol=RUN_TO_RUN)
    assert not (relaunched.store.dir / stages.ANALYTIC_HESSIAN_PARTS).exists()


def names(flags):
    return [entry['flag'] for entry in flags]


def test_a_solve_out_of_cycles_is_corrected(tmp_path, monkeypatch):
    """pyscf's Krylov solver raises when its cycles run out."""
    mf = water(False)
    whole = ckpt.checkpointed_hessian(mf, tmp_path / 'whole', 'water')
    monkeypatch.setattr(rhf_hessian.HessianBase, 'max_cycle', 3)
    flags = []
    with collecting(flags):
        cut = ckpt.checkpointed_hessian(mf, tmp_path / 'cut', 'water')
    miss = np.abs(cut - whole).max()
    print(f'\nthree cycles: off by {miss:.1e} Ha/Bohr^2')
    # the second attempt has the cycles to span water's 95 rotations
    assert miss < 1e-5 and 'hessian_cphf_unconverged' not in names(flags)


def test_corrections_out_of_cycles_keep_the_solution(tmp_path, monkeypatch):
    def out_of_cycles(*args, **kwargs):
        raise RuntimeError('Krylov solver failed to converge.')
    mf = water(False)
    whole = ckpt.checkpointed_hessian(mf, tmp_path / 'whole', 'water')
    # the corrections' solver alone: pyscf's solve_mo1 holds its own `cphf`
    monkeypatch.setattr(ckpt, 'cphf', SimpleNamespace(solve=out_of_cycles))
    flags = []
    with collecting(flags):
        hess = ckpt.checkpointed_hessian(mf, tmp_path / 'cut', 'water')
    assert 'hessian_cphf_unconverged' in names(flags)
    # pyscf's own solution, short of the bar and no worse
    assert np.abs(hess - whole).max() < 1e-2


def test_an_unconverged_block_is_flagged_computed_and_resumed(tmp_path,
                                                              monkeypatch):
    # no correction, and a bar no solution meets
    monkeypatch.setattr(constants, 'HESSIAN_CPHF_CORRECTIONS', 0)
    monkeypatch.setattr(constants, 'HESSIAN_CPHF_RESIDUAL', 1e-16)
    mf = water(False)
    results = []
    for _ in range(2):      # the second call reads every part back
        flags = []
        with collecting(flags), pytest.warns(ckpt.CPHFUnconverged):
            results.append(ckpt.checkpointed_hessian(mf, tmp_path, 'water'))
        assert names(flags) == ['hessian_cphf_unconverged']
    np.testing.assert_allclose(results[0], results[1], rtol=0, atol=1e-10)


def fitted_run(where, warm_starts=(), **scf):
    """A water run whose displaced SCFs are density-fitted, on `scf`; each
    warm start handed to their factory is appended to `warm_starts`."""
    run = run_at_r0(where, declaration(
        '--system', 'water', '--atom', WATER, '--hessian', 'numerical',
        '--hessian-grid', 'G3', qp_states='admitted'))
    build = run.mean_field_factory

    def fitted(numerics, warm_start=None, **kwargs):
        if isinstance(warm_starts, list):
            warm_starts.append(warm_start)
        return build(numerics.derive(
            'density-fitted displaced forces',
            scf=dict({'route': 'df', 'grid_level': None}, **scf)),
            warm_start=warm_start, **kwargs)
    run.mean_field_factory = fitted
    return run


def stopped_after(monkeypatch, forces, launch):
    """`launch()`, dying as it would compute force number `forces` + 1."""
    force, calls = hessian.gradient_at, []

    def dying(*args, **kwargs):
        if len(calls) == forces:
            raise Stop
        calls.append(1)
        return force(*args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(hessian, 'gradient_at', dying)
        with pytest.raises(Stop):
            launch()


def test_the_mean_field_numerical_hessian_resumes(tmp_path, monkeypatch):
    warm_starts = []
    whole = stages.ground_modes(fitted_run(tmp_path / 'whole', warm_starts))
    stopped_after(monkeypatch, 6, lambda: stages.ground_modes(
        fitted_run(tmp_path / 'cut', warm_starts)))
    resumed = stages.ground_modes(fitted_run(tmp_path / 'cut', warm_starts))
    assert resumed['info']['forces_reused'] == 6
    # bit for bit on one thread; the bar leaves room for threaded sums
    np.testing.assert_allclose(resumed['hess'], whole['hess'], rtol=0,
                               atol=1e-6)
    # a force must not depend on the forces computed before it
    assert warm_starts == [None] * 3


@pytest.mark.filterwarnings('ignore')
def test_a_resumed_hessian_counts_the_scfs_of_its_kept_forces(tmp_path,
                                                              monkeypatch):
    """Displaced SCFs that stop after two cycles, some of them in the launch
    before."""
    def launch(where):
        return stages.flag_scfs(fitted_run(tmp_path / where, max_cycle=2),
                                'hess', stages.ground_modes)
    whole = launch('whole')['numerical_flags']['scf_not_converged']
    assert whole >= 18
    stopped_after(monkeypatch, 6, lambda: launch('cut'))
    assert launch('cut')['numerical_flags']['scf_not_converged'] == whole


def short_scfs(histories):
    """A factory of density-fitted SCFs that stop after two cycles, their
    histories appended to `histories`."""
    def build(at):
        mf = scf.RHF(at).density_fit()
        histories.append(SCFHistory())
        histories[-1].attach(mf)
        mf.max_cycle = 2
        mf.kernel()
        report_scf_outcome(mf, histories[-1])
        return mf
    return build


@pytest.mark.filterwarnings('ignore')
def test_ranks_count_every_displaced_scf_however_often_stopped(tmp_path):
    """Two ranks, half of the displaced forces each: rank 0, which writes the
    record, counts the SCFs of all of them and the reference's, in one go,
    with some forces read back and with all."""
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)

    def count(comm):
        histories = []
        with kept_in(histories):
            hessian.numerical_hessian(
                mol, short_scfs(histories),
                map_fn=functools.partial(mpi_map, comm=comm),
                cache_dir=tmp_path, identity={'class': 'RHF', 'xc': None})
        return sum(h.not_converged for h in histories)

    whole = run_simulated(count, 2)[0]
    for path in sorted(tmp_path.glob('*.npz'))[::3]:
        path.unlink()
    partly, reused = (run_simulated(count, 2)[0] for _ in range(2))
    print(f'\nunconverged: {whole} in one go, {partly} partly read back, '
          f'{reused} all read back')
    assert whole == partly == reused >= 6 * mol.natm + 1


@pytest.mark.filterwarnings('ignore')
def test_a_surface_hessian_counts_the_scfs_of_its_kept_forces(tmp_path):
    """The Hessian of a surface, as a saddle check takes it, all of its
    forces read back in the second launch."""
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    for reused in (0, 6 * mol.natm):
        histories, info = [], {}
        surface = MeanFieldSurface(mol, short_scfs(histories),
                                   numerics=Numerics())
        with kept_in(histories):
            hessian.surface_hessian(surface, mol, cache_dir=tmp_path,
                                    info=info)
        assert info['forces_reused'] == reused
        assert sum(h.not_converged for h in histories) >= 6 * mol.natm
