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
  * the numerical Hessian on a mean field keeps its displaced forces.

Water and formaldehyde, density-fitted PBE0 (the agreement with pyscf on
density-fitted Hartree-Fock).
"""
import os
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics import constants
from src.gradients import df_hessian_checkpoint as ckpt
from src.photophysics import stages
from tests.photophysics_cases import Stop, declaration, run_at_r0

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
#: mean_field, partial, h1, cphf_plan and one cphf block per atom of water
WATER_PARTS = 4 + 3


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
    assert np.array_equal(relaunched.analytic_df_hessian(), whole)
    assert (relaunched.store.dir / stages.ANALYTIC_HESSIAN_PARTS).is_dir()
    record = stages.ground_modes(relaunched)
    assert np.array_equal(record['hess'], whole)
    assert not (relaunched.store.dir / stages.ANALYTIC_HESSIAN_PARTS).exists()


def test_the_mean_field_numerical_hessian_keeps_its_forces(tmp_path,
                                                           monkeypatch):
    run = run_at_r0(tmp_path, declaration(
        '--hessian', 'numerical', '--hessian-grid', 'G3',
        qp_states='admitted'))
    seen = {}

    def hessian(mol, factory, **kw):
        seen.update(kw)
        n = mol.natm
        return np.eye(3 * n).reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
    monkeypatch.setattr(stages, 'numerical_hessian', hessian)
    stages.ground_modes(run)
    assert seen['cache_dir'] == run.store.path('hess_forces')
    assert seen['identity'] == {'stamp': run.stamp_hash('hess')}
