"""An ADC(2) walk stopped after an accepted step resumes as the uninterrupted
walk, and an ADC(2) force record names each flag once.

Water (bent), STO-3G, DF-RHF on cc-pvdz-jkfit, ADC(2) singlet root 0 followed
by overlap (nroots 2, 1s frozen), the Cartesian trust-region walk with the
convergence thresholds ten times looser, the BLAS pools at one thread so two
uninterrupted walks repeat their bits:

  * the walk's checkpoint keeps the surface's record, which now exists for a
    model without a frozen chain: the loop's carried charges, the followed
    root and the roots' fold start, each with the nuclei it stands on;
  * a walk killed after two accepted steps and resumed from the state on disk
    ends at the uninterrupted walk's geometry and energy to the bit, in the
    gas phase and in toluene (a loop started from the charges it carried, not
    from the default start);
  * a record written by an older surface (the frames as a bare array triple)
    is read as the same frames, and a record's frames are the
    `FrozenFrames.to_record` of the captured ones.
  * every flag of `ADC2State.force` is in its record once.

Run: python -m pytest -q tests/test_adc2_surface_resume.py
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.factorization.isdf_jk import FrozenFrames
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import GEOM_OPT_CONV
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel import threads
from src.Base.utils.record_io import read_record, write_record
from src.environments.reaction_field import ContinuumField, NoMedium
from src.environments.solvent_screening import SolventScreening
from src.gradients import solvated_surface
from src.gradients.adc import ee_state_model
from src.gradients.adc.ee_state_model import ADC2State
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.state_models import HFState, MP2State
from src.properties.optimize import relax, restored_surface, surface_identity

LOOSE = {k: 10.0 * v for k, v in GEOM_OPT_CONV.items()}
KILLED_AFTER = 2
NUMERICS = Numerics(adc={'conv_tol': 1e-10, 'residual_tol': 1e-9},
                    solvent={'loop_tol_q': 1e-8, 'loop_tol_energy': 1e-10})


@pytest.fixture(autouse=True)
def one_thread():
    if threads.threadpool_limits is None:
        yield
        return
    with threads.threadpool_limits(limits=1):
        yield


class Killed(Exception):
    pass


def bent_water():
    return gto.M(atom='O 0 0 0.15; H 0 0.85 -0.45; H 0 -0.70 -0.50',
                 basis='sto-3g', verbose=0)


def make_scf(mol):
    mf = scf.RHF(mol).density_fit('cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle, mf.verbose = 1e-12, 1e-9, 100, 0
    return mf


def adc2_state(mol):
    mp2 = MP2State(HFState(mol, make_scf), 1, 'cc-pvdz-ri', numerics=NUMERICS)
    return ADC2State(mp2, 'singlet', 0, 2, None, follow='overlap')


def toluene(mol):
    return ContinuumField.from_environment(SolventScreening(mol, solvent='toluene'))


def surface(mol, make_field):
    return SolvatedSurface(mol, make_field, lambda m, field: adc2_state(m),
                           label='ADC(2) S1', numerics=NUMERICS)


def kept(directory, kill_after=None):
    paths = []

    def checkpoint(state):
        path = directory / f'{len(paths)}.json'
        write_record(path, state)
        paths.append(path)
        if kill_after is not None and len(paths) >= kill_after:
            raise Killed
    directory.mkdir()
    return checkpoint, paths


def walk(surf, mol, **kw):
    return relax(surf, mol, engine='cartesian', refreeze=0, conv=LOOSE,
                 verbose=False, **kw)


@pytest.mark.parametrize('make_field', (NoMedium, toluene), ids=('gas', 'toluene'))
def test_a_killed_adc2_walk_resumes_bitwise(tmp_path, make_field):
    mol = bent_water()
    every, states = kept(tmp_path / 'whole')
    mol_ref, info_ref = walk(surface(mol, make_field), mol, checkpoint=every)
    assert info_ref['converged'] and len(states) > KILLED_AFTER + 1
    killed, written = kept(tmp_path / 'killed', KILLED_AFTER + 1)
    with pytest.raises(Killed):
        walk(surface(mol, make_field), mol, checkpoint=killed)
    state = read_record(written[-1])
    held = state['surface']
    assert held is not None and held['chain'] is None
    assert held['follow']['y_follow'] is not None
    assert held['follow']['fold_start'] is not None
    assert (held['loop']['q'].size > 0) == (make_field is toluene)
    mol_again, info = walk(surface(mol, make_field), mol, resume=state)
    assert info['resume']['evaluations_reused'] == len(state['history'])
    assert np.array_equal(mol_again.atom_coords(), mol_ref.atom_coords())
    assert info['energy'] == info_ref['energy']
    assert info['cycles'] == info_ref['cycles']


def test_a_record_is_refused_on_an_evaluated_surface():
    mol = bent_water()
    surf = surface(mol, NoMedium)
    surf.total_gradient(mol)
    record = surf.to_record()
    assert record is not None
    with pytest.raises(ValueError, match='before its first evaluation'):
        surf.restore(record)


def test_a_checkpoint_of_another_declaration_is_refused():
    """The record of a root-0 surface goes into a root-1 surface only to be
    refused at its first evaluation, as for a rebuilt chain."""
    mol = bent_water()
    first = surface(mol, NoMedium)
    first.total_gradient(mol)
    record = first.to_record()
    assert record['model_identity']

    def other_root(m, field):
        mp2 = MP2State(HFState(m, make_scf), 1, 'cc-pvdz-ri', numerics=NUMERICS)
        return ADC2State(mp2, 'singlet', 1, 2, None, follow='overlap')
    other = SolvatedSurface(mol, NoMedium, other_root, label='ADC(2) S2',
                            numerics=NUMERICS)
    same = restored_surface(surface(mol, NoMedium), record)
    same.total_gradient(mol)
    taken = restored_surface(other, record)
    with pytest.raises(RuntimeError, match='force identity differs'):
        taken.total_gradient(mol)
    # a record of another class goes the old way, through its class
    with pytest.raises(Exception):
        restored_surface(surface(mol, NoMedium), dict(record, **{'class': 'src.x:Y'}))


def test_the_checkpoints_force_identity_is_compared_on_the_restore_route(
        monkeypatch):
    """A surface that takes its record in itself is held to the identity the
    checkpoint stamped, as a surface rebuilt from its record is (the identity
    stubbed here: a chain-carrying surface's is the same comparison)."""
    mol = bent_water()
    first = surface(mol, NoMedium)
    first.total_gradient(mol)
    record = first.to_record()
    monkeypatch.setattr(SolvatedSurface, 'identity', lambda self: {'k': 'one'})
    stamped = surface_identity(first)
    assert stamped is not None
    assert restored_surface(surface(mol, NoMedium), record, stamped)
    monkeypatch.setattr(SolvatedSurface, 'identity', lambda self: {'k': 'two'})
    with pytest.raises(RuntimeError, match='force identity differs'):
        restored_surface(surface(mol, NoMedium), record, stamped)


def test_a_surface_that_carried_nothing_writes_no_record():
    assert surface(bent_water(), NoMedium).to_record() is None


def test_frames_go_through_the_frozen_frames_record():
    reference = np.array([[0.0, 0.0, 0.3], [0.0, 1.6, -0.85], [0.0, -1.3, -0.95]])
    held = FrozenFrames.__new__(FrozenFrames)
    from src.Base.geometry.body_frame import BodyFrame
    held.reference, held.frames = reference, np.eye(3)[None].repeat(2, 0)
    held.body, held.selection = BodyFrame(reference), None
    out = solvated_surface._frozen_frames(held.to_record())
    assert np.array_equal(out.frames, held.frames)
    # the older form: the arrays, the selection a bare pair
    old = {'reference': reference, 'frames': held.frames,
           'selection': ([np.ones((2, 3))], np.zeros(2, int))}
    again = solvated_surface._frozen_frames(old)
    assert np.array_equal(again.frames, held.frames)
    assert np.array_equal(again.selection[1], old['selection'][1])


def test_each_flag_of_an_adc2_force_is_in_its_record_once(monkeypatch):
    mol = bent_water()
    model = adc2_state(mol)
    h = np.zeros((mol.nao, mol.nao))
    model(h, 0.0)

    def forced(*args, **kw):
        flags = []
        flag('zvector_short', 'the Z-vector stopped short', RuntimeWarning,
             into=flags)
        flag('root_low_weight', 'the root overlaps little', RuntimeWarning,
             into=flags)
        return (np.zeros((mol.natm, 3)),
                dict(dm_eff=np.zeros((mol.nao, mol.nao)), lr=[], flags=flags,
                     index=None))
    monkeypatch.setattr(ee_state_model, 'adc2_force', forced)
    _, info = model.force(h, 0.0)
    names = [f['flag'] for f in info['flags']]
    assert names.count('zvector_short') == 1
    assert names.count('root_low_weight') == 1
