"""A saddle check starts from a store walked without it, and walks nothing again.

The S1 walk's own records (`stages.S1_WALK_RECORDS`: the converged walk, its
progress and trajectory, the far start's chain) are stamped without the saddle
check, which only reads the walk's minimum; the s1 record, which the check
makes, is stamped with it. A launch with `--saddle-check 1` on a store seeded
from a run with `--saddle-check 0` sets the seed's s1 record and
every stage built on it aside (`stages.rechecked`), takes up the seed's walk
and checks its minimum. A walk record written before the walk's stamp dropped
the check (its stamp holds `saddle_check`) reads the same
(`record_compat.saddle_check_dropped`). The walk gate's gas-phase production
surface (formaldehyde/cc-pVDZ); everything after the saddle check's entry is
stubbed out.

Run: python -m pytest -q tests/test_seeded_saddle_check.py
"""
import numpy as np
import pytest

from src.Base.geometry.geometry import molecule_at
from src.gradients.gwbse.surface_factory import reference_mean_field
from src.photophysics import stages, walks
from src.photophysics.stages import S1_WALK_RECORDS
from src.photophysics.store import StoreRefused
from src.properties.optimize import nudge_vector, surface_record
from tests.photophysics_cases import Stop, declaration, refusing, run_at_r0

#: Bohr: how far from R0 the stand-in minimum lies.
MOVE = 0.02


def stage_run(root, check):
    """A Run of the S1 stage with `--saddle-check <check>` on the store in
    `root`, R0 at the input geometry."""
    decl = declaration('--saddle-check', str(check), '--relaxed-solvation',
                       'nonequilibrium', qp_states='admitted')
    return run_at_r0(root, decl)


def seeded(root, *, old_stamp=False):
    """The seed's store in `root`: a run without the saddle check that walked
    S1 (its walked record and its s1 record) and went on to T1 and the rates;
    with `old_stamp`, the walked record stamped as before the walk's stamp
    dropped the check. Returns (the seed's run, its minimum)."""
    seed = stage_run(root, 0)
    mol0 = seed.mol0
    mf0 = reference_mean_field(mol0, seed.factory,
                               seed.relaxed_spec.environment,
                               seed.declaration.numerics)
    surface = seed.excited_at(seed.relaxed_spec, mol0, mf0)
    minimum = molecule_at(mol0, mol0.atom_coords()
                          + nudge_vector(mol0.atom_coords(), MOVE))
    e = surface.total_energy(minimum)
    info = {'converged': True, 'cycles': 3, 'energy': e, 'omega': None,
            'history': [{'cycle': 0, 'e': e}], 'refreeze': 'measured',
            'refreeze_drift_meV': 0.0, 'refreeze_converged': True,
            'hessian': np.eye(3 * minimum.natm), 'status': 'ok',
            'opt_grad_max': 0.0}
    seed.write_walked('s1', minimum, info, 0, surface)
    if old_stamp:
        held = seed.store.held('s1_walked')
        seed.store.write('s1_walked', held['record'], seed.stamp('s1'))
        assert 'saddle_check' in seed.store.held('s1_walked')['stamp']
    seed.write('s1_progress', {'state': None})
    for name in ('s1', 't1', 't1_walked', 'rate'):
        seed.write(name, {'numerical_flags': {}, 'saddle_check': None,
                          'coords_bohr': minimum.atom_coords()})
    return seed, minimum


@pytest.mark.parametrize('old_stamp', [False, True])
def test_a_saddle_check_starts_from_a_walk_seeded_without_it(
        tmp_path, monkeypatch, old_stamp):
    _, minimum = seeded(tmp_path, old_stamp=old_stamp)
    run = stage_run(tmp_path, 1)
    # the seed's s1 record is another declaration's: read alone it refuses
    with pytest.raises(StoreRefused, match=r"differs in \['saddle_check'\]"):
        run.read('s1')
    # the walk is this declaration's
    assert run.read('s1_walked')['root'] == 0

    monkeypatch.setattr(stages, 'ground_minimum', lambda run_: {})
    monkeypatch.setattr(stages, 'describe_run', lambda *a: None)
    monkeypatch.setattr(stages.Run, 'refuse_early',
                        lambda self, stages=None: None)
    monkeypatch.setattr(stages.Run, 'walk',
                        refusing('the seeded walk was walked again'))
    monkeypatch.setattr(stages.Run, 'reference',
                        refusing('the seeded stage evaluated R0'))
    seen = {}

    def saddle_check(final, mol, walk, verbose=False, cache_dir=None):
        seen.update(mol=mol)
        raise Stop
    monkeypatch.setattr(walks, 'saddle_check', saddle_check)
    with pytest.raises(Stop):
        stages.run_tadf(run.declaration, run.store, max_memory=4000,
                        stages=('s0', 's1', 't1', 'rate'))
    # the check stood at the seed's minimum
    assert np.array_equal(seen['mol'].atom_coords(), minimum.atom_coords())
    # the seed's records made with another check are set aside, its walk stays
    for name in ('s1', 't1', 't1_walked', 'rate'):
        assert not run.store.has(name), name
    for name in ('s1_walked', 's1_progress'):
        assert run.store.has(name), name
    aside = list((run.store.dir / 'saddle_check').iterdir())
    assert len(aside) == 1 and aside[0].name.startswith('s1-')
    assert (aside[0] / 's1.json').exists()


def test_a_stage_of_this_check_and_another_declaration_stay(tmp_path):
    seeded(tmp_path)
    # the seed's own declaration: nothing set aside
    assert stages.rechecked(stage_run(tmp_path, 0), stages.STAGE_ORDER) == {}
    assert stages.rechecked(stage_run(tmp_path, 1), ('s0',)) == {}
    # a stage differing in more than the check is refused as before
    other = run_at_r0(tmp_path, declaration(
        '--saddle-check', '1', '--relaxed-solvation', 'nonequilibrium',
        '--nudge', '0.05', qp_states='admitted'))
    assert other.stamp('s1')['nudge_bohr'] != stage_run(
        tmp_path, 1).stamp('s1')['nudge_bohr']
    assert stages.rechecked(other, stages.STAGE_ORDER) == {}
    with pytest.raises(StoreRefused):
        stages.walk_again(other, stages.STAGE_ORDER)


def test_the_walk_records_carry_no_saddle_check(tmp_path):
    run = stage_run(tmp_path, 1)
    assert run.stamp('s1')['saddle_check'] == 1
    for name in S1_WALK_RECORDS:
        assert 'saddle_check' not in run.stamp(name), name
    for name in ('s1_escape_walked', 's1_escape_progress', 't1_walked'):
        assert 'saddle_check' in run.stamp(name), name
    assert ({k: v for k, v in run.stamp('s1').items() if k != 'saddle_check'}
            == run.stamp('s1_walked'))
