"""The drivers on a method's state models, `photophysics.method_stages` and
`photophysics.solvated`, go on with a walk that was stopped: the geometries
evaluated after a relaunch are those the whole walk evaluated.

Both hand `relax` the walk state their progress record holds
(`walks.resumed`). The optimizer then has the Hessian and the trust radius it
had, and the surface the charges, the followed root and the SCF frames it
carried. A relaunch that started a new walk at the last accepted geometry
would begin on the guessed Hessian and the first trust radius.

Water, Hartree-Fock in toluene, through each driver's walk, in both engines,
stopped after each of several accepted steps; one ADC(2) T1 walk of
formaldehyde in the gas phase, which follows its root by overlap. The first
geometry after the relaunch rests on the stored points alone and is the whole
walk's to 1e-10 Bohr; the later ones agree to the convergence of the SCFs and
the loops. A walk that ran out of steps has a new budget when it is taken up.

Run: python -m pytest -q tests/test_walk_drivers_resume.py
"""
import warnings

import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.state_models import HFState
from src.photophysics import solvated
from src.photophysics.store import Store
from src.photophysics.walks import resumed
from src.properties import optimize as walks
from src.properties.optimize import derived_walk
from tests.test_method_stages import mol as formaldehyde
from tests.test_method_stages import new_run, plugin
from tests.test_solvation_refusals import (_args, make_scf_loop, molecule,
                                           toluene)

#: water off its minimum in all three distances
START = [('O', (0, 0, 0)), ('H', (0, 0.86, 0.66)), ('H', (0.05, -0.70, 0.62))]
#: Bohr: the first geometry after a relaunch, and the later ones
FIRST, LATER = 1e-10, 1e-5
ENGINES = pytest.mark.parametrize('engine', ['cartesian', 'geometric'])


class Stopped(Exception):
    """The job's time limit, after an accepted step was stored."""


def surface(mol, numerics):
    return SolvatedSurface(mol, toluene, lambda m, f: HFState(m, make_scf_loop),
                           numerics=numerics)


def method_walk(store, start):
    """The stages' walk of S0, on the Hartree-Fock surface."""
    run = new_run(store.dir)
    run.mol0 = start
    run.store, run.surface = store, lambda kind, mol: surface(
        mol, run.plugin.loop_numerics(run.n_states))
    return run.walk('s0', 'S0', start, 0.0)[:2]


def solvated_walk(store, start):
    """The solvated driver's walk of S0, on the Hartree-Fock surface."""
    args = _args(store.dir, saddle_check=False)
    solvated._check_args(args, None)
    return solvated._minimum(args, surface(start, Numerics()), start, 0.0,
                             'S0', progress=(store, 'solvent_S0_progress'))


def triplet_walk(store, start):
    """The stages' ADC(2) walk of T1, nudged, its root followed by overlap."""
    run = new_run(store.dir, plugin(track='overlap'))
    run.store = store
    return run.walk('t1', 'triplet', start, 0.02)[:2]


def walked(monkeypatch, drive, store, start, stop=None):
    """(geometries evaluated, geometry reached, the walk's record) of
    `drive`, stopped (record None) once `stop` accepted steps are stored."""
    at, stored = [], []
    evaluate, write = walks.walk_evaluate, store.write

    def seen(s, m, *a, **kw):
        at.append(np.array(m.atom_coords()))
        return evaluate(s, m, *a, **kw)

    def writing(name, *a, **kw):
        write(name, *a, **kw)
        if name.endswith('_progress'):
            stored.append(name)
            if len(stored) == stop:
                raise Stopped
    with monkeypatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        patch.setattr(walks, 'walk_evaluate', seen)
        patch.setattr(store, 'write', writing)
        try:
            mol, out = drive(store, start)
        except Stopped:
            return at, None, None
    return at, mol.atom_coords(), out


def goes_on(monkeypatch, tmp_path, drive, start, stops):
    """Stop `drive` after each of `stops` stored states, relaunch it, and hold
    it against the walk in one launch."""
    def store(name):
        (tmp_path / name).mkdir()
        return Store.at(tmp_path / name)
    whole, minimum, out = walked(monkeypatch, drive, store('whole'), start)
    assert out['converged'] and 'resume' not in out
    for stop in stops:
        held = store(f'stop{stop}')
        before, _, none = walked(monkeypatch, drive, held, start, stop)
        assert none is None and len(before) < len(whole)
        after, reached, out = walked(monkeypatch, drive, held, start)
        assert len(before) + len(after) == len(whole)
        rest = whole[len(before):]
        assert np.abs(after[0] - rest[0]).max() < FIRST
        assert max(np.abs(a - b).max() for a, b in zip(after, rest)) < LATER
        assert np.abs(reached - minimum).max() < LATER
        assert out['converged']
        # the Cartesian walk enters an evaluation in its history a step later
        assert out['resume']['evaluations_reused'] == len(before) - (
            out['optimizer'] == 'internal')


@ENGINES
@pytest.mark.parametrize('drive', [method_walk, solvated_walk])
def test_a_stopped_walk_goes_on_where_it_stood(monkeypatch, tmp_path, drive,
                                               engine):
    if engine == 'geometric':
        pytest.importorskip('geometric')
    monkeypatch.setattr(walks, 'HAVE_GEOMETRIC', engine == 'geometric')
    goes_on(monkeypatch, tmp_path, drive, molecule(START), (2, 4))


def test_a_stopped_triplet_walk_keeps_its_root(monkeypatch, tmp_path):
    goes_on(monkeypatch, tmp_path, triplet_walk, formaldehyde(), (3,))


@pytest.mark.parametrize('drive', [method_walk, solvated_walk])
def test_a_state_without_the_run_is_read(monkeypatch, tmp_path, drive):
    """A geomeTRIC state written before the points of its run were kept: the
    walk goes on from its last accepted geometry, evaluating it no second
    time, and its record says that geomeTRIC started anew."""
    pytest.importorskip('geometric')
    start, store = molecule(START), Store.at(tmp_path)
    before = walked(monkeypatch, drive, store, start, 3)[0]
    name, = {n.split('.')[0] for n in store.names()
             if n.split('.')[0].endswith('_progress')}
    held = store.held(name)
    held['record']['state'].pop('run')
    store.write(name, held['record'], {
        k: v for k, v in held['stamp'].items() if k != 'identity'})
    after, _, out = walked(monkeypatch, drive, store, start)
    assert out['converged'] and out['resume']['geometric_restarted']
    assert out['resume']['evaluations_reused'] == len(before)
    assert np.abs(after[0] - before[-1]).max() > 1e-4


def test_a_walk_goes_on_in_its_own_engine(monkeypatch, tmp_path):
    """A Cartesian walk relaunched where geomeTRIC has become importable stays
    Cartesian; a geomeTRIC walk where it no longer is refuses by name."""
    monkeypatch.setattr(walks, 'HAVE_GEOMETRIC', False)
    start, store = molecule(START), Store.at(tmp_path)
    walked(monkeypatch, method_walk, store, start, 3)
    monkeypatch.setattr(walks, 'HAVE_GEOMETRIC', True)
    out = walked(monkeypatch, method_walk, store, start)[2]
    assert out['optimizer'] == 'internal' and out['converged']
    with pytest.raises(ImportError, match='stored walk'):
        monkeypatch.setattr(walks, 'HAVE_GEOMETRIC', False)
        walks.relax(None, start, resume={'engine': 'geometric'})


@ENGINES
def test_a_walk_out_of_steps_goes_on(engine):
    """Two steps a launch: every launch takes more of them, down to the
    minimum."""
    if engine == 'geometric':
        pytest.importorskip('geometric')
    start, states, lengths = molecule(START), [], []
    for launch in range(20):
        s = surface(start, Numerics())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mol, info = walks.relax(
                s, start, engine=engine, checkpoint=states.append,
                numerics=derived_walk(s, 'a short launch', max_cycle=2),
                **{'nudge': 0, **resumed(states[-1] if states else None)})
        lengths.append(len(info['history']))
        if info['converged']:
            break
    assert info['converged'] and launch
    assert all(b > a for a, b in zip(lengths, lengths[1:]))
