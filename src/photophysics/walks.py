"""What every walk of the photophysics drivers does around `relax`: its
progress kept in a `Store` after every accepted step, a relaunch that goes on
with the walk where it stood, and the saddle check at its minimum. The stages
(`stages.Run.walk`, `Run.saddle_checked`), the stages on a method plug-in
(`method_stages.MethodRun.walk`) and the solvated driver
(`solvated._minimum`) take these.

    walk_progress     the walk state a progress record holds for a walk from
                      this start, or None; another stamp refuses
                      (`Store.read`), another start is walked again; a record
                      written on another device (`Base.utils.device`) is
                      resumed only where it holds nothing in an orbital
                      gauge (`device_resume_check`)
    resumed           `relax`'s keywords that go on with the walk of such a
                      state, on its Hessian and trust radius and on the
                      surface it stood on
    resume_record     what a record says of a walk that was taken up
    restart_from      a new walk from a walk state's last accepted geometry,
                      on its optimizer Hessian, not nudged, recorded as
                      `restarted_from`
    checked_minimum   the saddle check on the surface the walk ended on, its
                      Hessian's forces on the surface's untied twin, and the
                      flags of its verdict
"""
import numpy as np

from src.photophysics.records import log
from src.photophysics.store import StoreRefused
from src.properties.excitations import (relaxation_flags, saddle_check,
                                        saddle_verdict)


def walk_progress(store, name, stamp, start, device='cpu'):
    """The walk state the progress record `name` of `store` holds for a walk
    from `start` under `stamp`, or None where there is none. Another stamp
    refuses the run (`Store.read`); a walk from another start is walked
    again and its progress overwritten. A record written on another device
    than `device` (the run's numerics.layout.device; a record that names
    none was written on the host) passes `device_resume_check` or refuses
    the run; the state it returns then names that device under
    'resumed_from_device'."""
    if not store.has(name):
        return None
    held = store.read(name, stamp)
    if not np.array_equal(held['start_bohr'], start.atom_coords()):
        log(f'WARNING {name} is a walk from another start; walking again '
            f'from this one')
        return None
    state = held['state']
    was = held.get('device', 'cpu')
    if was != device:
        device_resume_check(state, was, device, store.path(name))
        log(f'WARNING {name} was walked on the {was}; this run goes on on the '
            f'{device} from its last accepted geometry')
        state = dict(state, resumed_from_device=was)
    return state


def device_resume_check(state, was, device, where):
    """Refuse (StoreRefused) the resume on `device` of a walk state written
    on the device `was` unless the per-space orbital gauge check passes. A
    state that holds no orbitals (a geometry, an optimizer Hessian and the
    walk's history, as an ADC(2) walk's) has nothing in a gauge and passes;
    one whose surface record holds a mean field's orbitals, which another
    device's arithmetic can rotate within a degenerate space or flip in sign,
    is refused, since this run has no orbitals of its own at that geometry
    to compare them with before its first evaluation."""
    if _holds_orbitals(state.get('surface')):
        raise StoreRefused(
            f'{where} was walked on the {was} and holds the orbitals of its surface, '
            f'whose gauge this run on the {device} cannot check: resume it on the '
            f'{was}, or start the walk again from its start')


def _holds_orbitals(tree):
    """Whether a record tree holds orbital coefficients anywhere."""
    if isinstance(tree, dict):
        return 'mo_coeff' in tree or any(_holds_orbitals(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return any(_holds_orbitals(v) for v in tree)
    return False


def progress_writer(store, name, stamp, start, device='cpu'):
    """`checkpoint(state)` for `relax`: the walk state after every accepted
    step written as the progress record `name`, with the walk's start and the
    device it is walked on (the run's numerics.layout.device)."""
    start_bohr = np.array(start.atom_coords(), float)

    def checkpoint(state):
        store.write(name, {'start_bohr': start_bohr, 'state': state,
                           'device': device}, stamp)
    return checkpoint


def resumed(state):
    """The keywords with which `relax` goes on with the walk `state`
    (`walk_progress`) was written in, none where it is None. It takes the
    steps the walk would have taken had it not been stopped: on the optimizer
    Hessian and trust radius it had, on the surface its record restores, and
    not nudged; its budget of steps is a new one. A geomeTRIC state older than the points of its run goes on
    from its last accepted geometry as a new geomeTRIC run
    (`optimize_geometric`)."""
    return {} if state is None else {'resume': state, 'nudge': 0}


def resume_record(state, info):
    """The 'resume' entry of a walk's record: the walker's own
    (`info['resume']`: its pass, the length of the history it took over,
    whether geomeTRIC had to start a new run), G where the walk was taken up, and the
    device it was walked on before where that is another one."""
    out = dict(info.get('resume') or {}, G=float(state['energy']))
    if 'resumed_from_device' in state:
        out['device'] = state['resumed_from_device']
    return out


def restart_from(state, molecule_at):
    """(molecule, optimizer Hessian or None, restarted_from) of a new walk
    from the last accepted geometry of the walk state `state`;
    `molecule_at(coords)` is the run's molecule at coords (Bohr). The new
    walk is not nudged, and the record's `restarted_from` names the pass,
    the accepted steps and G where it restarted."""
    restarted = {'walk_pass': int(state['pass']),
                 'accepted_steps': len(state['history']),
                 'G': float(state['energy'])}
    hessian = state.get('hessian')
    return (molecule_at(np.asarray(state['coords'], float)),
            None if hessian is None else np.asarray(hessian, float),
            restarted)


def trajectory_entry(state, geometry_hash, step):
    """One accepted step of a walk for its trajectory record
    ('<stage>_trajectory'): `step` (its index among its pass's accepted
    steps, 0 the pass's start), the pass, the evaluations so far (the
    walk's history, rejected trial steps included), the `geometry_hash` of
    its nuclei, its coordinates (Bohr), E and |g|max."""
    coords = np.asarray(state['coords'], float).reshape(-1, 3)
    gradient = state.get('gradient')
    return {'step': int(step),
            'pass': int(state.get('pass', 0)),
            'evaluations': len(state.get('history') or []),
            'geometry_hash': str(geometry_hash),
            'coords_bohr': coords,
            'energy': float(state['energy']),
            'gmax': (None if gradient is None
                     else float(np.abs(np.asarray(gradient, float)).max()))}


def trajectory_step(path, geometry_hash):
    """The trajectory entry of the record `path`'s walk ('<stage>_trajectory'
    beside its '<stage>_progress') whose geometry hash begins with
    `geometry_hash` (at least 12 characters, as warnings print it); refused
    (ValueError) where none or several match, or the store keeps no
    trajectory."""
    import pathlib
    from src.Base.utils.record_io import read_record
    path = pathlib.Path(path)
    stage = path.name.split('_progress')[0]
    traj = path.with_name(f'{stage}_trajectory.json')
    key = str(geometry_hash)
    if len(key) < 12:
        raise ValueError(f'geometry hash {key!r}: give at least 12 characters')
    if not traj.exists():
        raise ValueError(f'{traj}: no trajectory record beside {path.name} '
                         '(written before walks kept one)')
    held = read_record(traj)
    entries = held.get('record', held)['steps']
    found = [e for e in entries if str(e['geometry_hash']).startswith(key)]
    if len({e['geometry_hash'] for e in found}) != 1:
        raise ValueError(f'{traj}: {len(found)} steps match geometry {key!r}')
    return found[-1]


def read_restart(path, geometry_hash=None):
    """(stage, walk state, digest) of another store's progress record `path`
    ('<stage>_progress.json'): read as it is, with no stamp check (it comes
    from another commit or surface); `digest` the `record_hash` of the
    geometry and optimizer Hessian it holds, which a walk restarted from it
    carries. With `geometry_hash`, the state of that recorded step of the
    walk instead (`trajectory_step`): its coordinates, step, pass and E, its
    optimizer Hessian only where it is the record's latest state (an older
    step keeps none). Refused (ValueError) where it is no walk state."""
    import pathlib
    from src.Base.utils.record_io import read_record, record_hash
    path = pathlib.Path(path)
    stage = path.name.split('_progress')[0]
    if not path.name.endswith('_progress.json') or not stage:
        raise ValueError(f'{path}: a restart reads a <stage>_progress.json record')
    held = read_record(path)
    body = held.get('record', held)
    state = body.get('state') if isinstance(body, dict) else None
    if not isinstance(state, dict) or 'coords' not in state:
        raise ValueError(f'{path}: holds no walk state with a geometry')
    if geometry_hash is not None:
        step = trajectory_step(path, geometry_hash)
        latest = np.allclose(np.asarray(step['coords_bohr'], float).ravel(),
                             np.asarray(state['coords'], float).ravel())
        state = {'coords': np.asarray(step['coords_bohr'], float),
                 'hessian': state.get('hessian') if latest else None,
                 'pass': int(step['pass']), 'energy': float(step['energy']),
                 'history': [None] * int(step['evaluations']),
                 'geometry_hash': step['geometry_hash']}
    hessian = state.get('hessian')
    digest = record_hash({
        'coords': np.asarray(state['coords'], float).tolist(),
        'hessian': None if hessian is None else np.asarray(hessian, float).tolist()})
    return stage, state, digest


def restart_provenance(path):
    """{'record', 'store', 'stage', 'commit', 'accepted_steps', 'walk_pass',
    'atoms'} of another store's progress record `path`: where a walk
    restarted from it comes from (the record's own provenance and stamp,
    None where it keeps none), stated in the restarted walk's record."""
    import pathlib
    from src.Base.utils.record_io import read_record
    path = pathlib.Path(path).resolve()
    held = read_record(path)
    body = held.get('record', held)
    state = body['state']
    provenance = held.get('provenance') or {}
    system = (held.get('stamp') or {}).get('system')
    return {'record': str(path), 'store': str(path.parent),
            'stage': path.name.split('_progress')[0],
            'commit': provenance.get('commit'),
            'accepted_steps': len(state.get('history') or []),
            'walk_pass': int(state.get('pass', 0)),
            'atoms': None if not system else list(system)[1]}


def refuse_foreign_molecule(path, atom_string, natm):
    """Refuse (ValueError) a restart record whose geometry has another
    atom count than the run's molecule (`natm`), or whose stamp names
    another element order than `atom_string` (the run's pyscf atom string)."""
    _, state, _ = read_restart(path)
    coords = np.asarray(state['coords'], float).reshape(-1, 3)
    if len(coords) != int(natm):
        raise ValueError(f'{path}: a walk of {len(coords)} atoms; this run '
                         f'has {natm}')
    theirs = restart_provenance(path)['atoms']
    if theirs is not None and _elements(theirs) != _elements(atom_string):
        raise ValueError(f'{path}: atoms {_elements(theirs)} in that order; '
                         f'this run has {_elements(atom_string)}')


def _elements(atom_string):
    """The element symbols of a pyscf atom string, in order."""
    parts = [p.strip() for p in str(atom_string).replace('\n', ';').split(';')]
    return [p.split()[0].rstrip('0123456789').capitalize() for p in parts if p]


def checked_minimum(surface, mol, walk, stage, **check):
    """(minimum, the escape walk's info or None, the check's record, its
    flags) of the saddle check (`excitations.saddle_check`, `check` its
    keywords) at the walk's minimum `mol` on `surface`, the surface the
    walk ended on. The Hessian's forces are taken on the surface's untied
    twin where it has one (`SolvatedSurface.untied`: every loop to its
    tolerances). The flags are the check's verdict (`saddle_verdict`) and,
    after an escape, the escape walk's own (`relaxation_flags` of
    '<stage> escape'), each warned about."""
    untied = getattr(surface, 'untied', None)
    moved, again, record = saddle_check(
        surface if untied is None else untied(), mol, walk, **check)
    flags = saddle_verdict(stage, record)
    if again is not None:
        flags = dict(relaxation_flags(f'{stage} escape', again), **flags)
    return moved, again, record, flags
