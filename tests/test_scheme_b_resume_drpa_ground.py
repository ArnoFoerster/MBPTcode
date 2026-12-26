"""A scheme-B surface on the dRPA ground state restored from a walk's record is
the surface the walk stood on (formaldehyde cc-pVDZ in toluene, scheme-b-eq,
TDA, G1 factors on 900 points, `--ground rpa`).

An excited state stands on two frozen chains, its own and the dRPA ground
chain built beside it in the same call; S0's surface is its ground chain; and
S0's own models, whose loop gives start charges where the cavity has a site the
carried charges do not stand on, freeze one more. The record keeps all three
(`SolvatedSurface.to_record`). Without them an excited state's ground chain is
built where the walk resumes: refused on an ISDF-K mean field, whose frames are
frozen at the walk's reference, and another surface without a word on a
density-fitted one. S0's chain has to come back as its ground chain, or the
surface refuses the model as one of another surface.

  * the surface is evaluated at a first geometry and at a second one; its
    record, written to disk and read back there, restores in a new run a
    surface that gives at a third geometry the energy and force of the one
    never stopped, on chains with its points: S0, and S1 on either mean
    field; S1 after a rebuild at the second geometry, with one carried charge
    dropped so that S0's loop runs at the third;
  * a record without the ground chains (written before records kept them)
    restores the same surface, each chain built again at its reference and
    named by the flag 'ground_chain_not_recorded' (S0's own on a
    density-fitted mean field is built where it is needed, and only its start
    charges are read here);
  * the energy such a record's surface gives where the walk stood is compared
    with the recorded one, and a difference above the bar is flagged.

Run: python -m pytest -q tests/test_scheme_b_resume_drpa_ground.py
"""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from src.Base.geometry.geometry import displaced
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import RESUMED_ENERGY_TOL
from src.Base.step_failed import StepFailed
from src.Base.pyscf.scf_convergence import WarmStart
from src.Base.utils.record_io import read_record, write_record
from src.photophysics.stages import Run
from tests.photophysics_cases import FORMALDEHYDE_B, run_of, scf_route

RPA = (*FORMALDEHYDE_B, '--ground', 'rpa', '--hessian', 'numerical',
       '--hessian-grid', 'G3')
#: Ha and Ha/Bohr: the bars of a surface restored from its record
#: (tests/test_scheme_b_resume_restores_surface.py)
DG, DGRAD = 1e-10, 1e-8
#: The same where S0's models start their charges from another chain: two
#: loops converged from different start charges
DG_START, DGRAD_START = 1e-7, 1e-6
#: Bohr: the step between two geometries, along random directions
STEP = 0.02
NOT_RECORDED, MOVED = 'ground_chain_not_recorded', 'resumed_energy_moved'


def same_chain(a, b):
    """Two chains frozen at one geometry on the same points."""
    return (np.array_equal(a.mol0.atom_coords(), b.mol0.atom_coords())
            and len(a.factorization.pts_local) == len(b.factorization.pts_local)
            and all(np.array_equal(p, q) for p, q in zip(
                a.factorization.pts_local, b.factorization.pts_local))
            and np.abs(np.asarray(a.mf0.mo_energy)
                       - np.asarray(b.mf0.mo_energy)).max() < 1e-8)


@pytest.mark.parametrize('kind, rebuilt, scf', [
    ('S0', False, 'isdf'), ('singlet', False, 'isdf'),
    ('singlet', True, 'isdf'), ('singlet', True, 'df')])
def test_a_restored_surface_is_the_one_the_walk_stood_on(tmp_path, kind,
                                                         rebuilt, scf):
    def run(name):
        return run_of(tmp_path / name, *RPA, *scf_route(scf, 900))
    walk = run('walk')
    rng = np.random.default_rng(11)
    first = walk.mol_in
    second = displaced(first, STEP * rng.standard_normal((first.natm, 3)))
    third = displaced(second, STEP * rng.standard_normal((first.natm, 3)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        surface = walk.loop_surface(kind, first, 'walk')
        surface.total_gradient(first)
        surface.commit(first)
        if rebuilt:
            surface = surface.refreeze(second)
        e_second = surface.total_gradient(second)[1]
        surface.commit(second)
        if rebuilt:
            surface._q, surface._q_keys = surface._q[:-1], surface._q_keys[:-1]
        write_record(tmp_path / 'record.json', surface.to_record())
        g, e, _ = surface.total_gradient(third)

        # the energy where the walk stood is asked of an older record alone
        records = {'kept': (read_record(tmp_path / 'record.json'), ())}
        if kind != 'S0':
            records['older'] = ({
                k: v for k, v in read_record(tmp_path / 'record.json').items()
                if k not in ('ground_half', 'ground_surface')}, (e_second,))
        for name, (record, energy) in records.items():
            flags = []
            with collecting(flags):
                back = run(name).scheme_b_restored(
                    's0' if kind == 'S0' else 's1', record, second, 'resume',
                    *energy)
                g_back, e_back, _ = back.total_gradient(third)
            dg, dgrad = ((DG_START, DGRAD_START)
                         if scf == 'df' and name == 'older' else (DG, DGRAD))
            assert abs(e_back - e) <= dg, (name, e_back, e)
            miss = float(np.abs(np.asarray(g_back) - np.asarray(g)).max())
            assert miss <= dgrad, (name, miss)
            assert MOVED not in [f['flag'] for f in flags], name
            built = [f['message'] for f in flags if f['flag'] == NOT_RECORDED]
            assert any("the state's" in m for m in built) == (name == 'older')
            assert name == 'older' or not built
            chains = ['_surface_key', '_ground_half']
            if rebuilt:
                assert any("S0's" in m for m in built) == (name == 'older')
                assert back._ground_key is not None
                if scf == 'isdf' or name == 'kept':
                    chains.append('_ground_key')
            for held in chains:
                mine, theirs = getattr(back, held), getattr(surface, held)
                assert (mine is None) == (theirs is None), (name, held)
                assert mine is None or same_chain(mine, theirs), (name, held)
            # what it writes next is again a whole record
            again = back.to_record()
            assert (again.get('ground_half') is None) == (kind == 'S0'), name
            if kind != 'S0' and name == 'kept':
                assert again['ground_surface'] is not None


@pytest.mark.parametrize('shift, flagged', [
    (0.1 * RESUMED_ENERGY_TOL, False), (-3.0 * RESUMED_ENERGY_TOL, True),
    (float('nan'), True), (None, True)])
def test_a_moved_energy_is_named(shift, flagged):
    """The comparison alone, on a stand-in surface; None: one that does
    not evaluate, which ends no walk. The SCF guess the comparison leaves is
    not the walk's: an empty holder is empty after it."""
    built, guess = [], WarmStart()

    def total_energy(_at):
        guess.dm = np.eye(2)
        if shift is None:
            raise StepFailed('refused')
        return -1.0 + shift

    def loop_surface(*_):
        built.append(SimpleNamespace(total_energy=total_energy))
        built[-1].restore = lambda _record, me=built[-1]: me
        return built[-1]
    run = SimpleNamespace(declaration=SimpleNamespace(ground='rpa'),
                          loop_surface=loop_surface, warm_start=guess)
    run.compare_resumed = lambda *a: Run.compare_resumed(run, *a)
    flags = []
    with warnings.catch_warnings(), collecting(flags):
        warnings.simplefilter('ignore')
        got = Run.scheme_b_restored(run, 's1', {}, None, 'resume', -1.0)
        kept = Run.scheme_b_restored(run, 's1', {'ground_half': {}}, None,
                                     'resume', -1.0)
        ground = Run.scheme_b_restored(run, 's0', {}, None, 'resume', -1.0)
    assert (MOVED in [f['flag'] for f in flags]) == flagged
    assert guess.dm is None
    # the walk goes on on a surface not evaluated yet: the second one built;
    # a record with its chain, and S0's, are not evaluated for this
    assert got is built[1]
    assert kept is built[2] and ground is built[3] and len(built) == 4
