"""A far start on the dRPA ground state walks E_HF + E_c^dRPA + Omega.

`Run.started_at` builds the chain AT a far start; the manifold over it drives
the excited half itself (`StateManifold`, `surface.driven_chain`), so it is
handed the whole surface. Handed the excited half alone, a composed surface
(`--ground rpa`) lost its ground state and the walk followed the Kohn-Sham
E_0 + Omega instead.

Formaldehyde/cc-pVDZ, `--ground rpa` (numerical Hessian on GH), a start 0.1
Bohr from R0; the walk and the property block are stubbed out:
- the S1 walk from the far start stands on a composed surface, and its energy
  and force at the start equal those of the run whose R0 IS the start (the
  input-geometry route) to 1e-10 Ha and Ha/Bohr;
- its force is the derivative of its energy along one direction (Richardson
  central difference at 1e-3 and 5e-4 Bohr, 1e-7 Ha/Bohr);
- the start's chain record restores the composed surface, and the T1 walk of a
  later launch refreezes it (ground half included) at the S1 minimum;
- without a far start, `Run.rebuilt_at` and the uISC `chain_at` refreeze the
  composed surface R0 froze (ground half included), from R0's reference both
  when `Run.reference` ran in this launch and when a later launch builds it
  again;
- under `--ground dft` the far start's surface is the excited chain itself, as
  before (the dft energies are bit for bit those of the parent commit).

Run: python -m pytest -q tests/test_far_start_drpa_ground.py
"""
from dataclasses import replace

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import BOHR_TO_ANGSTROM
from src.gradients.gwbse.rpa_bse_surface import ComposedSurface
from src.photophysics import stages, uisc
from src.photophysics.declaration import FarStart
from src.photophysics.records import label
from src.properties.optimize import nudge_vector
from tests.photophysics_cases import FORMALDEHYDE, Stop, declaration, run_at_r0

#: E_HF + E_c^dRPA has no analytic Hessian: its runs take the numerical one
RPA = ('--ground', 'rpa', '--hessian', 'numerical', '--hessian-grid', 'GH')
#: Bohr: how far from R0 the start lies
START_MOVE = 0.1


def start_text(mol, coords):
    """`coords` (Bohr) in `mol`'s atom order as an --atom / --far-start text."""
    return '; '.join(f'{mol.atom_pure_symbol(ia)} {c[0]:.12f} {c[1]:.12f} {c[2]:.12f}'
                     for ia, c in enumerate(np.asarray(coords) * BOHR_TO_ANGSTROM))


def walked_surface(run, monkeypatch):
    """The surface `stages.s1_minimum` hands the S1 walk (the walk stubbed)."""
    seen = {}

    def walk(surface, mol, stage=None, hess_init=None, resume=None, **kw):
        seen.update(surface=surface, start=mol)
        info = {'converged': True, 'cycles': 1, 'status': 'ok',
                'opt_grad_max': 0.0, 'energy': 0.0, 'history': [],
                'refreeze': 'measured', 'refreeze_drift_meV': 0.0,
                'refreeze_converged': True}
        return mol, info, 0, surface

    def props(ev, s_key, t_key, n_states, derivatives=True, spin_orbit=True, *,
              numerics):
        return {'coords_bohr': ev.mol.atom_coords(),
                'energy': {label(s_key): float(ev.energy[s_key])}}
    monkeypatch.setattr(run, 'walk', walk)
    monkeypatch.setattr(stages, 'geometry_properties', props)
    monkeypatch.setattr(stages, 'report_properties', lambda *a: None)
    stages.s1_minimum(run)
    return seen['surface'], seen['start']


def far_run(root, ground, start):
    decl = declaration(*ground)
    return run_at_r0(root, declaration(
        *ground, policies=replace(decl.policies, far_start=FarStart(start))))


def test_a_far_start_walks_the_drpa_ground_state(tmp_path, monkeypatch):
    r0_mol = gto.M(atom=FORMALDEHYDE, basis='cc-pvdz', verbose=0)
    r0 = r0_mol.atom_coords()
    text = start_text(r0_mol, r0 + nudge_vector(r0, START_MOVE, seed=11))

    run = far_run(tmp_path / 'far', RPA, text)
    surface, start = walked_surface(run, monkeypatch)
    g, e, _ = surface.total_gradient(start)

    # the run whose R0 is the start: its S1 surface at R0
    plain = run_at_r0(tmp_path / 'plain', declaration(*RPA, '--atom', text))
    assert np.array_equal(plain.mol0.atom_coords(), start.atom_coords())
    surface0, mol0 = walked_surface(plain, monkeypatch)
    g0, e0, _ = surface0.total_gradient(mol0)
    assert abs(e - e0) < 1e-10, (e, e0)
    assert np.abs(np.asarray(g) - np.asarray(g0)).max() < 1e-10

    # the force is the energy's derivative
    x = start.atom_coords()
    d = np.zeros_like(x)
    d[1, 2] = 1.0

    def energy(h):
        m = start.copy()
        m.set_geom_(x + h * d, unit='Bohr')
        return surface.total_gradient(m)[1]

    cd = {h: (energy(h) - energy(-h)) / (2 * h) for h in (1e-3, 5e-4)}
    fd = (4 * cd[5e-4] - cd[1e-3]) / 3
    assert abs(float(np.sum(np.asarray(g) * d)) - fd) < 1e-7, (np.sum(g * d), fd)

    # the start's record restores the composed surface, and a later launch's
    # T1 walk refreezes the whole of it at the S1 minimum
    assert isinstance(run.start_chain(start), ComposedSurface)
    seen = {}

    def refreeze(self, mol, mf=None, qp_floor=None):
        seen.update(surface=self, mol=mol, floor=qp_floor)
        raise Stop
    monkeypatch.setattr(ComposedSurface, 'refreeze', refreeze)
    # a later launch: no T1 start handed over by this launch's S1 stage
    run.first.pop('t1', None)
    with pytest.raises(Stop):
        stages.t1_minimum(run)
    assert isinstance(seen['surface'], ComposedSurface)
    assert np.array_equal(seen['surface'].mol0.atom_coords(), start.atom_coords())


def test_a_far_start_on_the_kohn_sham_ground_state_is_the_chain(tmp_path,
                                                                monkeypatch):
    r0_mol = gto.M(atom=FORMALDEHYDE, basis='cc-pvdz', verbose=0)
    r0 = r0_mol.atom_coords()
    text = start_text(r0_mol, r0 + nudge_vector(r0, START_MOVE, seed=11))
    run = far_run(tmp_path / 'far', ('--ground', 'dft'), text)
    manifold = run.started_at(run.start_molecule())
    assert manifold.chain is manifold.driven
    assert not isinstance(manifold.chain, ComposedSurface)


def test_a_rebuild_from_r0_refreezes_the_drpa_ground_state(tmp_path,
                                                         monkeypatch):
    run = run_at_r0(tmp_path / 'r0', declaration(*RPA))
    r0 = run.mol0.atom_coords()
    target = run.mol0.copy()
    target.set_geom_(r0 + nudge_vector(r0, START_MOVE, seed=11), unit='Bohr')
    seen = []

    def refreeze(self, mol, mf=None, qp_floor=None):
        seen.append((self, mol, qp_floor))
        return self
    monkeypatch.setattr(ComposedSurface, 'refreeze', refreeze)

    # a later launch: nothing frozen yet, R0's chain is built again
    assert run.frozen is None
    run.rebuilt_at(target)
    # this launch: the chain `Run.reference` froze
    run.reference()
    assert isinstance(run.frozen, ComposedSurface)
    run.rebuilt_at(target, qp_floor=[3, 4])
    uisc.chain_at(run, target, {'qp_partition': {'explicit': [3, 4]}})
    assert [floor for _, _, floor in seen] == [None, [3, 4], [3, 4]]
    for surface, mol, _ in seen:
        assert isinstance(surface, ComposedSurface)
        assert np.array_equal(surface.mol0.atom_coords(), r0)
        assert mol is target
    assert seen[1][0] is run.frozen and seen[2][0] is run.frozen
