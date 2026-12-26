"""A singlet walk is not refused for its triplet block.

The photophysics run's manifold holds both spins. On the full BSE the triplet's
A + B can lose positive definiteness where the singlet's holds (A - B is shared,
the bare exchange lowers the triplet's A + B), and the triplet's Casida solve
raised `ImaginaryRoot` out of the singlet task's every evaluation. With
`StateManifold(required_spins=)` a spin outside the required ones whose solve
finds the reference unstable is left out, recorded and flagged
'casida_unstable_other_spin'; the required spin, and any spin a force is
asked of, still refuses. A run of singlet stages alone requires the singlet
alone (`stages.walked_spins`).

H2/cc-pVDZ Hartree-Fock on the G1 grid, the space-time ISDF route; the
triplet's instability is forced by making its solve raise.
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.declaration import Excitation, GroundState, QPStates
from src.Base.numerical_flags import collecting
from src.Base.numerics.numerics import Numerics, numerics_of
from src.SingleReference.LinearResponse.davidson import ImaginaryRoot
from src.gradients.gwbse.state_following import StateFollower
from src.gradients.gwbse.state_manifold import StateManifold
from src.photophysics import stages
from src.properties.excitations import SurfaceSpec, surface_of
from tests.reference_scf import rhf_df_differentiable

S0, S1, T0 = ('singlet', 0), ('singlet', 1), ('triplet', 0)


@pytest.fixture(scope='module')
def h2():
    return gto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz', verbose=0)


@pytest.fixture(scope='module')
def excited(h2):
    spec = SurfaceSpec(GroundState('dft', 'hf'), chi0='space-time',
                       factorization='isdf', qp_states=QPStates('all'),
                       residues='explicit',
                       numerics=numerics_of({'grid_accuracy': 'G1',
                                             'qp_hamiltonian': False,
                                             'qp_switch': None}))
    return surface_of(spec, Excitation('singlet'), h2, rhf_df_differentiable)


def unstable(monkeypatch, spin):
    """`spin`'s Casida solve raises as an unstable reference does."""
    solve = StateFollower.solve_casida

    def raising(self, shared, **kwargs):
        if self.chain.spin == spin:
            raise ImaginaryRoot('forced: (A + B) not positive definite',
                                -1e-2, 1e-1)
        return solve(self, shared, **kwargs)
    monkeypatch.setattr(StateFollower, 'solve_casida', raising)


@pytest.fixture(scope='module')
def stable(h2, excited):
    return StateManifold(excited, states=(S0, S1, T0)).evaluate(h2)


def test_every_spin_required_still_refuses(h2, excited, monkeypatch):
    unstable(monkeypatch, 'triplet')
    with pytest.raises(ImaginaryRoot):
        StateManifold(excited, states=(S0, S1, T0)).evaluate(h2)


def test_a_stable_evaluation_is_unchanged(h2, excited, stable):
    ev = StateManifold(excited, states=(S0, S1, T0),
                       required_spins={'singlet'}).evaluate(h2)
    assert ev.unstable == {}
    for k in (S0, S1, T0):
        assert ev.energy[k] == stable.energy[k]
        assert ev.root[k] == stable.root[k]
    for spin in ('singlet', 'triplet'):
        for a, b in zip(ev.spectrum[spin], stable.spectrum[spin]):
            assert np.array_equal(a, b)


def test_the_singlet_carries_on_without_its_triplet(h2, excited, stable,
                                                    monkeypatch):
    unstable(monkeypatch, 'triplet')
    flags = []
    with collecting(flags), pytest.warns(RuntimeWarning, match='unstable'):
        ev = StateManifold(excited, states=(S0, S1, T0),
                           required_spins={'singlet'}).evaluate(h2)
    assert [f['flag'] for f in flags].count('casida_unstable_other_spin') == 1
    assert set(ev.unstable) == {'triplet'}
    assert 'triplet' not in ev.spectrum and T0 not in ev.energy
    for k in (S0, S1):
        assert ev.energy[k] == stable.energy[k]
    # the record: the singlet's energies and dipoles, nothing with a triplet
    props = stages.geometry_properties(ev, S0, T0, 2, derivatives=True,
                                       numerics=Numerics())
    assert set(props['energy']) == {stages.label(S0), stages.label(S1)}
    assert props['socme'] is None and props['nac'] is None
    assert set(props['unstable_spins']) == {'triplet'}
    stages.report_properties('test', props)


def test_a_force_on_the_unstable_spin_refuses(h2, excited, monkeypatch):
    unstable(monkeypatch, 'triplet')
    with pytest.raises(ImaginaryRoot):
        StateManifold(excited, states=(S0, T0),
                      required_spins={'singlet'}).evaluate(h2, gradients=(T0,))


def test_the_walked_spin_still_refuses(h2, excited, monkeypatch):
    unstable(monkeypatch, 'singlet')
    with pytest.raises(ImaginaryRoot):
        StateManifold(excited, states=(S0, T0),
                      required_spins={'singlet'}).evaluate(h2)


def test_singlet_stages_require_the_singlet_alone():
    assert stages.walked_spins(('s0', 'vert', 's1')) == {'singlet'}
    assert stages.walked_spins(('s0', 'vert')) == {'singlet'}
    assert stages.walked_spins(('s0', 'vert', 's1', 't1')) is None
    assert stages.walked_spins(('s0', 'vert', 's1', 'rate')) is None
