"""`PointCharges.mean_field` runs the ISDF-K exchange guard on the SCF it
converges with the charges attached, the state every later stage uses, and a
collapse there stops the run."""
import numpy as np
import pytest
from pyscf import gto, scf

import src.environments.environment as environment
from src.Base.factorization.isdf_exchange_guard import ISDFExchangeCollapse
from src.Base.numerics.numerics import Numerics
from src.environments.environment import PointCharges

CHARGES = ([[0.0, 0.0, 3.0], [0.0, 0.0, -3.0]], [0.5, -0.5])


@pytest.fixture
def mol():
    return gto.M(atom='H 0 0 0; F 0 0 0.92', basis='sto-3g', verbose=0)


def test_the_charged_scf_is_guarded(monkeypatch, mol):
    seen = []

    def guard(mf, first_dm=None, reference=None):
        seen.append((mf, first_dm))
        return {}

    monkeypatch.setattr(environment, 'guard_exchange', guard)
    mf = PointCharges(*CHARGES).mean_field(
        mol, lambda m: scf.RHF(m).run(), Numerics())
    assert len(seen) == 1
    guarded, first_dm = seen[0]
    assert guarded is mf and mf.converged
    # the start of the charged SCF is the gas density, not the charged one
    assert first_dm is not None and np.ndim(first_dm) == 2
    assert np.abs(first_dm - mf.make_rdm1()).max() > 1e-6


def test_a_collapse_in_the_charged_scf_stops_the_run(monkeypatch, mol):
    def guard(mf, first_dm=None, reference=None):
        raise ISDFExchangeCollapse('collapsed')

    monkeypatch.setattr(environment, 'guard_exchange', guard)
    with pytest.raises(ISDFExchangeCollapse):
        PointCharges(*CHARGES).mean_field(
            mol, lambda m: scf.RHF(m).run(), Numerics())
