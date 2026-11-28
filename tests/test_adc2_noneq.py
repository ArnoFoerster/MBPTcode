"""ADC(2) out of solvent equilibrium: the force of G_neq(X | S0), X in the
slow charges of the MP2 ground state's equilibrium loop, whose response to
the nuclei is `MP2State.loop_response` (lambda differences of the loop's
force, `solvation_loop.loop_response_by_difference`).

Water (distorted), cc-pVDZ, DF-RHF on cc-pvdz-jkfit, ADC(2) on cc-pvdz-ri, 1s
frozen, toluene (SMD constants, the default cavity), loops to 1e-10 charge /
1e-12 Ha. Checks:

  1. the analytic force of G_neq of S1 (the 'ss' arm) and of T1 against the
     central difference of G_neq along a fixed direction, to 1e-6 Ha/Bohr, as
     the dRPA ground state's (tests/test_scheme_b_drpa_ground);
  2. the response of S0's loop is part of what that bar sees: its term in the
     force along the direction is above 1e-6 Ha/Bohr.

Run: python -m pytest tests/test_adc2_noneq.py
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import BOHR_TO_ANGSTROM
from src.Base.numerics.numerics import Numerics
from src.environments.reaction_field import ContinuumField
from src.environments.solvent_screening import SolventScreening
from src.gradients.adc.ee_state_model import ADC2State
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.state_models import HFState, MP2State
from tests.adc_common import FD_STEP_SOLVATION, central

ATOMS = [('O', (0.02, -0.01, 0.1173)), ('H', (0.0, 0.7672, -0.4592)),
         ('H', (0.01, -0.7472, -0.4792))]
NUMERICS = Numerics(adc={'conv_tol': 1e-12, 'residual_tol': 1e-11},
                    solvent={'loop_tol_q': 1e-10, 'loop_tol_energy': 1e-12})


def molecule(shift=None):
    coords = np.array([xyz for _, xyz in ATOMS])
    if shift is not None:
        coords = coords + shift * BOHR_TO_ANGSTROM
    return gto.M(atom=[(s, tuple(c)) for (s, _), c in zip(ATOMS, coords)],
                 basis='cc-pvdz', verbose=0)


def make_scf(mol):
    mf = scf.RHF(mol).density_fit('cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle, mf.verbose = 1e-15, 1e-12, 200, 0
    return mf


def toluene(mol):
    return ContinuumField.from_environment(SolventScreening(mol, solvent='toluene'))


def states(kind):
    def build(mol, field):
        mp2 = MP2State(HFState(mol, make_scf), 1, 'cc-pvdz-ri', numerics=NUMERICS)
        return mp2 if kind == 'S0' else ADC2State(mp2, kind, 0, 3, None, follow='index')
    return build


@pytest.mark.parametrize('kind', ('singlet', 'triplet'))
def test_the_force_of_g_neq(kind):
    mol = molecule()
    surf = SolvatedSurface(mol, toluene, states(kind), make_ground=states('S0'),
                           noneq=True, numerics=NUMERICS)
    F = surf.total_gradient(mol)[0]
    assert surf.last['result'].converged and surf.last_ground['result'].converged
    u = np.random.default_rng(29).normal(size=(mol.natm, 3))
    u -= u.mean(axis=0)
    u /= np.linalg.norm(u)
    fd = central(lambda t: surf.total_energy(molecule(t * u)), FD_STEP_SOLVATION)
    an = float(np.sum(F * u))
    assert abs(fd - an) < 1e-6, (kind, an, fd)
    field = surf.last['field'] if 'field' in surf.last else toluene(mol)
    d0 = np.asarray(surf.last_ground['result'].dm_eff, float)
    dx = np.asarray(surf.last['result'].dm_eff, float)
    lam = field.electronic_potential(dx - d0)
    mu = field.charges(lam, 'static') - field.charges(lam, 'fast')
    term = surf.last_ground['state'].loop_response(field.operator(mu)[0], field, NUMERICS)
    assert abs(float(np.sum(term * u))) > 1e-6
