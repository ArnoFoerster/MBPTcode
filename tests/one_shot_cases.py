"""Water in a continuum, as the tests of the one-shot state-specific scheme
(`gradients.gwbse.one_shot_solvation`) set it up: the molecule, the mean field
and the Numerics of tests/test_gwbse_solvation_loop.py (cc-pVDZ, Hartree-Fock,
the diagonal quasiparticle scheme, the dense full BSE), on the separable
factors or on the density-fitted one."""
from src.gradients.gwbse.df_excited_state import DFExcitedStateChain
from src.gradients.gwbse.one_shot_solvation import one_shot
from src.gradients.gwbse.state_model import GWBSEState
from src.environments.reaction_field import ContinuumField
from tests.test_gwbse_solvation_loop import (ground_of, make_scf, numerics,
                                             screening)


def continuum(mol, eps_static=None, eps_inf=None):
    """The medium of `screening`: toluene where no constant is given."""
    return ContinuumField.from_environment(screening(mol, eps_static, eps_inf))


def density_fitted(chi0):
    """The chain builder of a state on the density-fitted factor."""
    def build(mol, mf, spin, state, bse_tda, environment, **kw):
        return DFExcitedStateChain(mol, None, spin=spin, state=state,
                                   bse_tda=bse_tda, environment=environment,
                                   mf=mf, numerics=numerics(mol), chi0=chi0)
    return build


def excited(mol, field, spin, build_chain=None, num=None, lr=True, **kw):
    """The lowest root of `spin`, a singlet with its linear-response term
    unless `lr` is False."""
    env = field.transition_environment() if spin == 'singlet' and lr else None
    return GWBSEState(mol, make_scf, spin, 0, lr_environment=env,
                      numerics=numerics(mol) if num is None else num,
                      build_chain=build_chain, **kw)


def evaluated(state, field, **kw):
    """`one_shot` of `state` in `field` on its own reference."""
    return one_shot(ground_of(state), state, field, **kw)
