"""The off-diagonal quasiparticle window's force at the size it is meant for:
water and formaldehyde, aug-cc-pVDZ, LRC-wPBEh, BSE in the Tamm-Dancoff
approximation, the window at the default broadening over an explicit
quasiparticle set: the orbitals the pole model admits (about one gap around
the frontier), with the window's energy between the set's farthest orbital
from mid-gap and the nearest one outside it, so the window is the set. In the
gas phase and in toluene (PCM), with the groups of the quasiparticle
Hamiltonian off and on.

The set is explicit, not 'all': with every orbital corrected, the core and
far virtual roots on the explicit route step the surface by up to 1e-5 Ha
within 1e-4 Bohr, with or without the window.

The lowest singlet's and triplet's analytic force against central
differences of the same surface. These are the molecules on which coupling
the window moves the lowest singlet by about 0.3 eV over the diagonal roots,
the first-order effect the option exists for.

The full window (FULL_WINDOW, 2 Ha) reaches past the set: its orbitals there
enter at their scissored energies on poles fitted to their own contractions,
and the far ones sit within the broadening of a pole of that model, so the
energy curves more; its force is taken against the Richardson difference of
the steps h and 2h. Groups on, as production runs it. So is the default
window (QP_OFFDIAGONAL_CUT, 20 eV), which also reaches past the set and
leaves the orbitals beyond it uncoupled.
"""
import warnings

import pytest
from pyscf import dft, gto

from src.Base.numerics.constants import (QP_OFFDIAGONAL_CUT,
                                         SCF_DIFFERENTIABLE_CONV_TOL,
                                         SCF_DIFFERENTIABLE_GRAD_TOL)
from src.Base.numerics.numerics import Numerics
from src.environments.solvent_screening import SolventScreening
from src.gradients.gwbse.excited_state import ExcitedStateChain
from tests.isdf_test_grid import g1_numerics
from tests.test_qp_hamiltonian import displaced

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
#: formaldehyde with C 0.1 Bohr out of plane, so no force vanishes by symmetry
FORMALDEHYDE = 'O 0 0 1.205; C 0.053 0 0; H 0 0.943 -0.587; H 0 -0.943 -0.587'
BASIS = 'aug-cc-pvdz'
#: the quasiparticle set, and the window's energy (Ha), per molecule
QP_SET = {'water': list(range(2, 16)), 'formaldehyde': list(range(4, 22))}
WINDOW = {'water': 0.64, 'formaldehyde': 0.527}
XC_GRID = 4
#: (atom, axis) per molecule
COORDINATES = {'water': ((0, 2), (1, 1)), 'formaldehyde': ((1, 0), (0, 2))}
#: Bohr, and the force/energy agreement asked (Ha/Bohr)
FD_STEP = 1e-4
FD_TOL = 1e-7
#: Ha: the window of the full self-energy, every orbital within it coupled
FULL_WINDOW = 2.0


def chain(name, environment, grouped, spin, window):
    mol = gto.M(atom={'water': WATER, 'formaldehyde': FORMALDEHYDE}[name],
                basis=BASIS, verbose=0)
    numerics = Numerics(qp={'window': QP_SET[name], 'residue_route': 'sop',
                            'hamiltonian': grouped, 'offdiagonal': window,
                            'switch': None},
                        bse={'solver': 'dense'})
    return ExcitedStateChain(
        mol, lrc_wpbeh, mf=lrc_wpbeh(mol), spin=spin, bse_tda=True,
        environment=(SolventScreening(mol, solvent='toluene') if environment
                     else None),
        numerics=g1_numerics(mol, numerics))


def lrc_wpbeh(mol):
    mf = dft.RKS(mol, xc='lrc-wpbeh').density_fit(auxbasis=BASIS + '-jkfit')
    mf.grids.level = XC_GRID
    mf.conv_tol = SCF_DIFFERENTIABLE_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
@pytest.mark.parametrize('grouped', [False, True], ids=['lone', 'groups'])
@pytest.mark.parametrize('environment', [False, True], ids=['gas', 'toluene'])
@pytest.mark.parametrize('name', ['water', 'formaldehyde'])
def test_the_window_force_is_the_derivative(name, environment, grouped, spin):
    warnings.simplefilter('ignore')
    ch = chain(name, environment, grouped, spin, WINDOW[name])
    mol = ch.mol0
    grad = ch.excitation_gradient()[0]
    window = ch.shared_forward(ch.mol0, ch.mf0).qp_h.window
    assert window is not None and list(window.members) == QP_SET[name]
    for atom, axis in COORDINATES[name]:
        fd = (ch.excitation(displaced(mol, atom, axis, FD_STEP))
              - ch.excitation(displaced(mol, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
@pytest.mark.parametrize('environment', [False, True], ids=['gas', 'toluene'])
@pytest.mark.parametrize('name', ['water', 'formaldehyde'])
def test_the_full_window_force_is_the_derivative(name, environment, spin):
    warnings.simplefilter('ignore')
    ch = chain(name, environment, True, spin, FULL_WINDOW)
    mol = ch.mol0
    grad = ch.excitation_gradient()[0]
    record = ch.conventions.qp_offdiagonal_record
    assert record['scissored'] and set(record['members']) > set(QP_SET[name])
    for atom, axis in COORDINATES[name]:
        e = {s: ch.excitation(displaced(mol, atom, axis, s * FD_STEP))
             for s in (-2, -1, 1, 2)}
        fd_h = (e[1] - e[-1]) / (2 * FD_STEP)
        fd_2h = (e[2] - e[-2]) / (4 * FD_STEP)
        fd = (4 * fd_h - fd_2h) / 3
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
@pytest.mark.parametrize('environment', [False, True], ids=['gas', 'toluene'])
@pytest.mark.parametrize('name', ['water', 'formaldehyde'])
def test_the_cut_window_force_is_the_derivative(name, environment, spin):
    """The default window (`offdiagonal=True`: QP_OFFDIAGONAL_CUT, 20 eV),
    which reaches past the set and leaves the farther orbitals out."""
    warnings.simplefilter('ignore')
    ch = chain(name, environment, True, spin, True)
    mol = ch.mol0
    grad = ch.excitation_gradient()[0]
    record = ch.conventions.qp_offdiagonal_record
    assert record['window_Ha'] == QP_OFFDIAGONAL_CUT
    assert record['scissored'] and record['left_out'] > 0
    for atom, axis in COORDINATES[name]:
        e = {s: ch.excitation(displaced(mol, atom, axis, s * FD_STEP))
             for s in (-2, -1, 1, 2)}
        fd_h = (e[1] - e[-1]) / (2 * FD_STEP)
        fd_2h = (e[2] - e[-2]) / (4 * FD_STEP)
        fd = (4 * fd_h - fd_2h) / 3
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])
