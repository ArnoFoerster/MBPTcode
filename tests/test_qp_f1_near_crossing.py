"""F1 where an orbital of another irrep nearly crosses a degenerate pair
(`FrozenConventions.hold_ks_pairs`): s-triazine (D3h), PBE0/cc-pVDZ, the
test ISDF grid, six roots, the quasiparticle Hamiltonian on the window at the
cut in mode B without the switch (F1), the Kohn-Sham pair rule on.

Occupied orbital 13 lies 1.6e-4 Ha below the degenerate pair 14/15. Along the
seeded direction 12 (`directional_difference.direction`) the symmetry breaks
and 13 mixes into the pair; their avoided crossing lies near +1e-3 bohr. Each
orbital matched on its own, 13 kept 0.56 of its slot at +2e-3 bohr and F1
refused (`ConventionsLost`). The three are matched as one unit, as the pair
rule takes them at one energy:

- the lowest singlet and triplet evaluate at +2e-3 bohr;
- the six singlet roots through the crossing (0.5 to 1.5e-3 bohr, five
  points) lie on a quadratic within RESIDUAL_TOL: root 0, roots 1 + 2 (split
  by 1e-7 Ha, so only their sum is smooth) and root 3 left at most 8e-8 Ha
  where measured; a convention switching an orbital between two slots' poles
  is a step of mHa.

Conventions restored from a record written before F1 held these units
(`qp_switched` None, the field unrecorded) only hold them until the next
commit, so such a record resumes with its own matching and force identity;
a record with no units, (), reads as no chain, as under the switch.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import (NUCLEAR_FD_STEP, QP_OFFDIAGONAL_CUT,
                                         QP_KS_BLOCK_SWITCH)
from src.Base.numerics.numerics import numerics_of
from src.gradients.gwbse.conventions import FrozenConventions, Unit
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.properties.nonadiabatic import spectrum_solve
from tests import directional_difference as dd
from tests.isdf_test_grid import g1
from tests.test_coupling_degenerate_pairs_fd import ks, triazine

#: the seeded direction along which 13 mixes into 14/15
DIRECTION = 12
#: Ha: a quadratic's largest residual over the crossing (measured <= 8e-8)
RESIDUAL_TOL = 3e-7
#: units of NUCLEAR_FD_STEP: the points through the avoided crossing
SCAN = (0.5, 0.75, 1.0, 1.25, 1.5)


def f1_chain(spin):
    mol = gto.M(atom=triazine(), basis='cc-pvdz', verbose=0)
    numerics = numerics_of({'nroots': 6, 'auxbasis': 'cc-pvdz-ri',
                            'counts': g1(mol), 'qp_hamiltonian': True,
                            'qp_switch': None,
                            'qp_offdiagonal': QP_OFFDIAGONAL_CUT})
    chain = ExcitedStateChain(mol, ks, spin=spin, state=0, numerics=numerics)
    mol_, mf = chain.mean_field(mol, None)
    chain.follower.forward(mol_, mf)
    return mol, chain


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_f1_evaluates_where_an_orbital_mixes_into_a_degenerate_pair(spin):
    warnings.simplefilter('ignore')
    mol, chain = f1_chain(spin)
    assert chain.qp_ks_block == tuple(QP_KS_BLOCK_SWITCH)
    units = [u.slots for u in chain.conventions.units() if u.kind == 'group']
    assert (13, 14, 15) in units, units
    solve = spectrum_solve(chain)
    u = dd.direction(mol, DIRECTION)
    omega = np.asarray(solve(dd.displaced(mol, u, 2 * NUCLEAR_FD_STEP))[1])
    assert np.all(np.isfinite(omega[:4])), omega
    if spin != 'singlet':
        return
    s = np.array(SCAN) * NUCLEAR_FD_STEP
    w = np.array([np.asarray(solve(dd.displaced(mol, u, x))[1])[:4]
                  for x in s])
    for name, y in (('root 0', w[:, 0]), ('roots 1 + 2', w[:, 1] + w[:, 2]),
                    ('root 3', w[:, 3])):
        residual = y - np.polyval(np.polyfit(s, y, 2), s)
        assert np.abs(residual).max() < RESIDUAL_TOL, (name, residual, y)


class _View:
    """A view at a geometry off the keys whose indices are the slots."""

    def __init__(self, conventions, qp_set, geometry='displaced'):
        self.conventions, self.qp_set = conventions, np.array(qp_set)
        self.perm, self.geometry = None, geometry

    def slot(self, p):
        return int(p)


def test_a_record_without_the_units_resumes_as_written():
    """A record written before F1 kept the units: the hold leaves them unset
    (not recorded, the force identity unchanged), keeps them for the next
    commit, and a record with none, (), matches as no chain."""
    eps = np.array([-0.50, -0.4999, -0.4998, -0.30, 0.10, 0.20])
    old = FrozenConventions.from_record(
        {'nocc': 4, 'commits': 1, 'key_coords': None}, None)
    old.hold_ks_pairs(_View(old, [0, 1, 2, 3, 4]), eps, 0.006)
    assert old.qp_switched is None
    assert 'qp_switched' not in old.to_record()
    assert old._held_switched['displaced'] == ((0, 1, 2),)
    none = FrozenConventions.from_record(
        {'nocc': 4, 'commits': 1, 'key_coords': None, 'qp_switched': ()},
        None)
    none.hold_ks_pairs(_View(none, [0, 1, 2, 3, 4]), eps, 0.006)
    assert none.qp_switched == ()
    assert none._flag_switched_mixed(Unit('group', (0, 1, 2)), None, None) == []
