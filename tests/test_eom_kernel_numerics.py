"""EOMCC keeps the Numerics it was constructed with.

`EOMCC.kernel(numerics=...)` takes that same Numerics, or one equal to it, or
None; another is refused with a `NumericsMismatch` that names the fields that
differ and says to construct the EOMCC with it. A sector (the restricted IP/EA
solvers, the spin-orbital EE one) is built once on the construction Numerics, so
an override at the kernel would leave some of its settings silently behind.

H2/6-31G, one root per sector. The EOMCC of the refusals and of the IP/EA roots
stands on the restricted ground state (no spin-orbital integrals, so no
openfermion); the EE roots need the spin-orbital one and skip without
openfermion.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics, NumericsMismatch
from src.SingleReference.CC.ccsdt.eom.eom import EOMCC
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import RestrictedGroundState

SECTORS = ('ee', 'ip', 'ea')


def tight(reason):
    """The construction Numerics; two calls are two equal objects."""
    return Numerics().derive(reason, ccsdt={'eom_tol': 1e-10, 'sector_residual_tol': 1e-7})


@pytest.fixture(scope='module')
def mf():
    return scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='6-31g', verbose=0)).run(conv_tol=1e-12)


@pytest.fixture(scope='module')
def restricted(mf):
    """On the restricted ground state: the refusals (every sector) and the IP/EA roots."""
    num = tight('the construction numerics')
    return EOMCC(mf, ground_state=RestrictedGroundState.from_mf(mf, num), numerics=num)


@pytest.fixture(scope='module')
def spin_orbital(mf):
    """On the spin-orbital integrals (openfermion): the EE roots."""
    pytest.importorskip('openfermion')
    return EOMCC(mf, numerics=tight('the construction numerics'))


def eom_of(sector, request):
    return request.getfixturevalue('spin_orbital' if sector == 'ee' else 'restricted')


@pytest.mark.parametrize('sector', SECTORS)
def test_other_numerics_at_the_kernel_are_refused(restricted, sector):
    other = Numerics().derive('a looser residual', ccsdt={'eom_tol': 1e-10,
                                                         'sector_residual_tol': 1e-4})
    with pytest.raises(NumericsMismatch, match='ccsdt.sector_residual_tol') as refused:
        restricted.kernel(sector, nroots=1, numerics=other)
    assert 'construct' in str(refused.value)


@pytest.mark.parametrize('sector', SECTORS)
def test_equal_numerics_at_the_kernel_go_on(sector, request):
    """The same object or an equal one: the roots of a kernel without numerics, bit for bit."""
    eom = eom_of(sector, request)
    plain = eom.kernel(sector, nroots=1).omega
    for numerics in (eom.numerics, tight('an equal copy')):
        assert np.array_equal(eom.kernel(sector, nroots=1, numerics=numerics).omega, plain)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
