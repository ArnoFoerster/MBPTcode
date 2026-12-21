"""A CC2 root finish that runs past the lowest doubles pole (cc2.model.CC2._root) is dropped and flagged.

In CC2 walks (cyanogen and diacetylene Sigma_u, acetylene and diacetylene Delta_u,
ozone 3A2), a finish started on a found root, or on a model root overlapping one above 0.5, was deflated
(folded_davidson.closest_root) onto a far Ritz root. Re-expanded about that w past the lowest doubles pole
2 min D1, the Taylor model diverged until (wc - w)^n overflowed and numpy eig raised on NaN. Here the first
deflated finish of water/6-31G is sent past the pole the same way. The roots come back finite, three of the four
lowest of the run without the runaway, and the finish is flagged.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto, lib, scf

from src.Base.numerical_flags import collecting
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3.space import EESpace

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
# two exact solves of the same root agree to their residual tolerance
TOL = 1e-8


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    return c.T @ mf.get_hcore() @ c, b, mf.mo_energy, no


def _roots(water, runaway, n=3):
    d = EESpace(*water, 'singlet')
    CC2(d).ground()
    if runaway:
        real, sent = d.model_root, []

        def model_root(images, wc, x0, diag, avoid, *a, **k):
            # the first deflated finish lands on a Ritz root far above every CC2 root
            if avoid and not sent:
                sent.append(wc)
                return 1.5 * (2.0 * float(d.d1.min())), x0
            return real(images, wc, x0, diag, avoid, *a, **k)
        d.model_root = model_root
    return CC2(d).roots(n)


def test_a_finish_past_the_doubles_pole_is_dropped(water):
    # the dropped finish's root is missing; the search goes on to the next one, so compare with one root more
    plain = [r['omega'] for r in _roots(water, False, 4)]
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        got = [r['omega'] for r in _roots(water, True)]
    assert len(got) == 3 and all(np.isfinite(got))
    assert all(min(abs(w - p) for p in plain) < TOL for w in got)
    assert any(f['flag'] == 'ee_cc3_root_not_converged' and 'past the lowest doubles pole' in f['message']
               for f in flags)
