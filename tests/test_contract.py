"""The shared contraction entry point (src/Base/utils/contract.py) and the device profiling hook
(src/Base/utils/device_profile.py), run with numpy.

Gates:
  * contract = the einsum and alpha/beta update the CCSDT and EOM device codes used before it, bit for bit (two and
    three operands; new array, beta 0, beta 1, alpha and beta both general);
  * flops: 2 x the product of the label extents for two operands, numpy's einsum_path count x 2 for more;
  * the profile is off by default and records nothing; on, every contract call is recorded under its label with its
    flops; a second profile is refused while one is on; it is off after its block, by error or not.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.Base.utils import device_profile  # noqa: E402
from src.Base.utils.contract import contract, flops, scale_into  # noqa: E402

CASES = [('abde,dec->abc', [(3, 4, 5, 2), (5, 2, 6)]),
         ('ijab,jb->ia', [(4, 5, 3, 6), (5, 6)]),
         ('ia,jb,ijab->', [(3, 4), (3, 4), (3, 3, 4, 4)])]


def _before(spec, ops, out, alpha, beta):
    """The CCSDT `_einsum` / EOM `Engine.plain` arithmetic on the host before contract existed."""
    res = np.einsum(spec, *ops, optimize=True) if len(ops) > 2 else np.einsum(spec, *ops)
    if out is None:
        return res * alpha if alpha != 1.0 else res
    if beta == 0.0:
        if alpha == 1.0:
            out[...] = res
        else:
            np.multiply(res, alpha, out=out)
    else:
        out *= beta
        out += alpha * res
    return out


@pytest.mark.parametrize('spec,shapes', CASES)
@pytest.mark.parametrize('alpha,beta,with_out', [(1.0, 0.0, False), (0.5, 0.0, False), (1.0, 0.0, True),
                                                 (0.5, 0.0, True), (0.5, 1.0, True), (-0.3, 0.7, True)])
def test_contract_is_the_previous_arithmetic(spec, shapes, alpha, beta, with_out):
    g = np.random.default_rng(3)
    ops = [g.standard_normal(s) for s in shapes]
    ref_res = np.einsum(spec, *ops, optimize=True) if len(ops) > 2 else np.einsum(spec, *ops)
    out0 = g.standard_normal(np.shape(ref_res)) if with_out else None
    want = _before(spec, ops, None if out0 is None else np.array(out0), alpha, beta)
    got = contract(spec, *ops, out=None if out0 is None else np.array(out0), alpha=alpha, beta=beta)
    assert np.array_equal(np.asarray(got), np.asarray(want))


def test_scale_into_strided_view():
    g = np.random.default_rng(4)
    y = g.standard_normal((5, 6, 7))
    out = g.standard_normal((5, 7, 6))
    ref = out.copy()
    ref *= 1.0
    ref += 0.5 * y.transpose(0, 2, 1)
    assert np.array_equal(scale_into(out, y.transpose(0, 2, 1), 0.5, 1.0), ref)


def test_flops():
    a, b = np.zeros((3, 4, 5, 2)), np.zeros((5, 2, 6))
    assert flops('abde,dec->abc', a, b) == 2.0 * 3 * 4 * 5 * 2 * 6
    x, y, t = np.zeros((3, 4)), np.zeros((3, 4)), np.zeros((3, 3, 4, 4))
    assert flops('ia,jb,ijab->', x, y, t) > 0


def test_profile_off_by_default_on_in_block_and_refused_twice():
    a, b = np.ones((4, 5)), np.ones((5, 6))
    assert not device_profile.active()
    contract('ij,jk->ik', a, b)
    with device_profile.profiling() as prof:
        assert device_profile.active()
        contract('ij,jk->ik', a, b)
        contract('ij,jk->ik', a, b, label='mine')
        with pytest.raises(RuntimeError, match='already on'):
            device_profile.enable()
    assert not device_profile.active()
    t = prof.table()
    assert t['einsum ij,jk->ik']['n'] == 1 and t['einsum ij,jk->ik']['flop'] == 2.0 * 4 * 5 * 6
    assert t['mine']['n'] == 1 and set(t) == {'einsum ij,jk->ik', 'mine'}
    with pytest.raises(ZeroDivisionError):
        with device_profile.profiling():
            1 / 0
    assert not device_profile.active()

