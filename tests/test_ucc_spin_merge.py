"""Merging of the spin-integrated UCC terms (src/CodeGeneration/ucc/spin.py): the merged terms of an element have the
value of the unmerged ones on random closed-shell tensors.

The tensors are cut from random spin-orbital tensors that are antisymmetric, spin conserving, real (the pair
symmetries of g, f symmetric) and invariant under the spin flip: exactly the relations the merge uses, and no other
closed-shell relation. The trial vector has no flip symmetry. Each element is summed term by term with numpy.einsum,
so the check does not go through the generated modules.
"""
import re
from itertools import permutations

import numpy as np
import pytest

from src.CodeGeneration.pdaggerq_interface import OCC_LETTERS
from src.CodeGeneration.ucc import spin
from src.CodeGeneration.ucc.commutator_engine import parity
from src.CodeGeneration.ucc.generate import element_terms
from src.SingleReference.CC.ucc.cache import UCCSpec, spin_blocks

#: merged vs unmerged sum, relative to the largest |element|: a few roundings of terms of size ~1
MERGE_TOL = 1e-12
NO, NV = 2, 3
FACTOR = re.compile(r'^(?:<(.*)\|\|(.*)>_(\w+)|(\w+)\((.*)\))$')


def _antisymmetrize(x, groups):
    for g in groups:
        out = np.zeros_like(x)
        for p in permutations(range(len(g))):
            axes = list(range(x.ndim))
            for k, pk in zip(g, p):
                axes[k] = g[pk]
            out += parity(list(p)) * np.transpose(x, axes)
        x = out
    return x


def _spin_mask(spaces, ms_shift, n_upper):
    """Mask of spin-orbital entries (index = 2 spatial + spin) whose spins balance: alpha count of the first
    n_upper axes minus that of the rest equals ms_shift and the same holds for the total count."""
    dims = [2 * (NO if s == 'o' else NV) for s in spaces]
    grids = np.meshgrid(*[np.arange(d) % 2 for d in dims], indexing='ij')
    up = sum(1 - grids[k] for k in range(n_upper))
    lo = sum(1 - grids[k] for k in range(n_upper, len(dims)))
    return (up - lo) == ms_shift


def _flip(x):
    """The tensor with every spin index flipped (alpha <-> beta), spin orbitals interleaved."""
    for ax in range(x.ndim):
        n = x.shape[ax]
        idx = np.arange(n) ^ 1
        x = np.take(x, idx, axis=ax)
    return x


def _random_so(rng, spaces, n_upper, groups, flip, ms_shift=0):
    x = rng.standard_normal([2 * (NO if s == 'o' else NV) for s in spaces])
    x *= _spin_mask(spaces, ms_shift, n_upper)
    x = _antisymmetrize(x, groups)
    if flip:
        x = x + _flip(x)
    return x


def _block(x, pattern):
    """The spatial block of a spin-orbital tensor for a spin pattern ('a' = even spin orbitals)."""
    sl = tuple(slice(0 if s == 'a' else 1, None, 2) for s in pattern)
    return x[sl]


def _closed_shell_tensors(rng, rank, kmax):
    o, v = 'o', 'v'
    nn = 2 * (NO + NV)
    so = {'f': _random_so_full(rng, nn)}
    g = rng.standard_normal([nn] * 4)
    g = g + g.transpose(2, 3, 0, 1)
    g = g + g.transpose(1, 0, 3, 2)
    g = _antisymmetrize(g, [(0, 1), (2, 3)])
    sp = np.arange(nn) % 2
    keep = ((sp[:, None, None, None] + sp[None, :, None, None]) == (sp[None, None, :, None] + sp[None, None, None, :]))
    g = g * keep
    g = g + _flip(g)
    so['g'] = g
    for n in range(1, rank + 1):
        t = _random_so(rng, [v] * n + [o] * n, n, [tuple(range(n)), tuple(range(n, 2 * n))], True)
        so[f't{n}'] = t
        so[f'l{n}'] = np.transpose(t, list(range(n, 2 * n)) + list(range(n)))
    for k in range(1, kmax + 1):
        groups = [gr for gr in (tuple(range(k - 1)), tuple(range(k - 1, 2 * k - 1))) if gr]
        so[f'r{k}'] = _random_so(rng, [v] * (k - 1) + [o] * k, k - 1, groups, False, ms_shift=-1)
    return so


def _random_so_full(rng, nn):
    f = rng.standard_normal((nn, nn))
    f = f + f.T
    sp = np.arange(nn) % 2
    f = f * (sp[:, None] == sp[None, :])
    return f + _flip(f)


def _array(so, name, labels):
    """The block named name (with spin suffix) indexed by labels' spaces."""
    base, pat = name.split('_')
    x = so[base]
    if base in ('f', 'g'):
        o = [slice(0, 2 * NO) if lab[0] in OCC_LETTERS else slice(2 * NO, None) for lab in labels]
        x = x[tuple(o)]
    return _block(x, pat)


def evaluate(terms, out, so):
    letters = {}
    res = None
    for term in terms:
        coef = float(term[0])
        ops, subs = [], []
        for fac in term[1:]:
            m = FACTOR.match(fac)
            if m.group(1) is not None:
                labels = m.group(1).split(',') + m.group(2).split(',')
                name = f'g_{m.group(3)}'
            else:
                labels, name = m.group(5).split(','), m.group(4)
            ops.append(_array(so, name, labels))
            subs.append(''.join(letters.setdefault(x, chr(97 + len(letters))) for x in labels))
        target = ''.join(letters.setdefault(x, chr(97 + len(letters))) for x in out)
        val = coef * np.einsum(','.join(subs) + '->' + target, *ops)
        res = val if res is None else res + val
    return res


CASES = [('ground', 0, None, 2), ('ground', 1, None, 2), ('ground', 2, None, 2), ('ion', 1, 2, 2), ('ion', 2, 2, 2),
         ('ground', 2, None, 3), ('ion', 2, 1, 3), ('ion', 2, 2, 3)]


@pytest.mark.parametrize('kind,a,b,bch', CASES)
def test_merged_terms_equal_the_unmerged_ones(kind, a, b, bch):
    spec = UCCSpec(rank=2, bch=bch, kmax=2, spin='restricted')
    out, terms = element_terms(kind, a, b, spec)
    so = _closed_shell_tensors(np.random.default_rng(7), 2, 2)
    pats = (spin_blocks(a, a, False) if a else ['']) if kind == 'ground' else spin_blocks(a - 1, a, True)
    for pat in pats:
        spins = dict(zip(out, pat))
        plain = spin.integrate(terms, spins)
        merged = spin.integrate(terms, spins, merge=True)
        assert len(merged) < len(plain)
        x, y = evaluate(plain, out, so), evaluate(merged, out, so)
        assert np.max(np.abs(x)) > 1e-3
        assert np.max(np.abs(x - y)) < MERGE_TOL * np.max(np.abs(x)), (pat, np.max(np.abs(x - y)))


def test_a_term_vanishing_by_its_own_symmetry_is_dropped():
    """g_aaaa(p,p,r,s) with a repeated summed label in an antisymmetric pair is zero."""
    terms = [(spin.Fraction(1), [('g_aaaa', ('m0', 'm0', 'i0', 'a0'))])]
    assert spin.merge_terms(terms, {'i0', 'a0'}) == []


def test_flip_pairs_merge_into_one_representative():
    """t2_bbbb and t2_aaaa with the same labels are one term after the merge (closed shell)."""
    terms = [(spin.Fraction(1), [('t2_aaaa', ('a0', 'e0', 'i0', 'm0')), ('f_aa', ('m0', 'e0'))]),
             (spin.Fraction(1), [('t2_bbbb', ('a0', 'e0', 'i0', 'm0')), ('f_bb', ('m0', 'e0'))])]
    merged = spin.merge_terms(terms, {'i0', 'a0'})
    assert len(merged) == 1 and merged[0][0] == 2
