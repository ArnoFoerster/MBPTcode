"""The UCC equation cache and generator without a molecule: a missing or stale module is refused and rewritten,
variants not built are refused, labels are order-general, generation imports no pdaggerq, and GENERATOR_VERSION is
raised whenever the generator's sources change.

The generated text depends on the commutator engine, the sigma emitter, the generator, the spin integration, the
shared emitters of pdaggerq_interface and codegen_common, and cache.py (spin_blocks orders the restricted
arguments). SOURCE_DIGEST pins their sha256 to GENERATOR_VERSION: an edit to any of them fails
test_generator_version_follows_its_sources until the version is raised (cache.py) and the digest recorded here, so a
module written by the old generator is never used.
"""
import hashlib
import os
import re
import subprocess
import sys

import pytest

from src.Base.numerics.numerics import Numerics
from src.CodeGeneration.ucc import commutator_engine as engine
from src.CodeGeneration.ucc.generate import GenerateUCC, module_source
from src.SingleReference.CC.ucc import cache
from src.SingleReference.CC.ucc.cache import GENERATOR_VERSION, UCCSpec

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: the sources the generated text depends on, relative to the repository
GENERATOR_SOURCES = [
    'src/CodeGeneration/ucc/commutator_engine.py',
    'src/CodeGeneration/hoisted_sigma_codegen.py',
    'src/CodeGeneration/ucc/generate.py',
    'src/CodeGeneration/ucc/dyson.py',
    'src/CodeGeneration/ucc/spin.py',
    'src/CodeGeneration/pdaggerq_interface.py',
    'src/CodeGeneration/codegen_common.py',
    'src/SingleReference/CC/ucc/cache.py',       # spin_blocks fixes the restricted argument order and names
]
#: GENERATOR_VERSION -> sha256 of GENERATOR_SOURCES (path, then bytes, in this order)
SOURCE_DIGEST = {5: 'f8311cfe5eacda441a6253d7c47062f7b6d8bf1765d31815264243dcaa8532b5',
                 6: '062f4f2dcc837e3df1e8c95017c3246c6624d5515fb86071fc0956f618755692',
                 7: '2c2bf7a7a4c45b93f5d528caffbd7782e8ca8ecc0cd2bd838b46576f414fd10d',
                 8: '63f3978c6766aad09ed461261745d9516ef32412b0a2e53f67f7c47e3f2f3ce3',
                 9: '4f1f15b153f542d5ff80888690fbf5f3409b8944d465bf91bb0dfa6345288b1e'}


def generator_digest():
    h = hashlib.sha256()
    for rel in GENERATOR_SOURCES:
        h.update(rel.encode())
        with open(os.path.join(REPO, rel), 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()


def test_generator_version_follows_its_sources():
    assert SOURCE_DIGEST.get(GENERATOR_VERSION) == generator_digest(), (
        'a generator source changed: raise GENERATOR_VERSION in src/SingleReference/CC/ucc/cache.py and record '
        f'SOURCE_DIGEST[{GENERATOR_VERSION + 1}] = {generator_digest()!r}')


def test_cache_refuses_missing_and_stale_modules_and_rewrites_them():
    spec = UCCSpec(rank=1, bch=2, kmax=1)
    path = spec.module_path()
    if os.path.exists(path):
        os.remove(path)
    with pytest.raises(ImportError, match='missing.*GenerateUCC'):
        cache.equations(spec)
    try:
        os.makedirs(cache.GENERATED_DIR, exist_ok=True)
        with open(path, 'w') as fh:
            fh.write(spec.key_line().replace('generator_version=', 'generator_version=0') + '\n')
        with pytest.raises(ImportError, match='stale'):
            cache.equations(spec)
        assert GenerateUCC(spec, log=None) == [path]
        assert GenerateUCC(spec, log=None) == []
        assert cache.equations(spec).UCC_KEY == spec.key_line()
    finally:
        if os.path.exists(path):
            os.remove(path)


@pytest.mark.parametrize('bad', [dict(dyson=True), dict(dyson=True, spin='restricted', kmax=1), dict(dyson=1),
                                 dict(spin='unrestricted'), dict(sector='ea'), dict(bch=1),
                                 dict(rank=0), dict(kmax=True), dict(bch=4, kmax=3),
                                 dict(bch=5, kmax=3, spin='restricted', dyson=True)])
def test_variants_not_built_are_refused(bad):
    with pytest.raises(ValueError):
        UCCSpec(**dict(dict(rank=2, bch=2, kmax=2), **bad))


def test_free_labels_are_order_general():
    """Bras of any class get distinct free labels (no fixed letter budget)."""
    labels = engine.Labels()
    ops, out = engine.ip_bra(7, labels)
    assert len(set(out)) == len(out) == 13
    ops, out = engine.ground_bra(6, labels)
    assert len(set(out)) == len(out) == 12


def test_generation_imports_no_pdaggerq():
    code = ("import sys; sys.modules['pdaggerq'] = None\n"
            "from src.SingleReference.CC.ucc.cache import UCCSpec\n"
            "from src.CodeGeneration.ucc.generate import module_source\n"
            "assert 'def sigma22' in module_source(UCCSpec(rank=2, bch=2, kmax=2))\n")
    env = dict(os.environ, PYTHONPATH=REPO)
    out = subprocess.run([sys.executable, '-c', code], cwd=REPO, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_numerics_refused():
    with pytest.raises(ValueError, match='conv_tol'):
        Numerics(ucc={'conv_tol': -1.0})
    with pytest.raises(ValueError, match='dense_limit'):
        Numerics(ucc={'dense_limit': -1})


def test_sigma_functions_free_each_prefix_after_its_last_read():
    """In every generated sigma function each r-dependent prefix is deleted once, after the last line that reads it: a
    call holds only the prefixes still to be read."""
    source = module_source(UCCSpec(rank=2, bch=2, kmax=2, spin='restricted', dyson=True))
    checked = 0
    for function in source.split('\ndef ')[1:]:
        lines = function.split('\n')
        deleted = {}
        for n, line in enumerate(lines):
            if line.startswith('    del '):
                for var in line[len('    del '):].split(', '):
                    deleted.setdefault(var, []).append(n)
        for n, line in enumerate(lines):
            m = re.match(r'    (_p\d+) = ', line)
            if not m:
                continue
            var = m.group(1)
            reads = [k for k, l in enumerate(lines)
                     if k > n and not l.startswith('    del ') and re.search(rf'\b{var}\b', l)]
            assert len(deleted.get(var, [])) == 1 and deleted[var][0] > max(reads, default=n), (function[:40], var)
            checked += 1
    assert checked


def test_four_commutators_with_3h2p_are_refused_naming_the_cause():
    with pytest.raises(ValueError, match='share almost no contraction prefixes'):
        UCCSpec(rank=2, bch=4, kmax=3, spin='restricted')
    UCCSpec(rank=2, bch=4, kmax=2, spin='restricted')


@pytest.mark.parametrize('kind,a,b,cap', [('ground', 2, None, 2), ('ion', 1, 2, 2), ('ion', 2, 2, 1)])
def test_order_pruning_equals_filtering_the_whole_element(kind, a, b, cap):
    """Dropping terms above the order cap while the commutators are expanded keeps exactly the terms of the whole
    element through that order (UCCSD, three commutators)."""
    order = {'g': 1, 'f': 0, 't2': 1, 'l2': 1}
    out = []
    for pruned in (False, True):
        labels = engine.Labels()
        if kind == 'ground':
            bra, _ = engine.ground_bra(a, labels)
            ket = None
        else:
            bra, _ = engine.ip_bra(a, labels)
            ket = engine.ip_ket(b, labels)
        extra = dict(order_cap=cap, factor_order=order) if pruned else {}
        terms = engine.hbar_element(bra, ket, 3, (2,), labels, set(labels.name), **extra)
        if not pruned:
            terms = [t for t in terms if engine.term_order(t, order) <= cap]
        out.append(sorted(map(tuple, engine.to_strings(terms, labels, exact=True))))
    assert out[0] == out[1] and out[0]
