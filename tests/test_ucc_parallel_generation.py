"""Generation of the UCC equations in a process pool and as a package of part files.

The text of a module must not depend on the number of workers, and a packaged module must give every function and
every intermediate bit for bit as the single file of the same variant (random inputs, Ne-free: no SCF needed).
"""
import importlib.util
import re
import sys

import numpy as np
import pytest

from src.CodeGeneration.ucc import generate as G
from src.SingleReference.CC.ucc.cache import UCCSpec, attachment_blocks, spin_blocks

SPECS = [UCCSpec(rank=2, bch=2, kmax=2),
         UCCSpec(rank=2, bch=2, kmax=2, spin='restricted'),
         UCCSpec(rank=2, bch=2, kmax=2, spin='restricted', dyson=True)]


@pytest.mark.parametrize('spec', SPECS, ids=lambda s: s.module_name())
def test_module_text_does_not_depend_on_workers(spec):
    assert G.module_source(spec, None, workers=3) == G.module_source(spec, None, workers=1)


def _load(path, name):
    loader_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(loader_spec)
    sys.modules[name] = module
    loader_spec.loader.exec_module(module)
    return module


def _inputs(spec, no, nv, rng):
    n = no + nv
    vals = []
    for a in G.restricted_arguments(spec):
        if a in ('o', 'v'):
            vals.append(slice(0, no) if a == 'o' else slice(no, n))
        elif a[0] in 'fg':
            vals.append(rng.standard_normal((n,) * (2 if a[0] == 'f' else 4)))
        else:
            k = int(a[1])
            vals.append(rng.standard_normal((nv,) * k + (no,) * k if a[0] == 't' else (no,) * k + (nv,) * k))
    return vals


@pytest.mark.parametrize('spec', [UCCSpec(rank=2, bch=2, kmax=3, spin='restricted'),
                                  UCCSpec(rank=2, bch=2, kmax=2, spin='restricted', dyson=True)],
                         ids=lambda s: s.module_name())
def test_package_equals_single_file(spec, tmp_path):
    base = spec.module_name()
    single_path = tmp_path / f'{base}_single.py'
    single_path.write_text(G.module_source(spec))
    files = G.package_sources(spec)
    assert len(files) > 2
    for suffix, text in files.items():
        (tmp_path / (f'{base}__{suffix}.py' if suffix else f'{base}.py')).write_text(text)
    single = _load(single_path, f'_single_{base}')
    pkg = _load(tmp_path / f'{base}.py', f'_pkg_{base}')
    no, nv = 3, 4
    rng = np.random.default_rng(11)
    args = _inputs(spec, no, nv, rng)
    names = re.findall(r'^def (\w+)\(', single_path.read_text(), re.M)
    blocks = set()
    for name in names:
        m = re.match(r'sigma(_ea)?(\d)(\d)_', name)
        if m:
            kl = (int(m.group(2)), int(m.group(3)))
            blocks.add(('ea',) + kl if m.group(1) else kl)
    i1, i2 = single.build_intermediates(blocks, *args), pkg.build_intermediates(blocks, *args)
    assert i1.keys() == i2.keys()
    assert all(np.array_equal(i1[k], i2[k]) for k in i1)
    for name in names:
        if name == 'build_intermediates':
            continue
        m = re.match(r'sigma(_ea)?(\d)(\d)_', name)
        if m:
            ea, l = bool(m.group(1)), int(m.group(3))
            pats = attachment_blocks(l) if ea else spin_blocks(l - 1, l, True)
            shape = (nv,) * l + (no,) * (l - 1) if ea else (nv,) * (l - 1) + (no,) * l
            rv = [rng.standard_normal(shape) for _ in pats]
            out1, out2 = getattr(single, name)(*rv, *args, i1), getattr(pkg, name)(*rv, *args, i2)
        else:
            out1, out2 = getattr(single, name)(*args), getattr(pkg, name)(*args)
        assert np.array_equal(out1, out2), name


def test_only_the_large_variants_are_packaged():
    assert not G.packaged(UCCSpec(rank=2, bch=4, kmax=2, spin='restricted'))
    assert not G.packaged(UCCSpec(rank=2, bch=3, kmax=3, spin='restricted'))
    assert not G.packaged(UCCSpec(rank=3, bch=4, kmax=3, spin='restricted', truncation='ucc3'))
