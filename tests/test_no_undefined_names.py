"""Every name a module of src/ reads is defined in it, imported or built in.

A missing import raises NameError only when the line that uses the name runs,
so neither importing the module nor compiling it shows the mistake. The
symbol table of the standard library lists the names each scope reads from the
module; they are compared with the names the module binds, without importing
any module of src/.
"""
import builtins
import pathlib
import symtable

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / 'src'
# set by the import system, or by the class statement in a class body
IMPLICIT = {'__file__', '__name__', '__doc__', '__package__', '__spec__',
            '__loader__', '__path__', '__builtins__', '__annotations__',
            '__module__', '__qualname__'}


def scopes(table):
    yield table
    for child in table.get_children():
        yield from scopes(child)


def undefined_names(source, filename='<source>'):
    """[(name, scope, first line of the scope)] of the names `source` reads
    from its module and never binds there."""
    module = symtable.symtable(source, filename, 'exec')
    tables = list(scopes(module))
    bound = {s.get_name() for t in tables for s in t.get_symbols()
             if (t is module or s.is_declared_global())
             and (s.is_assigned() or s.is_imported() or s.is_namespace())}
    return sorted({(s.get_name(), t.get_name(), t.get_lineno())
                   for t in tables for s in t.get_symbols()
                   if s.is_referenced() and (t is module or s.is_global())
                   and s.get_name() not in bound | IMPLICIT
                   and not hasattr(builtins, s.get_name())})


def test_every_name_is_defined():
    paths = sorted(SRC.rglob('*.py'))
    assert paths
    missing = {str(p.relative_to(SRC)): names for p in paths
               if (names := undefined_names(p.read_text(encoding='utf-8'), str(p)))}
    assert not missing, missing


@pytest.mark.parametrize('source, names', [
    ('def f():\n    return g()\n', ['g']),
    ('class A:\n    def f(self):\n        return [g(x) for x in self.y]\n', ['g']),
    ('from m import g\ndef f():\n    return g()\n', []),
    ('def f():\n    global g\n    g = 1\ndef h():\n    return g\n', []),
    ('def f(g):\n    return lambda: g\n', []),
])
def test_the_scan_sees_a_missing_import(source, names):
    assert [n for n, *_ in undefined_names(source)] == names
