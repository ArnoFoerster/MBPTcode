"""Test files collect from tests/ without PYTHONPATH.

Most test modules import `src` and `tests` at the top with no sys.path line of
their own; tests/conftest.py puts the repository root on sys.path, so a bare
`pytest`, or one run from tests/, collects them as `python -m pytest` from the
root does. The check collects such a module in a subprocess whose working
directory is tests/ and whose environment has no PYTHONPATH, and first
confirms that the module still has no path line of its own (otherwise it
would pass without the conftest and check nothing).

Run: pytest tests/test_collects_without_pythonpath.py
"""
import ast
import os
import subprocess
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
#: A light module that imports `src` and `tests` before any sys.path line.
PROBE = 'test_one_settings.py'


def first_root_import(path):
    """Whether the module's top level imports `src` or `tests` before any
    statement that touches sys.path."""
    with open(path) as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if 'sys.path' in ast.unparse(node):
            return False
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or '']
        else:
            continue
        if any(m.split('.')[0] in ('src', 'tests') for m in mods):
            return True
    return False


def test_the_probe_has_no_path_line_of_its_own():
    assert first_root_import(os.path.join(TESTS, PROBE))


def test_a_module_without_a_path_line_collects_from_tests():
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    run = subprocess.run(
        [sys.executable, '-m', 'pytest', '--collect-only', '-q',
         '-p', 'no:cacheprovider', PROBE],
        cwd=TESTS, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-3000:]
    assert 'error' not in run.stdout.splitlines()[-1], run.stdout[-3000:]
