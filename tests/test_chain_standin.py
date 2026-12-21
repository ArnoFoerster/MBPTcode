"""The shared `ExcitedStateChain` stand-in (`tests/chain_standin.py`) covers
every field `ExcitedStateChain.__init__` sets, so a new field there breaks
this one test, with the field named, instead of every test that builds the
chain without a molecule."""
import ast
import inspect
import textwrap

from src.gradients.gwbse.excited_state import ExcitedStateChain
from tests.chain_standin import MEAN_FIELD_FIELDS, chain_standin, standin_fields


def init_fields():
    """Every `self.<name> = ...` target in `ExcitedStateChain.__init__`."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(ExcitedStateChain.__init__)))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                for e in getattr(target, 'elts', [target]):
                    if (isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name)
                            and e.value.id == 'self'):
                        names.add(e.attr)
    return names


def test_the_standin_sets_every_init_field():
    missing = init_fields() - set(standin_fields()) - set(MEAN_FIELD_FIELDS)
    assert not missing, f'add to tests/chain_standin.py: {sorted(missing)}'


def test_each_standin_owns_its_containers():
    a, b = chain_standin(), chain_standin(nocc=5)
    assert a.qp_refit_orbitals is not b.qp_refit_orbitals
    assert a.follow_log is not b.follow_log and b.nocc == 5
