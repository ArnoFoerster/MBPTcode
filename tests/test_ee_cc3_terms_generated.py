"""The committed EE-CC3 term lists (ccsd/generated/ee_cc_sd_terms.py, cc3/generated/ee_cc3_triples_terms.py) are what
src/CodeGeneration/generate_ee_cc3_terms.py writes today (skipped where pdaggerq is missing): the same header, and
the same terms with the same coefficients. The order of the terms and of the factors inside one term is free: pdaggerq
keeps both in hash maps, whose order the C++ library decides, so a list written on Linux and one written on macOS
differ there."""
import ast
import os

import pytest

from src.CodeGeneration.pdaggerq_interface import pdaggerq_available

pytestmark = pytest.mark.skipif(not pdaggerq_available(),
                                reason='pdaggerq is not installed: the generator cannot run')

CC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'SingleReference', 'CC')


def terms_of(source):
    """(header, TERMS with the terms and the factors of every term sorted) of a generated module's text."""
    header, body = source.split('TERMS = ', 1)

    def ordered(node):
        if 'terms' not in node:
            return {key: ordered(value) for key, value in node.items()}
        return {**node, 'terms': sorted(((term[0], sorted(term[1]), *term[2:]) for term in node['terms']), key=repr)}
    return header, ordered(ast.literal_eval(body))


@pytest.mark.parametrize('name, source', [(os.path.join('ccsd', 'generated', 'ee_cc_sd_terms.py'), 'sd_source'),
                                          (os.path.join('cc3', 'generated', 'ee_cc3_triples_terms.py'),
                                           'triples_source')])
def test_generator_reproduces_the_committed_term_lists(name, source):
    from src.CodeGeneration import generate_ee_cc3_terms
    with open(os.path.join(CC, name)) as fh:
        committed = fh.read()
    assert terms_of(getattr(generate_ee_cc3_terms, source)()) == terms_of(committed)
