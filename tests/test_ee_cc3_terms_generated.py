"""The committed EE-CC3 term lists (ccsd/generated/ee_cc_sd_terms.py, cc3/generated/ee_cc3_triples_terms.py) are what
src/CodeGeneration/generate_ee_cc3_terms.py writes today, byte for byte (skipped where pdaggerq is missing)."""
import os

import pytest

from src.CodeGeneration.pdaggerq_interface import pdaggerq_available

pytestmark = pytest.mark.skipif(not pdaggerq_available(),
                                reason='pdaggerq is not installed: the generator cannot run')

CC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'SingleReference', 'CC')


@pytest.mark.parametrize('name, source', [(os.path.join('ccsd', 'generated', 'ee_cc_sd_terms.py'), 'sd_source'),
                                          (os.path.join('cc3', 'generated', 'ee_cc3_triples_terms.py'),
                                           'triples_source')])
def test_generator_reproduces_the_committed_term_lists(name, source):
    from src.CodeGeneration import generate_ee_cc3_terms
    with open(os.path.join(CC, name)) as fh:
        committed = fh.read()
    assert getattr(generate_ee_cc3_terms, source)() == committed
