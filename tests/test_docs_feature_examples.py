"""The python blocks of the feature pages in docs/methods, and the new
examples, run as published.

A page's blocks belong together: a later one may use names of an earlier one,
as a reader would who types them one after another. `run_page` puts them into
one script, runs it in an empty directory and checks each block's output
against the ```text block that follows it, number by number, to the last
printed digit and PRINTED_DIGITS more. An example is checked the same way
against the output quoted for it on the page (`quoted_output`).

A quoted number may change in its last digits with the BLAS library, so the
comparison allows PRINTED_DIGITS units of the last printed digit; numbers
below SMALL (forces at a minimum, differences of energies) are only required
to stay below it. A number printed to all its digits is compared to ROUND_OFF
of its size, and the lines of UNCERTAIN to the error the page states for them.
"""
import os
import re
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PAGES = os.path.join(REPO, 'docs', 'methods')
PRINTED_DIGITS = 3
SMALL = 1e-3
ROUND_OFF = 1e-8
#: How a line starts -> eV: the upper levels of aluminium lie far from the
#: Fermi level, and the page gives 0.025 eV as the error of their continuation
#: from the imaginary axis; another BLAS library moves them by that much.
UNCERTAIN = {'band 1: PBE': 0.03, 'eigenvalues of the quasiparticle': 0.03}
MARK = '@@ block '
NUMBER = re.compile(r'[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?')

#: The pages whose python blocks run one after another in one script; a tuple
#: names the ones that run (counted from 0) where the others are single lines
#: for a slab the reader has built already.
FEATURE_PAGES = {'../getting-started.md': None,
                 'quasiparticle-schemes.md': None,
                 'geometry-optimization.md': None,
                 'solvated-excited-states.md': None,
                 'vibrations.md': None,
                 'steom.md': None,
                 'triplet-transfer-and-annihilation.md': None,
                 'periodic.md': None,
                 'periodic-metals-and-slabs.md': (0, 1, 5),
                 'periodic-scgw.md': None}
#: Example -> the page that quotes its output.
EXAMPLES = {
    '27_quasiparticle_schemes.py': 'quasiparticle-schemes.md',
    '28_solvated_excited_states.py': 'solvated-excited-states.md',
    '29_solvated_excited_state_minimum.py': 'solvated-excited-states.md',
    '30_vibrations_in_gas_and_solvent.py': 'vibrations.md',
    '31_vibrational_circular_dichroism.py': 'vibrations.md',
    '32_steom_gw_bse.py': 'steom.md',
    '33_triplet_annihilation.py': 'triplet-transfer-and-annihilation.md',
    '34_crystal_gw_bse.py': 'periodic.md',
    '35_metal_quasiparticles.py': 'periodic-metals-and-slabs.md',
    '36_metal_slab.py': 'periodic-metals-and-slabs.md',
    '37_periodic_scgw.py': 'periodic-scgw.md',
}


def read(page):
    with open(os.path.join(PAGES, page)) as f:
        return f.read()


def fenced(page):
    """[(language, text, where it starts)] of the page's fenced blocks."""
    return [(m.group(1), textwrap.dedent(m.group(2)), m.start()) for m in
            re.finditer(r'^ *```(\w+)\n(.*?)^ *```', read(page), re.S | re.M)]


def python_blocks(page):
    """[(code, its output on the page or None)]: the ```text block after it,
    unless the text between the two names an example, whose output it is."""
    text, blocks, pairs = read(page), fenced(page), []
    for i, (language, code, start) in enumerate(blocks):
        if language != 'python':
            continue
        quoted = None
        if i + 1 < len(blocks) and blocks[i + 1][0] == 'text':
            _, output, at = blocks[i + 1]
            quoted = None if 'examples/' in text[start:at] else output
        pairs.append((code, quoted))
    return pairs


def quoted_output(example):
    """The first ```text block after the example's name on its page that is
    not the output of a python block."""
    page = EXAMPLES[example]
    at = read(page).index(f'examples/{example}')
    of_blocks = {quoted for _, quoted in python_blocks(page)}
    return next(text for language, text, start in fenced(page)
                if language == 'text' and start > at and text not in of_blocks)


def run(script, where):
    env = dict(os.environ,
               PYTHONPATH=REPO + os.pathsep + os.environ.get('PYTHONPATH', ''))
    out = subprocess.run([sys.executable, '-W', 'ignore', script], cwd=where,
                         env=env, capture_output=True, text=True, timeout=3000)
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout


def assert_same(got, quoted, what):
    """The same words, and the same numbers to a few units of the last
    printed digit. numpy pads a shorter number inside a bracket."""
    def lines(text):
        return [' '.join(line.split()).replace(' ]', ']').replace('[ ', '[')
                for line in text.splitlines() if line.strip()]

    ours, theirs = lines(got), lines(quoted)
    assert [NUMBER.sub('#', x) for x in ours] == [
        NUMBER.sub('#', x) for x in theirs], (
        f'{what} printed\n{got}\nand the page quotes\n{quoted}')
    for line, wanted in zip(ours, theirs):
        error = next((e for start, e in UNCERTAIN.items()
                      if wanted.startswith(start)), 0.0)
        for a, b in zip(NUMBER.findall(line), NUMBER.findall(wanted)):
            digits = len(b.partition('.')[2].partition('e')[0])
            x, y = float(a), float(b)
            size = max(abs(x), abs(y))
            allowed = max(1.001 * PRINTED_DIGITS * 10.0 ** (-digits),
                          ROUND_OFF * size, error)
            assert abs(x - y) <= allowed or size < SMALL, (
                f'{what}: {a} where the page quotes {b}\n{got}')


@pytest.mark.parametrize('page', FEATURE_PAGES)
def test_the_blocks_of_a_page_run(page, tmp_path):
    pairs = python_blocks(page)
    if FEATURE_PAGES[page] is not None:
        pairs = [pairs[i] for i in FEATURE_PAGES[page]]
    assert pairs, f'{page} has no python block'
    script = tmp_path / 'page.py'
    script.write_text('\n'.join(f'print({MARK + str(i)!r})\n{code}'
                                for i, (code, _) in enumerate(pairs)))
    where = tmp_path / 'run'
    where.mkdir()
    parts = run(str(script), str(where)).split(MARK)[1:]
    assert len(parts) == len(pairs)
    for i, (part, (_, quoted)) in enumerate(zip(parts, pairs)):
        if quoted is not None:
            assert_same(part.partition('\n')[2], quoted, f'{page} block {i}')


@pytest.mark.parametrize('example', sorted(EXAMPLES))
def test_an_example_prints_what_its_page_quotes(example, tmp_path):
    got = run(os.path.join(REPO, 'examples', example), str(tmp_path))
    assert_same(got, quoted_output(example), example)
